"""Suggested context labels from a video-language model (optional).

Configure any OpenAI-compatible chat endpoint that accepts images (VA_VLM_API_BASE, VA_VLM_API_KEY,
VA_VLM_MODEL). Around calls, keyframes are sampled every few seconds and the model is asked to pick
one of the project's context labels. Results are stored as source="vlm" suggestions; they are not
used as ground truth until a person accepts them (or the project opts in via label_sources).

Pose-based behaviour features (DeepLabCut SuperAnimal / SLEAP) plug in the same way: write
ContextLabel rows with source="pose".
"""
import base64
import subprocess
import tempfile
from pathlib import Path

import httpx
from sqlalchemy import delete, select

from . import versions
from .config import get_settings
from .db import session_scope
from .models import Call, ContextLabel, Project, Video
from .storage import storage

PROMPT = (
    "You are helping an animal-behaviour researcher label video of {species}. Look at these frames from "
    "a {span:.0f}-second window. Which ONE of these behavioural contexts best describes what the animals "
    "are doing: {labels}? If none fits or you cannot tell, answer 'unknown'. Reply with the label only."
)


def configured() -> bool:
    s = get_settings()
    return bool(s.vlm_api_base and s.vlm_model)


def _frames(video_path: Path, times: list[float]) -> list[str]:
    out = []
    with tempfile.TemporaryDirectory() as d:
        for i, t in enumerate(times):
            jpg = Path(d) / f"{i}.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, t):.2f}", "-i", str(video_path),
                            "-frames:v", "1", "-vf", "scale=512:-2", str(jpg)], check=False)
            if jpg.exists():
                out.append(base64.b64encode(jpg.read_bytes()).decode())
    return out


def _ask(frames, species, labels, span):
    s = get_settings()
    content = [{"type": "text", "text": PROMPT.format(species=species, span=span, labels=", ".join(labels))}]
    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}} for f in frames]
    r = httpx.post(f"{s.vlm_api_base.rstrip('/')}/chat/completions", timeout=60,
                   headers={"Authorization": f"Bearer {s.vlm_api_key}"} if s.vlm_api_key else {},
                   json={"model": s.vlm_model, "messages": [{"role": "user", "content": content}],
                         "max_tokens": 10, "temperature": 0})
    r.raise_for_status()
    ans = r.json()["choices"][0]["message"]["content"].strip().lower().strip(".")
    return next((lab for lab in labels if lab.lower() == ans), None)


def suggest_for_video(ctx, video_id: int, window_s: float = 5.0) -> int | None:
    if not configured():
        return None
    with session_scope() as s:
        v = s.get(Video, video_id)
        proj = s.get(Project, v.project_id)
        if not v.has_video:
            return 0
        calls = s.execute(select(Call.onset_s).where(Call.video_id == video_id).order_by(Call.onset_s)).all()
        labels, species, key = list(proj.contexts), proj.species, v.storage_key
        mv = versions.get_or_create(s, proj.id, "vlm", get_settings().vlm_model, {"window_s": window_s,
                                                                                  "prompt": PROMPT})
        mv_id = mv.id
        s.execute(delete(ContextLabel).where(ContextLabel.video_id == video_id, ContextLabel.source == "vlm"))
    # one query per window that contains calls
    windows = sorted({int(c.onset_s // window_s) for c in calls})
    path = storage().local_path(key)
    n = 0
    for i, w in enumerate(windows):
        t0 = w * window_s
        frames = _frames(path, [t0 + 0.5, t0 + window_s / 2, t0 + window_s - 0.5])
        try:
            lab = _ask(frames, species, labels, window_s)
        except Exception:
            lab = None
        if lab:
            with session_scope() as s:
                s.add(ContextLabel(project_id=ctx.project_id, video_id=video_id, start_s=t0, end_s=t0 + window_s,
                                   label=lab, source="vlm", labeler=get_settings().vlm_model, confidence=0.5,
                                   accepted=None, model_version_id=mv_id))
            n += 1
        ctx.progress((i + 1) / len(windows), vlm_suggestions=n)
    return n
