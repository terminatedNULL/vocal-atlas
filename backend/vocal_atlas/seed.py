"""Seeded demo project: synthetic songbird videos with partial human labels, so the dashboard is
never empty on first launch. Run: python -m vocal_atlas.seed [--videos 12] [--minutes 2]"""
import argparse
import json
from pathlib import Path

from sqlalchemy import select

from .config import get_settings
from .db import init_db, session_scope
from .models import ContextLabel, Project, ReferenceCall, Video
from .storage import storage
from .synth import CONTEXTS, INDIVIDUALS, make_dataset

BIRD_DEFAULTS = dict(species="Songbird (synthetic demo)", setting="field", freq_min_hz=1000.0, freq_max_hz=12000.0)


def create_bird_project(name="Garden songbirds (demo)", is_demo=True, **params) -> int:
    with session_scope() as s:
        p = Project(name=name, **BIRD_DEFAULTS, individuals=list(INDIVIDUALS), contexts=list(CONTEXTS),
                    encoder=get_settings().default_encoder, params=params, is_demo=is_demo)
        s.add(p)
        s.flush()
        return p.id


def add_video(project_id: int, path: Path, meta: dict | None = None) -> int:
    with session_scope() as s:
        v = Video(project_id=project_id, filename=path.name, storage_key="", meta=meta or {})
        s.add(v)
        s.flush()
        key = f"projects/{project_id}/videos/{v.id}/original{path.suffix}"
        storage().put_file(key, path)
        v.storage_key = key
        return v.id


def add_truth(video_id: int, truth: dict, label_fraction: float = 1.0, reference_span_s: float | None = None,
              labeler: str = "demo-annotator", rng=None):
    """Write ground-truth episodes as human context labels (a fraction of them) and exhaustive call
    boxes for the first `reference_span_s` seconds (detection precision/recall sample)."""
    import numpy as np

    rng = rng or np.random.default_rng(video_id)
    with session_scope() as s:
        v = s.get(Video, video_id)
        for ep in truth["episodes"]:
            if rng.random() < label_fraction:
                s.add(ContextLabel(project_id=v.project_id, video_id=video_id, start_s=ep["start"], end_s=ep["end"],
                                   label=ep["context"], source="human", labeler=labeler))
        if reference_span_s:
            span = min(reference_span_s, truth["duration_s"])
            for c in truth["calls"]:
                if c["offset"] <= span:
                    s.add(ReferenceCall(video_id=video_id, onset_s=c["onset"], offset_s=c["offset"],
                                        call_type=c["type"], individual=c["individual"], sample_start_s=0.0,
                                        sample_end_s=span))


def seed_demo(n_videos: int = 12, minutes: float = 2.0, cache_dir: Path | None = None, process: bool = True) -> int:
    from .pipeline import start_video

    cache = Path(cache_dir or get_settings().data_dir / "demo_cache")
    items = make_dataset(cache, n_videos, minutes * 60, seed=1)
    pid = create_bird_project()
    import numpy as np

    rng = np.random.default_rng(3)
    vids = []
    for i, (path, truth) in enumerate(items):
        vid = add_video(pid, path, truth.get("meta"))
        # ~60% of episodes labeled by a person; references on the first three videos (exhaustive sample)
        add_truth(vid, truth, label_fraction=0.6, reference_span_s=truth["duration_s"] if i < 3 else None, rng=rng)
        vids.append(vid)
    if process:
        for vid in vids:
            start_video(pid, vid)
        if get_settings().sync_jobs:
            # Inline mode: run the global steps once everything is in (re-cluster chains sequences + retrain).
            from .jobs import enqueue

            enqueue(pid, None, "recluster", "vocal_atlas.clustering.job_recluster", pid)
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=12)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--if-empty", action="store_true", help="only seed when there are no projects")
    a = ap.parse_args()
    init_db()
    if a.if_empty:
        with session_scope() as s:
            if s.scalars(select(Project.id)).first():
                print("projects exist; not seeding")
                return
    pid = seed_demo(a.videos, a.minutes)
    print(json.dumps({"project_id": pid}))


if __name__ == "__main__":
    main()
