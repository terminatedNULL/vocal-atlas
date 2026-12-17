"""Synthetic songbird videos with planted ground truth.

Used for the seeded demo project and for every acceptance test: call types, individuals, context
episodes, context->call associations and within-bout sequence motifs are all known, so detection
precision/recall, cluster ARI, heatmap recovery and sequence perplexity can be checked objectively.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

SR = 44100
CALL_TYPES = ["chip", "whistle", "trill", "upsweep", "buzz", "twonote"]
CONTEXTS = ["feeding", "alarm", "contact", "courtship", "aggression", "resting"]
INDIVIDUALS = {"Ada": 0.95, "Bo": 1.0, "Cy": 1.06}

# Planted associations: P(call type | context)
EMISSION = {
    "alarm": {"chip": 0.85, "buzz": 0.10, "upsweep": 0.05},
    "feeding": {"trill": 0.60, "chip": 0.15, "whistle": 0.15, "upsweep": 0.10},
    "contact": {"whistle": 0.50, "upsweep": 0.40, "twonote": 0.10},
    "courtship": {"twonote": 0.55, "trill": 0.30, "whistle": 0.15},
    "aggression": {"buzz": 0.70, "chip": 0.20, "upsweep": 0.10},
    "resting": {"whistle": 0.50, "upsweep": 0.50},
}
# Planted within-bout transitions (motifs): P(next | prev) override with this probability.
MOTIFS = {
    ("courtship", "twonote"): ("trill", 0.75),
    ("courtship", "trill"): ("twonote", 0.6),
    ("alarm", "chip"): ("chip", 0.85),
    ("contact", "whistle"): ("upsweep", 0.7),
}
CALLS_PER_MIN = {"alarm": 40, "feeding": 22, "contact": 18, "courtship": 22, "aggression": 20, "resting": 4}
CONTEXT_COLORS = {
    "feeding": (60, 140, 60), "alarm": (40, 40, 170), "contact": (150, 110, 40),
    "courtship": (140, 60, 140), "aggression": (30, 90, 180), "resting": (90, 90, 90),
}


def _env(n, attack=0.15, release=0.3):
    e = np.ones(n)
    a, r = max(1, int(n * attack)), max(1, int(n * release))
    e[:a] = np.linspace(0, 1, a) ** 1.5
    e[-r:] = np.linspace(1, 0, r) ** 1.5
    return e


def _sweep(f0, f1, dur, rng, harm=0.15, curve=1.0):
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    f = f0 + (f1 - f0) * t**curve
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + harm * np.sin(2 * ph)
    return y * _env(n)


def synth_call(kind: str, pitch: float, rng: np.random.Generator) -> np.ndarray:
    j = lambda x: x * rng.uniform(0.96, 1.04)  # noqa: E731
    if kind == "chip":
        return _sweep(j(6500) * pitch, j(3500) * pitch, j(0.045), rng, curve=0.6)
    if kind == "whistle":
        n = int(j(0.22) * SR)
        t = np.arange(n) / SR
        f = j(3000) * pitch * (1 + 0.01 * np.sin(2 * np.pi * 18 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        return (np.sin(ph) + 0.3 * np.sin(2 * ph)) * _env(n, 0.2, 0.25)
    if kind == "trill":
        parts = []
        for _ in range(7):
            parts.append(_sweep(j(4200) * pitch, j(5000) * pitch, 0.015, rng, harm=0.05))
            parts.append(np.zeros(int(0.011 * SR)))
        return np.concatenate(parts[:-1])
    if kind == "upsweep":
        return _sweep(j(2000) * pitch, j(5500) * pitch, j(0.13), rng, curve=1.4)
    if kind == "buzz":
        n = int(j(0.16) * SR)
        noise = rng.standard_normal(n)
        spec = np.fft.rfft(noise)
        fr = np.fft.rfftfreq(n, 1 / SR)
        spec[(fr < 4500 * pitch) | (fr > 7500 * pitch)] = 0
        y = np.fft.irfft(spec, n)
        y = y / (np.abs(y).max() + 1e-9)
        am = 0.6 + 0.4 * np.sin(2 * np.pi * 90 * np.arange(n) / SR)
        return y * am * _env(n, 0.1, 0.2)
    if kind == "twonote":
        a = _sweep(j(3600) * pitch, j(3550) * pitch, 0.08, rng, harm=0.2)
        b = _sweep(j(2600) * pitch, j(2550) * pitch, 0.09, rng, harm=0.2)
        return np.concatenate([a, np.zeros(int(0.022 * SR)), b])
    raise ValueError(kind)


def _pink(n, rng):
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[1:] /= np.sqrt(f[1:] / 100)
    spec[0] = 0
    y = np.fft.irfft(spec, n)
    return y / (y.std() + 1e-9)


def _choose(dist: dict, rng):
    keys = list(dist)
    p = np.array([dist[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def generate_audio(duration_s: float, rng: np.random.Generator, episodes=None):
    n = int(duration_s * SR)
    y = 0.006 * _pink(n, rng)
    # low rumble (wind/traffic) outside the bird band
    t = np.arange(n) / SR
    y += 0.01 * np.sin(2 * np.pi * 60 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t))
    if episodes is None:
        episodes, t0 = [], 0.0
        while t0 < duration_s - 3:
            d = float(rng.uniform(10, 28))
            ctx = CONTEXTS[rng.integers(len(CONTEXTS))]
            episodes.append({"start": t0, "end": min(duration_s, t0 + d), "context": ctx})
            t0 += d
    calls = []
    for ep in episodes:
        ctx = ep["context"]
        t = ep["start"] + rng.uniform(0.3, 1.5)
        rate = CALLS_PER_MIN[ctx] / 60.0
        while t < ep["end"] - 0.5:
            bout_len = int(rng.integers(2, 7)) if ctx != "resting" else 1
            who = list(INDIVIDUALS)[rng.integers(len(INDIVIDUALS))]
            prev = None
            for _ in range(bout_len):
                if prev is not None and (ctx, prev) in MOTIFS and rng.random() < MOTIFS[(ctx, prev)][1]:
                    kind = MOTIFS[(ctx, prev)][0]
                else:
                    kind = _choose(EMISSION[ctx], rng)
                sig = synth_call(kind, INDIVIDUALS[who], rng)
                amp = 10 ** (rng.uniform(-44, -12) / 20)
                i0 = int(t * SR)
                if i0 + len(sig) >= n or t >= ep["end"]:
                    break
                y[i0 : i0 + len(sig)] += amp * sig
                calls.append({"onset": t, "offset": t + len(sig) / SR, "type": kind, "individual": who,
                              "context": ctx})
                prev = kind
                t += len(sig) / SR + rng.uniform(0.12, 0.35)
            t += rng.exponential(1 / rate) + 0.8
    # a few broadband clicks (non-call distractors)
    for _ in range(int(duration_s / 20)):
        i0 = int(rng.uniform(0, duration_s - 0.01) * SR)
        y[i0 : i0 + 40] += 0.05 * rng.standard_normal(40)
    y = np.clip(y, -0.99, 0.99).astype(np.float32)
    return y, calls, episodes


def render_video(out: Path, y: np.ndarray, episodes: list, duration_s: float, fps: int = 4,
                 size=(320, 180), audio_codec="aac"):
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = out.with_suffix(".tmp.wav")
    sf.write(wav, y, SR, subtype="PCM_16")
    w, h = size
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
         "-c:a", audio_codec, *(["-b:a", "192k"] if audio_codec == "aac" else []), "-shortest", str(out)],
        stdin=subprocess.PIPE,
    )
    n_frames = int(duration_s * fps)
    frame = np.zeros((h, w, 3), np.uint8)
    for i in range(n_frames):
        t = i / fps
        ep = next((e for e in episodes if e["start"] <= t < e["end"]), episodes[-1])
        frame[:] = CONTEXT_COLORS[ep["context"]]
        cx = int(w / 2 + w / 3 * np.sin(t * 0.7))
        cy = int(h / 2 + h / 4 * np.cos(t * 1.1))
        cv2.circle(frame, (cx, cy), 14, (40, 200, 230), -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (cx + 9, cy - 5), 3, (20, 20, 20), -1, lineType=cv2.LINE_AA)
        cv2.putText(frame, f"{t:6.1f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1,
                    cv2.LINE_AA)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    wav.unlink(missing_ok=True)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed rendering synthetic video")


def make_video(out: Path, duration_s: float, seed: int, meta: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    y, calls, episodes = generate_audio(duration_s, rng)
    render_video(out, y, episodes, duration_s)
    truth = {"calls": calls, "episodes": episodes, "duration_s": duration_s, "seed": seed, "meta": meta or {}}
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def make_dataset(out_dir: Path, n_videos: int, duration_s: float, seed: int = 0) -> list[tuple[Path, dict]]:
    out_dir = Path(out_dir)
    items = []
    for i in range(n_videos):
        meta = {
            "recorded_at": f"2026-0{1 + i % 6}-{10 + i % 18:02d}",
            "location": ["Feeder garden", "Hedge line"][i % 2],
            "camera": ["cam-A", "cam-B"][(i // 2) % 2],
            "on_screen": list(INDIVIDUALS),
        }
        p = out_dir / f"bird_{seed}_{i:03d}.mp4"
        if p.exists() and p.with_suffix(".truth.json").exists():
            truth = json.loads(p.with_suffix(".truth.json").read_text())
        else:
            truth = make_video(p, duration_s, seed * 1000 + i, meta)
        items.append((p, truth))
    return items
