"""Call detection.

Default detector ("energy"): a band-limited, noise-whitened energy detector with hysteresis. It runs on
CPU in streaming chunks, so hour-long files never sit in memory as a spectrogram.

Optional "agile" filter: once a project has embeddings and a few human-confirmed calls / noise examples,
a linear classifier on encoder embeddings (Perch-style agile modeling) re-scores detections.
"""
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from . import audio

DEFAULTS = {
    "det_hi_db": 9.0,      # SNR to start a call
    "det_lo_db": 4.5,      # SNR to keep a call going (hysteresis)
    "det_min_dur_s": 0.02,
    "det_merge_gap_s": 0.03,
    "det_max_dur_s": 3.0,
    "det_low_conf": 0.5,
}


@dataclass
class Detection:
    onset_s: float
    offset_s: float
    freq_low_hz: float
    freq_high_hz: float
    confidence: float
    peak_snr_db: float


def _frame_snr(path, fmin, fmax, chunk_s=60.0):
    info = sf.info(str(path))
    sr = info.samplerate
    total = info.duration
    n_fft = int(2 ** np.ceil(np.log2(sr * 0.0116)))
    hop = n_fft // 4
    snr_all, t0 = [], 0.0
    pad = n_fft / sr
    while t0 < total:
        t1 = min(total, t0 + chunk_s)
        y, _ = audio.load(path, max(0, t0 - pad), min(total, t1 + pad))
        S, freqs, _ = audio.stft_db(y, sr, n_fft=n_fft, hop=hop)
        band = (freqs >= fmin) & (freqs <= min(fmax, sr / 2 - 1))
        Sb = S[band]
        floor = np.median(Sb, axis=1, keepdims=True)  # per-bin noise floor (whitening)
        snr = Sb - floor
        k = max(1, int(0.05 * snr.shape[0]))
        top = np.sort(snr, axis=0)[-k:].mean(axis=0)  # mean of the strongest 5% of bins per frame
        top = top - np.median(top)  # the noise-only level of this statistic becomes 0 dB
        # keep only frames belonging to [t0, t1)
        times = np.arange(len(top)) * hop / sr + max(0, t0 - pad)
        keep = (times >= t0) & (times < t1)
        snr_all.append(top[keep])
        t0 = t1
    snr = np.concatenate(snr_all) if snr_all else np.zeros(0)
    # light smoothing (3 frames)
    if len(snr) > 3:
        snr = np.convolve(snr, np.ones(3) / 3, mode="same")
    return snr, hop / sr, sr


def _segments(snr, dt, hi, lo, min_dur, merge_gap, max_dur):
    above_lo = snr > lo
    segs, i, n = [], 0, len(snr)
    while i < n:
        if snr[i] > hi:
            a = i
            while a > 0 and above_lo[a - 1]:
                a -= 1
            b = i
            while b < n - 1 and above_lo[b + 1]:
                b += 1
            segs.append([a, b])
            i = b + 1
        else:
            i += 1
    merged = []
    for a, b in segs:
        if merged and (a - merged[-1][1]) * dt <= merge_gap and (b - merged[-1][0]) * dt <= max_dur:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        dur = (b - a + 1) * dt
        if dur >= min_dur:
            out.append((a * dt, (b + 1) * dt, float(snr[a : b + 1].max())))
    return out


def _band(path, onset, offset, fmin, fmax):
    y, sr = audio.load(path, max(0, onset - 0.05), offset + 0.05)
    if len(y) < 64:
        return fmin, fmax
    S, freqs, hop = audio.stft_db(y, sr)
    band = (freqs >= fmin) & (freqs <= min(fmax, sr / 2 - 1))
    Sb, fb = S[band], freqs[band]
    n_pre = max(1, int(0.05 * sr / hop))
    floor = np.median(S[band][:, : n_pre], axis=1) if Sb.shape[1] > n_pre else np.median(Sb, axis=1)
    prof = (Sb[:, n_pre:-n_pre or None] if Sb.shape[1] > 2 * n_pre else Sb).max(axis=1) - floor
    strong = np.where(prof > max(6.0, prof.max() - 20))[0]
    if len(strong) == 0:
        return float(fb[0]), float(fb[-1])
    return float(fb[strong.min()]), float(fb[strong.max()])


def detect_energy(path, fmin: float, fmax: float, params: dict | None = None, progress=None) -> list[Detection]:
    p = {**DEFAULTS, **(params or {})}
    snr, dt, sr = _frame_snr(path, fmin, fmax)
    if progress:
        progress(0.5)
    segs = _segments(snr, dt, p["det_hi_db"], p["det_lo_db"], p["det_min_dur_s"], p["det_merge_gap_s"],
                     p["det_max_dur_s"])
    dets = []
    for i, (on, off, peak) in enumerate(segs):
        lo_f, hi_f = _band(path, on, off, fmin, fmax)
        conf = float(1 - np.exp(-(peak - p["det_lo_db"]) / 6.0))
        dets.append(Detection(on, off, lo_f, hi_f, max(0.0, min(1.0, conf)), peak))
        if progress and i % 200 == 0:
            progress(0.5 + 0.5 * i / max(1, len(segs)))
    return dets


def match_detections(detected: list[tuple[float, float]], reference: list[tuple[float, float]], min_iou=0.3):
    """Greedy one-to-one matching by temporal IoU. Returns (tp, fp, fn)."""
    pairs = []
    for i, (a0, a1) in enumerate(detected):
        for j, (b0, b1) in enumerate(reference):
            inter = max(0.0, min(a1, b1) - max(a0, b0))
            if inter <= 0:
                continue
            union = max(a1, b1) - min(a0, b0)
            iou = inter / union
            if iou >= min_iou:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_d, used_r = set(), set()
    for _, i, j in pairs:
        if i in used_d or j in used_r:
            continue
        used_d.add(i)
        used_r.add(j)
    tp = len(used_d)
    return tp, len(detected) - tp, len(reference) - tp


def precision_recall(detected, reference, min_iou=0.3) -> dict:
    tp, fp, fn = match_detections(detected, reference, min_iou)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "min_iou": min_iou}
