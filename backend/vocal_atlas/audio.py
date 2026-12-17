"""Audio extraction and rendering. Audio is always kept at its native sample rate."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

LOSSY_CODECS = {"aac", "mp3", "opus", "vorbis", "ac3", "eac3", "amr_nb", "amr_wb", "wmav2"}


def ffprobe(path: Path | str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def audio_streams(probe: dict) -> list[dict]:
    return [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]


def has_video_stream(probe: dict) -> bool:
    return any(
        s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0
        for s in probe.get("streams", [])
    )


def quality_warnings(probe: dict, freq_min: float, freq_max: float) -> list[str]:
    """Warn when the recording cannot capture the species' frequency range."""
    warnings = []
    streams = audio_streams(probe)
    if not streams:
        return ["No audio track found."]
    for s in streams:
        sr = int(s.get("sample_rate", 0) or 0)
        codec = s.get("codec_name", "?")
        if sr and sr / 2 < freq_max:
            warnings.append(
                f"Sample rate {sr} Hz captures only up to {sr // 2} Hz, below this species' "
                f"upper range of {int(freq_max)} Hz. Attach a separate higher-rate audio file if you have one."
            )
        if codec in LOSSY_CODECS:
            if freq_max > 15000:
                warnings.append(
                    f"Audio codec {codec} is lossy and often cuts frequencies above ~16 kHz; "
                    "high calls may be missing or distorted."
                )
            if freq_min < 30:
                warnings.append(
                    f"Audio codec {codec} and most camera mics roll off below ~30 Hz; infrasonic calls may be lost."
                )
    return warnings


def extract_channels(src: Path, out_dir: Path, stream_index: int = 0) -> list[dict]:
    """Extract every channel of one audio stream as mono WAV at the original rate."""
    probe = ffprobe(src)
    streams = audio_streams(probe)
    if not streams:
        return []
    st = streams[stream_index]
    sr = int(st["sample_rate"])
    nch = int(st.get("channels", 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for ch in range(nch):
        out = out_dir / f"ch{ch}.wav"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(src),
                "-map", f"0:a:{stream_index}",
                "-af", f"pan=mono|c0=c{ch}",
                "-ar", str(sr),  # explicit: never resample
                "-c:a", "pcm_f32le", str(out),
            ],
            check=True,
        )
        info = sf.info(str(out))
        results.append(
            {"channel": ch, "path": out, "sample_rate": info.samplerate, "duration_s": info.duration,
             "codec": st.get("codec_name")}
        )
    return results


def load(path: Path | str, start_s: float = 0.0, end_s: float | None = None) -> tuple[np.ndarray, int]:
    info = sf.info(str(path))
    sr = info.samplerate
    start = max(0, int(start_s * sr))
    stop = None if end_s is None else min(info.frames, int(end_s * sr))
    y, sr = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def stft_db(y: np.ndarray, sr: int, n_fft: int | None = None, hop: int | None = None):
    import librosa

    n_fft = n_fft or int(2 ** np.ceil(np.log2(sr * 0.0116)))  # ~11.6 ms windows, power of two
    hop = hop or n_fft // 4
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return 10 * np.log10(S + 1e-12), freqs, hop


def spectrogram_png(y: np.ndarray, sr: int, fmin: float, fmax: float, width: int = 256, height: int = 128) -> bytes:
    S, freqs, _ = stft_db(y, sr)
    band = (freqs >= fmin) & (freqs <= min(fmax, sr / 2))
    S = S[band][::-1]
    if S.size == 0:
        S = np.zeros((2, 2))
    hi = np.percentile(S, 99.5)
    lo = hi - 60
    img = np.clip((S - lo) / (hi - lo), 0, 1)
    img = (img * 255).astype(np.uint8)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    img = cv2.applyColorMap(img, cv2.COLORMAP_MAGMA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def wav_bytes(y: np.ndarray, sr: int) -> bytes:
    import io

    bio = io.BytesIO()
    sf.write(bio, y, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()
