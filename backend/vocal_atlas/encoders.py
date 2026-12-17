"""Swappable call encoders. Each returns one vector per call (mean-pooled over the call's frames).

- "mel"    built in, CPU only: log-mel shape descriptors restricted to the species' band.
- "perch2" Google DeepMind Perch 2.0 via perch-hoplite (needs tensorflow + Kaggle model access).
- "aves"   Earth Species Project AVES (HuBERT) via torchaudio (needs torch + weights URL).
- "avex"   Earth Species Project AVEX / AVES-2 (BEATs) via the `avex` package (needs torch + Hugging Face).

Add an encoder by subclassing Encoder and registering it in ENCODERS.
"""
from __future__ import annotations

import numpy as np

from . import audio


class EncoderUnavailable(RuntimeError):
    pass


class Encoder:
    name = "base"
    dim = 0
    target_sr: int | None = None  # None = use native rate

    def params(self) -> dict:
        return {}

    def embed_calls(self, path, calls: list[tuple[float, float]], fmin: float, fmax: float) -> np.ndarray:
        raise NotImplementedError


class MelEncoder(Encoder):
    """Built-in CPU encoder: compact log-mel spectral shape (16 bands: mean, std, mean of each temporal
    third) plus call-level temporal descriptors (duration, pulse count, amplitude dips, pitch slope and
    start-end change, pitch mean/spread, bandwidth, spectral flatness). The temporal block is tiled
    `temporal_weight` times so that, after per-dimension standardisation, timing and modulation weigh
    as much as spectral shape; on the synthetic benchmark this lifts cluster ARI from ~0.63 to ~0.85."""

    name = "mel"
    n_mels = 16
    temporal_weight = 6
    n_temporal = 9

    @property
    def dim(self):
        return self.n_mels * 5 + self.n_temporal * self.temporal_weight

    def params(self):
        return {"n_mels": self.n_mels, "temporal_weight": self.temporal_weight, "features": "mel-shape+temporal-v2"}

    @staticmethod
    def _melspec(y, sr, fmin, fmax, n_mels):
        import librosa

        n_fft = int(2 ** np.ceil(np.log2(sr * 0.0116)))
        hop = n_fft // 4
        fmax = min(fmax, sr / 2 - 1)
        M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=fmin,
                                           fmax=fmax, power=2.0)
        return M, librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)

    def _temporal(self, y, sr, fmin, fmax):
        M, mf = self._melspec(y, sr, fmin, fmax, 32)
        L = np.log(M + 1e-10)
        L = L - L.max()
        env = M.sum(0)
        env = env / (env.max() + 1e-12)
        act = env > 0.1
        w = np.exp(L - L.max(0, keepdims=True))
        cen = np.log((w * mf[:, None]).sum(0) / (w.sum(0) + 1e-9))
        c = cen[act] if act.sum() > 2 else cen
        slope = float(np.polyfit(np.linspace(0, 1, len(c)), c, 1)[0]) if len(c) > 2 else 0.0
        q = max(1, len(c) // 4)
        above = env > 0.5
        rises = int(np.sum(above[1:] & ~above[:-1]) + above[0])
        if act.any():
            a0, a1 = int(act.argmax()), len(env) - int(act[::-1].argmax())
            dips = float((env[a0:a1] < 0.25).mean())
            spec = M[:, act].mean(1)
        else:
            dips, spec = 0.0, M.mean(1)
        sp = spec / (spec.sum() + 1e-12)
        lm = np.log(mf)
        bw = float(np.sqrt((sp * (lm - lm @ sp) ** 2).sum()))
        flat = float(np.exp(np.mean(np.log(spec + 1e-12))) / (spec.mean() + 1e-12))
        return np.array([np.log(len(y) / sr), np.log1p(rises), dips, slope, c[:q].mean() - c[-q:].mean(), c.mean(),
                         c.std(), bw, flat], np.float32)

    def _one(self, y, sr, fmin, fmax):
        M, _ = self._melspec(y, sr, fmin, fmax, self.n_mels)
        L = np.log(M + 1e-10)
        L = np.maximum(L - L.max(), -14)  # level-invariant, floor the noise
        if L.shape[1] < 3:
            L = np.repeat(L, 3, axis=1)
        thirds = [a.mean(1) for a in np.array_split(L, 3, axis=1)]
        t = self._temporal(y, sr, fmin, fmax)
        return np.concatenate([L.mean(1), L.std(1)] + thirds + [np.tile(t, self.temporal_weight)]).astype(np.float32)

    def embed_calls(self, path, calls, fmin, fmax):
        out = []
        for on, off in calls:
            y, sr = audio.load(path, max(0.0, on - 0.01), off + 0.01)
            if len(y) < 64:
                y = np.pad(y, (0, 64 - len(y)))
            out.append(self._one(y, sr, fmin, fmax))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


class Perch2Encoder(Encoder):
    """Perch 2.0 (EfficientNet-B3, 32 kHz, 5 s windows). Calls are centred in a 5 s window;
    the window's frame embeddings are mean-pooled. Model loads via perch-hoplite / kagglehub."""

    name = "perch2"
    dim = 1536
    target_sr = 32000
    _model = None

    def params(self):
        return {"model": "perch_v2", "window_s": 5.0, "sr": 32000, "pool": "mean", "context": "isolated-in-silence"}

    def _load(self):
        if Perch2Encoder._model is None:
            try:
                from perch_hoplite.zoo import model_configs
            except ImportError as e:
                raise EncoderUnavailable(
                    "perch2 needs `pip install perch-hoplite tensorflow kagglehub` and network access to kaggle.com"
                ) from e
            Perch2Encoder._model = model_configs.load_model_by_name("perch_v2")
        return Perch2Encoder._model

    def embed_calls(self, path, calls, fmin, fmax):
        """Each call (plus 20 ms margins) is placed alone in the middle of a 5 s window of silence, so
        neighbouring calls in a bout do not leak into its embedding."""
        import librosa

        model = self._load()
        sr_t, win = self.target_sr, 5 * self.target_sr
        out = []
        for on, off in calls:
            y, sr = audio.load(path, max(0.0, on - 0.02), off + 0.02)
            y = librosa.resample(y, orig_sr=sr, target_sr=sr_t) if sr != sr_t else y
            y = y[:win]
            buf = np.zeros(win, np.float32)
            a = (win - len(y)) // 2
            buf[a : a + len(y)] = y
            emb = np.asarray(model.embed(buf).embeddings)  # [frames, channels, dim]
            out.append(emb.reshape(-1, emb.shape[-1]).mean(0).astype(np.float32))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


class AvesEncoder(Encoder):
    """AVES (HuBERT trained on animal sounds), 16 kHz input, mean-pooled over the call's frames."""

    name = "aves"
    dim = 768
    target_sr = 16000
    _model = None

    def params(self):
        from .config import get_settings

        return {"weights": get_settings().aves_model_url, "sr": 16000, "pool": "mean"}

    def _load(self):
        if AvesEncoder._model is None:
            try:
                import json
                import urllib.request

                import torch
                from torchaudio.models import wav2vec2_model
            except ImportError as e:
                raise EncoderUnavailable("aves needs `pip install torch torchaudio`") from e
            from .config import get_settings

            s = get_settings()
            try:
                cfg = json.loads(urllib.request.urlopen(s.aves_config_url, timeout=30).read())
                model = wav2vec2_model(**cfg, aux_num_out=None)
                state = torch.hub.load_state_dict_from_url(s.aves_model_url, map_location="cpu")
            except Exception as e:
                raise EncoderUnavailable(f"could not download AVES weights: {e}") from e
            model.load_state_dict(state)
            model.eval()
            AvesEncoder._model = model
        return AvesEncoder._model

    def embed_calls(self, path, calls, fmin, fmax):
        import librosa
        import torch

        model = self._load()
        out = []
        for on, off in calls:
            y, sr = audio.load(path, max(0.0, on - 0.05), off + 0.05)
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr) if sr != self.target_sr else y
            y = np.pad(y, (0, max(0, 800 - len(y))))
            with torch.no_grad():
                feats, _ = model.extract_features(torch.from_numpy(y)[None])
            out.append(feats[-1][0].mean(0).numpy().astype(np.float32))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


class AvexEncoder(Encoder):
    """Earth Species Project AVEX (AVES-2 family, BEATs backbone) via the `avex` package; weights come
    from Hugging Face. Frame features are mean-pooled over the call."""

    name = "avex"
    dim = 768
    target_sr = 16000
    model_name = "esp_aves2_sl_beats_all"
    _model = None

    def params(self):
        return {"model": self.model_name, "sr": 16000, "pool": "mean"}

    def _load(self):
        if AvexEncoder._model is None:
            try:
                from avex import load_model
            except ImportError as e:
                raise EncoderUnavailable("avex needs `pip install avex torch` and access to huggingface.co") from e
            AvexEncoder._model = load_model(self.model_name, return_features_only=True, device="cpu")
            AvexEncoder._model.eval()
        return AvexEncoder._model

    def embed_calls(self, path, calls, fmin, fmax):
        import librosa
        import torch

        model = self._load()
        out = []
        for on, off in calls:
            y, sr = audio.load(path, max(0.0, on - 0.05), off + 0.05)
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr) if sr != self.target_sr else y
            y = np.pad(y, (0, max(0, 3200 - len(y))))
            with torch.no_grad():
                f = model(torch.from_numpy(y.astype(np.float32))[None])
            out.append(f.mean(dim=1)[0].numpy().astype(np.float32))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


ENCODERS = {"mel": MelEncoder, "perch2": Perch2Encoder, "aves": AvesEncoder, "avex": AvexEncoder}


def get_encoder(name: str) -> Encoder:
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name}; choose from {list(ENCODERS)}")
    return ENCODERS[name]()


def availability() -> dict:
    """Which encoders can run in this install (import check only; no downloads)."""
    import importlib.util

    return {
        "mel": True,
        "perch2": importlib.util.find_spec("perch_hoplite") is not None,
        "aves": importlib.util.find_spec("torchaudio") is not None,
        "avex": importlib.util.find_spec("avex") is not None,
    }
