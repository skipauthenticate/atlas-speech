"""Score whether a speaker has finished a thought (Smart Turn v3.2)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

TURN_MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
TURN_MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
RATE = 16000
WINDOW = 8 * RATE  # the model reads the last eight seconds, right-aligned
N_FFT, HOP, N_MELS = 400, 160, 80


def _mel_filters() -> np.ndarray:
    """Slaney-style mel filter bank, as Whisper's feature extractor builds it."""

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = 3.0 * f / 200.0
        log_mel = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
        return np.where(f >= 1000.0, log_mel, mel)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = 200.0 * m / 3.0
        return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), f)

    fft_freqs = np.linspace(0, RATE / 2, N_FFT // 2 + 1)
    mel_points = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(RATE / 2), N_MELS + 2))
    diff = np.diff(mel_points)
    slopes = mel_points[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    filters = np.maximum(0, np.minimum(down, up))
    filters *= (2.0 / (mel_points[2 : N_MELS + 2] - mel_points[:N_MELS]))[None, :]
    return filters  # (freq bins, mels)


_FILTERS = _mel_filters()
_WINDOW_FN = np.hanning(N_FFT + 1)[:-1]  # periodic Hann


def features(samples: np.ndarray) -> np.ndarray:
    """Log-mel input for an 8 s, 16 kHz float32 clip: shape (1, 80, 800)."""
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    padded = np.pad(samples, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * _WINDOW_FN, axis=1)) ** 2
    mel = (power @ _FILTERS).T[:, :-1]
    log = np.log10(np.maximum(mel, 1e-10))
    log = np.maximum(log, log.max() - 8.0)
    return ((log + 4.0) / 4.0).astype(np.float32)[None]


class TurnDetector:
    def __init__(self, path: Path, threads: int = 2) -> None:
        if hashlib.sha256(path.read_bytes()).hexdigest() != TURN_MODEL_SHA256:
            raise ValueError(f"The checksum for {path.name} does not match.")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def score(self, samples: np.ndarray) -> float | None:
        """Probability in [0, 1] that the turn is complete, for 16 kHz float32 audio."""
        if samples.size < RATE // 5:
            return None
        tail = samples[-WINDOW:]
        tail = np.pad(tail, (WINDOW - tail.size, 0))
        value = float(self.session.run(None, {"input_features": features(tail)})[0].item())
        return value if math.isfinite(value) and 0 <= value <= 1 else None
