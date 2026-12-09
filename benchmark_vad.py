"""Compare interruption detectors on PCM microphone frames and recorded speech."""

import argparse
import io
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

from atlas_voice.speech_detection import SILERO_FILE, SileroDetector
from atlas_voice.turn_state import RealtimeTurnState

RATE = 24000
FRAME = 480
LEAD = 9600


def fan_noise(rng, length):
    white = rng.normal(size=length + 63)
    fan = np.convolve(white, np.ones(64) / 64, mode="valid") + 0.15 * white[:length]
    return (fan / np.sqrt(np.mean(fan**2))).astype(np.float32)


def tone(hz, ms, level):
    return level / 32768 * np.sin(np.arange(RATE * ms // 1000) * 2 * np.pi * hz / RATE)


def negative_clips(rng):
    return {
        "silence": np.zeros(RATE),
        "100 ms tone": tone(300, 100, 1414),
        "220 ms tone": tone(300, 220, 1414),
        "two second tone": tone(300, 2000, 1414),
        "60 Hz hum": tone(60, 2000, 4500),
        "fan-like noise": fan_noise(rng, RATE * 2) * 0.04,
        "one click": fan_noise(rng, 192) * 0.4,
        "eight clicks": np.tile(np.r_[fan_noise(rng, 192) * 0.4, np.zeros(2208)], 8),
        "white noise": rng.normal(0, 0.06, 2 * RATE),
    }


def read_clip(source):
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    return soxr.resample(samples, rate, RATE) if rate != RATE else samples


def onset_ms(signal, state, timings):
    state.clear_audio()
    first = None
    signal = np.pad(signal, (0, -len(signal) % FRAME))
    for start in range(0, len(signal), FRAME):
        pcm = (np.clip(signal[start : start + FRAME], -1, 1) * 32767).astype("<i2").tobytes()
        tick = perf_counter_ns()
        result = state.update_realtime_vad(pcm, min_speech_ms=96 if state.detector else 160)
        timings.append((perf_counter_ns() - tick) / 1e6)
        if result.speech_started and first is None:
            first = (start + FRAME) * 1000 // RATE
    return first


def run(args):
    rng = np.random.default_rng(716)
    tick = perf_counter_ns()
    silero = SileroDetector(args.models / SILERO_FILE, 96, 420)
    result = {"load_ms": round((perf_counter_ns() - tick) / 1e6, 2)}
    states = {
        "energy_160ms": RealtimeTurnState(RATE, 1),
        "silero_96ms": RealtimeTurnState(RATE, 1, detector=silero),
    }
    timings = {name: [] for name in states}
    negative = {}
    for case, clip in negative_clips(rng).items():
        signal = np.r_[np.zeros(LEAD), clip, np.zeros(RATE)].astype(np.float32)
        negative[case] = {
            name: onset_ms(signal, state, timings[name]) is not None
            for name, state in states.items()
        }
    result["false_interruptions"] = negative

    groups = {}
    if args.wav_dir:
        groups["WAV"] = [read_clip(path) for path in sorted(args.wav_dir.glob("*.wav"))]
    rows = pq.read_table(args.parquet, columns=["audio"]).to_pylist()
    groups["audiobook"] = [read_clip(io.BytesIO(row["audio"]["bytes"])) for row in rows]
    for group, clips in groups.items():
        for noisy in (False, True):
            starts = {name: [] for name in states}
            for clip in clips:
                signal = np.r_[np.zeros(LEAD), clip, np.zeros(RATE // 2)].astype(np.float32)
                if noisy:
                    rms = np.sqrt(np.mean(clip**2))
                    signal += fan_noise(rng, len(signal)) * rms / (10 ** (5 / 20))
                for name, state in states.items():
                    onset = onset_ms(signal, state, timings[name])
                    starts[name].append(None if onset is None else onset - 400)
            summary = {}
            for name, values in starts.items():
                inside = [v for v in values if v is not None and v >= 0]
                summary[name] = {
                    "before_clip": sum(v is not None and v < 0 for v in values),
                    "misses": values.count(None),
                    "inside_clip": len(inside),
                    "median_ms_from_clip_start": np.median(inside).item() if inside else None,
                }
            result[f"{group}_{'noisy' if noisy else 'clean'}"] = summary
    result["cpu_ms_per_20ms_frame"] = {
        name: dict(zip(("p50", "p95"), np.percentile(values, (50, 95)).round(4).tolist()))
        for name, values in timings.items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="LibriSpeech validation sample")
    parser.add_argument("--models", type=Path, default=Path("models/voice"))
    parser.add_argument(
        "--wav-dir", type=Path, help="Optional short local microphone or command clips"
    )
    print(json.dumps(run(parser.parse_args()), indent=2))
