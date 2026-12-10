"""Measure local speech stages on human recordings and short spoken replies."""

import argparse
import io
import json
import re
import statistics
import wave
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from rapidfuzz.distance import Levenshtein

from atlas_speech.download import KITTEN, MOONSHINE, PARAKEET, PHONON
from atlas_speech.models import load_recognizer, load_synthesizer, pcm16, recognize, speech_chunks

PHRASES = (
    "I am ready to help.",
    "Your voice stays on this device.",
    "Would you like me to read that again?",
    "The local voice connection is ready.",
    "Open the project and check the settings.",
)
MEDIUM = "moonshine-medium-streaming-en"


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def times(values):
    return {
        "p50_ms": round(statistics.median(values) * 1000),
        "p95_ms": round(float(np.percentile(values, 95)) * 1000),
    }


def clip(text, source, speaker):
    audio, rate = sf.read(source, dtype="float32")
    wav = io.BytesIO()
    sf.write(wav, audio, rate, format="WAV", subtype="PCM_16")
    return text, wav.getvalue(), rate, audio, speaker


def samples(path):
    if path.is_dir():
        clips = []
        # One sample per speaker limits the effect of any single voice. Select by ID.
        for speaker in sorted(folder for folder in path.iterdir() if folder.is_dir()):
            transcript = min(speaker.glob("*/*.trans.txt"))
            first = min(transcript.read_text().splitlines())
            key, text = first.split(" ", 1)
            clips.append(clip(text, transcript.parent / f"{key}.flac", speaker.name))
        return clips
    rows = pq.read_table(path, columns=["audio", "text", "speaker_id"]).to_pylist()
    return [clip(row["text"], io.BytesIO(row["audio"]["bytes"]), row["speaker_id"]) for row in rows]


def stream_transcript(transcriber, audio, rate):
    stream = transcriber.create_stream(update_interval=0.5)
    try:
        stream.start()
        # Replay in 100 ms blocks without waiting between blocks. CPU time includes all updates.
        for offset in range(0, len(audio), rate // 10):
            stream.add_audio(audio[offset : offset + rate // 10].tolist(), rate)
        start = perf_counter()
        transcript = stream.stop()
        finalize = perf_counter() - start
        if transcript is None:
            raise ValueError("Streaming recognition failed.")
        return " ".join(line.text for line in transcript.lines), finalize
    finally:
        stream.close()


def benchmark_recognition(model, models, threads, clips, medium_dir):
    start = perf_counter()
    if model == MEDIUM:
        from moonshine_voice import ModelArch, Transcriber

        recognizer = Transcriber(str(medium_dir), ModelArch.MEDIUM_STREAMING)
    else:
        recognizer = load_recognizer(models, model, threads)
    load = perf_counter() - start

    def run(clip):
        _, wav, rate, audio, _ = clip
        if model == MEDIUM:
            return stream_transcript(recognizer, audio, rate)
        return recognize(recognizer, wav), None

    start = perf_counter()
    run(clips[0])
    first = perf_counter() - start
    durations, finalizes = [], []
    errors = 0
    word_count = 0
    for clip in clips:
        start = perf_counter()
        text, finalize = run(clip)
        durations.append(perf_counter() - start)
        if finalize is not None:
            finalizes.append(finalize)
        reference = words(clip[0])
        errors += Levenshtein.distance(reference, words(text))
        word_count += len(reference)
    result = {
        "model": model,
        "load_ms": round(load * 1000),
        "first_clip_ms": round(first * 1000),
        "word_errors": errors,
        "reference_words": word_count,
        "wer": round(errors / word_count, 4),
        **times(durations),
        "total_processing_s": round(sum(durations), 3),
    }
    if finalizes:
        result["stop_to_final"] = times(finalizes)
        recognizer.close()
    return result


def supertonic_synthesizer(path, threads):
    import sherpa_onnx as sherpa

    model = sherpa.OfflineTtsSupertonicModelConfig(
        duration_predictor=str(path / "duration_predictor.int8.onnx"),
        text_encoder=str(path / "text_encoder.int8.onnx"),
        vector_estimator=str(path / "vector_estimator.int8.onnx"),
        vocoder=str(path / "vocoder.int8.onnx"),
        tts_json=str(path / "tts.json"),
        unicode_indexer=str(path / "unicode_indexer.bin"),
        voice_style=str(path / "voice.bin"),
    )
    tts = sherpa.OfflineTts(
        sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(supertonic=model, num_threads=threads)
        )
    )
    config = sherpa.GenerationConfig()
    config.num_steps = 8
    config.extra = {"lang": "en"}

    def chunks(phrase):
        yield pcm16(np.asarray(tts.generate(phrase, config).samples))

    return chunks, tts.sample_rate


def benchmark_synthesis(model, models, threads, recognizer, supertonic_dir=None):
    start = perf_counter()
    if supertonic_dir:
        chunks, rate = supertonic_synthesizer(supertonic_dir, threads)
    else:
        tts = load_synthesizer(models, threads, model)
        rate = 24000

        def chunks(phrase):
            return speech_chunks(tts, model, phrase)

    load = perf_counter() - start
    start = perf_counter()
    first = None
    for _ in chunks(PHRASES[0]):
        if first is None:
            first = perf_counter() - start
    cold_full = perf_counter() - start

    latencies, durations, outputs = [], [], []
    audio_seconds = 0.0
    for phrase in PHRASES * 4:
        start = perf_counter()
        frames = []
        for frame in chunks(phrase):
            if not frames:
                latencies.append(perf_counter() - start)
            frames.append(frame)
        durations.append(perf_counter() - start)
        pcm = b"".join(frames)
        audio_seconds += len(pcm) / (rate * 2)
        if len(outputs) < len(PHRASES):
            wav = io.BytesIO()
            with wave.open(wav, "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", ""))
                audio.writeframes(pcm)
            outputs.append((phrase, wav.getvalue()))
    errors = sum(
        Levenshtein.distance(words(phrase), words(recognize(recognizer, wav)))
        for phrase, wav in outputs
    )
    return {
        "model": model,
        "load_ms": round(load * 1000),
        "first_request_audio_ms": round(first * 1000),
        "first_request_full_ms": round(cold_full * 1000),
        "requests": len(durations),
        "first_audio": times(latencies),
        "complete": times(durations),
        "output_s": round(audio_seconds, 2),
        "realtime_factor": round(sum(durations) / audio_seconds, 3),
        "roundtrip_word_errors": errors,
        "roundtrip_reference_words": sum(len(words(p)) for p in PHRASES),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="A LibriSpeech Parquet file or extracted split directory."
    )
    parser.add_argument("--models", type=Path, default=Path("models/voice"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--medium-dir", type=Path, help="Also test the native Medium Streaming model."
    )
    parser.add_argument(
        "--supertonic-dir", type=Path, help="Include the Supertonic 3 synthesis model."
    )
    parser.add_argument("--skip-synthesis", action="store_true", help="Only measure recognition.")
    args = parser.parse_args()
    clips = samples(args.data)
    report = {
        "clips": len(clips),
        "speakers": len({c[4] for c in clips}),
        "speech_s": round(sum(len(c[3]) / c[2] for c in clips), 2),
        "recognition": [],
    }
    models = [MOONSHINE, PARAKEET]
    if args.medium_dir:
        models.append(MEDIUM)
    for model in models:
        report["recognition"].append(
            benchmark_recognition(model, args.models, args.threads, clips, args.medium_dir)
        )
    if not args.skip_synthesis:
        judge = load_recognizer(args.models, PARAKEET, args.threads)
        report["synthesis"] = [
            benchmark_synthesis(model, args.models, args.threads, judge)
            for model in (PHONON, KITTEN)
        ]
        if args.supertonic_dir:
            report["synthesis"].append(
                benchmark_synthesis(
                    "supertonic-3", args.models, args.threads, judge, args.supertonic_dir
                )
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
