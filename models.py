"""Load speech models once. Keep model data and audio on the host."""

import io
import struct
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx as sherpa

from .download import KITTEN, MEDIUM, MOONSHINE, PACKAGES, PARAKEET, PHONON

MAX_AUDIO_SECONDS = 30


def model_dir(models: Path, model: str, required: tuple[str, ...]) -> Path:
    path = models / PACKAGES[model][1]
    for name in required:
        if not (path / name).exists():
            raise FileNotFoundError(f"Missing {path / name}. Run python -m voice.download.")
    return path


def load_recognizer(models: Path, model: str, threads: int):
    if model == MEDIUM:
        try:
            from moonshine_voice import ModelArch, Transcriber
        except ImportError as error:
            raise ValueError(
                "Install voice/streaming-requirements.txt to use Moonshine Medium."
            ) from error
        path = models / MEDIUM
        if not (path / "streaming_config.json").is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m voice.download --stt {MEDIUM}.")
        return Transcriber(path, ModelArch.MEDIUM_STREAMING)
    if model == MOONSHINE:
        path = model_dir(
            models, model, ("encoder_model.ort", "decoder_model_merged.ort", "tokens.txt")
        )
        return sherpa.OfflineRecognizer.from_moonshine_v2(
            encoder=str(path / "encoder_model.ort"),
            decoder=str(path / "decoder_model_merged.ort"),
            tokens=str(path / "tokens.txt"),
            num_threads=threads,
        )
    if model == PARAKEET:
        path = model_dir(
            models,
            model,
            ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"),
        )
        return sherpa.OfflineRecognizer.from_transducer(
            encoder=str(path / "encoder.int8.onnx"),
            decoder=str(path / "decoder.int8.onnx"),
            joiner=str(path / "joiner.int8.onnx"),
            tokens=str(path / "tokens.txt"),
            num_threads=threads,
            model_type="nemo_transducer",
        )
    raise ValueError(f"Unknown recognition model {model}")


def load_synthesizer(models: Path, threads: int, model: str = PHONON):
    if model == PHONON:
        import ptts

        path = models / PHONON
        if not (path / "model.q8.gguf").is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m voice.download.")
        ptts.set_num_threads(threads)
        return ptts.TTS(str(path), device="cpu", quant="q8", lang="en")
    try:
        import piper_phonemize  # noqa: F401
    except ImportError as error:
        raise ValueError("Install voice/kitten-requirements.txt to use KittenTTS.") from error
    path = model_dir(models, KITTEN, ("model.int8.onnx", "tokens.txt", "voices.bin"))
    config = sherpa.OfflineTtsConfig(
        model=sherpa.OfflineTtsModelConfig(
            kitten=sherpa.OfflineTtsKittenModelConfig(
                model=str(path / "model.int8.onnx"),
                tokens=str(path / "tokens.txt"),
                voices=str(path / "voices.bin"),
            ),
            num_threads=threads,
        )
    )
    if not config.validate():
        raise ValueError(f"Invalid synthesis model in {path}")
    return sherpa.OfflineTts(config)


def read_audio(data: bytes):
    try:
        with wave.open(io.BytesIO(data)) as audio:
            rate = audio.getframerate()
            frames = audio.getnframes()
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or not 8000 <= rate <= 48000:
                raise ValueError("Send mono 16-bit PCM WAV at 8 to 48 kHz.")
            if frames < rate // 10 or frames > MAX_AUDIO_SECONDS * rate:
                raise ValueError(f"Send 0.1 to {MAX_AUDIO_SECONDS} seconds of audio.")
            pcm = audio.readframes(frames)
            if len(pcm) != 2 * frames:
                raise ValueError("The WAV file is incomplete.")
    except (EOFError, wave.Error, struct.error, RuntimeError) as error:
        raise ValueError("Invalid WAV file.") from error
    return rate, np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def recognize(recognizer, data: bytes, model: str = MOONSHINE) -> str:
    rate, samples = read_audio(data)
    if not samples.any():
        return ""
    if model == MEDIUM:
        transcript = recognizer.transcribe_without_streaming(samples.tolist(), rate)
        return transcript_text(transcript)
    stream = recognizer.create_stream()
    stream.accept_waveform(rate, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def transcript_text(transcript):
    if transcript is None:
        raise RuntimeError("Speech recognition failed.")
    return " ".join(line.text for line in transcript.lines).strip()


def kitten_pcm(tts, text: str, speaker: int) -> bytes:
    from piper_phonemize import phonemize_espeak

    sentences = phonemize_espeak(text, tts.lang or "en-us")
    phonemes = [[ord(char) for char in sentence] for sentence in sentences if sentence]
    if not phonemes:
        raise ValueError("The text has no spoken words.")
    if any(len(segment) > 397 for segment in phonemes):
        raise ValueError("Send a shorter sentence.")
    config = sherpa.GenerationConfig()
    config.sid = speaker
    config.phoneme_codepoints = phonemes
    generated = tts.generate("", config)
    samples = np.asarray(generated.samples, dtype=np.float32)
    if not samples.size:
        raise ValueError("The model could not produce audio for this text.")
    return pcm16(samples)


def pcm16(samples) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def speech_chunks(tts, model: str, text: str, speaker: int = 0):
    if model == PHONON:
        with tts.stream(text) as stream:
            for chunk in stream:
                if len(chunk):
                    yield pcm16(chunk)
    else:
        yield kitten_pcm(tts, text, speaker)


def synthesize(tts, model: str, text: str, speaker: int = 0) -> bytes:
    result = io.BytesIO()
    with wave.open(result, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", ""))
        for chunk in speech_chunks(tts, model, text, speaker):
            audio.writeframesraw(chunk)
    return result.getvalue()
