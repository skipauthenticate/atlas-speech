"""Install the selected speech models into a local directory."""

import argparse
import hashlib
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from atlas_voice.conversation import TURN_MODEL_FILE, TURN_MODEL_SHA256
from atlas_voice.speech_detection import SILERO_FILE, SILERO_SHA256

MOONSHINE = "moonshine-base-en"
PARAKEET = "parakeet-tdt-v3"
KITTEN = "kitten-nano-en"
PHONON = "phonon-31m-en"
MEDIUM = "moonshine-medium-streaming-en"
MEDIUM_REV = "quantized_26_11_02"
PHONON_REV = "92741c5b07d085ff840e26fea8ce43110b87852f"
PHONON_FILES = {
    "README.md": "fc04467c0e5560e89cd5bbded052e9b7f6c23e2abcdd03a32a3a07a27a7ea3ed",
    "config.json": "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
    "default-voice.safetensors": "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    "model.q8.gguf": "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae",
    "tokenizer.json": "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
}
MEDIUM_FILES = {
    "adapter.ort": "cbc25da09b781d3c7e4519fe7e7869d47caa6659e73b7d6f3dcc00613a5947af",
    "cross_kv.ort": "5a93856515ee2ba577ab968f1238a55b84e6d4cc55b005f7d82d618d7b2db0fc",
    "decoder_kv.ort": "83916c35fe11999ab1034cbc840602268b4f054282d4d7e0376ff2e55dcd4810",
    "encoder.ort": "29ceb7c83876b44a2c47200f5f864c602e4a91d80fd8a09b17246b5b64f2341d",
    "frontend.model.ort": "70d3b8de94e3b8e3b81b0fbb019e32a67d3eb40a174292e0db2e3536bdd833ba",
    "frontend.weights.ort": "627934b415c8db6f275a14e59ff419436b27279e00bbc8ea30a274973dfc6dec",
    "streaming_config.json": "28e83b7a28e91472692a035e0dae3116422ae43aeb2bef5ed822c44ce89b88af",
    "tokenizer.bin": "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d",
}
PACKAGES = {
    MOONSHINE: (
        "asr-models",
        "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
        "43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891",
    ),
    PARAKEET: (
        "asr-models",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
    ),
    KITTEN: (
        "tts-models",
        "kitten-nano-en-v0_8-int8",
        "6fa5be852612ce761094ba74ee6123b4fc4acfefa79bf64dc63acae4a83af2fd",
    ),
}


def fetch(url: str, path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    request = urllib.request.Request(
        url, headers={"User-Agent": "Atlas-Voice (local model installer)"}
    )
    with urllib.request.urlopen(request, timeout=120) as remote, path.open("wb") as output:
        for block in iter(lambda: remote.read(1024 * 1024), b""):
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"The checksum for {path.name} does not match.")


def install(models: Path, model: str) -> None:
    directory = model if model in (PHONON, MEDIUM) else PACKAGES[model][1]
    target = models / directory
    if target.is_dir():
        print(f"Using {target}")
        return

    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as work:
        staged = Path(work) / directory
        print(f"Downloading {model}", flush=True)
        if model in (PHONON, MEDIUM):
            staged.mkdir()
            if model == PHONON:
                base = f"https://huggingface.co/gradium/{model}/resolve/{PHONON_REV}"
                files = PHONON_FILES
            else:
                base = f"https://download.moonshine.ai/model/medium-streaming-en/{MEDIUM_REV}"
                files = MEDIUM_FILES
            for name, checksum in files.items():
                fetch(f"{base}/{name}", staged / name, checksum)
        else:
            release, _, checksum = PACKAGES[model]
            base = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/{release}"
            archive = Path(work) / "model.tar.bz2"
            fetch(f"{base}/{directory}.tar.bz2", archive, checksum)
            with tarfile.open(archive) as package:
                package.extractall(work, filter="data")
        # Rename only after every file passes its integrity check.
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        print(f"Installed {target}")


def install_vad(models: Path) -> None:
    base = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3"
    install_verified_file(models, SILERO_FILE, SILERO_SHA256, f"{base}/src/silero_vad/data/silero_vad.onnx")


def install_turn_detector(models: Path) -> None:
    revision = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
    url = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{revision}/{TURN_MODEL_FILE}"
    install_verified_file(models, TURN_MODEL_FILE, TURN_MODEL_SHA256, url)


def install_verified_file(models: Path, name: str, checksum: str, url: str) -> None:
    target = models / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == checksum:
        print(f"Using {target}")
        return
    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as work:
        staged = Path(work) / name
        fetch(url, staged, checksum)
        staged.replace(target)
    print(f"Installed {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/voice"))
    parser.add_argument("--stt", choices=(MOONSHINE, PARAKEET, MEDIUM), default=MOONSHINE)
    parser.add_argument("--tts", choices=(PHONON, KITTEN), default=PHONON)
    only = parser.add_mutually_exclusive_group()
    only.add_argument(
        "--vad-only", action="store_true", help="Install only the Silero speech detector"
    )
    only.add_argument("--turn-only", action="store_true", help="Install only the acoustic turn detector")
    args = parser.parse_args()
    if args.turn_only:
        install_turn_detector(args.models)
        return
    install_vad(args.models)
    if args.vad_only:
        return
    install_turn_detector(args.models)
    install(args.models, args.stt)
    install(args.models, args.tts)


if __name__ == "__main__":
    main()
