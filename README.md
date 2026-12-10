# Atlas Speech

Speech recognition, speech synthesis and end-of-turn scoring for [Atlas](https://github.com/skipauthenticate/atlas), behind OpenAI-style HTTP routes. It runs on the CPU, loads each model once and keeps audio in memory.

## Run it

Use Python 3.11 or newer.

```sh
git clone https://github.com/skipauthenticate/atlas-speech.git && cd atlas-speech
python3 -m venv .venv && .venv/bin/pip install -e '.[streaming]'
.venv/bin/atlas-speech-download --stt moonshine-medium-streaming-en
.venv/bin/atlas-speech --stt moonshine-medium-streaming-en
```

The service listens on `127.0.0.1:8091`. `--host` and `--port` change that. Models go to `models/voice`; `--models PATH` changes the directory on both commands. Every download is checked against a SHA-256 digest.

| Task | Default model | Other choices |
| --- | --- | --- |
| Recognition | Moonshine Base (`moonshine-base-en`) | `moonshine-medium-streaming-en` streams words as you speak; `parakeet-tdt-v3` |
| Synthesis | Phonon 31M (`phonon-31m-en`), streams 24 kHz audio | `kitten-nano-en` (install `.[kitten]`) |
| End of turn | Smart Turn v3.2, 8.7 MB | none |

## Routes

| Route | Input | Output |
| --- | --- | --- |
| `GET /health` | | models in use, and whether `streaming` and `turn` are available |
| `POST /v1/audio/transcriptions` | WAV body, or multipart `file` | `{"text"}` |
| `POST /v1/audio/speech` | `{"input", "response_format": "wav" \| "pcm"}` | WAV, or 24 kHz PCM16 streamed as it is made |
| `POST /v1/audio/turn` | WAV of the end of a turn | `{"probability"}` that the speaker has finished |
| `WS /v1/audio/transcriptions/stream` | `{"type":"start","sample_rate":16000}`, PCM16 blocks, `{"type":"finish"}` | `{"type":"partial","text"}` while audio arrives, then `{"type":"final","text","turn_probability"}`. Send `{"type":"flush"}` at a pause to get the text so far at once. |

The service accepts requests from its own host only. Browsers can't call it directly; Atlas does.

On an Apple M3 Pro, streaming recognition returned the final text 24 to 87 ms after the last audio block, for two synthesized 3-second questions. Smart Turn scored a finished question at 0.98 and an unfinished one at 0.20.

## Develop

```sh
.venv/bin/pip install -e '.[dev,streaming]'
.venv/bin/pytest -q && .venv/bin/ruff check .
```

Tests use generated audio and don't need model files.

## License

The code uses the MIT license. Each model keeps its own license; see its model card. Smart Turn uses BSD 2-Clause.
