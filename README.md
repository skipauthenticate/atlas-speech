# Local speech service

Atlas can run speech recognition and speech synthesis on the CPU while Torch runs the chat model. The speech service loads one model for each task at startup. Audio stays in memory.

## Run the service

Use Python 3.11 or 3.13. Run these commands from the Atlas repository in a Python virtual environment.

```sh
python -m pip install -r voice/requirements.txt
python -m voice.download
python -m voice.server
```

The installer downloads Moonshine Base and Phonon 31M into `models/voice`. It verifies each download with SHA-256, a file checksum. The service reads local files at startup. Set `--models PATH` on both commands to change the directory.

The default port is 8091. Atlas can call the service directly. To share one HTTP port with other local apps, start Torch with `--voice-port 8091`. The speech service binds to the loopback address on the same host.

### Live recognition

Moonshine v2 Medium processes speech while the person is talking. Install the optional packages and select the model on both commands.

```sh
python -m pip install -r voice/streaming-requirements.txt
python -m voice.download --stt moonshine-medium-streaming-en
python -m voice.server --stt moonshine-medium-streaming-en
```

Set these values in the Atlas `.env` file. Restart Atlas to load the changes.

```dotenv
ATLAS_STREAMING_ASR_URL=ws://127.0.0.1:8091/v1/audio/transcriptions/stream
ATLAS_TTS_MODEL=phonon-31m-en
```

The live transport uses a direct local WebSocket connection. A WebSocket keeps one connection open for a series of messages in both directions. The same service accepts complete WAV recordings through the Torch HTTP port. The Medium package has binary releases for Apple Silicon with macOS 15 or later and recent Linux ARM64 systems. The default and optional packages resolved as binaries for Ubuntu 22.04 ARM64 with Python 3.11. The runtime tests below ran on macOS.

### Other models

For Parakeet, add `--stt parakeet-tdt-v3` to both model commands. For KittenTTS, first install `voice/kitten-requirements.txt`. Then add `--tts kitten-nano-en` to both commands. Each option can be used independently. If you select Kitten, set the voice model in the Atlas `.env` file.

```dotenv
ATLAS_TTS_MODEL=kitten-nano-en
```

If you select Base or Parakeet, clear `ATLAS_STREAMING_ASR_URL` in the same file. Restart Atlas after each configuration change.

Use `--threads N` to change the number of CPU threads for the Sherpa and Phonon runtimes. The native Medium runtime chooses its own thread settings.

| Task | Model | Weight license | Source |
| --- | --- | --- | --- |
| Recognize a complete utterance | Moonshine Base English, 8-bit | MIT | [English models](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md) · [Sherpa model export](https://k2-fsa.github.io/sherpa/onnx/moonshine/models-v2.html) |
| Recognize live speech | Moonshine v2 Medium Streaming English, November 2026 weights | MIT | [Model list and licenses](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md) |
| Recognize a complete utterance | NVIDIA Parakeet TDT 0.6B v3, 8-bit | CC BY 4.0 | [NVIDIA model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) |
| Speak while generating audio | Gradium Phonon 31M English, 8-bit | Apache 2.0 | [Pinned model and default voice](https://huggingface.co/gradium/phonon-31m-en/tree/92741c5b07d085ff840e26fea8ce43110b87852f) |
| Speak a complete sentence | KittenTTS Nano English 0.8, 8-bit | Apache 2.0 | [KittenML model card](https://huggingface.co/KittenML/kitten-tts-nano-0.8-int8) |
| Synthesis benchmark candidate | Supertonic 3, 8-bit, eight generation steps | OpenRAIL-M | [Supertone model card](https://huggingface.co/Supertone/supertonic-3) |

Moonshine Base uses the original non-streaming architecture. The Sherpa export uses a merged decoder. Moonshine v2 Medium uses a streaming encoder that processes incoming audio blocks.

## Client protocol

- `GET /health` returns `status`, `stt_model`, and `tts_model`. Torch exposes this as `GET /v1/audio/health`.
- `POST /v1/audio/transcriptions` accepts a WAV body with `Content-Type: audio/wav` or a multipart upload with a `file` field. Send mono 16-bit audio at 8 to 48 kHz. Each turn can contain 0.1 to 30 seconds of audio. The response has a `text` field.
- `POST /v1/audio/speech` accepts JSON with `input`, optional `model`, `voice`, and `response_format`. Select `default` for Phonon. Kitten also accepts speaker numbers 0 to 7. Send one short sentence at a time. WAV is the default format. Use `"response_format":"pcm"` for streaming playback. The response contains 24 kHz mono signed 16-bit samples in little-endian order, with media type `audio/pcm`. Phonon emits samples during generation. Kitten returns the samples when the sentence is complete.
- `WS /v1/audio/transcriptions/stream` accepts local process clients when Medium is loaded. Send `{"type":"start","sample_rate":24000}`, then binary blocks of mono signed 16-bit little-endian samples. The rate can be 16000 or 24000. End the turn with `{"type":"finish"}`. The server returns `{"type":"final","text":"…"}` and closes the connection. It keeps rate-conversion state across blocks. Closing the connection releases the turn. Each block can contain up to 65,536 bytes. One recognizer handles one active turn. A second live session receives close code 1013 while the recognizer is busy. The server allows 5 seconds between messages, 30 seconds of audio, and 45 seconds per session.

```sh
curl -sS http://127.0.0.1:8091/health
curl -sS http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"The local voice connection is ready."}' -o reply.wav
curl -sS http://127.0.0.1:8091/v1/audio/transcriptions \
  -H 'Content-Type: audio/wav' --data-binary @reply.wav
```

## Local measurements

The measurements used an Apple M3 Pro with 36 GB of memory and Python 3.13.5 on December 9, 2026. The Sherpa and Phonon tests used two CPU threads. Each model processed one request before the warm measurements. Model load time excludes the Python process startup and file downloads. The 95th percentile (p95) is the time at or below which 95 percent of the measured requests finished.

### Speech recognition

The first test set contains 73 human recordings from one English audiobook speaker, 481 seconds of audio, and 1,150 reference words. Word error rate counts inserted, missing, and incorrect words, divided by the total number of reference words. The test ignores case and punctuation except apostrophes. Abbreviations and numbers keep their written form. [Test set](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)

| Model | Word errors | Word error rate | Model load | First clip processing | Warm processing, median / p95 | Finish to final text, median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moonshine Base | 85 | 7.39% | 317 ms | 102 ms | 84 / 270 ms | 84 / 270 ms |
| Parakeet v3 | 46 | 4.00% | 1,090 ms | 251 ms | 259 / 579 ms | 259 / 579 ms |
| Moonshine v2 Medium Streaming | 65 | 5.65% | 2,342 ms | 2,108 ms | 822 / 3,719 ms | 57 / 190 ms |

Base and Parakeet start recognition after the complete clip arrives. Medium starts during capture. The benchmark feeds Medium 100 ms blocks as fast as the runtime accepts them and requests an update every 0.5 seconds of audio. The total includes these updates. The finalization timer starts after the last block has finished processing. In a separate local WebSocket test, a 24 kHz clip arrived at real-time speed. Medium returned all six words 56 ms after the client sent the finish message.

The second test used 33 speakers from the more difficult `test-other` split. It used the first clip by identifier from the first chapter of each speaker. The sample contains 220 seconds of speech and 581 reference words. [LibriSpeech corpus](https://www.openslr.org/12/)

| Model | Word errors | Word error rate | Warm processing, median / p95 | Finish to final text, median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Moonshine Base | 52 | 8.95% | 89 / 367 ms | 89 / 367 ms |
| Parakeet v3 | 25 | **4.30%** | 200 / 586 ms | 200 / 586 ms |
| Moonshine v2 Medium Streaming | 42 | 7.23% | 906 / 3,207 ms | 97 / 205 ms |

Both samples contain read English speech. The tests did not measure overlapping speakers or speech captured in a noisy room.

### Speech synthesis

The test repeated five English replies four times per model. The replies contain 32 words in total before repetition. The Phonon run used the checkpoint's default voice. Kitten and Supertonic used speaker 0. The timer stopped when the model returned its first nonempty audio block. It excludes chat generation, transport, and playback.

| Model | Model load | First request, first audio | Warm first audio, median / p95 | Warm complete audio, median / p95 | Processing seconds per output second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phonon 31M | 58 ms | 30 ms | **5 / 6 ms** | 58 / 69 ms | 0.025 |
| KittenTTS Nano 0.8 | 288 ms | 395 ms | 436 / 498 ms | 436 / 498 ms | 0.174 |
| Supertonic 3 | 317 ms | 445 ms | 654 / 810 ms | 654 / 810 ms | 0.257 |

Parakeet recovered all 32 reference words for each synthesizer on the first pass. This small check measures machine transcription of the generated words. Human ratings of naturalness and live comparisons with commercial agents require separate listening tests.

### Repeat the tests

Run these commands from the Atlas checkout. The benchmark dependencies are separate from the server dependencies. The Supertonic archive is optional. Omit `--supertonic-dir` to skip it.

```sh
python -m pip install -r voice/requirements.txt -r voice/kitten-requirements.txt \
  -r voice/streaming-requirements.txt pyarrow soundfile rapidfuzz httpx
python -m voice.download
python -m voice.download --stt parakeet-tdt-v3 --tts kitten-nano-en
python -m voice.download --stt moonshine-medium-streaming-en
mkdir -p models/bench
curl --fail -L -o models/bench/clean.parquet \
  https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/main/clean/validation-00000-of-00001.parquet
curl --fail -L -o models/bench/supertonic.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
tar -xf models/bench/supertonic.tar.bz2 -C models/bench
python -m voice.benchmark models/bench/clean.parquet \
  --medium-dir models/voice/moonshine-medium-streaming-en \
  --supertonic-dir models/bench/sherpa-onnx-supertonic-3-tts-int8-2026-05-11
python -m unittest voice.test_service
```

The clean sample has SHA-256 `4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603`. The Supertonic archive has SHA-256 `82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427`. [Benchmark implementation](benchmark.py)

To reproduce the multi-speaker test, download the OpenSLR archive and pass the extracted split directory to the benchmark.

```sh
curl --fail -L -o models/bench/test-other.tar.gz https://www.openslr.org/resources/12/test-other.tar.gz
tar -xf models/bench/test-other.tar.gz -C models/bench
python -m voice.benchmark models/bench/LibriSpeech/test-other \
  --medium-dir models/voice/moonshine-medium-streaming-en --skip-synthesis
```

The test-other archive has SHA-256 `d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29`.
