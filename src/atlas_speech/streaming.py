"""Recognize one stretch of speech while it is spoken, over a WebSocket."""

import asyncio
import json
from time import monotonic

import numpy as np
import soxr
from fastapi import WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from .models import MAX_AUDIO_SECONDS, transcript_text

MAX_BLOCK_BYTES = 65536
TURN_TIMEOUT = 45
IDLE_TIMEOUT = 5


def mount_stream(app, recognizer, lock, turn_detector=None):
    @app.websocket("/v1/audio/transcriptions/stream")
    async def recognize_live(socket: WebSocket):
        """Protocol: {"type":"start","sample_rate":16000|24000}, PCM16 blocks, {"type":"finish"}.

        Replies: {"type":"partial","text"} while audio arrives, then
        {"type":"final","text","turn_probability"} and close. {"type":"flush"} asks for
        the text so far at once; the reply is a partial with "flushed": true.
        """
        # The caller is a local harness process, not a script from a browser page.
        if socket.headers.get("origin"):
            await socket.close(code=1008)
            return
        await socket.accept()
        if lock.locked():
            await socket.close(code=1013, reason="The recognizer is busy.")
            return
        lines: dict[int, str] = {}
        sent = ""

        def on_event(event):
            line = getattr(event, "line", None)
            if line is not None:
                lines[line.line_id] = line.text

        async def send_partial():
            nonlocal sent
            text = " ".join(t for _, t in sorted(lines.items()) if t).strip()
            if text and text != sent:
                sent = text
                await socket.send_json({"type": "partial", "text": text})

        async with lock:
            stream = None
            heard: list[np.ndarray] = []
            try:
                config = await asyncio.wait_for(socket.receive_json(), IDLE_TIMEOUT)
                if not isinstance(config, dict) or config.get("type") != "start":
                    raise ValueError("Send a start message.")
                rate = config.get("sample_rate")
                if type(rate) is not int or rate not in (16000, 24000):
                    raise ValueError("Select 16000 or 24000 Hz.")
                resampler = soxr.ResampleStream(rate, 16000, 1) if rate != 16000 else None
                stream = recognizer.create_stream(update_interval=0.3)
                stream.add_listener(on_event)
                stream.start()
                deadline = monotonic() + TURN_TIMEOUT
                size = 0
                while True:
                    timeout = min(IDLE_TIMEOUT, deadline - monotonic())
                    if timeout <= 0:
                        raise TimeoutError
                    message = await asyncio.wait_for(socket.receive(), timeout)
                    if message["type"] == "websocket.disconnect":
                        return
                    block = message.get("bytes")
                    if block is None:
                        command = json.loads(message.get("text") or "{}")
                        if command == {"type": "flush"}:
                            # The speaker paused: recognize everything heard so far, now.
                            result = await run_in_threadpool(stream.update_transcription, 1)
                            await socket.send_json(
                                {
                                    "type": "partial",
                                    "text": transcript_text(result),
                                    "flushed": True,
                                }
                            )
                            continue
                        if command != {"type": "finish"}:
                            raise ValueError("Send audio, a flush or a finish message.")
                        if size < rate // 10 * 2:
                            raise ValueError("Send at least 0.1 seconds of audio.")
                        if resampler is not None:
                            tail = resampler.resample_chunk(
                                np.empty(0, dtype=np.float32), last=True
                            )
                            if tail.size:
                                heard.append(tail)
                                await run_in_threadpool(stream.add_audio, tail.tolist(), 16000)
                        audio = np.concatenate(heard)
                        # Recognition and turn scoring read the same audio; run them together.
                        final, probability = await asyncio.gather(
                            run_in_threadpool(stream.stop),
                            run_in_threadpool(turn_detector.score, audio)
                            if turn_detector
                            else asyncio.sleep(0),
                        )
                        await socket.send_json(
                            {
                                "type": "final",
                                "text": transcript_text(final),
                                "turn_probability": probability,
                            }
                        )
                        await socket.close()
                        return
                    size += len(block)
                    if not block or len(block) % 2 or len(block) > MAX_BLOCK_BYTES:
                        raise ValueError("Send a complete block of mono PCM16 audio.")
                    if size > MAX_AUDIO_SECONDS * rate * 2:
                        raise ValueError(f"Keep turns under {MAX_AUDIO_SECONDS} seconds.")
                    samples = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768
                    if resampler is not None:
                        samples = resampler.resample_chunk(samples)
                    if samples.size:
                        heard.append(samples)
                        await run_in_threadpool(stream.add_audio, samples.tolist(), 16000)
                        await send_partial()
            except WebSocketDisconnect:
                pass
            except TimeoutError:
                await socket.close(code=1008, reason="The speech session expired.")
            except (ValueError, KeyError, RecursionError):
                await socket.close(code=1003, reason="Invalid speech message.")
            finally:
                if stream is not None:
                    stream.close()
