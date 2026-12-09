"""Receive one live turn from an Atlas client on the same host."""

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


def mount_stream(app, recognizer, lock):
    @app.websocket("/v1/audio/transcriptions/stream")
    async def recognize_live(socket: WebSocket):
        # The caller is the local Atlas process, not a script from a browser page.
        if socket.headers.get("origin"):
            await socket.close(code=1008)
            return
        await socket.accept()
        if lock.locked():
            await socket.close(code=1013, reason="The recognizer is busy.")
            return
        async with lock:
            stream = None
            try:
                config = await asyncio.wait_for(socket.receive_json(), IDLE_TIMEOUT)
                if not isinstance(config, dict) or config.get("type") != "start":
                    raise ValueError("Send a start message.")
                rate = config.get("sample_rate")
                if type(rate) is not int or rate not in (16000, 24000):
                    raise ValueError("Select 16000 or 24000 Hz.")
                resampler = soxr.ResampleStream(rate, 16000, 1) if rate != 16000 else None
                stream = recognizer.create_stream(update_interval=0.5)
                stream.start()
                deadline = monotonic() + TURN_TIMEOUT
                size = 0
                while True:
                    timeout = min(IDLE_TIMEOUT, deadline - monotonic())
                    if timeout <= 0:
                        raise asyncio.TimeoutError
                    message = await asyncio.wait_for(socket.receive(), timeout)
                    if message["type"] == "websocket.disconnect":
                        return
                    block = message.get("bytes")
                    if block is None:
                        if json.loads(message.get("text") or "{}") != {"type": "finish"}:
                            raise ValueError("Send audio or a finish message.")
                        if size < rate // 10 * 2:
                            raise ValueError("Send at least 0.1 seconds of audio.")
                        if resampler is not None:
                            tail = resampler.resample_chunk(
                                np.empty(0, dtype=np.float32), last=True
                            )
                            if tail.size:
                                await run_in_threadpool(stream.add_audio, tail.tolist(), 16000)
                        result = await run_in_threadpool(stream.stop)
                        await socket.send_json({"type": "final", "text": transcript_text(result)})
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
                        await run_in_threadpool(stream.add_audio, samples.tolist(), 16000)
            except WebSocketDisconnect:
                pass
            except asyncio.TimeoutError:
                await socket.close(code=1008, reason="The speech session expired.")
            except (ValueError, KeyError, RecursionError):
                await socket.close(code=1003, reason="Invalid speech message.")
            finally:
                if stream is not None:
                    stream.close()
