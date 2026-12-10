"""Serve speech recognition, speech synthesis and end-of-turn scoring over HTTP."""

import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, StreamingResponse

from .download import KITTEN, MEDIUM, MOONSHINE, PARAKEET, PHONON
from .models import (
    kitten_pcm,
    load_recognizer,
    load_synthesizer,
    read_audio,
    recognize,
    speech_chunks,
    synthesize,
)
from .turn import TURN_MODEL_FILE, TurnDetector

AUDIO_LIMIT = 3 * 1024 * 1024
TEXT_LIMIT = 16 * 1024


async def limited_stream(request: Request, limit: int):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, "The request exceeds the size limit.")
        yield chunk


async def read_body(request: Request, limit: int) -> bytes:
    return b"".join([chunk async for chunk in limited_stream(request, limit)])


def create_app(
    recognizer, synthesizer, stt_model: str, tts_model: str = PHONON, turn_detector=None
) -> FastAPI:
    app = FastAPI(title="Atlas speech", docs_url=None, redoc_url=None)
    # The two native engines can run together. Each processes one turn at a time.
    stt_lock = asyncio.Lock()
    tts_lock = asyncio.Lock()

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method == "POST":
            for name in ("origin", "referer"):
                source = request.headers.get(name)
                if source:
                    try:
                        parsed = urlsplit(source)
                        allowed = parsed.scheme == "http" and parsed.netloc == request.headers.get(
                            "host"
                        )
                    except ValueError:
                        allowed = False
                    if not allowed:
                        return JSONResponse({"detail": "Local callers only."}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Local callers only."}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "stt_model": stt_model,
            "tts_model": tts_model,
            "streaming": stt_model == MEDIUM,
            "turn": turn_detector is not None,
        }

    @app.post("/v1/audio/turn")
    async def turn(request: Request):
        """Probability that the speaker finished a thought, from a WAV of the turn's end."""
        if turn_detector is None:
            raise HTTPException(404, "Start the service with the turn model installed.")
        if request.headers.get("content-type", "").partition(";")[0].lower() not in (
            "audio/wav",
            "audio/x-wav",
            "audio/wave",
        ):
            raise HTTPException(415, "Send WAV audio.")
        try:
            rate, samples = read_audio(await read_body(request, AUDIO_LIMIT))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if rate != 16000:
            import soxr

            samples = soxr.resample(samples, rate, 16000)
        return {"probability": await run_in_threadpool(turn_detector.score, samples)}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        media_type = request.headers.get("content-type", "").partition(";")[0].lower()
        if media_type in ("audio/wav", "audio/x-wav", "audio/wave"):
            data = await read_body(request, AUDIO_LIMIT)
        elif media_type == "multipart/form-data":
            parser = MultiPartParser(
                request.headers, limited_stream(request, AUDIO_LIMIT), max_files=1, max_fields=4
            )
            # Keep a local caller's audio in memory for the entire upload.
            parser.spool_max_size = AUDIO_LIMIT
            try:
                form = await parser.parse()
            except MultiPartException as error:
                raise HTTPException(400, "Invalid audio upload.") from error
            try:
                upload = form.get("file")
                if not isinstance(upload, UploadFile):
                    raise HTTPException(400, "Send a file in the file field.")
                if form.get("model", stt_model) != stt_model:
                    raise HTTPException(400, "The requested recognition model is unavailable.")
                data = await upload.read()
            finally:
                await form.close()
        else:
            raise HTTPException(415, "Send WAV audio or a multipart WAV file.")
        try:
            async with stt_lock:
                if await request.is_disconnected():
                    raise HTTPException(499, "Client disconnected.")
                text = await run_in_threadpool(recognize, recognizer, data, stt_model)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"text": text}

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        if request.headers.get("content-type", "").partition(";")[0].lower() != "application/json":
            raise HTTPException(415, "Send a JSON object.")
        try:
            payload = json.loads(await read_body(request, TEXT_LIMIT))
        except (ValueError, RecursionError) as error:
            raise HTTPException(400, "Invalid JSON.") from error
        if not isinstance(payload, dict):
            raise HTTPException(400, "Send a JSON object.")
        text = payload.get("input")
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            raise HTTPException(422, "Send 1 to 1000 characters in input.")
        format_name = payload.get("response_format", "wav")
        if payload.get("model", tts_model) != tts_model or format_name not in ("wav", "pcm"):
            raise HTTPException(400, f"Select {tts_model} and WAV or PCM output.")
        voice = str(payload.get("voice", "default"))
        if voice == "default":
            voice = "0"
        voices = ("0",) if tts_model == PHONON else tuple(str(i) for i in range(8))
        if voice not in voices:
            raise HTTPException(400, "This voice is unavailable. Select default.")
        if not any(character.isalnum() for character in text):
            raise HTTPException(422, "Send text with spoken words.")

        if format_name == "pcm" and tts_model == PHONON:

            async def stream_audio():
                async with tts_lock:
                    if await request.is_disconnected():
                        return
                    frames = speech_chunks(synthesizer, tts_model, text.strip(), int(voice))
                    try:
                        async for frame in iterate_in_threadpool(frames):
                            yield frame
                    finally:
                        frames.close()

            return StreamingResponse(
                stream_audio(), media_type="audio/pcm", headers={"Cache-Control": "no-store"}
            )
        try:
            async with tts_lock:
                if await request.is_disconnected():
                    raise HTTPException(499, "Client disconnected.")
                if format_name == "pcm":
                    audio = await run_in_threadpool(
                        kitten_pcm, synthesizer, text.strip(), int(voice)
                    )
                else:
                    audio = await run_in_threadpool(
                        synthesize, synthesizer, tts_model, text.strip(), int(voice)
                    )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return Response(
            audio, media_type=f"audio/{format_name}", headers={"Cache-Control": "no-store"}
        )

    if stt_model == MEDIUM:
        from .streaming import mount_stream

        mount_stream(app, recognizer, stt_lock, turn_detector)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/voice"))
    parser.add_argument("--stt", choices=(MOONSHINE, PARAKEET, MEDIUM), default=MOONSHINE)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--tts", choices=(PHONON, KITTEN), default=PHONON)
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("Use a positive thread count and a port from 1 to 65535.")
    try:
        recognizer = load_recognizer(args.models, args.stt, args.threads)
        synthesizer = load_synthesizer(args.models, args.threads, args.tts)
        turn_path = args.models / TURN_MODEL_FILE
        turn_detector = TurnDetector(turn_path) if turn_path.is_file() else None
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    uvicorn.run(
        create_app(recognizer, synthesizer, args.stt, args.tts, turn_detector),
        host=args.host,
        port=args.port,
        limit_concurrency=16,
        ws_max_size=65536,
        ws_max_queue=8,
    )


if __name__ == "__main__":
    main()
