"""Contract tests. They use generated audio and do not require model weights."""

import io
import unittest
import wave
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from atlas_speech.download import MEDIUM, MOONSHINE, PHONON
    from atlas_speech.models import read_audio
    from atlas_speech.server import create_app
    from atlas_speech.turn import features
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Install the optional speech test dependencies: {error}") from error


def silent_wav(rate=24000):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, rate, rate, "NONE", ""))
        writer.writeframes(bytes(2 * rate))
    return output.getvalue()


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(None, None, MOONSHINE), base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_raw_and_multipart_wav(self):
        wav = silent_wav()
        raw = self.client.post(
            "/v1/audio/transcriptions", content=wav, headers={"Content-Type": "audio/wav"}
        )
        self.assertEqual(raw.json(), {"text": ""})
        upload = self.client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", wav)})
        self.assertEqual(upload.json(), {"text": ""})
        with self.assertRaises(ValueError):
            read_audio(wav[:-2])

    def test_health_and_input_errors(self):
        status = self.client.get("/health")
        self.assertEqual(
            status.json(),
            {
                "status": "ok",
                "stt_model": MOONSHINE,
                "tts_model": PHONON,
                "streaming": False,
                "turn": False,
            },
        )
        self.assertEqual(
            self.client.post("/v1/audio/speech", json={"input": "  "}).status_code, 422
        )
        self.assertEqual(
            self.client.post(
                "/v1/audio/speech", json={"input": "Hello", "voice": "unknown"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/v1/audio/transcriptions", content=b"bad", headers={"Content-Type": "audio/wav"}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/v1/audio/speech", json={"input": "x" * 20000}).status_code, 413
        )
        self.assertEqual(
            self.client.post(
                "/v1/audio/speech", headers={"Origin": "http://example.com"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/health", headers={"Host": "example.com"}).status_code, 400
        )

    def test_pcm_response_keeps_chunk_order(self):
        with patch("atlas_speech.server.speech_chunks", return_value=iter_frames()):
            result = self.client.post(
                "/v1/audio/speech", json={"input": "Hi", "response_format": "pcm"}
            )
        self.assertEqual(result.headers["content-type"], "audio/pcm")
        self.assertEqual(result.content, bytes(range(8)))

    def test_turn_scores_with_a_detector(self):
        self.assertEqual(
            self.client.post(
                "/v1/audio/turn", content=silent_wav(), headers={"Content-Type": "audio/wav"}
            ).status_code,
            404,
        )
        detector = MagicMock()
        detector.score.return_value = 0.9
        client = TestClient(
            create_app(None, None, MOONSHINE, turn_detector=detector), base_url="http://localhost"
        )
        result = client.post(
            "/v1/audio/turn", content=silent_wav(), headers={"Content-Type": "audio/wav"}
        )
        self.assertEqual(result.json(), {"probability": 0.9})
        # 24 kHz input reaches the model at 16 kHz.
        self.assertEqual(detector.score.call_args.args[0].size, 16000)

    def test_features_shape(self):
        self.assertEqual(features(np.zeros(128000, dtype=np.float32)).shape, (1, 80, 800))


def iter_frames():
    yield bytes(range(4))
    yield bytes(range(4, 8))


@unittest.skipUnless(find_spec("soxr"), "Install voice/streaming-requirements.txt.")
class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = MagicMock()
        self.stream = self.recognizer.create_stream.return_value
        self.stream.stop.return_value = SimpleNamespace(lines=[SimpleNamespace(text="Ready.")])
        self.client = TestClient(
            create_app(self.recognizer, None, MEDIUM), base_url="http://localhost"
        )
        self.addCleanup(self.client.close)
        self.path = "ws://localhost/v1/audio/transcriptions/stream"

    def test_final_and_resampling(self):
        with self.client.websocket_connect(self.path) as socket:
            socket.send_json({"type": "start", "sample_rate": 24000})
            signal = np.arange(24000, dtype="<i2").tobytes()
            for pos in range(0, len(signal), 1918):
                socket.send_bytes(signal[pos : pos + 1918])
            socket.send_json({"type": "finish"})
            self.assertEqual(
                socket.receive_json(),
                {"type": "final", "text": "Ready.", "turn_probability": None},
            )
        calls = self.stream.add_audio.call_args_list
        self.assertEqual(sum(len(call.args[0]) for call in calls), 16000)
        self.assertTrue(all(call.args[1] == 16000 for call in calls))
        self.stream.close.assert_called_once()

    def test_flush_returns_the_text_so_far(self):
        self.stream.update_transcription.return_value = SimpleNamespace(
            lines=[SimpleNamespace(text="So far")]
        )
        with self.client.websocket_connect(self.path) as socket:
            socket.send_json({"type": "start", "sample_rate": 16000})
            socket.send_bytes(bytes(3200))
            socket.send_json({"type": "flush"})
            self.assertEqual(
                socket.receive_json(), {"type": "partial", "text": "So far", "flushed": True}
            )
        self.stream.update_transcription.assert_called_once_with(1)

    def test_invalid_message_releases_model(self):
        with self.client.websocket_connect(self.path) as socket:
            socket.send_json({"type": "start", "sample_rate": 16000})
            socket.send_bytes(b"x")
            with self.assertRaises(WebSocketDisconnect) as caught:
                socket.receive_json()
        self.assertEqual(caught.exception.code, 1003)
        self.stream.close.assert_called_once()

    def test_one_active_stream(self):
        with self.client.websocket_connect(self.path) as first:
            first.send_json({"type": "start", "sample_rate": 16000})
            with (
                self.client.websocket_connect(self.path) as second,
                self.assertRaises(WebSocketDisconnect) as caught,
            ):
                second.receive_json()
            self.assertEqual(caught.exception.code, 1013)
        self.stream.close.assert_called_once()

    def test_origin_rejected(self):
        with (
            self.assertRaises(WebSocketDisconnect),
            self.client.websocket_connect(self.path, headers={"origin": "http://example.com"}),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
