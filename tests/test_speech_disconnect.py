"""Speech stops for a client that has gone, and never leaks a slot or a socket doing it.

Transcription is the expensive one: one slot by default, minutes of CPU. Synthesis is
network-bound and can really be cancelled. Both are held to the same promises as Face
(`tests/test_disconnect.py`), against a scripted request, and then against a real
uvicorn with a real socket closed in the middle of a request.
"""

from __future__ import annotations

import io
import socket
import threading
import time
from pathlib import Path

import anyio
import httpx
import pytest
import uvicorn
from starlette.datastructures import UploadFile

from app.api.deps import (
    get_speech_telemetry,
    get_stt_engine,
    get_stt_limiter,
    get_tts_engine,
    get_tts_limiter,
)
from app.core.config import get_settings
from app.core.disconnect import until_disconnect
from app.core.errors import ClientDisconnectedError
from app.main import create_app
from app.services.speech import stt as stt_module
from app.services.speech.stt import SpeechToTextService
from app.services.speech.tts import TextToSpeechService
from tests import audio_samples
from tests.conftest import API_KEY, MP3_FRAME, FakeSttEngine, FakeTtsEngine
from tests.test_disconnect import request_leaving_after


class RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list = []

    def begin(self, kind: str) -> int:
        return 1

    def end(self, kind: str, event) -> None:
        self.events.append(event)


# -- transcription: the native call is the last thing worth stopping ---------------------------


def test_a_client_that_leaves_during_validation_never_reaches_the_model(
    speech_settings, stt_engine: FakeSttEngine, monkeypatch
):
    """Validation decodes the audio in a thread and cannot be interrupted. The model call
    that would follow it can be not made - which is the expensive half."""
    real = stt_module.decode_audio

    def slow_decode(path: Path, **kwargs):
        time.sleep(0.4)
        return real(path, **kwargs)

    monkeypatch.setattr(stt_module, "decode_audio", slow_decode)
    limiter = anyio.Semaphore(1)
    telemetry = RecordingTelemetry()
    service = SpeechToTextService(
        engine=stt_engine, settings=speech_settings, limiter=limiter, telemetry=telemetry
    )

    async def main() -> None:
        upload = UploadFile(file=io.BytesIO(audio_samples.wav()), filename="clip.wav")
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(
                request_leaving_after(0.1),
                lambda: service.transcribe_upload(upload, language=None, caller="test"),
                what="speech.transcribe",
            )

    anyio.run(main)

    assert stt_engine.calls == []
    assert limiter.value == 1  # given back once, after validation ended
    (event,) = telemetry.events
    assert (event.outcome, event.status) == ("client_disconnected", 499)  # one event


def test_an_abandoned_transcription_is_dropped_in_the_queue(speech_settings, stt_engine):
    limiter = anyio.Semaphore(1)
    service = SpeechToTextService(
        engine=stt_engine, settings=speech_settings, limiter=limiter, telemetry=RecordingTelemetry()
    )

    async def main() -> None:
        upload = UploadFile(file=io.BytesIO(audio_samples.wav()), filename="clip.wav")
        async with limiter:  # somebody else's transcription holds the only slot
            with pytest.raises(ClientDisconnectedError):
                await until_disconnect(
                    request_leaving_after(0.1),
                    lambda: service.transcribe_upload(upload, language=None, caller="test"),
                    what="speech.transcribe",
                )

    anyio.run(main)

    assert stt_engine.calls == []
    assert limiter.value == 1


# -- synthesis: network-bound, so it really is cancelled ----------------------------------------


class SlowStt(FakeSttEngine):
    """A model call that takes 0.6 s and cannot be interrupted."""

    def transcribe(self, audio, options):  # noqa: ANN001, ANN201
        time.sleep(0.6)
        return super().transcribe(audio, options)


class SlowCleanStream(FakeTtsEngine):
    """A provider whose cleanup *awaits* - as closing a socket does."""

    def __init__(self) -> None:
        super().__init__([MP3_FRAME] * 5, delay=0.2)
        self.closed_cleanly = False
        self.yielded = 0

    async def stream(self, request):  # noqa: ANN001, ANN201
        try:
            async for chunk in super().stream(request):
                self.yielded += 1
                yield chunk
        finally:
            await anyio.sleep(0)  # a checkpoint: cancelled, it would raise before this ends
            self.closed_cleanly = True


def test_a_client_that_leaves_mid_synthesis_stops_it_and_closes_the_stream_properly(
    speech_settings,
):
    engine = SlowCleanStream()
    limiter = anyio.Semaphore(1)
    service = TextToSpeechService(
        engine=engine, settings=speech_settings, limiter=limiter, telemetry=RecordingTelemetry()
    )

    async def main() -> float:
        started = time.perf_counter()
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(
                request_leaving_after(0.3),
                lambda: service.synthesize(text="halo", caller="test"),
                what="speech.synthesize",
            )
        return time.perf_counter() - started

    elapsed = anyio.run(main)

    assert elapsed < 1.0, "carried on to the end of a 1 s synthesis"
    assert engine.closed == 1
    assert engine.closed_cleanly, "the stream's cleanup was cut short by the cancellation"
    assert limiter.value == 1


# -- one event per request, and it says what the caller got --------------------------------------


def test_a_transcription_finished_for_nobody_is_recorded_as_abandoned_not_as_a_success(
    speech_settings,
):
    """The model call cannot be interrupted, so it finishes - for a client that left during
    it and is answered nothing. The event used to say `ok 200`: every abandoned request that
    happened to finish counted as a success, and `status` is "what the caller received"."""
    engine = SlowStt()
    telemetry = RecordingTelemetry()
    service = SpeechToTextService(
        engine=engine, settings=speech_settings, limiter=anyio.Semaphore(1), telemetry=telemetry
    )

    async def main() -> None:
        upload = UploadFile(file=io.BytesIO(audio_samples.wav()), filename="clip.wav")
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(
                request_leaving_after(0.2),  # inside the model call, which takes 0.6 s
                lambda: service.transcribe_upload(upload, language=None, caller="test"),
                what="speech.transcribe",
            )

    anyio.run(main)

    assert len(engine.calls) == 1  # it did run to the end
    (event,) = telemetry.events
    assert (event.outcome, event.status) == ("client_disconnected", 499)
    assert event.transcribe_ms is not None  # and what it cost is still on the event


class LingeringStream(FakeTtsEngine):
    """All of the audio at once, then a stream that takes 0.5 s to say it is finished - as a
    provider does between its last audio frame and its end-of-turn message."""

    async def stream(self, request):  # noqa: ANN001, ANN201
        async for chunk in super().stream(request):
            yield chunk
        await anyio.sleep(0.5)


def test_a_synthesis_finished_for_nobody_is_recorded_as_abandoned_not_as_a_success(
    speech_settings,
):
    telemetry = RecordingTelemetry()
    service = TextToSpeechService(
        engine=LingeringStream(),
        settings=speech_settings,
        limiter=anyio.Semaphore(1),
        telemetry=telemetry,
    )

    async def main() -> None:
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(
                request_leaving_after(0.2),  # after the last chunk, before the stream ends
                lambda: service.synthesize(text="halo", caller="test"),
                what="speech.synthesize",
            )

    anyio.run(main)

    (event,) = telemetry.events
    assert (event.outcome, event.status) == ("client_disconnected", 499)


# -- against a real server ----------------------------------------------------------------------


class Live:
    def __init__(self, port: int) -> None:
        self.port = port

    def send(self, request: httpx.Request, *, hang_up_after: float | None) -> int | None:
        body = request.read()
        head = [f"{request.method} {request.url.raw_path.decode()} HTTP/1.1"]
        head += [f"{name}: {value}" for name, value in request.headers.items()]
        head += ["Connection: close", "", ""]
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as client:
            client.sendall("\r\n".join(head).encode() + body)
            if hang_up_after is not None:
                time.sleep(hang_up_after)
                return None
            received = b""
            while chunk := client.recv(65536):
                received += chunk
        return int(received.split(b"\r\n", 1)[0].split()[1])

    def synthesize(self, *, hang_up_after: float | None = None) -> int | None:
        request = httpx.Request(
            "POST",
            f"http://127.0.0.1:{self.port}/api/v1/speech/synthesize",
            json={"text": "halo"},
            headers={"X-API-Key": API_KEY},
        )
        return self.send(request, hang_up_after=hang_up_after)

    def transcribe(self, *, hang_up_after: float | None = None) -> int | None:
        request = httpx.Request(
            "POST",
            f"http://127.0.0.1:{self.port}/api/v1/speech/transcribe",
            files={"audio": ("clip.wav", audio_samples.wav(), "audio/wav")},
            headers={"X-API-Key": API_KEY},
        )
        return self.send(request, hang_up_after=hang_up_after)


@pytest.fixture
def live(monkeypatch, speech_settings):
    monkeypatch.setenv("FSA_MAX_CONCURRENT_INFERENCES", "1")
    get_settings.cache_clear()
    for singleton in (get_stt_limiter, get_tts_limiter, get_speech_telemetry):
        singleton.cache_clear()

    stt = SlowStt()
    tts = SlowCleanStream()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: speech_settings
    app.dependency_overrides[get_stt_engine] = lambda: stt
    app.dependency_overrides[get_tts_engine] = lambda: tts

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started

    harness = Live(server.servers[0].sockets[0].getsockname()[1])
    harness.stt, harness.tts = stt, tts
    yield harness

    server.should_exit = True
    thread.join(timeout=15)


def test_a_real_client_hanging_up_mid_synthesis_stops_it_and_closes_the_provider_stream(live):
    live.synthesize(hang_up_after=0.5)  # a synthesis takes 1 s; the client leaves at 0.5 s
    time.sleep(1.2)  # long enough for the rest of it, had it carried on

    assert live.tts.yielded < 5, "synthesised the whole thing for nobody"
    assert live.tts.closed == 1 and live.tts.closed_cleanly
    assert live.tts.active == 0
    assert live.synthesize() == 200  # the slot was not leaked


def test_a_real_client_that_hangs_up_while_queued_for_transcription_is_never_transcribed(live):
    answers: list[int | None] = []
    first = threading.Thread(target=lambda: answers.append(live.transcribe()))
    first.start()  # holds the only slot for ~0.6 s
    time.sleep(0.2)

    live.transcribe(hang_up_after=0.2)  # queues behind it, then leaves
    first.join(timeout=10)
    time.sleep(0.8)  # the slot is free; had the abandoned one lived, it would run here

    assert answers == [200]
    assert len(live.stt.calls) == 1, "the abandoned transcription reached the model"
    assert live.transcribe() == 200  # and the slot was not leaked
    assert len(live.stt.calls) == 2


def test_a_real_client_that_hangs_up_during_the_model_call_costs_that_call_and_no_slot(live):
    live.transcribe(hang_up_after=0.2)  # inside the model call, which takes 0.6 s
    time.sleep(0.2)
    began = time.perf_counter()

    assert live.transcribe() == 200  # waits for the call that could not be stopped, then runs
    waited = time.perf_counter() - began

    assert len(live.stt.calls) == 2
    assert waited >= 0.3, "the slot was handed on while the native call was still running"
