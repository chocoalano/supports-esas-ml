"""Speech gives up waiting for its slot, says so, and measures the wait.

The bounded wait is `tests/test_concurrency.py`'s; these are the places in Speech that use it.
"""

from __future__ import annotations

import io

import anyio
import pytest
from starlette.datastructures import UploadFile

from app.core.errors import ServiceBusyError
from app.services.speech.stt import SpeechToTextService
from app.services.speech.tts import TextToSpeechService
from tests import audio_samples


class RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list = []

    def begin(self, kind: str) -> int:
        return 1

    def end(self, kind: str, event) -> None:
        self.events.append(event)


def test_a_transcription_waiting_for_its_slot_gives_up_and_is_measured(speech_settings, stt_engine):

    patient = speech_settings.model_copy(update={"stt_queue_timeout_seconds": 0.05})
    limiter = anyio.Semaphore(1)
    telemetry = RecordingTelemetry()
    service = SpeechToTextService(
        engine=stt_engine, settings=patient, limiter=limiter, telemetry=telemetry
    )

    async def main() -> None:
        upload = UploadFile(file=io.BytesIO(audio_samples.wav()), filename="clip.wav")
        async with limiter:
            with pytest.raises(ServiceBusyError):
                await service.transcribe_upload(upload, language=None, caller="test")

    anyio.run(main)

    (event,) = telemetry.events
    assert (event.outcome, event.status) == ("busy", 503)
    assert event.wait_ms is not None and event.wait_ms >= 40  # the wait is what it measures
    assert stt_engine.calls == []


def test_a_synthesis_waiting_for_its_slot_gives_up_and_is_measured(speech_settings, tts_engine):

    patient = speech_settings.model_copy(update={"tts_queue_timeout_seconds": 0.05})
    limiter = anyio.Semaphore(1)
    telemetry = RecordingTelemetry()
    service = TextToSpeechService(
        engine=tts_engine, settings=patient, limiter=limiter, telemetry=telemetry
    )

    async def main() -> None:
        async with limiter:
            with pytest.raises(ServiceBusyError):
                await service.synthesize(text="halo")

    anyio.run(main)

    (event,) = telemetry.events
    assert (event.outcome, event.status) == ("busy", 503)
    assert event.wait_ms is not None and event.wait_ms >= 40
    assert tts_engine.requests == []
