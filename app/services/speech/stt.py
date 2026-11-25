"""Speech-to-text: the engine interface, and the service that bounds it.

The engine takes decoded samples, not a path. It used to take a path, so that
every provider - a local model, a remote API - could read the file its own way;
the price was a second decode, and the two decodes did not agree. On a damaged
or joined recording the validator measured audio the engine's library never
read, and a response reported a length it had transcribed half of. Samples and a
sample rate are as universal as a path - a remote provider writes them out as a
WAV - and there is only one reading of the file to be right or wrong.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Protocol

from anyio import Semaphore, to_thread
from fastapi import UploadFile

from app.core.concurrency import bounded_slot
from app.core.config import LANGUAGE_CODE, Settings
from app.core.disconnect import check_abandoned
from app.core.errors import (
    AppError,
    InvalidSpeechRequestError,
    LanguageNotSupportedError,
    ServiceBusyError,
)
from app.services.media import ensure_content_type
from app.services.speech.audio import AudioInfo, AudioSamples, decode_audio, receive_audio
from app.services.speech.telemetry import INTERNAL_ERROR, LogTelemetry, SpeechTelemetry, SttEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscribeOptions:
    #: Lowercase ISO 639 code, or None to let the engine detect it.
    language: str | None


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None
    language_probability: float | None
    segments: tuple[TranscriptSegment, ...] = ()


class SpeechToTextEngine(Protocol):
    """Interface the API depends on - trivially fakeable in tests."""

    name: str

    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def problem(self) -> str | None:
        """Why this engine could not transcribe right now, as a reason code - or None.

        For the readiness probe, so: configuration and the filesystem only. No model
        is loaded, nothing is downloaded, and what comes back is a code a caller with
        no key may read (`model_not_provisioned`), never a path or a library's words.
        Blocking, if briefly: called from a worker thread.
        """

    def transcribe(self, audio: AudioSamples, options: TranscribeOptions) -> Transcript:
        """Blocking. Loads the model on first use. Runs in a worker thread.

        `audio` is mono float32 at `audio.sample_rate` - already validated, already
        inside the length cap. An engine decodes nothing and reads no file.
        """


@dataclass(frozen=True)
class TranscriptionResult:
    transcript: Transcript
    audio: AudioInfo
    processing_ms: int


class SpeechToTextService:
    def __init__(
        self,
        *,
        engine: SpeechToTextEngine,
        settings: Settings,
        limiter: Semaphore,
        telemetry: SpeechTelemetry | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._limiter = limiter
        self._telemetry = telemetry or LogTelemetry()

    async def transcribe_upload(
        self, upload: UploadFile, *, language: str | None, caller: str
    ) -> TranscriptionResult:
        """The whole request: language, declared type, upload, validation, engine.

        One place, so every way a request can end - answered, refused, failed,
        abandoned - is measured once, here, and not in each route that calls it.
        """
        settings = self._settings
        event = SttEvent(
            caller=caller,
            provider=settings.stt_provider,
            model=settings.stt_model,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            in_flight=self._telemetry.begin("stt"),
        )
        started = time.perf_counter()
        try:
            options = self.options_for(language)
            event.language = options.language
            ensure_content_type(upload, settings.stt_allowed_audio_types, label="Audio")
            async with receive_audio(upload, max_bytes=settings.stt_max_audio_bytes) as path:
                event.upload_bytes = path.stat().st_size
                result = await self.transcribe(path, options, event=event)
            # The model call could not be interrupted, so it may have finished for a client
            # that left during it - who is answered nothing. Recorded as that, not as a
            # success: `status` is what the caller received, and a count of `ok` that
            # includes answers nobody read hides exactly the requests worth knowing about.
            check_abandoned()
            event.outcome, event.status = "ok", 200
            return result
        except AppError as exc:
            event.outcome, event.status = exc.code, exc.status_code
            raise
        except Exception:
            event.outcome, event.status = INTERNAL_ERROR, 500
            raise
        finally:
            event.total_ms = _ms_since(started)
            self._telemetry.end("stt", event)

    def options_for(self, language: str | None) -> TranscribeOptions:
        """Resolve and check the language, before any upload is written or decoded.

        Raises:
            InvalidSpeechRequestError: not a language code at all.
            LanguageNotSupportedError: a code outside `FSA_STT_ALLOWED_LANGUAGES`.
        """
        requested = language.strip().lower() if language and language.strip() else None

        if requested is not None and not LANGUAGE_CODE.fullmatch(requested):
            raise InvalidSpeechRequestError(
                "language must be an ISO 639 code such as 'id' or 'en'.",
                details={"field": "language"},
            )

        effective = requested or self._settings.stt_default_language
        self._ensure_allowed(effective)

        return TranscribeOptions(language=effective)

    async def transcribe(
        self, path: Path, options: TranscribeOptions, *, event: SttEvent | None = None
    ) -> TranscriptionResult:
        """Decode and transcribe a file already on disk. `event` collects timings."""
        event = event or SttEvent(caller="-", provider="-", model="-", device="-", compute_type="-")
        started = time.perf_counter()

        # Decoding waits for the same slot as inference: CPU-bound audio work in
        # this process is bounded by one number, FSA_STT_MAX_CONCURRENT, whichever
        # kind of work it is - and so is the memory decoded audio takes. An invalid
        # upload queues behind a transcription - the price of CPU use that stays
        # bounded under a burst of uploads.
        try:
            async with bounded_slot(
                self._limiter, timeout=self._settings.stt_queue_timeout_seconds
            ):
                event.wait_ms = _ms_since(started)
                step = time.perf_counter()
                decoded = await to_thread.run_sync(
                    partial(decode_audio, path, max_seconds=self._settings.stt_max_audio_seconds)
                )
                audio = decoded.info
                event.validate_ms = _ms_since(step)
                event.container, event.audio_seconds = audio.container, audio.duration_seconds
                # The model call is the expensive half and cannot be interrupted once it
                # starts, so this is where a client that left during validation is noticed.
                check_abandoned()
                step = time.perf_counter()
                transcript = await to_thread.run_sync(
                    self._engine.transcribe, decoded.audio, options
                )
                event.transcribe_ms = _ms_since(step)
        except ServiceBusyError:
            # Only waiting for the slot can raise this, and a refusal's whole cost
            # is that wait: it is the number an operator looks for when the queue is full.
            event.wait_ms = _ms_since(started)
            raise

        if options.language is None and not transcript.text.strip():
            # Nothing was said, so there is no language to report. With nothing to listen
            # to - silence, noise, speech too quiet to hear - the model still returns one:
            # measured, `en` at 0.39 every time, which is its default and not a detection.
            # Passed on, it is a false statement about the audio, and with an allow-list it
            # refused a recording that has no language in it. A language the *caller* chose
            # is not touched: that is not a detection to retract.
            transcript = replace(transcript, language=None, language_probability=None)

        event.language, event.segments = transcript.language, len(transcript.segments)
        if options.language is None:
            # Nothing was asked for, so nothing was checked before inference.
            # The allow-list still means what it says about what comes back.
            self._ensure_allowed(transcript.language)

        return TranscriptionResult(
            transcript=transcript,
            audio=audio,
            processing_ms=int((time.perf_counter() - started) * 1000),
        )

    def _ensure_allowed(self, language: str | None) -> None:
        allowed = self._settings.stt_allowed_languages

        if language is not None and allowed and language not in allowed:
            raise LanguageNotSupportedError(
                f"Language '{language}' is not supported by this service.",
                details={"language": language, "allowed": allowed},
            )


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
