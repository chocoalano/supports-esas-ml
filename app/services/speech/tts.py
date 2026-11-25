"""Text-to-speech: the engine interface, and the service that bounds it.

A provider is a stream of MP3 bytes and nothing more. Everything a caller can
get wrong, and everything a remote provider can do to us, is handled here once
rather than in each provider:

- which voice: the caller names an alias; only this module knows what the
  provider calls it
- `rate` / `volume`: parsed to integers before they go anywhere
- how long: a wall-clock timeout around the provider
- how big: a byte ceiling enforced while the bytes arrive
- what comes back: non-empty, and MP3, or it is an error

Nothing is sent to the caller until all of it is in hand, so a provider that
fails half-way produces a JSON error, never a truncated MP3 under a 200.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from anyio import Semaphore, fail_after

from app.core.concurrency import bounded_slot
from app.core.config import PROSODY_RANGE, Settings, VoiceAlias, parse_prosody_percent
from app.core.disconnect import check_abandoned
from app.core.errors import (
    AppError,
    InvalidSpeechRequestError,
    PayloadTooLargeError,
    ServiceBusyError,
    SpeechProviderError,
    SpeechProviderTimeoutError,
    TtsOutputTooLargeError,
    VoiceNotAvailableError,
)
from app.services.speech.telemetry import INTERNAL_ERROR, LogTelemetry, SpeechTelemetry, TtsEvent

logger = logging.getLogger(__name__)

MEDIA_TYPE = "audio/mpeg"


@dataclass(frozen=True)
class SynthesisRequest:
    """What a provider is handed. Every field is already validated."""

    text: str
    #: The provider's own identifier for the voice - resolved from an alias,
    #: never a string a caller sent.
    voice: str
    rate_percent: int
    volume_percent: int


class TextToSpeechEngine(Protocol):
    """Interface the API depends on - trivially fakeable in tests."""

    name: str

    def problem(self) -> str | None:
        """Why this engine could not synthesise right now, as a reason code - or None.

        For the readiness probe: what can be known without asking the provider. Whether
        a remote provider is up is not something a probe may find out by calling it.
        """

    def stream(self, request: SynthesisRequest) -> AsyncIterator[bytes]:
        """Yield MP3 bytes as the provider produces them. Network-bound: no thread."""


@dataclass(frozen=True)
class Synthesis:
    audio: bytes
    #: The alias that was used - the only name for a voice a caller ever sees.
    voice: str
    media_type: str = MEDIA_TYPE


class TextToSpeechService:
    def __init__(
        self,
        *,
        engine: TextToSpeechEngine,
        settings: Settings,
        limiter: Semaphore,
        telemetry: SpeechTelemetry | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._limiter = limiter
        self._telemetry = telemetry or LogTelemetry()

    async def synthesize(
        self,
        *,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
        volume: str | None = None,
        caller: str = "-",
    ) -> Synthesis:
        event = TtsEvent(
            caller=caller,
            provider=self._settings.tts_provider,
            in_flight=self._telemetry.begin("tts"),
            text_chars=len(text.strip()),
        )
        started = time.perf_counter()
        try:
            alias, request = self.prepare(text=text, voice=voice, rate=rate, volume=volume)
            event.voice = alias.id

            try:
                async with bounded_slot(
                    self._limiter, timeout=self._settings.tts_queue_timeout_seconds
                ):
                    event.wait_ms = _ms_since(started)
                    step = time.perf_counter()
                    try:
                        with fail_after(self._settings.tts_timeout_seconds):
                            audio = await self._collect(request)
                    except TimeoutError as exc:
                        raise SpeechProviderTimeoutError(
                            "The speech provider did not answer in time.",
                            details={"timeout_seconds": self._settings.tts_timeout_seconds},
                        ) from exc
                    finally:
                        event.synthesize_ms = _ms_since(step)
            except ServiceBusyError:
                # Only waiting for the slot can raise this; see `SpeechToTextService`.
                event.wait_ms = _ms_since(started)
                raise

            event.output_bytes = len(audio)
            # The last check for a client that has gone was at the last chunk; the stream
            # can end some time after it. As `SpeechToTextService`: nobody received this.
            check_abandoned()
            event.outcome, event.status = "ok", 200
            return Synthesis(audio=audio, voice=alias.id)
        except AppError as exc:
            event.outcome, event.status = exc.code, exc.status_code
            raise
        except Exception:
            event.outcome, event.status = INTERNAL_ERROR, 500
            raise
        finally:
            event.total_ms = _ms_since(started)
            self._telemetry.end("tts", event)

    def prepare(
        self, *, text: str, voice: str | None, rate: str | None, volume: str | None
    ) -> tuple[VoiceAlias, SynthesisRequest]:
        """Validate a request completely, before a semaphore slot or a socket is spent."""
        spoken = text.strip()
        if not spoken:
            raise InvalidSpeechRequestError("text must not be empty.", details={"field": "text"})

        limit = self._settings.tts_max_text_chars
        if len(spoken) > limit:
            raise PayloadTooLargeError(
                f"text exceeds the maximum of {limit} characters.",
                details={"field": "text", "max_chars": limit, "chars": len(spoken)},
            )

        alias = self._resolve_voice(voice)

        return alias, SynthesisRequest(
            text=spoken,
            voice=alias.provider_voice,
            rate_percent=self._prosody("rate", rate, self._settings.tts_default_rate),
            volume_percent=self._prosody("volume", volume, self._settings.tts_default_volume),
        )

    def _resolve_voice(self, voice: str | None) -> VoiceAlias:
        name = voice.strip() if voice and voice.strip() else self._settings.tts_default_voice
        aliases = self._settings.voice_alias_map

        if (alias := aliases.get(name)) is None:
            # Provider identifiers are refused like any other unknown name. The
            # contract is the alias; accepting a provider's id "just this once"
            # is how a caller ends up depending on it.
            raise VoiceNotAvailableError(
                "That voice is not available.",
                details={"voice": name[:64], "available": list(aliases)},
            )

        return alias

    @staticmethod
    def _prosody(field: str, value: str | None, default: str) -> int:
        chosen = value.strip() if value and value.strip() else default
        parsed = parse_prosody_percent(chosen)

        if parsed is None:
            low, high = PROSODY_RANGE
            raise InvalidSpeechRequestError(
                f"{field} must look like '+10%' or '-25%', between {low:+d}% and {high:+d}%.",
                details={"field": field, "min": low, "max": high},
            )

        return parsed

    async def _collect(self, request: SynthesisRequest) -> bytes:
        limit = self._settings.tts_max_output_bytes
        parts: list[bytes] = []
        total = 0

        try:
            stream = self._engine.stream(request)
            try:
                async for chunk in stream:
                    # Between two chunks: a safe place to stop for a client that has
                    # gone. Raised here, in our frame, the `finally` below closes the
                    # stream while nothing is cancelled, so the provider's own cleanup -
                    # closing a socket - runs to the end.
                    check_abandoned()
                    total += len(chunk)
                    if total > limit:
                        raise TtsOutputTooLargeError(
                            "The speech provider produced more audio than this service returns.",
                            details={"max_bytes": limit},
                        )
                    parts.append(chunk)
            finally:
                # Closed here, so a refusal part-way closes the provider's stream -
                # and its socket - instead of leaving it to the garbage collector.
                # Only if there is something to close: the Protocol promises an
                # `AsyncIterator`, and a plain one has no `aclose` (an async
                # generator, which every provider here is, does).
                if (close := getattr(stream, "aclose", None)) is not None:
                    await close()
        except AppError:
            raise
        except (TimeoutError, asyncio.TimeoutError) as exc:
            # The provider's own timeout (separate classes before Python 3.11).
            # To the caller it is the same event as ours, so it is the same 504.
            raise SpeechProviderTimeoutError("The speech provider did not answer in time.") from exc
        except Exception as exc:
            # The provider's exception stays in the log. Its class name would be
            # an invitation to branch on the provider, which callers must not.
            logger.warning(
                "TTS provider %s failed: %s", self._engine.name, _for_the_log(exc, request)
            )
            raise SpeechProviderError(
                "The speech provider failed to synthesise the audio."
            ) from exc

        audio = b"".join(parts)

        if not audio:
            raise SpeechProviderError("The speech provider returned no audio.")

        if not _looks_like_mp3(audio[:4]):
            raise SpeechProviderError("The speech provider returned something other than MP3.")

        return audio


#: How much of a provider's own words one failure may put in the log.
_LOGGED_CHARS = 160
#: A run of the request's text this long, found in a provider's message, is a quotation.
_QUOTED_CHARS = 12
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_NAME_PARTS = re.compile(r"[A-Za-z0-9]+")


def _for_the_log(exc: Exception, request: SynthesisRequest) -> str:
    """What a provider's failure says, as one bounded line that is safe to keep.

    Not `repr(exc)`. A provider's exception is whatever its HTTP client made it, and
    that is not written for a log: one refused websocket handshake was 2 KB - the
    request URL with its tokens, every header, a cookie - to say "403". So: the kind of
    exception, its HTTP status when it carries one, and its message - cut to a line, with
    URLs removed and without the two things this service never logs:

    - the provider's name for the voice, in the form it was configured *and* the form a
      provider rewrites it to (Edge is given `id-ID-ArdiNeural` and speaks of
      `... Voice (id-ID, ArdiNeural)`), so each part of the name is removed, not only
      the string that was sent;
    - the text to be spoken. A message that quotes a run of it is withheld whole: what
      was said is somebody's, and which part a provider chose to quote is not ours to
      guess at.
    """
    described = type(exc).__name__
    if isinstance(status := getattr(exc, "status", None), int):
        described += f" status={status}"

    message = getattr(exc, "message", None)
    if not isinstance(message, str):
        message = str(exc)
    message = " ".join(_URL.sub("<url>", message[:4000]).split())

    for name in _voice_names(request.voice):
        message = message.replace(name, "<provider voice>")

    if _quotes(message, request.text):
        message = "<message withheld: it quotes the text>"
    elif len(message) > _LOGGED_CHARS:
        message = message[:_LOGGED_CHARS] + "..."

    return f"{described}: {message}" if message else described


def _voice_names(voice: str) -> list[str]:
    """The voice as configured, then each part of it long enough to be a name."""
    parts = [part for part in _NAME_PARTS.findall(voice) if len(part) >= 4]

    return [name for name in (voice, *sorted(parts, key=len, reverse=True)) if name]


def _quotes(message: str, text: str) -> bool:
    length = min(_QUOTED_CHARS, len(text))
    if length < 4:
        return False

    lowered, spoken = message.lower(), " ".join(text.lower().split())

    return any(
        spoken[start : start + length] in lowered for start in range(len(spoken) - length + 1)
    )


def _looks_like_mp3(head: bytes) -> bool:
    """ID3 tag or an MPEG audio frame sync. A 200 labelled audio/mpeg is only ever that."""
    return head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
