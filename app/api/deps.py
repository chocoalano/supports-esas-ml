"""Dependency wiring.

Heavy objects (the face engine, the frame sampler, the concurrency limiter) are
process-wide singletons; the service that ties them together is resolved through
`Depends` so tests can override any single piece.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Annotated, TypeVar

from anyio import Semaphore
from fastapi import Depends, Header, Request

from app.api.security import require_api_key
from app.api.throttle import FixedWindowLimiter
from app.core.config import Settings, get_settings
from app.core.disconnect import CancellableFaceEngine, CancellableFrameSampler
from app.core.errors import OcrDisabledError, SttDisabledError, TtsDisabledError
from app.services.challenge import ChallengeService
from app.services.face_engine import FaceEngine, InsightFaceEngine
from app.services.face_guard import FlooredVerificationService
from app.services.face_opencv import OpenCvFaceEngine
from app.services.liveness import LivenessService
from app.services.ocr.engine import OcrEngine
from app.services.ocr.factory import build_ocr_engine
from app.services.ocr.fields.semantic import SemanticScorer, build_scorer
from app.services.ocr.fields.service import FieldExtractionService
from app.services.ocr.gate import OcrGate
from app.services.ocr.service import OcrService
from app.services.speech.providers import build_stt_engine, build_tts_engine
from app.services.speech.stt import SpeechToTextEngine, SpeechToTextService
from app.services.speech.telemetry import LogTelemetry, SpeechTelemetry
from app.services.speech.tts import TextToSpeechEngine, TextToSpeechService
from app.services.verification import VerificationService
from app.services.video import FrameSampler, OpenCVFrameSampler

SettingsDep = Annotated[Settings, Depends(get_settings)]

T = TypeVar("T")


def built_once(build: Callable[..., T]) -> Callable[..., T]:
    """`lru_cache`, with the building done by one thread at a time.

    A cache alone is not enough for an object everybody must share. `lru_cache` holds no
    lock while its function runs, and a sync dependency runs in the thread pool: requests
    that arrive together before the first call has finished each build their own object,
    and all but one are handed something nobody else has. For the inference limiter that
    was a private semaphore - the concurrency cap not applying to the first burst after a
    restart, which is when everybody clocks in - and for the engine, the model twice.

    Keeps `cache_clear` (the tests reset these) and is still one function object, which
    is what `dependency_overrides` is keyed on.
    """
    cached = lru_cache(build)
    lock = threading.RLock()

    @wraps(build)
    def get(*args: object) -> T:
        with lock:
            return cached(*args)

    get.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    get.cache_info = cached.cache_info  # type: ignore[attr-defined]

    return get


@built_once
def get_face_engine() -> FaceEngine:
    """The configured engine - one of two, never both and never one *for* the other.

    `insightface` is the engine this service shipped with, and is built only when an operator names
    it: embeddings of the two models are not comparable, so a failure of one is not something the
    other can quietly cover for.
    """
    settings = get_settings()
    if settings.face_provider == "insightface":
        return InsightFaceEngine(settings)

    return OpenCvFaceEngine(settings)


@built_once
def get_frame_sampler() -> FrameSampler:
    return OpenCVFrameSampler(get_settings())


@built_once
def get_inference_limiter() -> Semaphore:
    return Semaphore(max(1, get_settings().max_concurrent_inferences))


@built_once
def limiter_for(requests_per_minute: int) -> FixedWindowLimiter:
    """One limiter per configured rate, shared by every request that uses it.

    Keyed on the number rather than being a plain singleton so a test - or a
    process reconfigured between runs - gets a limiter that matches its own
    settings instead of the first ones ever seen.
    """
    return FixedWindowLimiter(requests_per_minute)


#: The workspace a request is being made for, when the caller says.
#:
#: One installation of a multi-tenant application is one API key, so counting
#: per key counts every company as one caller: the first company to clock in at
#: 08:00 spends the whole allowance and every other company is told the face
#: service is unavailable. The caller is the only party that knows which
#: workspace a request belongs to, so it travels in a header and the limit is
#: counted per key *and* workspace.
#:
#: It is not access control and is not treated as any: an unknown value buys a
#: caller its own bucket inside its own key's ceiling and nothing else.
TENANT_HEADER = "X-Tenant"


def guard(
    settings: SettingsDep,
    caller: Annotated[str | None, Depends(require_api_key)],
    x_tenant: Annotated[str | None, Header(alias=TENANT_HEADER)] = None,
) -> str:
    """Admit a request: known key first, then within its rate.

    One dependency rather than two on every route, because the order matters and
    a route that got it the other way round would let an unknown caller spend a
    known one's allowance.
    """
    identity = caller or "anonymous"
    limiter_for(settings.rate_limit_per_minute).hit(scope(identity, x_tenant))

    return identity


def scope(caller: str, tenant: str | None) -> str:
    """The bucket a request is counted in.

    Trimmed and truncated because it comes off the wire: an unbounded header
    value would let a caller mint unbounded buckets inside a dict this process
    keeps in memory.
    """
    workspace = (tenant or "").strip()[:64]

    return f"{caller}|{workspace}" if workspace else caller


#: Every route that costs CPU depends on this. It is the whole of the service's
#: access control, so a new route without it is a new open door.
GuardDep = Annotated[str, Depends(guard)]


FaceEngineDep = Annotated[FaceEngine, Depends(get_face_engine)]
FrameSamplerDep = Annotated[FrameSampler, Depends(get_frame_sampler)]


def get_verification_service(
    engine: FaceEngineDep,
    sampler: FrameSamplerDep,
    settings: SettingsDep,
) -> VerificationService:
    return FlooredVerificationService(
        engine=CancellableFaceEngine(engine),
        sampler=CancellableFrameSampler(sampler),
        settings=settings,
        limiter=get_inference_limiter(),
    )


VerificationServiceDep = Annotated[VerificationService, Depends(get_verification_service)]


@built_once
def get_challenge_service() -> ChallengeService:
    """Cached: it holds the HMAC key, which must not be regenerated per request."""
    return ChallengeService(get_settings())


def get_liveness_service(
    engine: FaceEngineDep,
    sampler: FrameSamplerDep,
    settings: SettingsDep,
) -> LivenessService:
    return LivenessService(
        engine=CancellableFaceEngine(engine),
        sampler=CancellableFrameSampler(sampler),
        settings=settings,
        limiter=get_inference_limiter(),
    )


ChallengeServiceDep = Annotated[ChallengeService, Depends(get_challenge_service)]
LivenessServiceDep = Annotated[LivenessService, Depends(get_liveness_service)]


# --- Speech ------------------------------------------------------------------
#
# Speech shares nothing with Face below this line: its own engines, its own
# semaphores. `get_inference_limiter()` stays Face's alone, and so does the
# meaning of FSA_MAX_CONCURRENT_INFERENCES.


@lru_cache
def get_stt_engine() -> SpeechToTextEngine:
    return build_stt_engine(get_settings())


@lru_cache
def get_tts_engine() -> TextToSpeechEngine:
    return build_tts_engine(get_settings())


@lru_cache
def get_speech_telemetry() -> SpeechTelemetry:
    """Process-wide: it counts requests in flight. Swap it here for a metrics sink."""
    return LogTelemetry()


@lru_cache
def get_stt_limiter() -> Semaphore:
    return Semaphore(max(1, get_settings().stt_max_concurrent))


@lru_cache
def get_tts_limiter() -> Semaphore:
    return Semaphore(max(1, get_settings().tts_max_concurrent))


def require_stt(settings: SettingsDep) -> None:
    if not settings.stt_enabled:
        raise SttDisabledError("Speech-to-text is disabled on this service.")


def require_tts(settings: SettingsDep) -> None:
    if not settings.tts_enabled:
        raise TtsDisabledError("Text-to-speech is disabled on this service.")


# The feature gate is declared before the engine, and FastAPI resolves a
# dependency's parameters in order: a disabled feature refuses the request
# without its engine ever being constructed.


SpeechTelemetryDep = Annotated[SpeechTelemetry, Depends(get_speech_telemetry)]


def get_stt_service(
    settings: SettingsDep,
    _enabled: Annotated[None, Depends(require_stt)],
    engine: Annotated[SpeechToTextEngine, Depends(get_stt_engine)],
    telemetry: SpeechTelemetryDep,
) -> SpeechToTextService:
    return SpeechToTextService(
        engine=engine, settings=settings, limiter=get_stt_limiter(), telemetry=telemetry
    )


def get_tts_service(
    settings: SettingsDep,
    _enabled: Annotated[None, Depends(require_tts)],
    engine: Annotated[TextToSpeechEngine, Depends(get_tts_engine)],
    telemetry: SpeechTelemetryDep,
) -> TextToSpeechService:
    return TextToSpeechService(
        engine=engine, settings=settings, limiter=get_tts_limiter(), telemetry=telemetry
    )


TtsEnabledDep = Annotated[None, Depends(require_tts)]


def engine_for_probe(request: Request, provider: Callable[[], T]) -> T:
    """The engine a route would be handed by `Depends(provider)`, asked for by hand.

    For the readiness probe only. `Depends` resolves before the route runs, so a route
    that names an engine gets one built whether or not its feature is on - and the probe
    must answer `disabled` for a feature without building anything for it. What `Depends`
    would have honoured is honoured here: an override first, then the singleton.
    """
    return request.app.dependency_overrides.get(provider, provider)()
SttServiceDep = Annotated[SpeechToTextService, Depends(get_stt_service)]
TtsServiceDep = Annotated[TextToSpeechService, Depends(get_tts_service)]


# --- OCR ---------------------------------------------------------------------
#
# OCR shares nothing with Face or Speech below this line but the guard above: its own engine,
# its own gate - a semaphore of its own and a bounded queue in front of it. A burst of
# documents cannot take a slot attendance was waiting for, and the other way round.


@lru_cache
def get_ocr_engine() -> OcrEngine:
    return build_ocr_engine(get_settings())


@lru_cache
def get_ocr_gate() -> OcrGate:
    settings = get_settings()

    return OcrGate(
        max_concurrent=settings.ocr_max_concurrent,
        max_queued=settings.ocr_max_queued,
        queue_timeout=settings.ocr_queue_timeout_seconds,
    )


def require_ocr(settings: SettingsDep) -> None:
    if not settings.ocr_enabled:
        raise OcrDisabledError("OCR is disabled on this service.")


# Declared before the engine, as the Speech gates are: a disabled OCR refuses the request
# before anything about it is constructed.
def get_ocr_service(
    settings: SettingsDep,
    _enabled: Annotated[None, Depends(require_ocr)],
    engine: Annotated[OcrEngine, Depends(get_ocr_engine)],
    gate: Annotated[OcrGate, Depends(get_ocr_gate)],
) -> OcrService:
    return OcrService(engine=engine, settings=settings, gate=gate)


OcrEngineDep = Annotated[OcrEngine, Depends(get_ocr_engine)]
OcrServiceDep = Annotated[OcrService, Depends(get_ocr_service)]


# --- field extraction against a caller's schema -----------------------------------------------
#
# The matching stage has a gate of its own (see `FieldExtractionService`), and the local
# embedding model - when it is provisioned - is loaded once per process. `None` when it is not:
# extraction then runs on the lexicon alone and says so in `meta.semantic`.


@lru_cache
def get_semantic_scorer() -> SemanticScorer | None:
    return build_scorer(get_settings())


@lru_cache
def get_extract_gate() -> OcrGate:
    settings = get_settings()

    return OcrGate(
        max_concurrent=settings.ocr_extract_max_concurrent,
        max_queued=settings.ocr_extract_max_queued,
        queue_timeout=settings.ocr_queue_timeout_seconds,
    )


def get_field_service(
    settings: SettingsDep,
    ocr: OcrServiceDep,
    scorer: Annotated[SemanticScorer | None, Depends(get_semantic_scorer)],
    gate: Annotated[OcrGate, Depends(get_extract_gate)],
) -> FieldExtractionService:
    return FieldExtractionService(ocr=ocr, settings=settings, scorer=scorer, gate=gate)


FieldServiceDep = Annotated[FieldExtractionService, Depends(get_field_service)]
