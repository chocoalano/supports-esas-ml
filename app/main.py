"""Application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from app.api.admission import OcrAdmission
from app.api.deps import (
    get_challenge_service,
    get_face_engine,
    get_ocr_engine,
    get_semantic_scorer,
    get_speech_telemetry,
    get_stt_engine,
    get_stt_limiter,
    get_tts_engine,
    get_tts_limiter,
)
from app.api.request_id import OcrRequestId
from app.api.routes import health, liveness, ocr, ocr_fields, speech, verify
from app.core.config import RuntimeRole, Settings, get_settings, ocr_profile_overrides
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.services.face_readiness import blocking, describe, face_startup_problems
from app.services.ocr.factory import library_problem
from app.services.ocr.fields.semantic import semantic_problem
from app.services.ocr.service import sweep_stale_workdirs
from app.services.ocr.workdir import workdir_problem
from app.services.speech.providers import stt_provisioning_problem, tts_provisioning_problem

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

FACE_DESCRIPTION = (
    "Stateless face-similarity API. Send 5 reference photos plus either a "
    "captured still (`/face/verify-image`) or a recorded video clip "
    "(`/face/verify`); the response reports how closely the person in it "
    "matches the photos. Nothing is persisted.\n\n"
    "Liveness is a property of a clip and never of a still: `/face/verify` "
    "can check a signed challenge across frames, and `/face/verify-image` "
    "reports no liveness at all. A caller sending a photograph owns that "
    "question and has to answer it some other way."
)

SPEECH_DESCRIPTION = (
    "Speech: `/speech/transcribe` turns a recording into text and "
    "`/speech/synthesize` turns text into MP3. Voices are this service's own "
    "aliases, listed by `/speech/voices`; no provider's identifiers are part of "
    "the contract. Nothing is persisted."
)

OCR_DESCRIPTION = (
    "OCR: `/ocr/extract` reads a PNG or a PDF and returns its text as an array of pages, "
    "each with lines, positions and the engine's own confidence. `/ocr/extract-fields` reads "
    "a document against a schema the caller sends and returns exactly those fields, each "
    "with the text it was read from and a status that says when it could not be - never a "
    "guess. `/ocr/ready` says whether it could. Nothing is persisted."
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    if settings.serves_face:
        # Instantiated here so a missing FSA_CHALLENGE_SECRET is warned about at
        # boot, not on the first challenge request. Only where Face is served: a
        # Speech runtime has no challenges to sign.
        get_challenge_service()

    if not settings.api_key_map:
        if settings.debug:
            logger.warning(
                "FSA_API_KEYS is not set and FSA_DEBUG is on: every request is admitted. "
                "This is the local-development path and must not be deployed."
            )
        else:
            logger.error(
                "FSA_API_KEYS is not set. Every request will be refused with 503 until "
                "it is. This service performs face recognition on whatever it is sent, "
                "so it does not open itself by default."
            )
    if malformed := settings.malformed_api_keys:
        # Dropped rather than admitted as an empty password, which is the safe
        # direction and the silent one. Named here so a key that was meant to
        # work shows up as a misconfiguration rather than as a 401 nobody can
        # explain. The labels, never the values: this is a log.
        logger.error(
            "FSA_API_KEYS has %d entr%s with no usable key, which will be ignored: %s",
            len(malformed),
            "y" if len(malformed) == 1 else "ies",
            ", ".join(malformed),
        )
    if duplicates := settings.duplicate_api_key_labels:
        logger.error(
            "FSA_API_KEYS defines duplicate label(s); the first value is retained: %s",
            ", ".join(duplicates),
        )

    # Only where Face is served. `FSA_WARM_UP_ON_STARTUP` defaults to true, so without the
    # role check a Speech runtime would load the face engine - and OpenCV with it - into
    # the process that holds PyAV: two FFmpeg builds in one address space, which is one
    # of the things running Speech apart exists to prevent.
    if settings.serves_face:
        _start_face(settings)

    if settings.serves_speech:
        _start_speech(settings)
    elif settings.stt_enabled or settings.tts_enabled:
        logger.warning(
            "FSA_STT_ENABLED/FSA_TTS_ENABLED are set, but FSA_RUNTIME_ROLE=%s mounts no "
            "speech endpoints, so they have no effect here. Speech is served by its own "
            "process with FSA_RUNTIME_ROLE=speech.",
            settings.runtime_role.value,
        )
    if settings.serves_ocr:
        _start_ocr(settings)
    elif settings.ocr_enabled:
        logger.warning(
            "FSA_OCR_ENABLED is set, but FSA_RUNTIME_ROLE=%s mounts no OCR endpoints, so it has "
            "no effect here. OCR is served by its own process with FSA_RUNTIME_ROLE=ocr.",
            settings.runtime_role.value,
        )
    yield


def _start_face(settings: Settings) -> None:
    """Say at boot, once and in full, what would otherwise surface as a 503 at the door.

    Logged, never raised: a configuration written before the engine was replaced still
    boots, `/health` still answers, and nothing falls back to another engine. What changed
    is who finds out and when. It used to be the first person to clock in, one reason per
    restart - the acknowledgement, then the challenge pool, then the model directory - with
    a traceback in the log each time. Now every reason is on one line here, with the
    variables that settle it.
    """
    problems = face_startup_problems(settings)

    if blocking(problems):
        logger.error(
            "The face engine cannot load as configured, and every Face request will be "
            "refused with 503 `engine_unavailable` until this is settled (%d item%s): %s",
            len(problems),
            "" if len(problems) == 1 else "s",
            describe(problems),
        )
        # Not attempted: it would fail on what was just said, with a traceback.
        return

    if problems:
        logger.warning("Face configuration: %s", describe(problems))

    if settings.warm_up_on_startup:
        try:
            get_face_engine().load()
        except Exception:  # pragma: no cover - startup must not hard-fail
            logger.exception("Face engine warm-up failed; it will retry on first request.")


def _start_ocr(settings: Settings) -> None:
    """Say at boot what would otherwise surface as a 503 on the first document.

    Logged, never raised: an OCR runtime without its engine still starts and still answers
    `/ocr/ready` - with why not - and a Face or Speech runtime is not involved at all.
    """
    if settings.runtime_role is RuntimeRole.ALL:
        logger.warning(
            "FSA_RUNTIME_ROLE=all serves OCR with Face and Speech in one process. That is for "
            "development and tests; in production each runs as its own process."
        )

    if not settings.ocr_enabled:
        logger.warning(
            "FSA_RUNTIME_ROLE=%s mounts the OCR endpoints, but FSA_OCR_ENABLED is off: every "
            "OCR request will be refused with 503.",
            settings.runtime_role.value,
        )
        return

    if overridden := ocr_profile_overrides(settings):
        logger.warning(
            "FSA_OCR_PROFILE=low_resource is on, but %d of its settings were given explicitly and "
            "differ from it, so this server is not sized as the profile says: %s. A .env copied "
            "from .env.example does this; start from deploy/env/ocr-low-resource.env.example.",
            len(overridden),
            ", ".join(f"{k}={now} (profile: {want})" for k, (now, want) in overridden.items()),
        )

    # Documents a killed process left on disk: removed before anything new is read.
    if swept := sweep_stale_workdirs(settings.ocr_temp_dir):
        logger.warning(
            "Removed %d OCR working director%s a dead process left behind.",
            swept,
            "y" if swept == 1 else "ies",
        )

    status = get_ocr_engine().readiness()
    problem = (
        library_problem()
        or workdir_problem(settings.ocr_temp_dir)
        or (None if status.ready else status.reason)
    )
    if problem:
        logger.error(
            "OCR is enabled but cannot read documents: %s. Requests will be refused with 503 "
            "until this is fixed. See scripts/provision_ocr_languages.py.",
            problem,
        )
    elif status.degraded:
        logger.warning(
            "OCR reads documents, but not as configured: %s. FSA_OCR_AUTO_ROTATE is on and the "
            "engine has no `osd` data, so a page lying on its side is read as it lies. Provision "
            "it with scripts/provision_ocr_languages.py, or turn FSA_OCR_AUTO_ROTATE off.",
            status.degraded,
        )

    _start_semantic(settings)


def _start_semantic(settings: Settings) -> None:
    """The optional embedding model for `/ocr/extract-fields`. Logged, never raised: without it
    the lexicon still matches fields, and raw OCR is not involved at all."""
    if not settings.ocr_semantic_enabled:
        return

    if (problem := semantic_problem(settings)) is not None:
        logger.warning(
            "FSA_OCR_SEMANTIC_ENABLED is on but the model cannot be used (%s); field extraction "
            "runs on the lexicon alone. See scripts/provision_semantic_model.py.",
            problem,
        )
        return

    scorer = get_semantic_scorer()
    if scorer is None:
        logger.warning("The semantic model is provisioned but did not load; lexicon only.")
    else:
        logger.info("Semantic model ready: %s.", scorer.name)


def _start_speech(settings: Settings) -> None:
    """Say at boot what would otherwise surface as a 503 on the first request.

    Warnings, not failures: invalid Speech values already stopped the boot when
    `Settings` was built. What is left here is legal but probably not meant.
    """
    if settings.runtime_role is RuntimeRole.ALL:
        logger.warning(
            "FSA_RUNTIME_ROLE=all serves Face and Speech in one process. That is for "
            "development and tests; in production each runs as its own process, so "
            "that Speech cannot take attendance down with it."
        )

    if not settings.stt_enabled and not settings.tts_enabled:
        logger.warning(
            "FSA_RUNTIME_ROLE=%s mounts the speech endpoints, but FSA_STT_ENABLED and "
            "FSA_TTS_ENABLED are both off: every speech request will be refused with 503.",
            settings.runtime_role.value,
        )

    # The process-wide singletons, built here on one thread. They are `lru_cache`d and
    # resolved as dependencies on worker threads, and `lru_cache` holds no lock while it
    # builds: two first requests arriving together each got an engine and a semaphore of
    # their own - a model loaded twice, or a limit of one slot that admitted two. Cheap,
    # all of them: an engine object imports nothing and loads nothing until it is used.
    # Only for what is switched on - a disabled feature builds nothing, here as anywhere.
    get_speech_telemetry()
    if settings.stt_enabled:
        get_stt_engine()
        get_stt_limiter()
    if settings.tts_enabled:
        get_tts_engine()
        get_tts_limiter()

    if settings.stt_enabled:
        _start_stt(settings)

    if settings.tts_enabled and (problem := tts_provisioning_problem(settings)):
        # STT said at boot what it was missing and TTS said nothing: a runtime without
        # its provider's library started without a word and answered 503 one synthesis
        # at a time. Logged, not fatal, for the reason the STT check is.
        logger.error(
            "Text-to-speech is enabled but cannot serve: %s. Syntheses will be refused "
            "with 503 until this is fixed.",
            problem,
        )


def _start_stt(settings: Settings) -> None:
    # The one place the model's files are read against their manifest: once, here, so
    # that neither the first transcription nor a readiness probe pays for it. Not a
    # model load. Logged rather than fatal: TTS in the same runtime does not need the
    # model, and every transcription will say what is wrong with a fast 503.
    if problem := stt_provisioning_problem(settings, verify_contents=True):
        logger.error(
            "Speech-to-text is enabled but cannot load as configured: %s. Transcriptions "
            "will be refused with 503 until this is fixed.",
            problem,
        )
        return

    if settings.stt_warm_up_on_startup:
        try:
            get_stt_engine().load()
        except Exception:  # pragma: no cover - startup must not hard-fail
            logger.exception("Speech-to-text warm-up failed; it will retry on first request.")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="\n\n".join(
            part
            for part, served in (
                (FACE_DESCRIPTION, settings.serves_face),
                (SPEECH_DESCRIPTION, settings.serves_speech),
                (OCR_DESCRIPTION, settings.serves_ocr),
            )
            if served
        ),
        debug=settings.debug,
        lifespan=lifespan,
    )

    if settings.serves_ocr:
        # Added before CORS, so CORS wraps it and an early refusal still carries its headers.
        # An oversized upload or a full queue is answered from the request's head, before the
        # framework has taken the body in. Only an OCR runtime has it.
        app.add_middleware(OcrAdmission, prefix=settings.api_prefix)
        # Added after it, so it wraps it: the early 413 and 503 carry the request id as well,
        # like every other answer under /ocr/ - a refusal is the answer a caller most needs to
        # match with a log line.
        app.add_middleware(OcrRequestId, prefix=settings.api_prefix)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health.router, prefix=settings.api_prefix)

    # The role is enforced here, and not only in nginx. A route that is not
    # mounted cannot be reached by a routing mistake: a Face request that lands
    # on the Speech runtime is a 404, not a model loading.
    if settings.serves_face:
        app.include_router(verify.router, prefix=settings.api_prefix)
        app.include_router(liveness.router, prefix=settings.api_prefix)
        _mount_demo(app)

    if settings.serves_speech:
        app.include_router(speech.router, prefix=settings.api_prefix)

    if settings.serves_ocr:
        app.include_router(ocr.router, prefix=settings.api_prefix)
        app.include_router(ocr_fields.router, prefix=settings.api_prefix)

    return app


def _mount_demo(app: FastAPI) -> None:
    """The Face playground. It calls /face/*, so it exists where those do."""

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/demo")

    @app.get("/demo", include_in_schema=False)
    async def demo() -> FileResponse:
        """Browser playground: pick 5 photos, record a clip, see the score."""
        return FileResponse(STATIC_DIR / "index.html")


app = create_app()
