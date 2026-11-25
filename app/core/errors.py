"""Domain errors and their HTTP representation."""

from __future__ import annotations

import re
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Plain integers rather than `starlette.status` constants: the constant names for
# 413/422 were renamed and the old ones now emit deprecation warnings.


class AppError(Exception):
    """Base class for errors that map to a clean JSON response."""

    code: str = "error"
    status_code: int = 400

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        #: Response headers this error carries with it, e.g. `Retry-After`.
        self.headers = headers or {}


class InvalidUploadError(AppError):
    code = "invalid_upload"
    status_code = 422


class PayloadTooLargeError(AppError):
    code = "payload_too_large"
    status_code = 413


class UnsupportedMediaError(AppError):
    code = "unsupported_media_type"
    status_code = 415


class ServiceBusyError(AppError):
    """No slot came free within the configured wait.

    503 and not 429: it is the service that is full, not this caller that is asking
    too often - and 429 is the rate limit's, which a caller answers differently.
    """

    code = "busy"
    status_code = 503

    def __init__(self, message: str, *, retry_after_seconds: int) -> None:
        super().__init__(
            message,
            details={"retry_after_seconds": retry_after_seconds},
            headers={"Retry-After": str(retry_after_seconds)},
        )


class ClientDisconnectedError(AppError):
    """The caller hung up before the answer was ready.

    499 is nginx's name for it. Nobody is left to read the response, so what matters
    is that it is raised at all: it is what stops work that nobody is waiting for.
    """

    code = "client_disconnected"
    status_code = 499


class NoFaceDetectedError(AppError):
    code = "no_face_detected"
    status_code = 422


class ReferenceFacesUnusableError(AppError):
    """The person's enrolment photos cannot be scored — not their capture.

    Its own code, because the caller has to tell these two apart and cannot.
    Both used to be `no_face_detected`, so an employee whose enrolment held one
    unreadable photo was told to move closer to the camera and try again, on
    every attempt, forever. The instruction was impossible: nothing they do in
    front of the lens changes a photograph an administrator uploaded months ago.
    """

    code = "reference_faces_unusable"
    status_code = 422


class VideoDecodeError(AppError):
    code = "video_decode_failed"
    status_code = 422


class EngineUnavailableError(AppError):
    code = "engine_unavailable"
    status_code = 503


# --- Speech ------------------------------------------------------------------
#
# Every one of these is its own code on purpose. A caller that falls back from
# one feature to another has to know *which* engine is down, and "your audio is
# not audio" has to be distinguishable from "your audio is too long" without
# parsing an English sentence.


class SttDisabledError(AppError):
    code = "stt_disabled"
    status_code = 503


class TtsDisabledError(AppError):
    code = "tts_disabled"
    status_code = 503


class AudioDecodeError(AppError):
    code = "audio_decode_failed"
    status_code = 422


class NoAudioStreamError(AppError):
    """The container opened, but holds nothing to listen to.

    Separate from `audio_decode_failed` because "open" is not "audio": FFmpeg
    has demuxers for images and video too, and a video-only MP4 is a perfectly
    valid container.
    """

    code = "no_audio_stream"
    status_code = 422


class AudioTooLongError(AppError):
    code = "audio_too_long"
    status_code = 422


class LanguageNotSupportedError(AppError):
    code = "language_not_supported"
    status_code = 422


class SpeechEngineUnavailableError(AppError):
    """Not `engine_unavailable`: a caller has to know it is speech that is down, not face."""

    code = "speech_engine_unavailable"
    status_code = 503


class VoiceNotAvailableError(AppError):
    code = "voice_not_available"
    status_code = 422


class InvalidSpeechRequestError(AppError):
    code = "invalid_request"
    status_code = 422


class SpeechProviderError(AppError):
    """A remote provider failed. 502, not 503: it is somebody else's outage.

    The caller retries these differently from a local engine that is not
    loaded, which is why they do not share a status.
    """

    code = "speech_provider_failed"
    status_code = 502


class TtsOutputTooLargeError(SpeechProviderError):
    """The provider kept sending past the configured ceiling; nothing was returned."""

    code = "tts_output_too_large"


class SpeechProviderTimeoutError(AppError):
    code = "speech_provider_timeout"
    status_code = 504


# --- OCR ---------------------------------------------------------------------
#
# A document reaches this service from outside, so every way it can be refused has its own
# code: a caller that falls back to another path has to know *which* limit it hit without
# parsing a sentence. Size and page limits all share `payload_too_large` (413) with
# `details.limit` naming the one that was exceeded, as the image pixel cap already does.


class OcrDisabledError(AppError):
    code = "ocr_disabled"
    status_code = 503


class DocumentDecodeError(AppError):
    """The bytes carry the right signature and the decoder still cannot read them."""

    code = "document_decode_failed"
    status_code = 422


class PdfPasswordProtectedError(AppError):
    code = "pdf_password_protected"
    status_code = 422


class InvalidOcrRequestError(AppError):
    """A parameter is outside its contract. Same code as the Speech equivalent, on purpose."""

    code = "invalid_request"
    status_code = 422


class OcrEngineUnavailableError(AppError):
    """Not `engine_unavailable` (Face) or `speech_engine_unavailable`: a caller has to know
    it is OCR that is down."""

    code = "ocr_engine_unavailable"
    status_code = 503


class OcrLanguageDataMissingError(AppError):
    code = "ocr_language_data_missing"
    status_code = 503


class OcrEngineFailedError(AppError):
    """The engine ran and did not produce a reading. Its own words stay in the log."""

    code = "ocr_engine_failed"
    status_code = 500


class InvalidSchemaError(AppError):
    """The field schema the caller sent is outside the vocabulary this service reads.

    `details` says which field (`path`) and why (`reason`) - never the schema itself back, which
    can be large and is the caller's.
    """

    code = "invalid_schema"
    status_code = 422


class InvalidOptionsError(AppError):
    code = "invalid_options"
    status_code = 422


class SemanticUnavailableError(AppError):
    """Matching was asked to be semantic (`semantic: "required"`) and the model is not there."""

    code = "ocr_semantic_unavailable"
    status_code = 503


class ProcessingTimeoutError(AppError):
    code = "processing_timeout"
    status_code = 504


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        headers = dict(exc.headers)
        if "/ocr/" in request.url.path:
            supplied = request.headers.get("X-Request-ID", "")
            headers.setdefault(
                "X-Request-ID",
                supplied if re.fullmatch(r"[A-Za-z0-9._-]{8,64}", supplied) else uuid.uuid4().hex,
            )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
            headers=headers or None,
        )
