"""Domain errors and their HTTP representation."""

from __future__ import annotations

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


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
            headers=exc.headers or None,
        )
