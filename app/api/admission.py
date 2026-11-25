"""Admission to the OCR routes, decided from the request's head and not from its body.

Starlette parses a multipart body, and spools it to disk past a megabyte, before any dependency
runs. A refusal made in the route - the upload limit, a full queue - is therefore made after the
whole upload has been taken in, which on a small server is the cost to avoid. This middleware
answers three things from what has arrived so far:

* a declared `Content-Length` over what OCR can accept: 413, the body is not read;
* a body with no declared length (chunked) that grows past it: 413 as soon as it does;
* a queue that is full and has no slot free: 503 with `Retry-After`, the body is not read.

The numbers are the ones the route enforces precisely afterwards (`ocr_max_upload_bytes` per
file and the form's small fields); this is the early, coarse door in front of that. It reads
the settings and the gate the way the routes do, through the app's dependency overrides, so a
test that substitutes either substitutes it here as well. It is meant to be installed only where
OCR is served: a Face or Speech runtime does not have it.
"""

from __future__ import annotations

import math

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.deps import get_ocr_gate
from app.core.config import get_settings

#: What a multipart request adds to the file: its framing and the small form fields (the schema
#: is counted separately, from its own limit).
FRAMING_BYTES = 64 * 1024


class OcrAdmission:
    def __init__(self, app: ASGIApp, *, prefix: str) -> None:
        self.app = app
        self.prefix = prefix.rstrip("/") + "/ocr/"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith(self.prefix)
        ):
            await self.app(scope, receive, send)
            return

        overrides = getattr(scope.get("app"), "dependency_overrides", {})
        settings = overrides.get(get_settings, get_settings)()
        if not settings.ocr_enabled:
            await self.app(scope, receive, send)  # the route says why not, in its own words
            return

        limit = settings.ocr_max_upload_bytes + settings.ocr_schema_max_bytes + FRAMING_BYTES
        declared = _content_length(scope)
        if declared is not None and declared > limit:
            await _too_large(limit)(scope, receive, send)
            return

        gate = overrides.get(get_ocr_gate, get_ocr_gate)()
        if gate.is_full:
            await _busy(settings.ocr_queue_timeout_seconds)(scope, receive, send)
            return

        if declared is not None:
            await self.app(scope, receive, send)
            return

        await self._guard_unbounded(scope, receive, send, limit)

    async def _guard_unbounded(
        self, scope: Scope, receive: Receive, send: Send, limit: int
    ) -> None:
        """A body that does not say how long it is: counted as it arrives."""
        total = 0
        refused = False

        async def counting() -> Message:
            nonlocal total, refused
            message = await receive()
            if refused:
                return {"type": "http.disconnect"}
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    refused = True
                    await _too_large(limit)(scope, receive, send)
                    return {"type": "http.disconnect"}  # nobody is listening any more

            return message

        async def guarded(message: Message) -> None:
            if not refused:  # whatever the route says after we have answered is dropped
                await send(message)

        try:
            await self.app(scope, counting, guarded)
        except Exception:
            if not refused:
                raise


def _content_length(scope: Scope) -> int | None:
    for name, value in scope["headers"]:
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None

    return None


def _too_large(limit: int) -> JSONResponse:
    return JSONResponse(
        status_code=413,
        content={
            "error": {
                "code": "payload_too_large",
                "message": "The request is larger than this service accepts.",
                "details": {"limit": "request_bytes", "max": limit},
            }
        },
        headers={"Connection": "close"},
    )


def _busy(queue_timeout: float) -> JSONResponse:
    seconds = max(1, math.ceil(queue_timeout))

    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "code": "busy",
                "message": "The OCR queue is full; try again shortly.",
                "details": {"retry_after_seconds": seconds},
            }
        },
        headers={"Retry-After": str(seconds), "Connection": "close"},
    )
