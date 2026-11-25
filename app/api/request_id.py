"""One correlation id for every answer under the OCR routes - the refusals above all.

A caller matches an answer with this service's log line by `X-Request-ID`. The routes used to
set that header on the response object FastAPI injects, and an exception throws that object
away: the header was on every 200 and on no 4xx or 5xx, which is the wrong way round. A 401
from the guard, a 422 from the form's validation and a 413 or 503 from the admission
middleware never reached a route at all.

So the id is decided here, once, before any of them: the caller's own when it is a sane one,
else a fresh one. It is put in the request's state for the route (its log line and its body
carry the same id) and on whatever answer comes back. Installed only where OCR is served, and
only for paths under `/ocr/`: Face and Speech answers are exactly what they were.
"""

from __future__ import annotations

import re
import uuid

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "X-Request-ID"
#: What a caller's id must look like to be echoed back and written to the log: no spaces, no
#: line breaks, nothing that could forge a header or a log line.
_SANE = re.compile(r"[A-Za-z0-9._-]{8,64}")
_STATE_KEY = "ocr_request_id"
_HEADER = REQUEST_ID_HEADER.lower().encode("ascii")


def request_id_of(request: Request) -> str:
    """The id of this request: the one decided at the door, or - where the middleware is not
    installed - the same decision made here."""
    known = getattr(request.state, _STATE_KEY, None)

    return known or _decide(request.headers.get(REQUEST_ID_HEADER, ""))


def _decide(supplied: str) -> str:
    return supplied if _SANE.fullmatch(supplied) else uuid.uuid4().hex


class OcrRequestId:
    def __init__(self, app: ASGIApp, *, prefix: str) -> None:
        self.app = app
        self.prefix = prefix.rstrip("/") + "/ocr/"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(self.prefix):
            await self.app(scope, receive, send)
            return

        supplied = next((v for k, v in scope["headers"] if k == _HEADER), b"")
        request_id = _decide(supplied.decode("latin-1"))
        scope.setdefault("state", {})[_STATE_KEY] = request_id
        value = request_id.encode("ascii")

        async def stamped(message: Message) -> None:
            if message["type"] == "http.response.start":
                # One header, and this one: a route that set its own set the same id.
                kept = [(k, v) for k, v in message.get("headers", []) if k.lower() != _HEADER]
                message = {**message, "headers": [*kept, (_HEADER, value)]}
            await send(message)

        await self.app(scope, receive, stamped)
