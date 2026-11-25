"""OCR: PNG and PDF documents in, an array of pages out.

Behind `GuardDep` like every route that costs CPU. The one thing here that is not: the
readiness probe, which an orchestrator calls without a key, as it does `/health`, and which
says no more than whether OCR could read a document right now.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated

from anyio import Lock, to_thread
from fastapi import APIRouter, Form, Request, Response
from fastapi.responses import JSONResponse

from app.api.deps import GuardDep, OcrEngineDep, OcrServiceDep, SettingsDep
from app.api.request_id import REQUEST_ID_HEADER, request_id_of
from app.core.disconnect import until_disconnect
from app.core.errors import AppError, PayloadTooLargeError
from app.schemas.ocr import (
    SCHEMA_VERSION,
    BoxOut,
    LineOut,
    MetaOut,
    OcrExtractForm,
    OcrReadiness,
    OcrResponse,
    PageOut,
    WordOut,
)
from app.schemas.verification import ErrorResponse
from app.services.ocr.engine import OcrEngine
from app.services.ocr.factory import library_problem
from app.services.ocr.service import Extraction
from app.services.ocr.types import Box, Page
from app.services.ocr.workdir import workdir_problem

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ocr", tags=["ocr"])


_GUARDED = {
    401: {"model": ErrorResponse, "description": "Missing or unrecognised API key"},
    429: {"model": ErrorResponse, "description": "Too many requests for this key"},
}


@router.post(
    "/extract",
    response_model=OcrResponse,
    response_model_exclude_unset=True,
    summary="Read the text of a PNG or PDF document",
    responses={
        **_GUARDED,
        413: {
            "model": ErrorResponse,
            "description": "Too large: `details.limit` is one of `upload_bytes`, `image_pixels`, "
            "`pdf_pages`, `rendered_pixels`, `cumulative_rendered_pixels`, `response_bytes`",
        },
        415: {"model": ErrorResponse, "description": "Not a PNG or a PDF"},
        422: {
            "model": ErrorResponse,
            "description": "Empty, corrupt or password-protected document; a parameter outside "
            "its contract; a language not on the allow-list",
        },
        499: {"model": ErrorResponse, "description": "The client disconnected (nobody reads this)"},
        500: {"model": ErrorResponse, "description": "The OCR engine failed on this document"},
        503: {
            "model": ErrorResponse,
            "description": "OCR disabled, engine or language data unavailable, or the queue is "
            "full (`busy`, with `Retry-After`)",
        },
        504: {"model": ErrorResponse, "description": "The processing deadline was exceeded"},
    },
)
async def extract(
    request: Request,
    caller: GuardDep,
    settings: SettingsDep,
    service: OcrServiceDep,
    form: Annotated[OcrExtractForm, Form()],
) -> Response:
    """Stateless: the document is read and forgotten. The answer is the pages, in order.

    A request is all or nothing - a page that cannot be read, or a deadline that runs out,
    is an error and never a shorter list marked completed. A page range chosen with
    `page_from`/`page_to` is the scope of the request, not a partial result.
    """
    request_id = _request_id(request)
    started = time.perf_counter()
    outcome, status = "cancelled", 499  # what it stays if the client goes before an answer
    extraction: Extraction | None = None

    try:
        params = service.parameters(
            languages=form.languages,
            detail=form.detail,
            mode=form.mode,
            page_from=form.page_from,
            page_to=form.page_to,
        )
        extraction = await until_disconnect(
            request, lambda: service.extract(form.file, params), what="ocr.extract"
        )
        body = _present(extraction, request_id, form.detail)

        # Serialised once, here, and sent as it is: the limit is on the bytes that leave, and
        # the length of a string is not that - text outside ASCII is two to four bytes a
        # character. Handing the model back instead would have the framework serialise it
        # again, for a body that can be megabytes.
        payload = body.model_dump_json(exclude_unset=True).encode("utf-8")
        if len(payload) > settings.ocr_max_response_bytes:
            raise PayloadTooLargeError(
                "The extracted text is larger than this service returns; read fewer pages "
                "at a time with page_from and page_to.",
                details={"limit": "response_bytes", "max": settings.ocr_max_response_bytes},
            )

        outcome, status = "ok", 200
        return Response(
            content=payload,
            media_type="application/json",
            headers={REQUEST_ID_HEADER: request_id},
        )
    except AppError as exc:
        outcome, status = exc.code, exc.status_code
        raise
    except Exception:
        outcome, status = "internal_error", 500
        raise
    finally:
        _log(request_id, caller, outcome, status, extraction, time.perf_counter() - started)


@router.get(
    "/ready",
    response_model=OcrReadiness,
    summary="Whether OCR could read a document right now",
    responses={503: {"model": OcrReadiness, "description": "Not ready, and why"}},
)
async def ready(request: Request, settings: SettingsDep, engine: OcrEngineDep) -> Response:
    """Open, like `/health`: a probe has no key. It says ready or why not, and nothing else -
    no path, no library message, no document."""
    if not settings.ocr_enabled:
        return _readiness(503, engine.name, None, "disabled")

    # What the engine says about itself is a child process (`--version`, `--list-langs`), with
    # timeouts of ten and fifteen seconds. Asked from here it would stop the event loop - every
    # other request, every disconnect watcher, every queue timeout - for as long as it took, on
    # a route nobody needs a key for. So it is asked from a thread, and by one probe at a time:
    # the others wait here, on the loop, and then find the answer cached. Without the lock each
    # of them would hold a thread of the pool the documents are read on.
    async with _probe_lock(request):
        code, version, reason = await to_thread.run_sync(_probe, engine, settings.ocr_temp_dir)

    return _readiness(code, engine.name, version, reason)


def _probe(engine: OcrEngine, temp_dir: str | None) -> tuple[int, str, str | None]:
    version = engine.version()
    if problem := library_problem() or workdir_problem(temp_dir):
        return 503, version, problem

    status = engine.readiness()
    if status.ready:
        # Ready and still something to say: documents are read, but not as configured.
        return 200, version, status.degraded

    return 503, version, status.reason


def _probe_lock(request: Request) -> Lock:
    """One lock per application, made on first use: it belongs to the loop that serves it."""
    state = request.app.state
    if getattr(state, "ocr_probe_lock", None) is None:
        state.ocr_probe_lock = Lock()  # no await between the check and this: no second lock

    return state.ocr_probe_lock


def _readiness(code: int, engine: str, version: str | None, reason: str | None) -> JSONResponse:
    body = OcrReadiness(
        status="ready" if code == 200 else "not_ready",
        engine=engine,
        engine_version=version,
        reason=reason,
    )

    return JSONResponse(status_code=code, content=body.model_dump())


def _request_id(request: Request) -> str:
    """The caller's own correlation id when it is a sane one, else a fresh one.

    Decided once per request, at the door (`app/api/request_id.py`), so that the header on the
    answer - a refusal included - the body and the log line all carry the same one."""
    return request_id_of(request)


def _box(box: Box | None) -> BoxOut | None:
    return None if box is None else BoxOut(x=box.x, y=box.y, width=box.width, height=box.height)


def _page(page: Page, detail: str) -> PageOut:
    lines: list[LineOut] = []

    if detail != "page":
        for line in page.lines:
            fields: dict = {
                "index": line.index,
                "text": line.text,
                "confidence": line.confidence,
                "bounding_box": _box(line.box),
            }
            # `words` is set only when asked for, so that it is *absent* otherwise - not an empty
            # list that reads as a line with no words in it.
            if detail == "word":
                fields["words"] = [
                    WordOut(
                        index=word.index,
                        text=word.text,
                        confidence=word.confidence,
                        bounding_box=_box(word.box),
                    )
                    for word in line.words
                ]
            lines.append(LineOut(**fields))

    return PageOut(
        page=page.page,
        method=page.method,
        status=page.status,
        text=page.text,
        confidence=page.confidence,
        lines=lines,
        warnings=page.warnings,
        rotation_applied=page.rotation_applied,
    )


def _present(extraction: Extraction, request_id: str, detail: str) -> OcrResponse:
    pages = [_page(page, detail) for page in extraction.pages]
    status = "completed" if any(page.status == "completed" for page in pages) else "no_text"

    return OcrResponse(
        success=True,
        request_id=request_id,
        data=pages,
        meta=MetaOut(
            schema_version=SCHEMA_VERSION,
            file_type=extraction.file_type,
            total_pages=extraction.total_pages,
            processed_pages=len(pages),
            page_from=extraction.page_from,
            page_to=extraction.page_to,
            languages=list(extraction.params.languages),
            detail=extraction.params.detail,
            mode=extraction.params.mode,
            processing_time_ms=extraction.processing_ms,
            engine=extraction.engine,
            engine_version=extraction.engine_version,
            status=status,
        ),
    )


def _log(
    request_id: str,
    caller: str,
    outcome: str,
    status: int,
    extraction: Extraction | None,
    seconds: float,
) -> None:
    """One line per request: what happened and how big - never what the document said."""
    methods: dict[str, int] = {}
    if extraction:
        for page in extraction.pages:
            methods[page.method] = methods.get(page.method, 0) + 1

    fields = {
        "request_id": request_id,
        "caller": caller,
        "outcome": outcome,
        "status": status,
        "file_type": extraction.file_type if extraction else "-",
        "upload_bytes": extraction.upload_bytes if extraction else "-",
        "pages_total": extraction.total_pages if extraction else "-",
        "pages_read": len(extraction.pages) if extraction else "-",
        "methods": ",".join(f"{k}:{v}" for k, v in sorted(methods.items())) or "-",
        "rendered_mpix": round(extraction.rendered_pixels / 1e6, 1) if extraction else "-",
        "queue_ms": extraction.queue_wait_ms if extraction else "-",
        "total_ms": int(seconds * 1000),
    }
    level = logging.INFO if status < 500 else logging.WARNING
    logger.log(level, "ocr.extract %s", " ".join(f"{k}={v}" for k, v in fields.items()))
