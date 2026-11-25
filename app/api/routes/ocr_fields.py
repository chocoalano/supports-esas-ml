"""`POST /ocr/extract-fields`: a PNG or PDF and a schema in, exactly those fields out.

Behind `GuardDep` like every route that costs CPU. HTTP 200 means the request was *processed*,
not that every field was found: what was and was not is in `meta.status` and in
`meta.field_results`, field by field, and the client fills a form only from what is
`extracted` (or `derived`, if it asked for the derivation) and leaves the rest to the person.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Form, Request, Response

from app.api.deps import FieldServiceDep, GuardDep, SettingsDep
from app.api.routes.ocr import REQUEST_ID_HEADER, _box, _request_id
from app.core.disconnect import until_disconnect
from app.core.errors import AppError, PayloadTooLargeError
from app.schemas.ocr_fields import (
    SCHEMA_VERSION,
    CandidateOut,
    CoverageMeta,
    DocumentMeta,
    ExtractFieldsForm,
    FieldResultOut,
    FieldsCapabilities,
    FieldsMeta,
    FieldsResponse,
    RefOut,
    SemanticMeta,
    TimingMeta,
    VerificationMeta,
)
from app.schemas.verification import ErrorResponse
from app.services.ocr.fields.normalize import to_json
from app.services.ocr.fields.results import DERIVED, EXTRACTED, FieldResult, overall_status
from app.services.ocr.fields.schema import (
    DERIVE_OPERATIONS,
    DESCRIPTOR_KEYWORDS,
    MAX_DERIVE_DEPTH,
    TYPE_NAMES,
    FieldSpec,
    SchemaSpec,
)
from app.services.ocr.fields.service import FieldsResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ocr", tags=["ocr"])

_GUARDED = {
    401: {"model": ErrorResponse, "description": "Missing or unrecognised API key"},
    429: {"model": ErrorResponse, "description": "Too many requests for this key"},
}


@router.post(
    "/extract-fields",
    response_model=FieldsResponse,
    response_model_exclude_unset=True,
    summary="Read a PNG or PDF into the fields a schema asks for",
    responses={
        **_GUARDED,
        413: {"model": ErrorResponse, "description": "Too large (upload, pages, text, output)"},
        415: {"model": ErrorResponse, "description": "Not a PNG or a PDF"},
        422: {
            "model": ErrorResponse,
            "description": "`invalid_schema` or `invalid_options` (with `details.reason` and "
            "`details.path`), an unreadable document, or a parameter outside its contract",
        },
        499: {"model": ErrorResponse, "description": "The client disconnected"},
        500: {"model": ErrorResponse, "description": "The OCR engine failed on this document"},
        503: {
            "model": ErrorResponse,
            "description": "OCR disabled or unavailable, `ocr_semantic_unavailable` when "
            "`semantic: required` cannot be met, or the queue is full (`busy`, `Retry-After`)",
        },
        504: {"model": ErrorResponse, "description": "The processing deadline was exceeded"},
    },
)
async def extract_fields(
    request: Request,
    response: Response,
    caller: GuardDep,
    settings: SettingsDep,
    service: FieldServiceDep,
    form: Annotated[ExtractFieldsForm, Form()],
) -> FieldsResponse:
    """Stateless: the document and the schema are used for this request and forgotten.

    Every value in `data` is text that was on the page, re-derived from the text `meta` cites
    for it. A field the document does not name is `null` and `not_found`; two plausible
    readings are `null` and `ambiguous`; the same label saying two things is `conflict`.
    Nothing is defaulted or guessed.
    """
    request_id = _request_id(request)
    response.headers[REQUEST_ID_HEADER] = request_id
    started = time.perf_counter()
    outcome, status = "cancelled", 499
    result: FieldsResult | None = None
    body: FieldsResponse | None = None

    try:
        result = await until_disconnect(
            request,
            lambda: service.extract_fields(
                form.file,
                schema_text=form.field_schema,
                options_text=form.options,
                languages=form.languages,
                page_from=form.page_from,
                page_to=form.page_to,
            ),
            what="ocr.extract_fields",
        )
        body = _present(result, request_id)

        size = len(body.model_dump_json(exclude_unset=True))
        if size > settings.ocr_extract_max_output_bytes:
            raise PayloadTooLargeError(
                "The extracted fields are larger than this service returns; ask for fewer "
                "fields or use `evidence: minimal`.",
                details={
                    "limit": "extract_output_bytes",
                    "max": settings.ocr_extract_max_output_bytes,
                },
            )

        outcome, status = "ok", 200
        return body
    except AppError as exc:
        outcome, status = exc.code, exc.status_code
        raise
    except Exception:
        outcome, status = "internal_error", 500
        raise
    finally:
        _log(request_id, caller, outcome, status, result, body, time.perf_counter() - started)


@router.get(
    "/extract-fields/capabilities",
    response_model=FieldsCapabilities,
    summary="What `extract-fields` accepts, from configuration alone",
    responses=_GUARDED,
)
async def capabilities(
    caller: GuardDep, settings: SettingsDep, service: FieldServiceDep
) -> FieldsCapabilities:
    return FieldsCapabilities(
        schema_version=SCHEMA_VERSION,
        types=sorted(set(TYPE_NAMES)),
        keywords=sorted(DESCRIPTOR_KEYWORDS),
        derive_operations=sorted(DERIVE_OPERATIONS),
        limits={
            "schema_bytes": settings.ocr_schema_max_bytes,
            "fields": settings.ocr_schema_max_fields,
            "depth": settings.ocr_schema_max_depth,
            "array_items": settings.ocr_schema_max_array_items,
            "derive_dependencies": settings.ocr_schema_max_derive_dependencies,
            "derive_depth": MAX_DERIVE_DEPTH,
            "document_characters": settings.ocr_extract_max_chars,
            "output_bytes": settings.ocr_extract_max_output_bytes,
            "deadline_seconds": settings.ocr_extract_deadline_seconds,
        },
        semantic=service.semantic_meta(),
    )


# --- the answer -------------------------------------------------------------------------------


def _count(spec: FieldSpec) -> int:
    """Fields the caller named: each scalar, and each array as one; objects only hold them."""
    total = 0
    for child in spec.children:
        total += _count(child) if child.type == "object" else 1

    return total


def _field_out(result: FieldResult, level: str) -> FieldResultOut:
    fields: dict[str, Any] = {"status": result.status, "review_required": result.review_required}
    if result.reason:
        fields["reason"] = result.reason
    if level == "minimal":
        return FieldResultOut(**fields)

    if result.page is not None:
        fields["page"] = result.page
    if result.source_text is not None:
        fields["source_text"] = result.source_text
    fields["ocr_confidence"] = result.ocr_confidence
    if result.match_score is not None:
        fields["match_score"] = result.match_score
    fields["confidence"] = None
    if result.steps:
        fields["normalization"] = list(result.steps)
    if result.source_fields:
        fields["source_fields"] = list(result.source_fields)
    if result.reference_date is not None:
        fields["reference_date"] = result.reference_date.isoformat()
    if level != "detailed":
        return FieldResultOut(**fields)

    if result.basis:
        fields["basis"] = result.basis
    if result.box is not None:
        fields["bounding_box"] = _box(result.box)
    if result.refs:
        fields["evidence_refs"] = [
            RefOut(page=r.page, line=r.line, start=r.start, end=r.end) for r in result.refs
        ]
    if result.candidates:
        fields["candidates"] = [
            CandidateOut(
                page=c.page,
                source_text=c.source_text,
                match_score=c.match_score,
                value=c.value,
                reason=c.reason,
            )
            for c in result.candidates
        ]

    return FieldResultOut(**fields)


def _schema_level(results: dict[str, FieldResult], schema: SchemaSpec) -> list[FieldResult]:
    return [r for path, r in results.items() if "[" not in path]


def _present(result: FieldsResult, request_id: str) -> FieldsResponse:
    outcome, extraction, options = result.outcome, result.extraction, result.options
    results = outcome.results
    top = _schema_level(results, result.schema)

    notes = []
    if result.semantic_status == "partial":
        notes.append("semantic_ranking_covered_only_part_of_the_document_text")
    complete = not notes
    status = overall_status(list(results.values()), coverage_complete=complete)

    methods: dict[str, int] = {}
    for page in extraction.pages:
        methods[page.method] = methods.get(page.method, 0) + 1

    requested = _count(result.schema.root)
    extracted = sum(1 for r in top if r.status == EXTRACTED)
    derived = sum(1 for r in top if r.status == DERIVED)

    meta = FieldsMeta(
        schema_version=SCHEMA_VERSION,
        status=status,
        requested_fields=requested,
        extracted_fields=extracted,
        derived_fields=derived,
        unresolved_fields=requested - extracted - derived,
        review_required=status != "completed",
        field_results={path: _field_out(r, options.evidence) for path, r in results.items()},
        document=DocumentMeta(
            file_type=extraction.file_type,
            total_pages=extraction.total_pages,
            processed_pages=len(extraction.pages),
            page_from=extraction.page_from,
            page_to=extraction.page_to,
            languages=list(extraction.params.languages),
            engine=extraction.engine,
            engine_version=extraction.engine_version,
            methods=methods,
        ),
        semantic=SemanticMeta(
            requested=options.semantic,
            status=result.semantic_status,
            model=result.semantic_model,
            reason=result.semantic_reason,
        ),
        coverage=CoverageMeta(complete=complete, characters=result.characters, notes=notes),
        verification=VerificationMeta(
            rereads=outcome.verification.get("rereads", 0),
            verified=outcome.verification.get("verified", 0),
            disagreed=outcome.verification.get("disagreed", 0),
            inconclusive=outcome.verification.get("inconclusive", 0),
        ),
        timings=TimingMeta(
            ocr_ms=extraction.processing_ms, match_ms=result.match_ms, total_ms=result.processing_ms
        ),
        processing_time_ms=result.processing_ms,
    )

    return FieldsResponse(success=True, request_id=request_id, data=outcome.data, meta=meta)


def _log(
    request_id: str,
    caller: str,
    outcome: str,
    status: int,
    result: FieldsResult | None,
    body: FieldsResponse | None,
    seconds: float,
) -> None:
    """One line per request: what happened and how much - never a value, a label or a schema."""
    meta = body.meta if body else None
    fields = {
        "request_id": request_id,
        "caller": caller,
        "outcome": outcome,
        "status": status,
        "result": meta.status if meta else "-",
        "requested": meta.requested_fields if meta else "-",
        "extracted": meta.extracted_fields if meta else "-",
        "derived": meta.derived_fields if meta else "-",
        "unresolved": meta.unresolved_fields if meta else "-",
        "semantic": result.semantic_status if result else "-",
        "pages_read": len(result.extraction.pages) if result else "-",
        "ocr_ms": result.extraction.processing_ms if result else "-",
        "match_ms": result.match_ms if result else "-",
        "total_ms": int(seconds * 1000),
    }
    level = logging.INFO if status < 500 else logging.WARNING
    logger.log(level, "ocr.extract_fields %s", " ".join(f"{k}={v}" for k, v in fields.items()))


_ = to_json  # re-exported for callers that build their own responses
