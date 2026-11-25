"""`/ocr/extract-fields`: read the document with the OCR service, then match it to the schema.

Two stages with two gates. Reading the document is `OcrService.extract`, unchanged: the OCR
gate, the deadline, the temporary directory, the cancellation rules. Matching it to the schema
is CPU work of its own - and the embedding model's - so it has its own small gate: a burst of
schemas cannot take a slot Face, Speech or plain OCR was waiting for, and the other way round.
With `ocr_single_slot` (the low resource profile) there is one gate and one slot instead,
held for both stages: matching includes looking at the page again, which is OCR work.
Neither stage keeps anything: the document, the schema and the values live as long as the
request.
"""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

from anyio import to_thread
from fastapi import UploadFile

from app.core.config import Settings
from app.core.errors import PayloadTooLargeError, SemanticUnavailableError
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine, Outcome
from app.services.ocr.fields.schema import (
    Limits,
    Options,
    SchemaSpec,
    parse_options,
    parse_schema,
    require_reference_dates,
)
from app.services.ocr.fields.semantic import SemanticScorer, semantic_problem
from app.services.ocr.gate import OcrGate
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.service import DocumentSession, Extraction, OcrService

logger = logging.getLogger(__name__)


@dataclass
class FieldsResult:
    schema: SchemaSpec
    options: Options
    extraction: Extraction
    outcome: Outcome
    characters: int
    semantic_status: str
    semantic_reason: str | None
    semantic_model: str | None
    match_ms: int = 0
    processing_ms: int = 0


class FieldExtractionService:
    def __init__(
        self,
        *,
        ocr: OcrService,
        settings: Settings,
        scorer: SemanticScorer | None,
        gate: OcrGate,
    ) -> None:
        self._ocr = ocr
        self._settings = settings
        self._scorer = scorer
        self._gate = gate

    async def extract_fields(
        self,
        upload: UploadFile,
        *,
        schema_text: str,
        options_text: str | None,
        languages: str | None,
        page_from: int | None,
        page_to: int | None,
    ) -> FieldsResult:
        started = time.perf_counter()
        settings = self._settings

        # Everything that can be refused without the document is refused before it is read.
        options = parse_options(options_text)
        schema = parse_schema(schema_text, Limits.from_settings(settings))
        require_reference_dates(schema.root, options)
        if options.semantic == "required" and self._scorer is None:
            raise SemanticUnavailableError(
                "The local semantic model is not available on this server.",
                details={"reason": semantic_problem(settings) or "model_failed_to_load"},
            )
        params = self._ocr.parameters(
            languages=languages, detail="word", mode="auto", page_from=page_from, page_to=page_to
        )

        # One slot for the whole request, or - by default - one for reading and one for matching.
        single = settings.ocr_single_slot

        async with self._ocr.session(upload, params, hold_slot=single) as session:
            extraction = session.extraction
            doc = DocumentModel.from_extraction(extraction)
            characters = doc.character_count()
            if characters > settings.ocr_extract_max_chars:
                raise PayloadTooLargeError(
                    "The document has more text than this service matches against a schema in "
                    "one request; read fewer pages at a time with page_from and page_to.",
                    details={"limit": "extract_chars", "max": settings.ocr_extract_max_chars},
                )

            # Under one slot the request already holds it: asking again could wait for itself.
            async with nullcontext() if single else self._gate.slot():
                matched = time.perf_counter()
                outcome = await to_thread.run_sync(
                    partial(self._match, doc, schema, options, session, params.languages)
                )
                match_ms = int((time.perf_counter() - matched) * 1000)

        status, reason, model = self._semantic_state(options, outcome)

        return FieldsResult(
            schema=schema,
            options=options,
            extraction=extraction,
            outcome=outcome,
            characters=characters,
            semantic_status=status,
            semantic_reason=reason,
            semantic_model=model,
            match_ms=match_ms,
            processing_ms=int((time.perf_counter() - started) * 1000),
        )

    def semantic_meta(self):  # noqa: ANN201
        """What the local model is right now, from configuration alone (no document involved)."""
        from app.schemas.ocr_fields import SemanticMeta

        if self._scorer is None:
            return SemanticMeta(
                requested="auto",
                status="unavailable",
                reason=semantic_problem(self._settings) or "model_failed_to_load",
            )

        return SemanticMeta(requested="auto", status="used", model=self._scorer.name)

    def _match(
        self,
        doc: DocumentModel,
        schema: SchemaSpec,
        options: Options,
        session: DocumentSession,
        languages: tuple[str, ...],
    ) -> Outcome:
        settings = self._settings
        engine = FieldEngine(
            scorer=self._scorer,
            max_texts=settings.ocr_semantic_max_texts,
            allow_semantic_only=settings.ocr_semantic_accept_alone,
            max_array_items=settings.ocr_schema_max_array_items,
            max_rereads=settings.ocr_verify_max_rereads,
            verify_below=settings.ocr_verify_confidence,
            verify_scope=settings.ocr_verify_scope,
            glyph_mode=settings.ocr_glyph_check,
            max_verify_scale=settings.ocr_verify_max_scale,
        )

        return engine.run(
            doc,
            schema,
            options,
            deadline=Deadline(settings.ocr_extract_deadline_seconds),
            reread=session.reread if settings.ocr_verify_retry else None,
            glyphs=session.glyphs,
            languages=languages,
        )

    def _semantic_state(
        self, options: Options, outcome: Outcome
    ) -> tuple[str, str | None, str | None]:
        if options.semantic == "off":
            return "off", None, None
        if self._scorer is None:
            return "unavailable", semantic_problem(self._settings) or "model_failed_to_load", None
        if outcome.semantic_partial:
            return "partial", "text_limit", self._scorer.name

        return "used", None, self._scorer.name
