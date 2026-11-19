"""Request and response models of `/ocr/extract-fields`.

The response keeps what the caller asked for apart from what the service knows about it:
`data` has exactly the requested fields, in the requested shape, and nothing else; everything
that explains it - why a value is null, where a value was read, how it was derived - is in
`meta.field_results`, keyed by the same paths (`items[0].quantity`).

`confidence` is always null. Three different things could be called that and none is a
calibrated probability that a value is right: `ocr_confidence` is the engine's own mean word
figure over the words the value was read from, `match_score` is how well a label matched the
field (a ranking number), and whether the value is in the document at all is not a score - a
value that is not in the cited text is never returned.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app.schemas.ocr import BoxOut

SCHEMA_VERSION = "1.0"

FieldStatus = Literal[
    "extracted", "derived", "not_found", "ambiguous", "conflict", "invalid", "low_confidence"
]
ExtractionStatus = Literal["completed", "partial", "no_match", "review_required"]


class ExtractFieldsForm(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=False)

    file: UploadFile = Field(description="A PNG image or a PDF, as for `/ocr/extract`.")
    field_schema: str = Field(
        alias="schema",
        description='The fields wanted, as a JSON object: `{"name": "string", "umur": '
        '"int"}`, or with descriptors `{"name": {"type": "string", "aliases": '
        "[...]}}`. Nested objects and arrays are written as nested objects and one-element "
        "lists. The vocabulary is fixed and documented; anything else is refused with 422.",
    )
    languages: str | None = Field(default=None, description="As for `/ocr/extract`.")
    options: str | None = Field(
        default=None,
        description="A JSON object: `evidence` (`minimal`, `standard`, `detailed`), `semantic` "
        "(`auto`, `off`, `required`), `date_order` (`dmy`, `mdy`), `number_style` (`id`, `en`), "
        "`reference_date` (`YYYY-MM-DD`).",
    )
    page_from: int | None = Field(default=None, ge=1)
    page_to: int | None = Field(default=None, ge=1)


class RefOut(BaseModel):
    page: int
    line: int
    start: int
    end: int


class CandidateOut(BaseModel):
    page: int
    source_text: str
    match_score: float
    value: Any = None
    reason: str | None = None


class FieldResultOut(BaseModel):
    status: FieldStatus
    review_required: bool
    reason: str | None = Field(default=None, description="Why the value is null, as a stable code.")
    page: int | None = None
    source_text: str | None = Field(
        default=None, description="The text of the document the value was read from."
    )
    ocr_confidence: float | None = None
    match_score: float | None = None
    confidence: float | None = Field(
        default=None, description="Always null: no calibrated confidence is available."
    )
    normalization: list[str] | None = None
    source_fields: list[str] | None = Field(
        default=None, description="For `derived`: the fields it was computed from."
    )
    reference_date: str | None = None
    basis: str | None = None
    bounding_box: BoxOut | None = None
    evidence_refs: list[RefOut] | None = None
    candidates: list[CandidateOut] | None = None


class DocumentMeta(BaseModel):
    file_type: Literal["png", "pdf"]
    total_pages: int
    processed_pages: int
    page_from: int
    page_to: int
    languages: list[str]
    engine: str
    engine_version: str
    methods: dict[str, int]


class SemanticMeta(BaseModel):
    requested: Literal["auto", "off", "required"]
    status: Literal["used", "partial", "off", "unavailable"]
    model: str | None = None
    reason: str | None = None


class CoverageMeta(BaseModel):
    complete: bool
    characters: int
    notes: list[str]


class VerificationMeta(BaseModel):
    rereads: int = Field(description="Places on the page that were read again for this request.")
    verified: int = Field(description="Values every re-reading agreed with.")
    disagreed: int = Field(description="Values held back because the readings differ.")
    inconclusive: int = Field(description="Values no re-reading could read.")


class TimingMeta(BaseModel):
    ocr_ms: int = Field(description="Queue wait and reading the document, before matching.")
    match_ms: int = Field(description="Matching the schema, re-reads included.")
    total_ms: int


class FieldsMeta(BaseModel):
    schema_version: str
    status: ExtractionStatus
    requested_fields: int
    extracted_fields: int
    derived_fields: int
    unresolved_fields: int
    review_required: bool
    field_results: dict[str, FieldResultOut]
    document: DocumentMeta
    semantic: SemanticMeta
    coverage: CoverageMeta
    verification: VerificationMeta
    timings: TimingMeta
    processing_time_ms: int


class FieldsResponse(BaseModel):
    success: bool
    request_id: str
    data: dict[str, Any]
    meta: FieldsMeta


class FieldsCapabilities(BaseModel):
    schema_version: str
    types: list[str]
    keywords: list[str]
    derive_operations: list[str]
    limits: dict[str, int | float]
    semantic: SemanticMeta
