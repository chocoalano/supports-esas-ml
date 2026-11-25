"""What extraction produces for each requested field, and how the whole is summarised."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.services.ocr.fields.document import Ref
from app.services.ocr.types import Box

EXTRACTED = "extracted"
DERIVED = "derived"
NOT_FOUND = "not_found"
AMBIGUOUS = "ambiguous"
CONFLICT = "conflict"
INVALID = "invalid"
LOW_CONFIDENCE = "low_confidence"

RESOLVED = {EXTRACTED, DERIVED}
#: A person has to decide - the document said something, and it is not safe to use as it is.
FLAGGED = {AMBIGUOUS, CONFLICT, INVALID, LOW_CONFIDENCE}


@dataclass
class CandidateInfo:
    """One of the places a value could have come from - shown when asked, for a person to choose."""

    page: int
    source_text: str
    match_score: float
    value: Any = None
    reason: str | None = None


@dataclass
class FieldResult:
    path: str
    status: str
    value: Any = None
    reason: str | None = None
    page: int | None = None
    source_text: str | None = None
    refs: list[Ref] = field(default_factory=list)
    box: Box | None = None
    #: The engine's mean word figure over the words the value was read from. Not a probability
    #: that the value is right; null for a text layer, which has no such figure.
    ocr_confidence: float | None = None
    #: How well the label matched the field. A ranking number, not a probability.
    match_score: float | None = None
    basis: str | None = None
    steps: tuple[str, ...] = ()
    source_fields: tuple[str, ...] = ()
    reference_date: date | None = None
    candidates: list[CandidateInfo] = field(default_factory=list)
    required: bool = False

    @property
    def review_required(self) -> bool:
        return self.status not in RESOLVED


def overall_status(results: list[FieldResult], *, coverage_complete: bool = True) -> str:
    """The one word for the whole request.

    Precedence: any field a person must decide on (`ambiguous`, `conflict`, `invalid`,
    `low_confidence`) makes it `review_required`; else nothing found at all is `no_match`;
    else something missing is `partial`; else `completed`. An incomplete read of the document
    is never `completed`.
    """
    statuses = [r.status for r in results]
    if any(s in FLAGGED for s in statuses):
        return "review_required"
    if not any(s in RESOLVED for s in statuses):
        return "no_match"
    if not coverage_complete or any(s == NOT_FOUND for s in statuses):
        return "partial"

    return "completed"
