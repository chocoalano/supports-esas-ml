"""The one gate every value passes: it must be re-derivable from text that is on the page.

A candidate - from the label matcher, from a table, or from anything that may later propose
values - is a *claim*: this value, from these spans of the document. `verify` checks the claim
against the document model itself, not against what the claimant says it found: every span has
to exist, and normalising the text of those spans has to give exactly the claimed value. A
value that is not on the page, or a span that does not exist, comes back as a reason and is
never returned as a result.
"""

from __future__ import annotations

from typing import Any

from app.services.ocr.fields.document import DocumentModel, Ref
from app.services.ocr.fields.normalize import Context, ValueRejected, normalize
from app.services.ocr.fields.schema import FieldSpec
from app.services.ocr.types import Box


class Evidence:
    __slots__ = ("box", "confidence", "page", "refs", "text")

    def __init__(
        self,
        refs: list[Ref],
        text: str,
        page: int,
        box: Box | None,
        confidence: float | None,
    ) -> None:
        self.refs = refs
        self.text = text
        self.page = page
        self.box = box
        self.confidence = confidence


def read_evidence(doc: DocumentModel, refs: list[Ref]) -> Evidence | str:
    """The text the spans point at - or `evidence_not_found` if any of them points at nothing."""
    if not refs:
        return "evidence_not_found"

    texts: list[str] = []
    for ref in refs:
        text = doc.text_of(ref)
        if text is None:
            return "evidence_not_found"
        texts.append(text)
    if len({ref.page for ref in refs}) != 1:
        return "evidence_spans_pages"

    box: Box | None = None
    figures: list[float] = []
    for ref in refs:
        found = doc.box_of(ref)
        if found is not None:
            box = found if box is None else box.union(found)
        figure = doc.confidence_of(ref)
        if figure is not None:
            figures.append(figure)

    confidence = round(sum(figures) / len(figures), 4) if figures else None

    return Evidence(refs, " ".join(texts), refs[0].page, box, confidence)


def verify(
    doc: DocumentModel,
    spec: FieldSpec,
    refs: list[Ref],
    claimed: Any,
    ctx: Context,
) -> Evidence | str:
    """The evidence for `claimed`, or why it is not evidence."""
    evidence = read_evidence(doc, refs)
    if isinstance(evidence, str):
        return evidence

    try:
        again = normalize(spec, evidence.text, ctx).value
    except ValueRejected:
        return "value_not_in_evidence"

    if again != claimed or type(again) is not type(claimed):
        return "value_not_in_evidence"

    return evidence
