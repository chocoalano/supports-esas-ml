"""Request and response models of `/ocr/extract`.

The response is the one place this service answers in an envelope (`success`, `request_id`,
`data`, `meta`): a document is an array of pages, and a caller reading it wants the page
array and the facts about the run in separate hands. Errors are the service's usual
`{"error": {...}}`.

Confidence is whatever the engine said, 0.0-1.0, or null. It is not a probability that the
text is right, and a text layer, which has no such figure, has null - not 1.0.
"""

from __future__ import annotations

from typing import Literal

from fastapi import UploadFile
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"

Detail = Literal["page", "line", "word"]
Mode = Literal["auto", "native", "ocr"]


class OcrExtractForm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: UploadFile = Field(
        description="A PNG image or a PDF. What it is is decided from its first bytes and by "
        "decoding it - not by its name and not by the Content-Type sent with it."
    )
    languages: str | None = Field(
        default=None,
        description="Tesseract language codes, comma or `+` separated, e.g. `ind,eng`. "
        "Omitted: the configured default. Each must be on the service's allow-list.",
    )
    detail: Detail = Field(
        default="line",
        description="`page`: page text only (`lines` is empty). `line`: lines with text, "
        "confidence and box. `word`: the same, each line carrying its `words`.",
    )
    mode: Mode = Field(
        default="auto",
        description="PDF only. `auto`: a page's own text where it has enough, OCR where it "
        "does not. `native`: the text layer only - a page without one stays empty, it is "
        "never silently read as a picture. `ocr`: every page as a picture. A PNG is always OCR.",
    )
    page_from: int | None = Field(default=None, ge=1, description="First page, counting from 1.")
    page_to: int | None = Field(default=None, ge=1, description="Last page, inclusive.")


class BoxOut(BaseModel):
    """Fractions of the page as returned, origin top left: x, y, width, height in 0.0-1.0."""

    x: float
    y: float
    width: float
    height: float


class WordOut(BaseModel):
    index: int
    text: str
    confidence: float | None
    bounding_box: BoxOut | None


class LineOut(BaseModel):
    index: int
    text: str
    confidence: float | None = Field(description="Mean of the words' figures; null if none.")
    bounding_box: BoxOut | None
    words: list[WordOut] | None = Field(
        default=None, description="Present only for `detail=word`; absent otherwise."
    )


class PageOut(BaseModel):
    page: int = Field(description="Page number, from 1.")
    method: Literal["native", "ocr", "hybrid"] = Field(
        description="What was actually run on this page. `hybrid`: its text layer, plus OCR of "
        "what the text layer does not cover (pictures)."
    )
    status: Literal["completed", "no_text"]
    text: str
    confidence: float | None = Field(
        description="Mean of the engine's word figures on this page; null for native text. "
        "Not a probability that the text is correct."
    )
    lines: list[LineOut]
    warnings: list[str]
    rotation_applied: int = Field(
        description="Degrees clockwise the page was turned to read it upright. Boxes are in "
        "the upright page."
    )


class MetaOut(BaseModel):
    schema_version: str
    file_type: Literal["png", "pdf"]
    total_pages: int
    processed_pages: int
    page_from: int
    page_to: int
    languages: list[str]
    detail: Detail
    mode: Mode
    processing_time_ms: int
    engine: str
    engine_version: str
    status: Literal["completed", "no_text"]


class OcrResponse(BaseModel):
    success: bool
    request_id: str
    data: list[PageOut]
    meta: MetaOut


class OcrReadiness(BaseModel):
    status: Literal["ready", "not_ready"]
    engine: str
    engine_version: str | None = None
    #: Why not: `disabled`, `image_library_not_installed`, `pdf_reader_not_installed`,
    #: `temp_dir_unusable`, `engine_not_installed`, `engine_failed_to_run`,
    #: `language_data_missing`, `language_data_unreadable`, `language_data_not_loadable`.
    #: With `ready` it is null, or what is degraded: `orientation_data_missing` or
    #: `orientation_data_not_loadable` (auto-rotate is on and the engine's `osd` data is absent
    #: or unusable, so a sideways page is read as it lies).
    reason: str | None = None
