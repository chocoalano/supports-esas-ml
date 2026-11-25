"""A word the engine gave a confidence of exactly zero is the weakest word there is.

A critical value (a number, a date, an identifier) is held back when its weakest word is below a
threshold. The weakest word was found with a truthiness test, and 0.0 is falsy: a word read with
no confidence at all was skipped as if it had no figure, while one read at 0.01 was held.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from app.services.ocr.types import Box, Line, Page, Word

LIMITS = Limits.from_settings(Settings(_env_file=None))
SCHEMA = {"kode": {"type": "string", "pattern": r"[A-Z]{2} \d{4} [A-Z]{2} \d{4}"}}


def page_with(confidences: list[float]) -> Page:
    """`Kode : AB 1234 CD 5678`, each word of the value with the confidence given."""
    tokens = ["Kode", ":", "AB", "1234", "CD", "5678"]
    figures = [0.99, 0.99, *confidences]
    words, x = [], 0.08
    for index, token in enumerate(tokens):
        if index == 2:
            x += 0.2  # the value stands in its own column
        width = len(token) * 0.011
        words.append(Word(index, token, figures[index], Box.clamped(x, 0.06, width, 0.016)))
        x += width + 0.009
    box = words[0].box
    for word in words[1:]:
        box = box.union(word.box)
    line = Line(index=0, text=" ".join(tokens), confidence=0.9, box=box, words=words)

    return Page(page=1, method="ocr", status="completed", text="", confidence=None, lines=[line])


def read(confidences: list[float]):
    spec = parse_schema(json.dumps(SCHEMA), LIMITS)
    doc = DocumentModel.from_pages([page_with(confidences)])

    return FieldEngine().run(doc, spec, Options())


@pytest.mark.parametrize("weakest", [0.0, 0.01, 0.54])
def test_a_critical_value_with_a_word_below_the_threshold_is_held_zero_included(weakest):
    outcome = read([0.99, weakest, 0.99, 0.99])
    result = outcome.results["kode"]

    assert outcome.data == {"kode": None}
    assert (result.status, result.reason) == ("low_confidence", "hard_to_read")
    assert result.ocr_confidence >= 0.70  # the mean alone would have let it through


def test_the_same_value_read_well_is_returned():
    outcome = read([0.99, 0.56, 0.99, 0.99])

    assert outcome.data == {"kode": "AB 1234 CD 5678"}
