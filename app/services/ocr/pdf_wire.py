"""What crosses the pipe between the service and its PDF worker: plain JSON, nothing else.

Both ends import this, so a page's lines, words and boxes are encoded and decoded by one
piece of code. Only data crosses: no object, no path the worker chose, nothing that could be
executed - the parent reads it as JSON and builds its own dataclasses from it, and anything
that does not fit is refused rather than repaired.
"""

from __future__ import annotations

import math
from typing import Any

from app.services.ocr.types import Box, Line, Word

#: How far outside 0.0-1.0 a fraction of the page may be and still be one: the reader rounds
#: to six places, and the sum of two rounded figures can pass 1.0 by one of them.
_SLACK = 1e-3

# What the worker says is read strictly: the reading end raises `ValueError` or `TypeError` on
# anything that is not exactly the shape and type it would have written itself, and the caller
# (`pdf_isolated`) turns that into "the worker is not believed". JSON that parses is not yet an
# answer: a parser that was taken over writes well-formed JSON too, and Python's reader accepts
# NaN and Infinity, which no number of a page can be.


def number(value: Any, *, low: float | None = None, high: float | None = None) -> float:
    """A finite number - not a bool, not text that looks like one - within the bounds given."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("not a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError("number out of range")

    return float(value)


def whole(value: Any) -> int:
    """A count or an index: an integer that is not negative (and not a bool, and not 1.5)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("not a count")

    return value


def box_to(box: Box | None) -> list[float] | None:
    return None if box is None else [box.x, box.y, box.width, box.height]


def box_from(raw: Any) -> Box | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("not a box")
    x, y, width, height = (number(v, low=-_SLACK, high=1.0 + _SLACK) for v in raw)

    return Box(x, y, width, height)


def line_to(line: Line) -> dict[str, Any]:
    return {
        "i": line.index,
        "t": line.text,
        "c": line.confidence,
        "b": box_to(line.box),
        "w": [
            {"i": w.index, "t": w.text, "c": w.confidence, "b": box_to(w.box)} for w in line.words
        ],
    }


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("not text")

    return value


def _confidence(value: Any) -> float | None:
    return None if value is None else number(value, low=0.0, high=1.0)


def _word_from(raw: Any) -> Word:
    if not isinstance(raw, dict):
        raise TypeError("not a word")

    return Word(whole(raw["i"]), _text(raw["t"]), _confidence(raw["c"]), box_from(raw["b"]))


def line_from(raw: Any) -> Line:
    if not isinstance(raw, dict) or not isinstance(raw["w"], list):
        raise TypeError("not a line")

    return Line(
        index=whole(raw["i"]),
        text=_text(raw["t"]),
        confidence=_confidence(raw["c"]),
        box=box_from(raw["b"]),
        words=[_word_from(word) for word in raw["w"]],
    )
