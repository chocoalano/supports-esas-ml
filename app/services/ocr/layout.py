"""Words become lines, lines become a page - the same way for engine output and for a text layer."""

from __future__ import annotations

import math
from itertools import groupby

from app.services.ocr.types import Box, Line, RawWord, Word


def mean_confidence(values: list[float | None]) -> float | None:
    """The plain mean of the figures there are - not a probability that the text is right.

    It is what the engine's own per-word figures average to, and nothing is added to it: a
    word without a figure is left out of the mean rather than counted as 0 or as 1, and no
    figures at all is None. Native text has none, so a page of it has none.
    """
    present = [v for v in values if v is not None and math.isfinite(v)]

    return round(sum(present) / len(present), 4) if present else None


def lines_from_raw(raw: list[RawWord], page_w: int, page_h: int, *, with_words: bool) -> list[Line]:
    """Lines in the engine's reading order, boxes as fractions of the page it read."""
    lines: list[Line] = []

    for _, group in groupby(raw, key=lambda word: word.group):
        members = list(group)
        words = [
            Word(
                index=position,
                text=word.text,
                # An engine's figure is never allowed to be NaN or infinite in an answer.
                confidence=word.confidence if _finite(word.confidence) else None,
                box=Box.from_pixels(word.left, word.top, word.width, word.height, page_w, page_h),
            )
            for position, word in enumerate(members)
        ]
        lines.append(
            Line(
                index=len(lines),
                text=" ".join(word.text for word in words),
                confidence=mean_confidence([word.confidence for word in words]),
                box=_union([word.box for word in words]),
                words=words if with_words else [],
            )
        )

    return lines


def renumber(lines: list[Line]) -> list[Line]:
    """Reading order top to bottom, then left to right, and indexes that follow it."""
    ordered = sorted(
        lines,
        key=lambda line: (line.box.y, line.box.x) if line.box else (float("inf"), 0.0),
    )
    for position, line in enumerate(ordered):
        line.index = position

    return ordered


def _union(boxes: list[Box | None]) -> Box | None:
    present = [box for box in boxes if box is not None]
    if not present:
        return None

    merged = present[0]
    for box in present[1:]:
        merged = merged.union(box)

    return merged


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)
