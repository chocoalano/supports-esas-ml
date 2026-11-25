"""Pages with *known geometry*, for testing how fields are found without running an OCR engine.

A page is a list of rows; a row is a list of `(x, text)` cells. Words inside a cell are spaced
like ordinary text and cells are left where the caller put them, so a gap between two cells is
a column gap exactly when the test says so. The geometry is the caller's - nothing is derived
from what the code under test does with it.
"""

from __future__ import annotations

from app.services.ocr.types import Box, Line, Page, Word

CHAR_W = 0.011  # width of one character, as a fraction of the page width
ROW_H = 0.016  # height of a text row
PITCH = 0.032  # distance between row baselines


def page_of(
    rows: list[list[tuple[float, str]]],
    *,
    number: int = 1,
    top: float = 0.06,
    pitch: float = PITCH,
    method: str = "ocr",
    confidence: float | None = 0.95,
    tilt: float = 0.0,
) -> Page:
    """`tilt` is the page's slope in page fractions: text further right sits that much lower
    per unit of width, as on a scan that went through the feeder a little crooked."""
    """One engine line per row, as an engine reports a row with its cells joined by spaces."""
    lines: list[Line] = []

    for row_index, cells in enumerate(rows):
        y = top + row_index * pitch
        words: list[Word] = []
        for x, text in cells:
            cursor = x
            for token in text.split():
                width = len(token) * CHAR_W
                lowered = y + tilt * (cursor + width / 2 - 0.5)
                words.append(
                    Word(
                        index=len(words),
                        text=token,
                        confidence=confidence,
                        box=Box.clamped(cursor, lowered, width, ROW_H),
                    )
                )
                cursor += width + CHAR_W * 0.8
        if not words:
            continue

        box = words[0].box
        for word in words[1:]:
            box = box.union(word.box)
        lines.append(
            Line(
                index=len(lines),
                text=" ".join(w.text for w in words),
                confidence=confidence,
                box=box,
                words=words,
            )
        )

    text = "\n".join(line.text for line in lines)

    return Page(
        page=number,
        method=method,
        status="completed" if lines else "no_text",
        text=text,
        confidence=confidence,
        lines=lines,
    )


def form(*pairs: tuple[str, str], label_x: float = 0.08, value_x: float = 0.34, colon: bool = True):
    """`Label : value` rows with the value in its own column."""
    return [
        [(label_x, f"{label}{' :' if colon else ''}"), (value_x, value)] for label, value in pairs
    ]
