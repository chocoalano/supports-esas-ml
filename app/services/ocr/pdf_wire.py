"""What crosses the pipe between the service and its PDF worker: plain JSON, nothing else.

Both ends import this, so a page's lines, words and boxes are encoded and decoded by one
piece of code. Only data crosses: no object, no path the worker chose, nothing that could be
executed - the parent reads it as JSON and builds its own dataclasses from it, and anything
that does not fit is refused rather than repaired.
"""

from __future__ import annotations

from typing import Any

from app.services.ocr.types import Box, Line, Word


def box_to(box: Box | None) -> list[float] | None:
    return None if box is None else [box.x, box.y, box.width, box.height]


def box_from(raw: Any) -> Box | None:
    if raw is None:
        return None
    x, y, width, height = (float(v) for v in raw)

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


def line_from(raw: dict[str, Any]) -> Line:
    return Line(
        index=int(raw["i"]),
        text=str(raw["t"]),
        confidence=raw["c"],
        box=box_from(raw["b"]),
        words=[Word(int(w["i"]), str(w["t"]), w["c"], box_from(w["b"])) for w in raw["w"]],
    )
