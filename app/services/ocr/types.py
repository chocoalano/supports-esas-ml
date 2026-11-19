"""What the OCR pipeline passes around. Plain data: no library object ever leaves this package."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Box:
    """A rectangle as fractions of the page, origin at the top left, 0.0 to 1.0."""

    x: float
    y: float
    width: float
    height: float

    @staticmethod
    def from_pixels(left: float, top: float, width: float, height: float, page_w: int, page_h: int):
        if page_w <= 0 or page_h <= 0:
            return None

        return Box.clamped(left / page_w, top / page_h, width / page_w, height / page_h)

    @staticmethod
    def clamped(x: float, y: float, width: float, height: float) -> Box | None:
        """Inside the page, rounded, and `None` when it is not a rectangle at all."""
        if not all(math.isfinite(v) for v in (x, y, width, height)):
            return None

        x0, y0 = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        x1, y1 = min(max(x + width, 0.0), 1.0), min(max(y + height, 0.0), 1.0)
        if x1 <= x0 or y1 <= y0:
            return None

        return Box(round(x0, 6), round(y0, 6), round(x1 - x0, 6), round(y1 - y0, 6))

    def union(self, other: Box) -> Box:
        x0, y0 = min(self.x, other.x), min(self.y, other.y)
        x1 = max(self.x + self.width, other.x + other.width)
        y1 = max(self.y + self.height, other.y + other.height)

        return Box(round(x0, 6), round(y0, 6), round(x1 - x0, 6), round(y1 - y0, 6))


@dataclass
class RawWord:
    """One word as the engine reported it, in pixels of the image it was given."""

    text: str
    #: 0.0-1.0 from the engine's own figure, or None when it gave none.
    confidence: float | None
    left: int
    top: int
    width: int
    height: int
    #: The engine's grouping, which is what makes lines: (block, paragraph, line).
    group: tuple[int, int, int]


@dataclass
class Word:
    index: int
    text: str
    confidence: float | None
    box: Box | None


@dataclass
class Line:
    index: int
    text: str
    confidence: float | None
    box: Box | None
    words: list[Word] = field(default_factory=list)


@dataclass
class Page:
    page: int
    #: "native", "ocr" or "hybrid" - only what was actually run.
    method: str
    #: "completed" or "no_text".
    status: str
    text: str
    confidence: float | None
    lines: list[Line]
    warnings: list[str] = field(default_factory=list)
    #: Degrees clockwise the page was turned to read it upright; boxes are in that frame.
    rotation_applied: int = 0


@dataclass(frozen=True)
class RotationEstimate:
    #: Degrees clockwise that turn the picture upright: 0, 90, 180 or 270.
    degrees: int
    confidence: float
