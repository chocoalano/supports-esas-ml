"""PDF pages: the text layer, what the page looks like, and a picture of it.

PDFium is not thread-safe - not across documents either - and this service runs requests in
worker threads, so every call into it is made while holding one lock for the whole process.
Tesseract, which is where the time goes, runs outside it. A page's handles are closed as soon
as it has been read, and the document's when the request is over, whichever way it ends.

Nothing in a PDF is run or followed: no JavaScript engine is built into this PDFium, form
environments are never initialised, attachments and links are never opened, and nothing is
fetched. A PDF here is data.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.errors import (
    DocumentDecodeError,
    OcrEngineUnavailableError,
    PdfPasswordProtectedError,
)
from app.services.ocr.layout import mean_confidence
from app.services.ocr.types import Box, Line, Word

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

#: One lock for every PDFium call in the process. Reentrant so a helper may call a helper.
_PDFIUM = threading.RLock()


@dataclass(frozen=True)
class PageInfo:
    #: The page as displayed - rotation applied - in PDF points.
    width_pt: float
    height_pt: float
    #: How much of the page pictures cover, 0.0-1.0. A sum of their areas, so an overlap
    #: counts twice and the figure can only be too high, never too low.
    image_coverage: float


@dataclass
class NativePage:
    lines: list[Line]
    #: Characters that are neither whitespace nor control codes.
    visible_chars: int
    #: False when the text layer could not be tied to character boxes, so boxes are absent.
    boxes_available: bool = True


class PdfFile:
    """One open PDF. Use as a context manager; every method takes the process-wide lock."""

    def __init__(self, path: Path) -> None:
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            logger.error(
                "pypdfium2 is not installed (%s). Run `pip install -r requirements.txt`.", exc
            )
            raise OcrEngineUnavailableError(
                "The PDF reader is not installed on this server.",
                details={"reason": "pdf_reader_not_installed"},
            ) from exc

        self._pdfium = pdfium
        with _PDFIUM:
            try:
                self._document = pdfium.PdfDocument(str(path))
            except pdfium.PdfiumError as exc:
                if getattr(exc, "err_code", None) == pdfium.raw.FPDF_ERR_PASSWORD:
                    raise PdfPasswordProtectedError(
                        "The PDF is password protected and cannot be read."
                    ) from exc
                logger.info("PDFium refused a document (code %s)", getattr(exc, "err_code", "?"))
                raise DocumentDecodeError("The PDF could not be read.") from exc

            self.page_count = len(self._document)

    def __enter__(self) -> PdfFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with _PDFIUM:
            document, self._document = self._document, None
            if document is not None:
                document.close()

    @contextmanager
    def _page(self, index: int):  # noqa: ANN202
        with _PDFIUM:
            page = self._document[index]
            try:
                yield page
            finally:
                page.close()

    # -- what the page is ----------------------------------------------------------------------

    def info(self, index: int) -> PageInfo:
        with self._page(index) as page:
            width, height = page.get_size()
            area = max(width * height, 1e-9)
            covered = 0.0
            try:
                for item in page.get_objects(filter=[self._pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                    left, bottom, right, top = item.get_bounds()
                    covered += max(right - left, 0.0) * max(top - bottom, 0.0)
            except self._pdfium.PdfiumError:
                logger.info("PDFium could not list the pictures on a page")

            return PageInfo(width, height, min(covered / area, 1.0))

    # -- the text layer ------------------------------------------------------------------------

    def native(self, index: int, *, with_words: bool) -> NativePage:
        """Lines and words from the page's own text, boxed as fractions of the displayed page.

        Boxes come from the character boxes; a character with an empty box (the line breaks
        PDFium inserts) takes no part. Where the text cannot be matched to the character
        boxes one-to-one, the text is still returned and the boxes are not.
        """
        with self._page(index) as page:
            text_page = page.get_textpage()
            try:
                return self._native(page, text_page, with_words)
            finally:
                text_page.close()

    def _native(self, page, text_page, with_words: bool) -> NativePage:  # noqa: ANN001
        count = text_page.count_chars()
        # `surrogatepass`: half a surrogate pair (a broken /ToUnicode entry) stays in the string
        # as one unit, so that the units below are counted exactly as PDFium counted them. It is
        # not printable and is dropped with the other things that are not text.
        text = text_page.get_text_range(errors="surrogatepass") if count else ""
        frame = _Frame(page)
        places = self._places(text_page, text, count)
        matched = places is not None

        lines: list[Line] = []
        words: list[Word] = []
        current: list[tuple[str, Box | None]] = []
        visible = 0

        def end_word() -> None:
            if not current:
                return
            boxes = [box for _, box in current if box is not None]
            words.append(
                Word(
                    index=len(words),
                    text="".join(ch for ch, _ in current),
                    confidence=None,
                    box=_merge(boxes) if boxes else None,
                )
            )
            current.clear()

        def end_line() -> None:
            end_word()
            if not words:
                return
            lines.append(
                Line(
                    index=len(lines),
                    text=" ".join(word.text for word in words),
                    confidence=mean_confidence([]),
                    box=_merge([w.box for w in words if w.box is not None]),
                    words=list(words) if with_words else [],
                )
            )
            words.clear()

        unit = 0
        for char in text:
            # A character outside the basic plane is two units of PDFium's text, and two of its
            # characters: its box is both of theirs.
            first, unit = unit, unit + (2 if ord(char) > 0xFFFF else 1)
            if char in "\r\n":
                end_line()
                continue
            if char.isspace():
                end_word()
                continue
            if not char.isprintable():
                continue

            visible += 1
            box = None
            if matched:
                box = _merge(
                    [frame.box(*text_page.get_charbox(places[at])) for at in range(first, unit)]
                )
            current.append((char, box))

        end_line()

        return NativePage(lines, visible, boxes_available=matched)

    def _places(self, text_page, text: str, count: int) -> list[int] | range | None:  # noqa: ANN001
        """For each UTF-16 unit of `text`, the index of the PDFium character it came from.

        The two are not the same list. PDFium counts characters in UTF-16 units - an emoji is two
        - and leaves some control characters (a NUL, the hyphen marks) out of the text while
        still counting them. Comparing `len(text)` with the character count therefore failed for
        one emoji or one NUL anywhere on a page, and the page lost every box it had. PDFium keeps
        the mapping itself; it is asked, and what it says is checked before it is believed. None
        when it cannot be established, and the page is then returned without boxes.
        """
        units = sum(2 if ord(char) > 0xFFFF else 1 for char in text)
        lookup = getattr(self._pdfium.raw, "FPDFText_GetCharIndexFromTextIndex", None)
        if lookup is None:  # a build without the mapping: only the plain case can be trusted
            return range(count) if units == count == len(text) else None

        if units == 0 or lookup(text_page, units) != -1:
            return None  # PDFium's text is longer than what was decoded: not the same text
        if units == count and lookup(text_page, units - 1) == count - 1:
            return range(count)  # nothing left out, nothing doubled: one to one

        places = [lookup(text_page, at) for at in range(units)]
        rising = all(0 <= a < b < count for a, b in zip(places, places[1:], strict=False))
        if not rising or not 0 <= places[0] < count:
            return None

        return places

    # -- a picture of the page -----------------------------------------------------------------

    def render_gray(
        self, index: int, dpi: int, *, white_out: list[Box] | None = None
    ) -> np.ndarray:
        """The displayed page as 8-bit grayscale at `dpi`, with `white_out` painted over.

        The caller has already checked that the size is allowed; this does not decide that.
        """
        import cv2

        with self._page(index) as page:
            bitmap = page.render(scale=dpi / 72.0, may_draw_forms=False)
            try:
                gray = cv2.cvtColor(bitmap.to_numpy(), cv2.COLOR_BGR2GRAY)
            finally:
                bitmap.close()

        if white_out:
            height, width = gray.shape
            for box in white_out:
                # A little margin: the character boxes are the glyphs' own, and a pixel of
                # their edge left behind is a sliver the engine would read as a character.
                x0, y0 = max(int(box.x * width) - 2, 0), max(int(box.y * height) - 2, 0)
                x1 = min(int((box.x + box.width) * width) + 3, width)
                y1 = min(int((box.y + box.height) * height) + 3, height)
                gray[y0:y1, x0:x1] = 255

        return gray


class _Frame:
    """Maps a rectangle in a page's own coordinates to the page as it is displayed.

    PDF puts the origin at the bottom left of the unrotated page; the answer wants the top
    left of the page as shown, which differs by a quarter turn for a rotated page.
    """

    def __init__(self, page) -> None:  # noqa: ANN001
        left, bottom, right, top = page.get_bbox()
        self._x0, self._y1 = left, top
        self._width = max(right - left, 1e-9)
        self._height = max(top - bottom, 1e-9)
        self._rotation = page.get_rotation() % 360

    def box(self, left: float, bottom: float, right: float, top: float) -> Box | None:
        if right <= left or top <= bottom:
            return None

        u0, u1 = (left - self._x0) / self._width, (right - self._x0) / self._width
        v0, v1 = (self._y1 - top) / self._height, (self._y1 - bottom) / self._height
        corners = [(u0, v0), (u1, v0), (u0, v1), (u1, v1)]
        turn = {
            0: lambda u, v: (u, v),
            90: lambda u, v: (1.0 - v, u),
            180: lambda u, v: (1.0 - u, 1.0 - v),
            270: lambda u, v: (v, 1.0 - u),
        }[self._rotation]
        moved = [turn(u, v) for u, v in corners]
        xs, ys = [p[0] for p in moved], [p[1] for p in moved]

        return Box.clamped(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def _merge(boxes: list[Box | None]) -> Box | None:
    present = [box for box in boxes if box is not None]
    if not present:
        return None

    merged = present[0]
    for box in present[1:]:
        merged = merged.union(box)

    return merged
