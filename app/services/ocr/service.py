"""OCR: one request in, one array of pages out.

What decides how a page is read, in `mode=auto`:

* The page has a text layer of at least `ocr_native_min_chars` visible characters: that text
  is the answer (`native`). One character is not "a text layer": a page number on a scan is a
  text layer, and the page is still a picture.
* ...and pictures cover a real share of the page: the words the text layer already has are
  painted out of a render of the page and the rest is read by the engine (`hybrid`). Painting
  them out is what stops the same words being read twice. Only readable words are kept - a
  photograph yields noise, and noise is not text.
* Anything else is read as a picture (`ocr`).

`mode=native` never reads a picture and `mode=ocr` never trusts a text layer; neither is ever
turned into the other behind the caller's back.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from anyio import to_thread
from fastapi import UploadFile

from app.core.config import Settings
from app.core.errors import (
    AppError,
    InvalidOcrRequestError,
    InvalidUploadError,
    LanguageNotSupportedError,
    OcrLanguageDataMissingError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)
from app.services.ocr import glyphs as shapes
from app.services.ocr import imaging
from app.services.ocr.engine import OcrEngine
from app.services.ocr.gate import OcrGate
from app.services.ocr.layout import lines_from_raw, mean_confidence, renumber
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.pdf import PageInfo, PdfFile
from app.services.ocr.pdf_isolated import IsolatedPdfFile
from app.services.ocr.types import Box, Line, Page
from app.services.ocr.workdir import private_directory

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024
#: Declared Content-Types that are not refused outright. Not a boundary - the signature and the
#: decoder are - but a caller that says `image/jpeg` is told so without a byte being read.
ACCEPTED_TYPES = {
    "image/png",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}
#: Pictures covering at least this share of a page make `auto` look for text inside them.
HYBRID_IMAGE_COVERAGE = 0.15
#: A word read out of a picture on a page that already has text must be this sure to be kept.
HYBRID_MIN_CONFIDENCE = 0.60
MAX_LANGUAGES = 4
#: A turned page that reads at least this well is not second-guessed...
TURN_TRUSTED = 0.80
#: ...and one that reads worse is only given up for the page as it was if that reads this
#: much better.
TURN_MARGIN = 0.03


@dataclass(frozen=True)
class ExtractionParams:
    languages: tuple[str, ...]
    detail: str
    mode: str
    page_from: int | None
    page_to: int | None


@dataclass
class Extraction:
    pages: list[Page]
    file_type: str
    total_pages: int
    page_from: int
    page_to: int
    params: ExtractionParams
    engine: str
    engine_version: str
    processing_ms: int = 0
    upload_bytes: int = 0
    rendered_pixels: int = 0
    queue_wait_ms: int = 0


@dataclass
class _Budget:
    """Pixels this request may still render, so the cumulative limit is one running total."""

    pixels: int
    used: int = 0
    #: Pages of this request that may go to the OCR engine, and how many have.
    ocr_pages: int = 10**9
    ocr_used: int = 0

    def allows(self, pixels: int) -> bool:
        return self.used + pixels <= self.pixels

    def spend(self, pixels: int) -> None:
        self.used += pixels

    def allows_ocr_page(self) -> bool:
        return self.ocr_used < self.ocr_pages

    def spend_ocr_page(self) -> None:
        self.ocr_used += 1


class OcrService:
    def __init__(self, *, engine: OcrEngine, settings: Settings, gate: OcrGate) -> None:
        self._engine = engine
        self._settings = settings
        self._gate = gate
        imaging.configure_vision(settings.ocr_engine_threads)

    # -- the request -------------------------------------------------------------------------

    def parameters(
        self,
        *,
        languages: str | None,
        detail: str,
        mode: str,
        page_from: int | None,
        page_to: int | None,
    ) -> ExtractionParams:
        """Check everything that can be checked without the document."""
        settings = self._settings
        if page_from is not None and page_to is not None and page_from > page_to:
            raise InvalidOcrRequestError(
                "page_from must not be greater than page_to.",
                details={"field": "page_from", "page_from": page_from, "page_to": page_to},
            )

        requested = [c for c in _split(languages)] if languages and languages.strip() else None
        codes = tuple(dict.fromkeys(requested or settings.ocr_default_languages))
        if not codes or len(codes) > MAX_LANGUAGES:
            raise InvalidOcrRequestError(
                f"languages must name between 1 and {MAX_LANGUAGES} languages.",
                details={"field": "languages"},
            )

        outside = [c for c in codes if c not in settings.ocr_allowed_languages]
        if outside:
            raise LanguageNotSupportedError(
                "That language is not supported by this service.",
                details={
                    "languages": [c[:16] for c in outside],
                    "allowed": settings.ocr_allowed_languages,
                },
            )

        return ExtractionParams(codes, detail, mode, page_from, page_to)

    async def extract(
        self,
        upload: UploadFile,
        params: ExtractionParams,
        *,
        kind_hint: str | None = None,
    ) -> Extraction:
        """Read the upload. Raises an `AppError` for every refusal; never returns a part."""
        async with self.session(upload, params) as session:
            return session.extraction

    @asynccontextmanager
    async def session(
        self, upload: UploadFile, params: ExtractionParams, *, hold_slot: bool = False
    ) -> AsyncIterator[DocumentSession]:
        """The document, read - and kept, in its private directory, until the block ends.

        Reading is `extract`; keeping the file is for whoever has to look at the page again
        (`DocumentSession.reread`). The directory is removed when the block exits, however it
        exits, and nothing here outlives it.

        The slot of the gate is given back when the reading is done - unless `hold_slot`: the
        caller is about to look at the page again (Tesseract, a second render), and a host sized
        for one document must not read another meanwhile. The slot is then given back when the
        block ends, however it ends.
        """
        started = time.perf_counter()
        settings = self._settings

        declared = (upload.content_type or "").split(";")[0].strip().lower()
        if declared and declared not in ACCEPTED_TYPES:
            raise UnsupportedMediaError(
                "Only PNG and PDF documents are accepted.",
                details={"supported": ["png", "pdf"]},
            )

        # Before the upload is read: a language whose data is not installed is a refusal that
        # costs nothing, and the engine is asked in a thread because it is a child process.
        installed = await to_thread.run_sync(self._engine.installed_languages)
        missing = [code for code in params.languages if code not in installed]
        if missing:
            raise OcrLanguageDataMissingError(
                "Language data for this request is not installed on this server.",
                details={"reason": "language_data_missing", "languages": missing},
            )

        workdir = private_directory(settings.ocr_temp_dir)
        try:
            os.chmod(workdir, 0o700)  # `mkdtemp` already does; stated, not assumed
            path = workdir / "document"  # a name this service chose; the client's is never used
            size, kind = await self._receive(upload, path)
            self._check_scope(kind, params)

            async with AsyncExitStack() as held:
                await held.enter_async_context(self._gate.slot())
                waited = time.perf_counter()
                result = await to_thread.run_sync(partial(self._process, path, kind, params))
                if not hold_slot:
                    await held.aclose()

                result.upload_bytes = size
                result.queue_wait_ms = int((waited - started) * 1000)
                result.processing_ms = int((time.perf_counter() - started) * 1000)

                yield DocumentSession(self, path, kind, result)
        finally:
            # A directory of one file this service wrote. `rmtree` unlinks; it does not claim
            # the bytes are gone from the disk, and nothing here says they are.
            shutil.rmtree(workdir, ignore_errors=True)

    async def _receive(self, upload: UploadFile, path: Path) -> tuple[int, str]:
        """Copy the upload to `path`, refusing at the byte limit, and say what it is."""
        limit = self._settings.ocr_max_upload_bytes
        total = 0
        head = b""

        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            while chunk := await upload.read(CHUNK_SIZE):
                total += len(chunk)
                if total > limit:
                    raise PayloadTooLargeError(
                        f"The upload exceeds the maximum of {limit} bytes.",
                        details={"limit": "upload_bytes", "max": limit},
                    )
                if len(head) < 1024:
                    head += chunk[: 1024 - len(head)]
                handle.write(chunk)
        await upload.close()

        if total == 0:
            raise InvalidUploadError("The upload is empty.")

        return total, imaging.sniff(head)

    def _check_scope(self, kind: str, params: ExtractionParams) -> None:
        if kind == "png":
            if params.mode == "native":
                raise InvalidOcrRequestError(
                    "mode=native applies to PDF only; a PNG has no text layer.",
                    details={"field": "mode"},
                )
            if params.page_from not in (None, 1) or params.page_to not in (None, 1):
                raise InvalidOcrRequestError(
                    "A PNG is one page; page_from and page_to may only be 1.",
                    details={"field": "page_from"},
                )

    # -- reading (a worker thread; nothing here touches the event loop) ----------------------

    def _process(self, path: Path, kind: str, params: ExtractionParams) -> Extraction:
        deadline = Deadline(self._settings.ocr_processing_deadline_seconds)
        base = {
            "params": params,
            "engine": self._engine.name,
            "engine_version": self._engine.version(),
        }

        if kind == "png":
            gray = imaging.decode_png(
                path.read_bytes(), max_pixels=self._settings.ocr_max_image_pixels
            )
            deadline.checkpoint()
            page = self._read_picture(1, gray, params, deadline)

            return Extraction(
                pages=[page], file_type="png", total_pages=1, page_from=1, page_to=1, **base
            )

        budget = _Budget(
            self._settings.ocr_max_cumulative_rendered_pixels,
            ocr_pages=self._settings.ocr_max_ocr_pages,
        )
        with self._open_pdf(path, deadline) as pdf:
            total = pdf.page_count
            first = params.page_from or 1
            last = params.page_to or total
            if first > total or last > total:
                raise InvalidOcrRequestError(
                    f"The document has {total} pages.",
                    details={"field": "page_to", "total_pages": total},
                )
            if last - first + 1 > self._settings.ocr_max_pdf_pages:
                raise PayloadTooLargeError(
                    f"Reading {last - first + 1} pages at once exceeds the maximum of "
                    f"{self._settings.ocr_max_pdf_pages}; use page_from and page_to.",
                    details={"limit": "pdf_pages", "max": self._settings.ocr_max_pdf_pages},
                )

            if params.mode == "ocr" and last - first + 1 > budget.ocr_pages:
                # Every page goes to the engine, so this is known from the count: refused before
                # a second of Tesseract has been spent on a request that cannot be served.
                raise _too_many_for_the_engine(budget.ocr_pages)

            pages: list[Page] = []
            for number in range(first, last + 1):
                deadline.checkpoint()  # between pages: the place a departed client is noticed
                pages.append(self._read_pdf_page(pdf, number, params, deadline, budget))

        result = Extraction(
            pages=pages,
            file_type="pdf",
            total_pages=total,
            page_from=first,
            page_to=last,
            **base,
        )
        result.rendered_pixels = budget.used

        return result

    def _open_pdf(self, path: Path, deadline: Deadline):  # noqa: ANN202
        """The PDF reader: in a process of its own, unless this deployment turned that off."""
        if self._settings.ocr_pdf_isolation == "process":
            return IsolatedPdfFile(path, settings=self._settings, deadline=deadline)

        return PdfFile(path)

    def _read_pdf_page(
        self,
        pdf: PdfFile,
        number: int,
        params: ExtractionParams,
        deadline: Deadline,
        budget: _Budget,
    ) -> Page:
        settings = self._settings
        index = number - 1
        info = pdf.info(index)

        if params.mode == "ocr":
            return self._render_and_read(pdf, number, index, info, params, deadline, budget)

        native = pdf.native(index, with_words=True)
        warnings: list[str] = []
        if native.lines and not native.boxes_available:
            warnings.append("Positions are unavailable for this page's text layer.")

        if params.mode == "native":
            if native.visible_chars == 0:
                warnings.append(
                    "The page has no text layer; mode=native does not read pictures. "
                    "Use mode=auto or mode=ocr."
                )
            return _page(number, "native", native.lines, warnings)

        # auto
        if native.visible_chars < settings.ocr_native_min_chars:
            if native.visible_chars:
                warnings.append(
                    f"The text layer has only {native.visible_chars} visible characters; "
                    "the page was read as a picture."
                )
            return self._render_and_read(
                pdf, number, index, info, params, deadline, budget, warnings=warnings
            )

        if info.image_coverage >= HYBRID_IMAGE_COVERAGE:
            if not native.boxes_available:
                # Nothing can be painted out of the render, so the engine would be given the
                # page with its text layer still on it - and would read every line of it again.
                warnings.append(
                    "Pictures on this page were not read: its text layer has no positions, so "
                    "the text could not be kept out of the picture and would be read twice."
                )
                return _page(number, "native", native.lines, warnings)

            extra = self._read_pictures_on_text_page(
                pdf, index, info, native.lines, params, deadline, budget
            )
            if extra is None:
                warnings.append(
                    "Pictures on this page were not read: rendering it would exceed a size limit, "
                    "or this request has already used its pages for the OCR engine."
                )
            elif extra:
                lines = renumber([*native.lines, *extra])
                return _page(number, "hybrid", lines, warnings)

        return _page(number, "native", native.lines, warnings)

    def _render_and_read(
        self,
        pdf: PdfFile,
        number: int,
        index: int,
        info: PageInfo,
        params: ExtractionParams,
        deadline: Deadline,
        budget: _Budget,
        *,
        warnings: list[str] | None = None,
    ) -> Page:
        dpi = self._render_dpi(info)
        if dpi is None:
            raise PayloadTooLargeError(
                f"Page {number} would render at {self._render_pixels(info)} pixels at "
                f"{self._settings.ocr_render_dpi} dpi, and at "
                f"{self._settings.ocr_effective_min_render_dpi} "
                f"dpi, the lowest it is read at, still more than "
                f"{self._settings.ocr_max_rendered_page_pixels}.",
                details={
                    "limit": "rendered_pixels",
                    "page": number,
                    "max": self._settings.ocr_max_rendered_page_pixels,
                },
            )
        pixels = self._render_pixels(info, dpi)
        if dpi < self._settings.ocr_render_dpi:
            warnings = [
                *(warnings or []),
                f"Page {number} was rendered at {dpi} dpi instead of "
                f"{self._settings.ocr_render_dpi}: at the full resolution it would exceed "
                f"{self._settings.ocr_max_rendered_page_pixels} pixels.",
            ]
        if not budget.allows(pixels):
            raise PayloadTooLargeError(
                "The pages of this request would render more pixels than one request may.",
                details={
                    "limit": "cumulative_rendered_pixels",
                    "max": self._settings.ocr_max_cumulative_rendered_pixels,
                },
            )

        if not budget.allows_ocr_page():
            raise _too_many_for_the_engine(budget.ocr_pages)

        deadline.checkpoint()
        budget.spend(pixels)
        budget.spend_ocr_page()
        gray = pdf.render_gray(index, dpi)

        return self._read_picture(number, gray, params, deadline, warnings=warnings)

    def _read_pictures_on_text_page(
        self,
        pdf: PdfFile,
        index: int,
        info: PageInfo,
        native_lines: list[Line],
        params: ExtractionParams,
        deadline: Deadline,
        budget: _Budget,
    ) -> list[Line] | None:
        """Lines found in what the text layer does not cover. None: could not be attempted."""
        dpi = self._render_dpi(info)
        pixels = self._render_pixels(info, dpi) if dpi else 0
        if dpi is None or not budget.allows(pixels) or not budget.allows_ocr_page():
            return None

        boxes: list[Box] = [
            word.box for line in native_lines for word in line.words if word.box is not None
        ]
        deadline.checkpoint()
        budget.spend(pixels)
        budget.spend_ocr_page()
        gray = imaging.prepare(pdf.render_gray(index, dpi, white_out=boxes))
        raw = self._engine.recognize(gray, params.languages, deadline)
        kept = [
            word
            for word in raw
            if word.confidence is not None
            and word.confidence >= HYBRID_MIN_CONFIDENCE
            and sum(ch.isalnum() for ch in word.text) >= 2
        ]

        return lines_from_raw(kept, gray.shape[1], gray.shape[0], with_words=True)

    def _read_picture(
        self,
        number: int,
        gray,  # noqa: ANN001 - ndarray
        params: ExtractionParams,
        deadline: Deadline,
        *,
        warnings: list[str] | None = None,
    ) -> Page:
        gray = imaging.prepare(gray)
        degrees = 0
        if self._settings.ocr_auto_rotate:
            estimate = self._engine.detect_rotation(gray, deadline)
            if estimate is not None and estimate.degrees:
                degrees = estimate.degrees

        turned = imaging.rotate_clockwise(gray, degrees) if degrees else gray
        lines = self._read_upright(turned, params, deadline)
        rotation = degrees

        # The orientation guess is weakest where the page has least to show it - a few lines on an
        # otherwise empty page - and a wrong turn is read as nonsense with full diligence. So a
        # turn whose reading is not good is checked against the page as it was: whichever reads
        # better wins, and with no difference the guess stands.
        if degrees and reading_quality(lines) < TURN_TRUSTED:
            as_uploaded = self._read_upright(gray, params, deadline)
            if reading_quality(as_uploaded) >= reading_quality(lines) + TURN_MARGIN:
                lines, rotation = as_uploaded, 0

        return _page(number, "ocr", lines, warnings or [], rotation)

    def _read_upright(self, gray, params: ExtractionParams, deadline: Deadline) -> list[Line]:  # noqa: ANN001
        deadline.checkpoint()
        height, width = gray.shape
        level, inverse = imaging.deskew(gray)
        raw = self._engine.recognize(level, params.languages, deadline)
        if inverse is not None:
            # Read on the straightened page; answered in the page as it was turned upright.
            raw = imaging.map_back(raw, inverse, width, height)

        return lines_from_raw(raw, width, height, with_words=True)

    def _render_pixels(self, info: PageInfo, dpi: int | None = None) -> int:
        scale = (dpi or self._settings.ocr_render_dpi) / 72.0

        return math.ceil(info.width_pt * scale) * math.ceil(info.height_pt * scale)

    def _render_dpi(self, info: PageInfo) -> int | None:
        """The resolution this page is rendered at: the configured one, or the highest lower one
        that keeps it under the pixel limit - and None when that is below the floor.

        Every render of a page (the first reading, the second look, the pictures on a text page)
        asks here, so they are always at the same resolution. A page is never read coarser than
        `ocr_min_render_dpi`: a page read too coarsely is read wrong, and the caller is better
        served by a refusal than by a wrong identifier.
        """
        settings = self._settings
        wanted = settings.ocr_render_dpi
        limit = settings.ocr_max_rendered_page_pixels
        if self._render_pixels(info, wanted) <= limit:
            return wanted

        area = max(info.width_pt * info.height_pt, 1.0)
        dpi = min(wanted - 1, math.floor(math.sqrt(limit / area) * 72.0))
        while (
            dpi >= settings.ocr_effective_min_render_dpi and self._render_pixels(info, dpi) > limit
        ):
            dpi -= 1

        return dpi if dpi >= settings.ocr_effective_min_render_dpi else None


#: One re-read may take this long; the request's own deadline is the larger bound.
REREAD_SECONDS = 15.0
#: Upright pages kept while values on them are read again; more would be pixels held for nothing.
REREAD_PAGES_KEPT = 2
#: Words of a page that teach what its zeros and letters look like, and how sure the engine must
#: have been of them. A page has hundreds; the first few hundred are plenty.
CALIBRATION_WORDS = 600
CALIBRATION_CONFIDENCE = 0.80


class DocumentSession:
    """The document as read, with the means to look at a place on it again.

    A second look is a different question to the engine than the first - one value, enlarged,
    in a frame of paper, in one language model - and the way two answers to different
    questions that still agree become evidence. Nothing about it is kept beyond the request,
    and what it renders counts against the same pixel budget as the first reading.
    """

    def __init__(self, service: OcrService, path: Path, kind: str, extraction: Extraction) -> None:
        self._service = service
        self._path = path
        self._kind = kind
        self.extraction = extraction
        self._upright: dict[int, object] = {}
        self._calibrations: dict[int, shapes.Calibration] = {}
        self._rendered = extraction.rendered_pixels

    def reread(self, page: int, box: Box, languages: tuple[str, ...], scale: float) -> str | None:
        """The text of `box` on `page`, read alone. None when nothing could be read there."""
        gray = self._page(page)
        if gray is None:
            return None

        crop = imaging.crop_for_reread(gray, box, scale)
        if crop is None:
            return None

        words = self._service._engine.recognize(crop, languages, Deadline(REREAD_SECONDS), psm=7)
        text = " ".join(word.text for word in words).strip()

        return text or None

    def glyphs(self, page: int, box: Box, text: str) -> list[shapes.Evidence] | None:
        """What the shapes of the look-alike characters of `text` allow them to be.

        `text` is one word of an OCR'd page, `box` where it stands. The yardstick is the page
        itself: `_calibration` collects its plain zeros, ones, letters O and I and `l`. None when
        the page cannot be looked at or the word cannot be measured mark for mark.
        """
        gray = self._page(page)
        crop = imaging.crop_word(gray, box) if gray is not None else None
        if crop is None:
            return None

        return shapes.inspect(crop, text, calibration=self._calibration(page, gray))

    def _calibration(self, number: int, gray) -> shapes.Calibration:  # noqa: ANN001
        if number in self._calibrations:
            return self._calibrations[number]

        calibration = shapes.Calibration()
        page = next((p for p in self.extraction.pages if p.page == number), None)
        words = [w for line in (page.lines if page else []) for w in line.words]
        for word in words[:CALIBRATION_WORDS]:
            if word.confidence is None or word.confidence < CALIBRATION_CONFIDENCE:
                continue  # a text layer has no shapes; a doubtful reading teaches nothing
            crop = imaging.crop_word(gray, word.box)
            if crop is not None:
                calibration.add(crop, word.text)
        self._calibrations[number] = calibration

        return calibration

    def _page(self, number: int):  # noqa: ANN202 - an ndarray, or None
        if number in self._upright:
            return self._upright[number]

        page = next((p for p in self.extraction.pages if p.page == number), None)
        if page is None:
            return None

        service, settings = self._service, self._service._settings
        if self._kind == "png":
            gray = imaging.decode_png(
                self._path.read_bytes(), max_pixels=settings.ocr_max_image_pixels
            )
        else:
            with service._open_pdf(self._path, Deadline(REREAD_SECONDS)) as pdf:
                info = pdf.info(number - 1)
                dpi = service._render_dpi(info)
                if dpi is None:
                    return None
                pixels = service._render_pixels(info, dpi)
                if self._rendered + pixels > settings.ocr_max_cumulative_rendered_pixels:
                    return None
                self._rendered += pixels
                gray = pdf.render_gray(number - 1, dpi)

        gray = imaging.rotate_clockwise(imaging.prepare(gray), page.rotation_applied)
        if len(self._upright) >= REREAD_PAGES_KEPT:
            self._upright.pop(next(iter(self._upright)))
        self._upright[number] = gray

        return gray


def _too_many_for_the_engine(limit: int) -> PayloadTooLargeError:
    return PayloadTooLargeError(
        f"More than {limit} pages of this document would need the OCR engine; read fewer pages "
        "at a time with page_from and page_to.",
        details={"limit": "ocr_pages", "max": limit},
    )


def reading_quality(lines: list[Line]) -> float:
    """How well a page read: the engine's own confidence over its words, weighted by their length.

    Words of fewer than two letters or digits are punctuation and specks and weigh nothing. A page
    with nothing in it scores 0.0, so it never beats a page that read.
    """
    weight = total = 0.0
    for line in lines:
        for word in line.words:
            size = sum(ch.isalnum() for ch in word.text)
            if size >= 2 and word.confidence is not None:
                weight += size
                total += size * word.confidence

    return total / weight if weight else 0.0


def _page(
    number: int, method: str, lines: list[Line], warnings: list[str], rotation: int = 0
) -> Page:
    text = "\n".join(line.text for line in lines)
    figures = [word.confidence for line in lines for word in line.words]

    return Page(
        page=number,
        method=method,
        status="completed" if text.strip() else "no_text",
        text=text,
        confidence=mean_confidence(figures),
        lines=lines,
        warnings=warnings,
        rotation_applied=rotation,
    )


def _split(languages: str) -> list[str]:
    return [item.strip().lower() for item in languages.replace("+", ",").split(",") if item.strip()]


__all__ = ["sweep_stale_workdirs", "ExtractionParams", "Extraction", "OcrService", "AppError"]


#: How old a working directory must be before it is taken to belong to nobody. Far more than a
#: request can last (the deadline is 90 s by default and the queue wait is on top of it), so a
#: directory this old cannot be a request in flight - in this worker or in another sharing the
#: same temporary directory.
STALE_WORKDIR_SECONDS = 3600


def sweep_stale_workdirs(
    directory: str | None, *, older_than_seconds: int = STALE_WORKDIR_SECONDS
) -> int:
    """Remove working directories a dead process left behind; return how many.

    A request removes its own directory in a `finally`, which does not run when the process is
    killed outright (`kill -9`, the OOM killer, a crash). What it was reading - somebody's
    document - would then stay on disk for ever. At boot, directories named like this service's
    own and old enough to belong to nobody are removed.

    Only real directories (a symlink is never followed), only those whose name starts with the
    prefix this service uses, only those untouched for `older_than_seconds`. Anything else in the
    directory is not this service's to remove. `rmtree` unlinks; it does not erase the disk.
    """
    root = Path(directory or tempfile.gettempdir())
    cutoff = time.time() - older_than_seconds
    removed = 0

    try:
        entries = list(os.scandir(root))
    except OSError:
        return 0

    for entry in entries:
        try:
            if (
                entry.name.startswith("fsa-ocr-")
                and entry.is_dir(follow_symlinks=False)
                and entry.stat(follow_symlinks=False).st_mtime < cutoff
            ):
                shutil.rmtree(entry.path, ignore_errors=True)
                removed += 1
        except OSError:
            continue

    return removed
