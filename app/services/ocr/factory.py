"""Which concrete engine backs the OCR interface."""

from __future__ import annotations

from app.core.config import Settings
from app.core.errors import OcrEngineUnavailableError
from app.services.ocr.engine import OcrEngine


def build_ocr_engine(settings: Settings) -> OcrEngine:
    if settings.ocr_engine == "tesseract":
        from app.services.ocr.tesseract import TesseractEngine

        return TesseractEngine(settings)

    raise OcrEngineUnavailableError(f"Unknown OCR engine '{settings.ocr_engine}'.")


def library_problem() -> str | None:
    """Why documents cannot be read here for want of a library, or None. Cheap: nothing is imported.

    The libraries are optional for the runtimes that never read a document, so their absence is
    something to say - at boot, on the readiness probe, and as a 503 - and never an ImportError
    inside a request.
    """
    from importlib.util import find_spec

    if find_spec("PIL") is None:
        return "image_library_not_installed"
    if find_spec("pypdfium2") is None:
        return "pdf_reader_not_installed"

    return None
