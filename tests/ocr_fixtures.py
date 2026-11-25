"""A fake OCR engine with answers a test can work out by hand, and clients built around it.

The engine is fake so that what is under test is this service's logic - page selection, native
versus picture, limits, boxes, confidence, the envelope - and not Tesseract's reading, which
`scripts/verify_ocr.py` measures on the real engine with ground truth. PDFium, Pillow and OpenCV
are real here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_ocr_engine, get_ocr_gate
from app.core.config import RuntimeRole, Settings, get_settings
from app.main import create_app
from app.services.ocr.engine import EngineReadiness
from app.services.ocr.gate import OcrGate
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.types import RawWord, RotationEstimate
from tests.conftest import API_KEY


def default_words(image: np.ndarray) -> list[RawWord]:
    """What the fake 'reads': two lines, at fixed places, if the picture has any ink at all.

    Worked out by hand, for a picture of width W and height H:
      line 1  "Faktur INV/2026/001"  words at 0.10W-0.30W (0.90) and 0.35W-0.65W (0.80)
              -> line confidence 0.85, box x=0.10 y=0.10 width=0.55 height=0.05
      line 2  "Total"                word at 0.10W-0.30W, y=0.20H (0.70)
              -> line confidence 0.70
      page confidence = (0.90 + 0.80 + 0.70) / 3 = 0.80
    """
    if image.min() >= 128:
        return []

    height, width = image.shape

    def word(text: str, x: float, y: float, w: float, conf: float, line: int) -> RawWord:
        return RawWord(
            text,
            conf,
            round(width * x),
            round(height * y),
            round(width * w),
            round(height * 0.05),
            (1, 1, line),
        )

    return [
        word("Faktur", 0.10, 0.10, 0.20, 0.90, 1),
        word("INV/2026/001", 0.35, 0.10, 0.30, 0.80, 1),
        word("Total", 0.10, 0.20, 0.20, 0.70, 2),
    ]


class FakeOcrEngine:
    name = "fake-ocr"

    def __init__(
        self,
        reader: Callable[[np.ndarray], list[RawWord]] = default_words,
        *,
        rotation: RotationEstimate | None = None,
        installed: tuple[str, ...] = ("ind", "eng", "osd"),
    ) -> None:
        self.reader = reader
        self.rotation = rotation
        self.installed = frozenset(installed)
        #: (languages, (height, width)) of every picture handed to `recognize`.
        self.reads: list[tuple[tuple[str, ...], tuple[int, int]]] = []
        self.rotation_checks = 0
        self.psms: list[int] = []
        self.images: list[np.ndarray] = []

    def version(self) -> str:
        return "0.0-test"

    def readiness(self) -> EngineReadiness:
        return EngineReadiness(True, None, tuple(sorted(self.installed)))

    def installed_languages(self) -> frozenset[str]:
        return self.installed

    def recognize(
        self, image: np.ndarray, languages: tuple[str, ...], deadline: Deadline, *, psm: int = 3
    ):
        deadline.checkpoint()
        self.psms.append(psm)
        self.reads.append((languages, image.shape))
        self.images.append(image.copy())

        return self.reader(image)

    def detect_rotation(self, image: np.ndarray, deadline: Deadline) -> RotationEstimate | None:
        deadline.checkpoint()
        self.rotation_checks += 1

        return self.rotation


@pytest.fixture
def ocr_settings(settings: Settings, tmp_path) -> Settings:
    """OCR on, in a role that serves it, with small limits and a temp directory to inspect."""
    work = tmp_path / "ocr-temp"
    work.mkdir()

    return settings.model_copy(
        update={
            "runtime_role": RuntimeRole.OCR,
            "ocr_enabled": True,
            "ocr_temp_dir": str(work),
            "ocr_native_min_chars": 20,
        }
    )


@pytest.fixture
def ocr_engine() -> FakeOcrEngine:
    return FakeOcrEngine()


def make_ocr_client(
    settings: Settings, engine, gate: OcrGate | None = None, *, raise_server_exceptions: bool = True
) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ocr_engine] = lambda: engine
    shared = gate or OcrGate(
        max_concurrent=settings.ocr_max_concurrent,
        max_queued=settings.ocr_max_queued,
        queue_timeout=settings.ocr_queue_timeout_seconds,
    )
    app.dependency_overrides[get_ocr_gate] = lambda: shared

    return TestClient(
        app, headers={"X-API-Key": API_KEY}, raise_server_exceptions=raise_server_exceptions
    )


@pytest.fixture
def ocr_client(ocr_settings, ocr_engine):
    with make_ocr_client(ocr_settings, ocr_engine) as client:
        yield client


EXTRACT = "/api/v1/ocr/extract"


def post_document(client, data: bytes, name: str = "doc", content_type: str | None = None, **form):
    """Upload `data`. The name and the Content-Type are deliberately free to be wrong."""
    return client.post(
        EXTRACT,
        files={"file": (name, data, content_type or "application/octet-stream")},
        data=form,
    )
