"""One thread, everywhere the OCR service computes.

A host of one vCPU gains nothing from a library that starts a thread per core, and loses to the
context switches. Tesseract and the PDF worker are separate processes and are told in their
environment (`test_ocr_engine`, `test_ocr_pdf_isolation`); OpenCV lives in this process and is
told here.
"""

from __future__ import annotations

import cv2
import pytest

from app.services.ocr import imaging
from app.services.ocr.gate import OcrGate
from app.services.ocr.service import OcrService
from tests.ocr_fixtures import FakeOcrEngine


@pytest.fixture
def opencv_as_it_was():
    threads, opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    yield
    cv2.setNumThreads(threads)
    cv2.ocl.setUseOpenCL(opencl)


def test_opencv_is_asked_for_the_configured_threads_and_not_given_opencl(
    opencv_as_it_was, monkeypatch
):
    asked = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: asked.append(n))
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 8)  # it starts on a thread per core

    imaging.configure_vision(1)

    assert asked == [1]
    assert cv2.ocl.useOpenCL() is False  # this one takes effect on every build, and is checked


def test_nothing_is_asked_when_it_is_already_so(opencv_as_it_was, monkeypatch):
    asked = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: asked.append(n))
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 1)

    imaging.configure_vision(1)

    assert asked == []


def test_an_ocr_service_applies_its_threads_setting_to_opencv(
    ocr_settings, opencv_as_it_was, monkeypatch
):
    asked = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: asked.append(n))
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 8)

    OcrService(
        engine=FakeOcrEngine(),
        settings=ocr_settings.model_copy(update={"ocr_engine_threads": 1}),
        gate=OcrGate(max_concurrent=1, max_queued=1, queue_timeout=1),
    )

    assert asked == [1]
