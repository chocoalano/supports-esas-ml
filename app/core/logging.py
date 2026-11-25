"""Minimal logging setup."""

from __future__ import annotations

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level.upper())
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level.upper())

    # onnxruntime is chatty on first load. It is what the legacy face provider
    # (InsightFace) and the OCR semantic model run on; the default face engine is OpenCV.
    logging.getLogger("onnxruntime").setLevel(logging.WARNING)
