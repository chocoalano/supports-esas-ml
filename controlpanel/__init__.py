"""Control Panel for the Face Similarity API runtimes (face, speech, ocr).

Nothing in this package imports `app`: the panel is released apart from the API engine and must
stay light (no OpenCV, no ONNX). It supervises the engine as a child process and talks to it over
HTTP, files and a stop-request file only.
"""

from __future__ import annotations

__version__ = "1.0.0"
APP_NAME = "Python API Server"
