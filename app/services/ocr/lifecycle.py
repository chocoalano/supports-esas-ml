"""Where a request may be stopped: before the next unit of work, never in the middle of one."""

from __future__ import annotations

import time

from app.core.disconnect import check_abandoned
from app.core.errors import ProcessingTimeoutError


class Deadline:
    """How long one request may spend with a slot - from the moment it holds one.

    Not a hard timeout: PDFium and an image conversion cannot be interrupted, so they are
    asked about the deadline *between* units of work. What can be stopped at any moment is the
    Tesseract child process, which `TesseractEngine` kills when this runs out or the client
    leaves.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._end = time.monotonic() + seconds

    def remaining(self) -> float:
        return self._end - time.monotonic()

    def checkpoint(self) -> None:
        """Raise if the client has gone, or the time is up. Called at every safe point."""
        check_abandoned()

        if self.remaining() <= 0:
            raise ProcessingTimeoutError(
                "The document took longer to read than this service allows.",
                details={"deadline_seconds": self.seconds},
            )
