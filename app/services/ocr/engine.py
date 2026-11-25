"""The OCR engine interface. A new engine is one class that satisfies it and one factory branch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

    from app.services.ocr.lifecycle import Deadline
    from app.services.ocr.types import RawWord, RotationEstimate


@dataclass(frozen=True)
class EngineReadiness:
    ready: bool
    #: A short stable code, never a path or a library message: `engine_not_installed`,
    #: `engine_failed_to_run`, `language_data_missing`, `language_data_unreadable`,
    #: `language_data_not_loadable`, `temp_dir_unusable`.
    reason: str | None = None
    languages: tuple[str, ...] = ()
    #: Set only when `ready`: documents are read, but not as configured. Auto-rotate is on and
    #: the engine's `osd` data is absent (`orientation_data_missing`) or cannot be used
    #: (`orientation_data_not_loadable`), so a sideways page is read as it lies.
    degraded: str | None = None


class OcrEngine(Protocol):
    name: str

    def version(self) -> str:
        """The engine's own version string, or `unknown`."""

    def readiness(self) -> EngineReadiness:
        """Whether a request could be read right now. Cheap, and never raises."""

    def installed_languages(self) -> frozenset[str]:
        """Language codes this engine can read. Raises `OcrEngineUnavailableError`."""

    def recognize(
        self,
        image: np.ndarray,
        languages: tuple[str, ...],
        deadline: Deadline,
        *,
        psm: int = 3,
    ) -> list[RawWord]:
        """Words of an upright 8-bit grayscale picture, in reading order, in its own pixels.

        `psm` is the engine's page segmentation mode: 3 reads a page, 7 a single line of text
        (what a second reading of one value is)."""

    def detect_rotation(self, image: np.ndarray, deadline: Deadline) -> RotationEstimate | None:
        """How far to turn the picture to make it upright, or None when it cannot tell."""
