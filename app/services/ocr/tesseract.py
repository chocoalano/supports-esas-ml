"""`OcrEngine` backed by the Tesseract executable.

A child process rather than a binding, and that is a decision: a process can be stopped. When
the client leaves or the deadline runs out, Tesseract is killed and reaped at once - which
none of the in-process native calls in this service can offer - and a crash in it cannot take
the service down. The cost is a process start per page, measured in `scripts/verify_ocr.py`.

The command line is an argument list and never a string: no shell, and nothing from a request
reaches it except language codes that have already been matched against a fixed pattern and an
allow-list. The child gets a small environment of its own - not this process's, which holds
the API keys.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.config import Settings
from app.core.errors import (
    OcrEngineFailedError,
    OcrEngineUnavailableError,
    OcrLanguageDataMissingError,
    PayloadTooLargeError,
)
from app.services.ocr.engine import EngineReadiness
from app.services.ocr.types import RawWord, RotationEstimate

if TYPE_CHECKING:
    import numpy as np

    from app.services.ocr.lifecycle import Deadline

logger = logging.getLogger(__name__)

#: Tesseract's own guidance: an orientation figure under about 2 is not to be trusted.
MIN_ORIENTATION_CONFIDENCE = 2.0
#: How often a running child is asked whether anybody still wants its answer.
POLL_SECONDS = 0.05
LANGUAGE = re.compile(r"[a-z]{3}(?:_[a-z]{2,8})?")
#: A page (3), a block (6), one line (7), one word (8): the modes this service uses.
SEGMENTATION_MODES = frozenset({3, 6, 7, 8})
#: How long the list of installed languages is trusted. Provisioning one is rare and the next
#: request after it should see it, so this is short.
LANGUAGE_CACHE_SECONDS = 30.0
#: The longest side Tesseract accepts: it keeps coordinates in 16 bits and answers anything
#: longer with "Image too large". A limit on the *side*, which no pixel-count limit implies - a
#: page one point wide and 200 inches long is 5 x 60000 pixels.
MAX_IMAGE_SIDE = 32_767


class TesseractEngine:
    name = "tesseract"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._version: str | None = None
        self._languages: tuple[float, frozenset[str]] | None = None
        #: Held while the engine is being asked about itself, so that requests and probes
        #: arriving together with a cold cache start one child process and not one each.
        self._asking = threading.Lock()

    # -- readiness ---------------------------------------------------------------------------

    def _binary(self) -> str | None:
        return shutil.which(self._settings.ocr_tesseract_binary)

    def _tessdata(self) -> list[str]:
        directory = self._settings.ocr_tessdata_dir
        return ["--tessdata-dir", directory] if directory else []

    def version(self) -> str:
        if self._version is not None:
            return self._version

        with self._asking:
            if self._version is None:
                self._version = self._ask_version()

        return self._version

    def _ask_version(self) -> str:
        binary = self._binary()
        if binary:
            try:
                done = subprocess.run(
                    [binary, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    env=self._environment(),
                )
                first = (done.stdout or done.stderr).splitlines()
                match = re.search(r"(\d+\.\d+(?:\.\d+)?\S*)", first[0] if first else "")
                if match:
                    return match.group(1)
            except (OSError, subprocess.SubprocessError):
                pass

        return "unknown"

    def _fresh_languages(self) -> frozenset[str] | None:
        cached = self._languages
        if cached and time.monotonic() - cached[0] < LANGUAGE_CACHE_SECONDS:
            return cached[1]

        return None

    def installed_languages(self) -> frozenset[str]:
        known = self._fresh_languages()
        if known is not None:
            return known

        with self._asking:
            # Whoever held the lock was asking the same question: its answer is this one's.
            known = self._fresh_languages()
            if known is not None:
                return known

            return self._ask_languages()

    def _ask_languages(self) -> frozenset[str]:
        now = time.monotonic()
        binary = self._binary()
        if binary is None:
            raise OcrEngineUnavailableError(
                "The OCR engine is not installed on this server.",
                details={"reason": "engine_not_installed"},
            )

        try:
            done = subprocess.run(
                [binary, "--list-langs", *self._tessdata()],
                capture_output=True,
                text=True,
                timeout=15,
                env=self._environment(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.error("Tesseract could not list its languages: %s", type(exc).__name__)
            raise OcrEngineUnavailableError(
                "The OCR engine could not be started.",
                details={"reason": "engine_failed_to_run"},
            ) from exc

        if done.returncode != 0:
            logger.error("Tesseract --list-langs exited with %d", done.returncode)
            raise OcrEngineUnavailableError(
                "The OCR engine could not be started.",
                details={"reason": "engine_failed_to_run"},
            )

        # The first line is a header naming the directory; what follows is one code a line.
        codes = frozenset(
            line.strip()
            for line in done.stdout.splitlines()[1:]
            if LANGUAGE.fullmatch(line.strip())
        )
        self._languages = (now, codes)

        return codes

    def readiness(self) -> EngineReadiness:
        try:
            installed = self.installed_languages()
        except OcrEngineUnavailableError as exc:
            return EngineReadiness(False, exc.details.get("reason", "engine_failed_to_run"))

        wanted = set(self._settings.ocr_default_languages)
        if not wanted <= installed:
            return EngineReadiness(False, "language_data_missing", tuple(sorted(installed)))

        return EngineReadiness(True, None, tuple(sorted(installed)))

    # -- reading -----------------------------------------------------------------------------

    def recognize(
        self,
        image: np.ndarray,
        languages: tuple[str, ...],
        deadline: Deadline,
        *,
        psm: int = 3,
    ) -> list[RawWord]:
        for code in languages:  # defence in depth: the service has already validated these
            if not LANGUAGE.fullmatch(code):
                raise OcrEngineFailedError("Invalid language code.")
        if psm not in SEGMENTATION_MODES:  # an integer from this list, never text from a caller
            raise OcrEngineFailedError("Invalid segmentation mode.")
        if max(image.shape) > MAX_IMAGE_SIDE:
            raise _too_long()

        command = [
            "-l",
            "+".join(languages),
            "--psm",
            str(psm),
            *self._tessdata(),
            # A parameter and not the `tsv` config: that is a file under `<tessdata>/configs/`,
            # which a directory holding only language data does not have - and Tesseract then
            # answers in plain text without saying so.
            "-c",
            "tessedit_create_tsv=1",
        ]
        code, out, err = self._run(command, _encode(image), deadline)
        if code != 0:
            self._fail(err, code)

        return parse_tsv(out.decode("utf-8", errors="replace"), image.shape[1], image.shape[0])

    def detect_rotation(self, image: np.ndarray, deadline: Deadline) -> RotationEstimate | None:
        if max(image.shape) > MAX_IMAGE_SIDE:
            return None  # the reading that follows says why; this only cannot tell

        command = ["--psm", "0", "-l", "osd", *self._tessdata()]
        code, out, _ = self._run(command, _encode(image), deadline)
        if code != 0:
            return None  # "too few characters" is how a page without text answers

        text = out.decode("utf-8", errors="replace")
        rotate = re.search(r"^Rotate:\s*(\d+)", text, re.M)
        confidence = re.search(r"^Orientation confidence:\s*([\d.]+)", text, re.M)
        if not rotate or not confidence:
            return None

        degrees, figure = int(rotate.group(1)) % 360, float(confidence.group(1))
        if degrees not in (0, 90, 180, 270) or figure < MIN_ORIENTATION_CONFIDENCE:
            return None

        return RotationEstimate(degrees, figure)

    # -- the child process -------------------------------------------------------------------

    def _environment(self) -> dict[str, str]:
        threads = str(self._settings.ocr_engine_threads)

        return {
            "PATH": os.environ.get("PATH", ""),
            "LC_ALL": "C",
            # One OpenMP thread per page by default. Concurrency comes from requests, which
            # the OCR semaphore bounds - not from each page fanning out over every core.
            "OMP_THREAD_LIMIT": threads,
            "OMP_NUM_THREADS": threads,
        }

    def _run(
        self, options: list[str], payload: bytes, deadline: Deadline
    ) -> tuple[int, bytes, bytes]:
        binary = self._binary()
        if binary is None:
            raise OcrEngineUnavailableError(
                "The OCR engine is not installed on this server.",
                details={"reason": "engine_not_installed"},
            )

        # The picture goes in a file of this call's own, in a directory only this process can
        # read, with a name this code chose. It is not piped to stdin: `communicate` writes
        # input only on its first call, so a poll loop that retries it leaves the child
        # waiting for an end-of-input that never comes - which is how this was found.
        with tempfile.TemporaryDirectory(
            prefix="fsa-ocr-page-", dir=self._settings.ocr_temp_dir or None
        ) as directory:
            picture = Path(directory) / "page.png"
            descriptor = os.open(picture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)

            deadline.checkpoint()
            try:
                process = subprocess.Popen(
                    [binary, str(picture), "stdout", *options],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=self._environment(),
                    start_new_session=True,
                )
            except OSError as exc:
                logger.error("Tesseract could not be started: %s", type(exc).__name__)
                raise OcrEngineUnavailableError(
                    "The OCR engine could not be started.",
                    details={"reason": "engine_failed_to_run"},
                ) from exc

            try:
                while True:
                    try:
                        out, err = process.communicate(timeout=POLL_SECONDS)
                        return process.returncode, out, err
                    except subprocess.TimeoutExpired:
                        deadline.checkpoint()  # raises when the client has gone or time is up
            finally:
                # On every way out - an answer, a deadline, a departed client, any error - the
                # child is gone and collected before this returns. No orphan, no zombie.
                if process.poll() is None:
                    process.kill()
                try:
                    process.communicate(timeout=5)
                except (subprocess.TimeoutExpired, ValueError, OSError):
                    process.wait()

    def _fail(self, stderr: bytes, code: int) -> None:
        # What Tesseract says goes to the log as a category, not as text: it can quote what it
        # read, and what it read is somebody's document.
        text = stderr.decode("utf-8", errors="replace")
        if "Failed loading language" in text or "Error opening data file" in text:
            logger.error("Tesseract could not load language data (exit %d)", code)
            self._languages = None
            raise OcrLanguageDataMissingError(
                "Language data for this request is not installed on this server.",
                details={"reason": "language_data_missing"},
            )

        if "Image too large" in text:  # a build with another limit than the one checked above
            raise _too_long()

        logger.error("Tesseract failed (exit %d)", code)
        raise OcrEngineFailedError("The OCR engine could not read this document.")


def _too_long() -> PayloadTooLargeError:
    return PayloadTooLargeError(
        f"A page is longer than {MAX_IMAGE_SIDE} pixels on one side, which is more than the OCR "
        "engine reads.",
        details={"limit": "image_side_pixels", "max": MAX_IMAGE_SIDE},
    )


def _encode(image: np.ndarray) -> bytes:
    import cv2

    ok, buffer = cv2.imencode(".png", image, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise OcrEngineFailedError("The page could not be prepared for the OCR engine.")

    return buffer.tobytes()


def parse_tsv(tsv: str, page_w: int, page_h: int) -> list[RawWord]:
    """Words from Tesseract's TSV, in the order it gave them (which is reading order).

    Only word rows (level 5) with text. Its confidence is 0-100, or -1 for none; it becomes
    0.0-1.0, or None. Boxes that fall outside the picture are clamped, not trusted.
    """
    words: list[RawWord] = []

    for row in tsv.splitlines()[1:]:
        cells = row.split("\t")
        if len(cells) < 12 or cells[0] != "5":
            continue

        text = "".join(ch for ch in cells[11] if ch.isprintable()).strip()
        if not text:
            continue

        try:
            block, paragraph, line = int(cells[2]), int(cells[3]), int(cells[4])
            left, top, width, height = (int(cells[i]) for i in (6, 7, 8, 9))
            figure = float(cells[10])
        except ValueError:
            continue

        confidence = round(figure / 100.0, 4) if 0.0 <= figure <= 100.0 else None
        left, top = max(0, min(left, page_w)), max(0, min(top, page_h))
        width, height = max(0, min(width, page_w - left)), max(0, min(height, page_h - top))
        words.append(RawWord(text, confidence, left, top, width, height, (block, paragraph, line)))

    return words
