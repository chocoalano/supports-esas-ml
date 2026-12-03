"""`OcrEngine` backed by the Tesseract executable.

A child process rather than a binding, and that is a decision: a process can be stopped. When
the client leaves or the deadline runs out, Tesseract is killed and reaped at once - which
none of the in-process native calls in this service can offer - and a crash in it cannot take
the service down. The cost is a process start per page, measured in `scripts/verify_ocr.py`.

The child leads a session and a process group of its own, and it is the group that is killed:
`FSA_OCR_TESSERACT_BINARY` may be a wrapper script, and what the wrapper started must not
outlive the request either.

The command line is an argument list and never a string: no shell, and nothing from a request
reaches it except language codes that have already been matched against a fixed pattern and an
allow-list. The child gets a small environment of its own - not this process's, which holds
the API keys.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.config import Settings
from app.core.errors import (
    AppError,
    OcrEngineFailedError,
    OcrEngineUnavailableError,
    OcrLanguageDataMissingError,
    PayloadTooLargeError,
)
from app.services.ocr.engine import EngineReadiness
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.types import RawWord, RotationEstimate
from app.services.ocr.workdir import private_directory

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

#: Tesseract's own guidance: an orientation figure under about 2 is not to be trusted.
MIN_ORIENTATION_CONFIDENCE = 2.0
#: How often a running child is asked whether anybody still wants its answer.
POLL_SECONDS = 0.05
#: How long a child that was sent SIGKILL is waited for before the wait is given up.
KILL_WAIT_SECONDS = 5.0
LANGUAGE = re.compile(r"[a-z]{3}(?:_[a-z]{2,8})?")
#: A page (3), a block (6), one line (7), one word (8): the modes this service uses.
SEGMENTATION_MODES = frozenset({3, 6, 7, 8})
#: How long the list of installed languages is trusted. Provisioning one is rare and the next
#: request after it should see it, so this is short.
LANGUAGE_CACHE_SECONDS = 30.0
#: How long one language may take to prove that it loads, and how long that proof is kept when
#: the data file cannot be watched for changes (it is kept for as long as the file is the same
#: file otherwise). A proof that failed is kept only as long as the language list, so that a
#: repair is noticed as soon as a missing language is.
LOAD_PROOF_TIMEOUT = 30.0
LOAD_PROOF_SECONDS = 300.0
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
        #: Where the engine said its language data is, when the settings do not.
        self._data_dir: str | None = None
        #: language -> (what its data file was, when, did it load).
        self._proofs: dict[str, tuple[object, float, bool]] = {}
        self._proving = threading.Lock()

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
        lines = done.stdout.splitlines()
        named = re.search(r'"(.+)"', lines[0]) if lines else None
        self._data_dir = named.group(1) if named else None
        codes = frozenset(
            line.strip() for line in lines[1:] if LANGUAGE.fullmatch(line.strip())
        )
        self._languages = (now, codes)

        return codes

    def readiness(self) -> EngineReadiness:
        """Whether a document could be read now - not whether files with the right names exist.

        `--list-langs` lists file names. A model the service user cannot read (installed mode
        0600 by root) or a file that is not a model is listed all the same, and this said
        "ready" while every request was refused. So each default language is also asked to
        load, once, and again only when its file changes.
        """
        try:
            installed = self.installed_languages()
        except OcrEngineUnavailableError as exc:
            return EngineReadiness(False, exc.details.get("reason", "engine_failed_to_run"))

        listed = tuple(sorted(installed))
        wanted = sorted(set(self._settings.ocr_default_languages))
        if not set(wanted) <= installed:
            return EngineReadiness(False, "language_data_missing", listed)

        for code in wanted:
            if self._unreadable(code):
                return EngineReadiness(False, "language_data_unreadable", listed)
        for code in wanted:
            if problem := self.load_problem(code):
                return EngineReadiness(False, problem, listed)

        return EngineReadiness(True, None, listed, degraded=self._orientation_problem(installed))

    def _orientation_problem(self, installed: frozenset[str]) -> str | None:
        """Without usable `osd` data nothing fails: a sideways page is simply read as it lies.
        Ready, then, but not as configured - and said, because nothing else would say it."""
        if not self._settings.ocr_auto_rotate:
            return None
        if "osd" not in installed:
            return "orientation_data_missing"
        if self._unreadable("osd") or self.load_problem("osd"):
            return "orientation_data_not_loadable"

        return None

    def _data_file(self, code: str) -> Path | None:
        directory = self._settings.ocr_tessdata_dir or self._data_dir

        return Path(directory) / f"{code}.traineddata" if directory else None

    def _unreadable(self, code: str) -> bool:
        """The file is there and this process may not read it. Known without a child process."""
        file = self._data_file(code)

        return file is not None and file.is_file() and not os.access(file, os.R_OK)

    def load_problem(self, code: str) -> str | None:
        """Why `code` cannot be read with, or None. One child process, and then remembered."""
        if not LANGUAGE.fullmatch(code):
            return "language_data_not_loadable"

        file = self._data_file(code)
        try:
            stat = file.stat() if file is not None else None
        except OSError:
            stat = None
        signature = (stat.st_size, stat.st_mtime_ns, stat.st_ino) if stat else None

        with self._proving:
            known = self._proofs.get(code)
            if known is not None and known[0] == signature:
                age = time.monotonic() - known[1]
                kept = signature is not None or age < LOAD_PROOF_SECONDS
                if (known[2] and kept) or (not known[2] and age < LANGUAGE_CACHE_SECONDS):
                    return None if known[2] else "language_data_not_loadable"

            try:
                status, _, err = self._run(
                    ["-l", code, "--psm", "6", *self._tessdata()],
                    _blank_png(),
                    Deadline(LOAD_PROOF_TIMEOUT),
                )
            except OcrEngineUnavailableError as exc:
                return exc.details.get("reason", "engine_failed_to_run")
            except AppError:  # it did not answer in time: that is not a verdict on the data
                return "engine_failed_to_run"

            loaded = status == 0 and not _load_failure(err.decode("utf-8", errors="replace"))
            self._proofs[code] = (signature, time.monotonic(), loaded)

            return None if loaded else "language_data_not_loadable"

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
        directory = private_directory(self._settings.ocr_temp_dir, kind="page-")
        try:
            picture = directory / "page.png"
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
                _end(process)
        finally:
            # The page is somebody's document: gone with the call, however the call ended.
            shutil.rmtree(directory, ignore_errors=True)

    def _fail(self, stderr: bytes, code: int) -> None:
        # What Tesseract says goes to the log as a category, not as text: it can quote what it
        # read, and what it read is somebody's document.
        text = stderr.decode("utf-8", errors="replace")
        if _load_failure(text):
            logger.error("Tesseract could not load language data (exit %d)", code)
            # What a request found out beats what was proved before it.
            self._languages = None
            self._proofs.clear()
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


def _end(process: subprocess.Popen) -> None:
    """Kill what is left of a child and of everything it started, and collect it.

    The whole group, not the one process: the child leads a session of its own, and when the
    configured binary is a wrapper script the engine is the wrapper's child. Killing only the
    wrapper left the engine reading on for nobody - and still holding the pipes, which is what
    a `communicate` after the kill then waited five seconds for.

    The group is signalled only while the child has not been collected. Until then its process
    id - which is the group's - cannot have been given to anything else; afterwards it can.
    """
    if process.poll() is None:
        _kill_group(process)
        try:
            process.wait(timeout=KILL_WAIT_SECONDS)
        except subprocess.TimeoutExpired:  # pragma: no cover - a killed process answers wait
            logger.error("Tesseract (pid %s) did not die after SIGKILL", process.pid)

    # Closed, not drained: nobody wants what a killed child had left to say, and a descendant
    # that slipped out of the group must not be waited for.
    for stream in (process.stdout, process.stderr):
        with contextlib.suppress(OSError, ValueError):
            if stream is not None:
                stream.close()


def _kill_group(process: subprocess.Popen) -> None:
    """SIGKILL the child's process group; on Windows (no groups, no SIGKILL) kill its tree."""
    if sys.platform == "win32":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(  # noqa: S603 - fixed argument list
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                timeout=KILL_WAIT_SECONDS,
                check=False,
            )
        with contextlib.suppress(OSError):
            process.kill()
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


def _load_failure(stderr: str) -> bool:
    """Tesseract's two ways of saying that a language's data could not be used."""
    return "Failed loading language" in stderr or "Error opening data file" in stderr


def _blank_png(width: int = 64, height: int = 32) -> bytes:
    """A small white picture, written by hand: what a language is asked to "read" to prove that
    it loads. Not through OpenCV - the readiness probe must not be what first imports it."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit grayscale
    rows = (b"\x00" + b"\xff" * width) * height

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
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
