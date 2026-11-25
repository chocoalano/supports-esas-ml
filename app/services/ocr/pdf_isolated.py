"""`PdfFile`'s interface, answered by a worker process.

One worker per open document. The parent writes a question and waits for the answer in short
slices, so that it notices - between any two of them - that the time is up or that the client
has gone, and then it does not ask nicely: it kills the worker's whole process group and
reaps it. A worker that dies or answers in something that is not the protocol is not
believed: the document is reported as one that could not be read (422), the worker is gone,
and the service carries on. A page whose text or picture is larger than the frame this
deployment allows (`FSA_OCR_PDF_MAX_FRAME_MB`) is a size limit and is named as one (413): the
frame is not read, and the worker is gone as well.

This contains a crash or a hang. It does not make PDFium safe, and the worker still runs as the
same user: on Linux put it under the unit's own sandboxing (see deploy/systemd).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

import app
from app.core.config import Settings
from app.core.disconnect import check_abandoned
from app.core.errors import (
    DocumentDecodeError,
    OcrEngineUnavailableError,
    PayloadTooLargeError,
    PdfPasswordProtectedError,
    ProcessingTimeoutError,
)
from app.services.ocr import pdf_wire
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.pdf import NativePage, PageInfo
from app.services.ocr.types import Box

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The JSON line that starts every answer. Small by construction: what can be large - a page's
#: text, a picture - travels in the frame after it, under the configurable limit.
HEADER_LIMIT = 1024 * 1024
#: Questions whose answer is a frame. Only for these is a frame over the limit a document that
#: is too large; a frame after any other answer is not the protocol.
FRAMED = frozenset({"native", "render"})
SLICE_SECONDS = 0.1
#: A worker asked to stop by closing its input gets this long before it is not asked again.
CLOSE_GRACE_SECONDS = 1.0
DEFAULT_COMMAND = [sys.executable, "-m", "app.services.ocr.pdf_worker"]

#: Every variable a library of the worker reads to decide how many threads to start.
THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class IsolatedPdfFile:
    def __init__(self, path: Path, *, settings: Settings, deadline: Deadline) -> None:
        self._path = Path(path)
        self._settings = settings
        self._deadline = deadline
        self._buffer = bytearray()
        self._process: subprocess.Popen | None = None
        self.page_count = 0
        self._max_frame = settings.ocr_pdf_max_frame_mb * 1024 * 1024
        self._spawn()
        try:
            opened = self._call("open", path=str(path))
            self.page_count = self._believed(lambda: pdf_wire.whole(opened["pages"]))
        except BaseException:
            self.close()
            raise

    # -- the process ---------------------------------------------------------------------------

    @property
    def pid(self) -> int:
        return self._process.pid

    def _spawn(self) -> None:
        settings = self._settings
        cpu = (
            settings.ocr_pdf_worker_cpu_seconds
            or int(settings.ocr_processing_deadline_seconds) + 30
        )
        root = str(Path(app.__file__).resolve().parent.parent)
        # Its own small environment: none of our keys, secrets or settings.
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LC_ALL": "C",
            "PYTHONPATH": root,
            "PYTHONDONTWRITEBYTECODE": "1",
            # A child with an environment of its own gets none of this process's settings, so the
            # thread limit has to be handed over: numpy's BLAS and friends would otherwise start
            # one thread per core in a process that should be using one.
            **dict.fromkeys(THREAD_LIMIT_VARIABLES, str(settings.ocr_engine_threads)),
        }
        command = [
            *(settings.ocr_pdf_worker_command or DEFAULT_COMMAND),
            "--cpu-seconds", str(cpu),
            "--memory-mb", str(settings.ocr_pdf_worker_memory_mb),
        ]  # fmt: skip
        try:
            self._process = subprocess.Popen(  # noqa: S603 - an argument list, no shell
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=str(self._path.resolve().parent),  # the request's own private directory
                env=env,
                start_new_session=True,  # its own group: what is killed is this and its children
                close_fds=True,
                bufsize=0,
            )
        except OSError as exc:
            # No more processes under the unit's task limit, no memory, no descriptors - or a
            # command that is not there. This server's condition, not the document's: a 503
            # like the engine's own, not an OSError that leaves as a 500.
            logger.error("ocr.pdf worker could not be started: %s", type(exc).__name__)
            raise OcrEngineUnavailableError(
                "The PDF reader could not be started.",
                details={"reason": "pdf_reader_failed_to_start"},
            ) from exc
        os.set_blocking(self._process.stdout.fileno(), False)
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._process.stdout, selectors.EVENT_READ)

    def _kill(self) -> None:
        process = self._process
        # Only while it has not been collected. Until then its process id - which is its
        # group's - cannot have been given to anything else; once `poll` or `wait` has taken its
        # exit status the system is free to reuse it, and a signal sent to "the group" could
        # reach a stranger. A worker that has been collected is already gone.
        if process is None or process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - a killed process answers wait
            logger.error("ocr.pdf worker %s did not die after SIGKILL", process.pid)

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.write(b'{"op": "close"}\n')
                    process.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                try:
                    process.wait(timeout=CLOSE_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    self._process = process
                    self._kill()
                    self._process = None
            for stream in (process.stdin, process.stdout):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass
            with contextlib.suppress(Exception):  # a selector that will not close: nothing to do
                self._selector.close()

    def __enter__(self) -> IsolatedPdfFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- one question, one answer --------------------------------------------------------------

    def _fail(self, reason: str) -> DocumentDecodeError:
        self._kill()
        return DocumentDecodeError("The PDF could not be read.", details={"reason": reason})

    def _wait(self) -> None:
        """Until something can be read - or the time is up, the client is gone, or it died."""
        while True:
            remaining = self._deadline.remaining()
            if remaining <= 0:
                self._kill()
                raise ProcessingTimeoutError(
                    "The document took longer to read than this service allows.",
                    details={"deadline_seconds": self._deadline.seconds},
                )
            try:
                check_abandoned()
            except BaseException:
                self._kill()
                raise
            if self._selector.select(timeout=min(SLICE_SECONDS, remaining)):
                return

    def _read(self, until_newline: bool, count: int = 0) -> bytes:
        while True:
            if until_newline:
                at = self._buffer.find(b"\n")
                if at >= 0:
                    line = bytes(self._buffer[:at])
                    del self._buffer[: at + 1]
                    return line
                if len(self._buffer) > HEADER_LIMIT:
                    raise self._fail("pdf_worker_protocol")
            elif len(self._buffer) >= count:
                data = bytes(self._buffer[:count])
                del self._buffer[:count]
                return data

            self._wait()
            try:
                chunk = os.read(self._process.stdout.fileno(), 1 << 20)
            except BlockingIOError:
                continue
            if not chunk:  # the worker is gone mid-answer
                code = self._process.poll()
                logger.warning(
                    "ocr.pdf worker ended unexpectedly (exit %s)", code if code is not None else "?"
                )
                raise self._fail("pdf_parser_failed")
            self._buffer += chunk

    def _exchange(self, op: str, **fields: Any) -> tuple[dict[str, Any], bytes]:
        process = self._process
        if process is None or process.poll() is not None:
            raise self._fail("pdf_parser_failed")

        payload = json.dumps({"op": op, **fields}).encode() + b"\n"
        try:
            process.stdin.write(payload)
        except (BrokenPipeError, OSError):
            raise self._fail("pdf_parser_failed") from None

        try:
            head = json.loads(self._read(True))
            size = int(head["binary"])
            if not isinstance(head, dict) or size < 0:
                raise ValueError("frame")
            if size > self._max_frame and op not in FRAMED:
                raise ValueError("frame")
        except (ValueError, KeyError, TypeError):
            raise self._fail("pdf_worker_protocol") from None

        if size > self._max_frame:
            # Not read: the limit is on what this process will hold. The worker is in the
            # middle of writing it and is not asked to stop nicely.
            self._kill()
            raise PayloadTooLargeError(
                "A page of this PDF holds more text or pixels than this service takes from its "
                "PDF reader in one piece.",
                details={
                    "limit": "pdf_frame_bytes",
                    "max": self._max_frame,
                    "page": int(fields.get("index", 0)) + 1,
                },
            )

        binary = self._read(False, size) if size else b""
        if head.get("ok") is not True:
            self._raise(head.get("error"))
        if not isinstance(head.get("result"), dict):
            raise self._fail("pdf_worker_protocol")

        return head["result"], binary

    def _believed(self, read: Callable[[], T]) -> T:
        """What `read` makes of the worker's answer - or the worker is not believed.

        JSON that parses is not yet an answer. A count that is text, a width that is infinite,
        a line without its text: each used to leave as a KeyError, ValueError or OverflowError
        and reach the caller as a 500. They are what a parser that was taken over would write,
        and they are answered like any other breach of the protocol: the worker is killed and
        the document is one that could not be read.
        """
        try:
            return read()
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError):
            raise self._fail("pdf_worker_protocol") from None

    def _raise(self, error: Any) -> None:
        if error == "password":
            raise PdfPasswordProtectedError("The PDF is password protected and cannot be read.")
        if error == "unavailable":
            raise OcrEngineUnavailableError(
                "The PDF reader is not installed on this server.",
                details={"reason": "pdf_reader_not_installed"},
            )
        if error == "decode":
            raise DocumentDecodeError("The PDF could not be read.")

        raise self._fail("pdf_parser_failed")

    def _call(self, op: str, **fields: Any) -> dict[str, Any]:
        return self._exchange(op, **fields)[0]

    # -- what PdfFile answers --------------------------------------------------------------------

    def info(self, index: int) -> PageInfo:
        raw = self._call("info", index=index)

        return self._believed(
            lambda: PageInfo(
                pdf_wire.number(raw["width_pt"], low=0.0),
                pdf_wire.number(raw["height_pt"], low=0.0),
                pdf_wire.number(raw["image_coverage"], low=0.0, high=1.0),
            )
        )

    def native(self, index: int, *, with_words: bool) -> NativePage:
        _, data = self._exchange("native", index=index, words=with_words)

        def read() -> NativePage:
            raw = json.loads(data)
            if not isinstance(raw["lines"], list) or not isinstance(raw["boxes"], bool):
                raise TypeError("not a page")

            return NativePage(
                lines=[pdf_wire.line_from(line) for line in raw["lines"]],
                visible_chars=pdf_wire.whole(raw["visible"]),
                boxes_available=raw["boxes"],
            )

        return self._believed(read)

    def render_gray(
        self, index: int, dpi: int, *, white_out: list[Box] | None = None
    ) -> np.ndarray:
        boxes = [pdf_wire.box_to(b) for b in white_out or []]
        raw, data = self._exchange("render", index=index, dpi=dpi, white_out=boxes)

        def read() -> np.ndarray:
            shape = raw["shape"]
            if not isinstance(shape, list) or len(shape) != 2:
                raise ValueError("not a shape")
            height, width = (pdf_wire.whole(v) for v in shape)
            if height * width != len(data):
                raise ValueError("the picture is not the size it says")

            return np.frombuffer(data, dtype=np.uint8).reshape(height, width).copy()

        return self._believed(read)


_ = time  # the module's clock is the Deadline's; kept importable for tests that patch it
