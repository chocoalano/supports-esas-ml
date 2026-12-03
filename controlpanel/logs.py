"""Log files for the panel's side: rotating writers, tailing with rotation detection, parsing."""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import paths
from .sanitize import Sanitizer

MAX_BYTES = 10 * 1024 * 1024
BACKUPS = 5

#: Per-service log files written by the engine host (`controlpanel.api_host`).
STREAMS = {
    "app": "app.log",
    "error": "error.log",
    "access": "access.log",
    "startup": "startup.log",
    "stderr": "stderr.log",  # raw fd 2: native libraries that bypass Python logging
}

_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARNING|ERROR|CRITICAL|WARN|FATAL)\b")


def service_log_dir(name: str) -> Path:
    directory = paths.logs_dir() / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class SafeRotatingFileHandler(RotatingFileHandler):
    """Rotation that cannot take the service down. On Windows a second process holding the same
    file (a uvicorn worker) makes the rename fail with PermissionError; the log then keeps
    growing past its cap until the next attempt instead of raising inside the request path."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("delay", True)  # open on first write: workers do not all hold it at boot
        super().__init__(*args, **kwargs)

    def doRollover(self) -> None:  # noqa: N802 - logging API name
        try:
            super().doRollover()
        except OSError:
            if self.stream is None:
                self.stream = self._open()


class SanitizingFilter(logging.Filter):
    """Masks credentials in every record before any handler writes it. Referenced by name from the
    dictConfig handed to uvicorn, so each worker process builds its own from the environment."""

    def __init__(self, name: str = "") -> None:
        super().__init__(name)
        import os

        known = [os.environ.get("FSA_CHALLENGE_SECRET", "")]
        for entry in os.environ.get("FSA_API_KEYS", "").split(","):
            known.append(entry.partition(":")[2].strip() if ":" in entry else entry.strip())
        self._sanitizer = Sanitizer(known)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = self._sanitizer.clean(record.getMessage())
            record.args = None
        except Exception:  # noqa: BLE001 - never let masking drop or break a log line
            pass
        return True


def make_rotating(path: Path, level: int = logging.DEBUG) -> RotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = SafeRotatingFileHandler(
        path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8"
    )
    handler.setLevel(level)
    return handler


def parse_level(line: str) -> str:
    match = _LEVEL_RE.search(line[:120])
    if not match:
        return "INFO"
    level = match.group(1)
    return {"WARN": "WARNING", "FATAL": "CRITICAL"}.get(level, level)


@dataclass(frozen=True)
class LogLine:
    service: str
    stream: str
    level: str
    text: str
    ts: float


class Tail:
    """Follows one log file. Survives rotation (size shrink or inode change) and missing files."""

    def __init__(self, service: str, stream: str, path: Path, sanitizer: Sanitizer | None = None):
        self.service, self.stream, self.path = service, stream, path
        self._sanitizer = sanitizer or Sanitizer()
        self._offset: int | None = None
        self._inode: int | None = None
        self._partial = ""

    def seek_to_end(self) -> None:
        try:
            stat = self.path.stat()
            self._offset, self._inode = stat.st_size, stat.st_ino
        except OSError:
            self._offset = None

    def read_last(self, max_lines: int = 200) -> list[LogLine]:
        """The most recent lines already on disk (for when a viewer opens), then follow from the end."""
        lines: deque[str] = deque(maxlen=max_lines)
        try:
            with self.path.open("rb") as handle:
                size = handle.seek(0, 2)
                handle.seek(max(0, size - 256 * 1024))
                for raw in handle.read().decode("utf-8", errors="replace").splitlines():
                    lines.append(raw)
            self.seek_to_end()
        except OSError:
            return []
        return [self._line(t) for t in lines if t.strip()]

    def poll(self) -> list[LogLine]:
        try:
            stat = self.path.stat()
        except OSError:
            self._offset = None
            return []
        if self._offset is None or stat.st_ino != self._inode or stat.st_size < self._offset:
            # the file appeared after we looked, or was rotated/truncated: read it from the start
            self._offset = 0
            self._inode = stat.st_ino
            self._partial = ""
        if stat.st_size == self._offset:
            return []
        try:
            with self.path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read(1024 * 1024)
                self._offset = handle.tell()
        except OSError:
            return []
        text = self._partial + chunk.decode("utf-8", errors="replace")
        *complete, self._partial = text.split("\n")
        return [self._line(t.rstrip("\r")) for t in complete if t.strip()]

    def _line(self, text: str) -> LogLine:
        return LogLine(
            self.service, self.stream, parse_level(text), self._sanitizer.clean(text), time.time()
        )


def export_lines(lines: list[LogLine], destination: Path) -> int:
    """Write what the viewer shows to a file. Lines are already sanitised."""
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for item in lines:
            out.write(f"[{item.service}/{item.stream}] {item.text}\n")
    return len(lines)
