"""Where OCR writes: one directory under the configured temporary directory, per request and per
page handed to the engine.

Kept in one place because both the service and the engine make such directories, and both must
answer the same way when they cannot: a temporary directory that is missing, is a file, or was
made read-only by the unit's sandbox is this server's fault, said as a 503 with a reason - not an
`OSError` that reaches the caller as a plain-text 500 while the readiness probe says "ready".
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from pathlib import Path

from app.core.errors import OcrEngineUnavailableError

logger = logging.getLogger(__name__)

#: Every directory this service makes starts with this, which is also how the sweep at boot
#: recognises what a killed process left behind.
PREFIX = "fsa-ocr-"


def private_directory(directory: str | None, *, kind: str = "") -> Path:
    """A new directory only this user can enter, under `directory` (None: the system's).

    Raises `OcrEngineUnavailableError` (`temp_dir_unusable`) when it cannot be made. The path is
    logged and never returned to a caller.
    """
    try:
        return Path(tempfile.mkdtemp(prefix=f"{PREFIX}{kind}", dir=directory or None))
    except OSError as exc:
        logger.error(
            "The OCR temporary directory cannot be used (%s: %s). Check FSA_OCR_TEMP_DIR and, "
            "under systemd, ReadWritePaths.",
            type(exc).__name__,
            directory or tempfile.gettempdir(),
        )
        raise OcrEngineUnavailableError(
            "The OCR working directory cannot be used on this server.",
            details={"reason": "temp_dir_unusable"},
        ) from exc


def workdir_problem(directory: str | None) -> str | None:
    """`temp_dir_unusable` when a request could not make its working directory, else None.

    Found out by making one and removing it: permission bits do not say what a read-only mount
    or a sandbox will refuse, and the two system calls are what a request would do first anyway.
    """
    try:
        probe = private_directory(directory, kind="probe-")
    except OcrEngineUnavailableError:
        return "temp_dir_unusable"

    with contextlib.suppress(OSError):  # made but not removable: the boot sweep knows the prefix
        os.rmdir(probe)

    return None
