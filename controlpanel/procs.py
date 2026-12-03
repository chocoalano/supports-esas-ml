"""Process ownership, instance locking and the stop-request channel.

The panel only ever signals or kills a process it can prove it started: the recorded pid must
still have the recorded creation time. A recycled pid fails that test, so another program that
happens to hold an old pid of ours is never touched.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import psutil

from . import paths

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200


def state_file(name: str) -> Path:
    return paths.runtime_dir() / f"{name}.state.json"


def stop_file(name: str) -> Path:
    return paths.runtime_dir() / f"{name}.stop"


def lock_file(name: str) -> Path:
    return paths.runtime_dir() / f"{name}.lock"


@dataclass(frozen=True)
class Owned:
    pid: int
    create_time: float
    started_at: float
    mode: str


def write_state(name: str, proc: psutil.Process, mode: str) -> None:
    state_file(name).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": proc.pid,
        "create_time": proc.create_time(),
        "started_at": time.time(),
        "mode": mode,
    }
    tmp = state_file(name).with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, state_file(name))


def clear_state(name: str) -> None:
    with contextlib.suppress(OSError):
        state_file(name).unlink()


def read_owned(name: str) -> tuple[Owned, psutil.Process] | None:
    """The live process recorded for `name`, or None when it is gone or its pid was recycled."""
    try:
        data = json.loads(state_file(name).read_text(encoding="utf-8"))
        owned = Owned(
            int(data["pid"]),
            float(data["create_time"]),
            float(data["started_at"]),
            str(data["mode"]),
        )
        proc = psutil.Process(owned.pid)
        if abs(proc.create_time() - owned.create_time) > 1.0:
            return None
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        return owned, proc
    except (OSError, ValueError, KeyError, psutil.Error):
        return None


def request_stop(name: str) -> None:
    stop_file(name).parent.mkdir(parents=True, exist_ok=True)
    stop_file(name).write_text(str(time.time()), encoding="utf-8")


def stop_requested(name: str) -> bool:
    return stop_file(name).exists()


def clear_stop(name: str) -> None:
    with contextlib.suppress(OSError):
        stop_file(name).unlink()


def tree(proc: psutil.Process) -> list[psutil.Process]:
    with contextlib.suppress(psutil.Error):
        return [proc, *proc.children(recursive=True)]
    return [proc]


def kill_tree(proc: psutil.Process, grace: float = 3.0) -> None:
    """Terminate then kill `proc` and everything under it. Callers establish ownership first."""
    members = tree(proc)
    for member in members:
        with contextlib.suppress(psutil.Error):
            member.terminate()
    _, alive = psutil.wait_procs(members, timeout=grace)
    for member in alive:
        with contextlib.suppress(psutil.Error):
            member.kill()
    psutil.wait_procs(alive, timeout=grace)


def spawn_flags() -> dict:
    if sys.platform == "win32":
        # No console window; its own group so a Ctrl+C aimed at the panel never reaches it.
        return {"creationflags": CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


class InstanceLock:
    """Exclusive, OS-held lock per service name: whichever of manual mode or the Windows service
    starts first holds it, so the same service can never run twice. Released by the OS if the
    holder dies, so a crash never leaves a stale lock."""

    def __init__(self, name: str) -> None:
        self.path = lock_file(name)
        self._handle: IO[bytes] | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")  # noqa: SIM115 - held for the process lifetime
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle is not None:
            with contextlib.suppress(OSError):
                self._handle.close()
            self._handle = None


def lock_held(name: str) -> bool:
    """Whether some process currently holds the instance lock for `name`."""
    probe = InstanceLock(name)
    if probe.acquire():
        probe.release()
        return False
    return True
