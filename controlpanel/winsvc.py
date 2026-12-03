"""Windows Service mode through WinSW (https://github.com/winsw/winsw).

One Windows service per API service, named `PythonAPIServer-<name>`. The service runs the very
same host executable the panel runs in manual mode, so behaviour is identical; only the owner
differs. The shared instance lock (`procs.InstanceLock`) is what guarantees the two modes never
run the same service at once.

Safety rules: only services this module generated (name prefix + our marker in the XML) are ever
changed - another application's service is never touched - and elevation is requested for the one
operation that needs it, not for the panel.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from . import launch, paths
from .config import ServiceSpec

PREFIX = "PythonAPIServer-"
MARKER = "<!-- managed-by: python-api-server-control-panel -->"
CREATE_NO_WINDOW = 0x08000000


def service_id(name: str) -> str:
    return PREFIX + name


def winsw_dir() -> Path:
    return paths.runtime_dir() / "winsw"


def winsw_source() -> Path:
    return paths.app_dir() / "tools" / "winsw" / "WinSW-x64.exe"


def render_xml(spec: ServiceSpec) -> str:
    """The WinSW definition. Pure: no secrets in it (the host reads them from the restricted
    secrets file), no shell strings (executable and arguments are separate)."""
    host = launch.engine_command()
    if len(host) != 1:
        raise RuntimeError("Windows Service mode needs the packaged engine executable")
    log_dir = paths.logs_dir() / spec.name / "winsw"
    delay = max(int(spec.restart_delay), 1)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        MARKER,
        "<service>",
        f"  <id>{escape(service_id(spec.name))}</id>",
        f"  <name>Python API Server - {escape(spec.title)}</name>",
        f"  <description>{escape(spec.title)} (managed by the Python API Server control panel)</description>",
        f"  <executable>{escape(host[0])}</executable>",
        f"  <arguments>run --service {escape(spec.name)}</arguments>",
        f"  <stopexecutable>{escape(host[0])}</stopexecutable>",
        f"  <stoparguments>stop --service {escape(spec.name)} --timeout {int(spec.shutdown_timeout)}"
        "</stoparguments>",
        f"  <stoptimeout>{int(spec.shutdown_timeout) + 10} sec</stoptimeout>",
        '  <env name="CP_MODE" value="windows-service"/>',
        f'  <env name="CP_HOME" value="{escape(str(paths.home()))}"/>',
        f"  <workingdirectory>{escape(str(launch.working_dir(spec)))}</workingdirectory>",
        f"  <startmode>{'Automatic' if spec.auto_start else 'Manual'}</startmode>",
    ]
    if spec.auto_restart:
        for _ in range(min(spec.max_restart_attempts or 1, 10)):
            lines.append(f'  <onfailure action="restart" delay="{delay} sec"/>')
        lines.append("  <resetfailure>1 hour</resetfailure>")
    else:
        lines.append('  <onfailure action="none"/>')
    lines += [
        f"  <logpath>{escape(str(log_dir))}</logpath>",
        '  <log mode="roll-by-size"><sizeThreshold>10240</sizeThreshold><keepFiles>5</keepFiles></log>',
        "</service>",
    ]
    return "\n".join(lines) + "\n"


@dataclass
class ServiceInfo:
    installed: bool
    state: str  # running | stopped | start_pending | ... | not installed | unsupported


def is_admin() -> bool:
    if sys.platform != "win32":
        return os.geteuid() == 0
    with contextlib.suppress(Exception):
        return bool(ctypes.windll.shell32.IsUserAnAdmin())  # type: ignore[attr-defined]
    return False


def query(name: str) -> ServiceInfo:
    if sys.platform != "win32":
        return ServiceInfo(False, "unsupported")
    import psutil

    try:
        svc = psutil.win_service_get(service_id(name))
        return ServiceInfo(True, svc.status())
    except Exception:  # noqa: BLE001 - psutil raises NoSuchProcess for an unknown service
        return ServiceInfo(False, "not installed")


class WinServiceError(RuntimeError):
    pass


def _wrapper(name: str) -> tuple[Path, Path]:
    return winsw_dir() / f"{service_id(name)}.exe", winsw_dir() / f"{service_id(name)}.xml"


def _owns(name: str) -> bool:
    _, xml = _wrapper(name)
    try:
        return MARKER in xml.read_text(encoding="utf-8")
    except OSError:
        return False


def _run_wrapper(exe: Path, command: str, elevate: bool) -> int:
    if sys.platform != "win32":
        raise WinServiceError("Windows Service mode is only available on Windows")
    if elevate and not is_admin():
        # One UAC prompt for this one command; the panel itself keeps running unelevated.
        result = ctypes.windll.shell32.ShellExecuteW(  # type: ignore[attr-defined]
            None, "runas", str(exe), command, None, 0
        )
        if result <= 32:
            raise WinServiceError("administrator permission was not granted")
        return 0
    done = subprocess.run(  # noqa: S603 - fixed wrapper path + fixed verb
        [str(exe), command], capture_output=True, creationflags=CREATE_NO_WINDOW, check=False
    )
    if done.returncode != 0:
        raise WinServiceError((done.stdout + done.stderr).decode("utf-8", "replace")[-400:])
    return done.returncode


def install(spec: ServiceSpec) -> None:
    if not winsw_source().exists():
        raise WinServiceError("WinSW is not bundled (tools/winsw/WinSW-x64.exe is missing)")
    existing = query(spec.name)
    exe, xml = _wrapper(spec.name)
    if existing.installed and not _owns(spec.name):
        raise WinServiceError(f"a service named {service_id(spec.name)} exists and is not ours")
    winsw_dir().mkdir(parents=True, exist_ok=True)
    shutil.copyfile(winsw_source(), exe)
    xml.write_text(render_xml(spec), encoding="utf-8")
    if not existing.installed:
        _run_wrapper(exe, "install", elevate=True)


def uninstall(name: str) -> None:
    if not query(name).installed:
        return
    if not _owns(name):
        raise WinServiceError("refusing to remove a service this panel did not install")
    exe, _ = _wrapper(name)
    _run_wrapper(exe, "stop", elevate=True)
    _run_wrapper(exe, "uninstall", elevate=True)


def control(name: str, verb: str) -> None:
    if verb not in ("start", "stop", "restart"):
        raise ValueError(verb)
    if not _owns(name):
        raise WinServiceError("this service was not installed by the panel")
    _run_wrapper(_wrapper(name)[0], verb, elevate=True)
