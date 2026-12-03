"""Where things live. Binaries are read-only; everything writable goes under `home()`.

Resolution order for the writable home:
  1. `CP_HOME` (tests, advanced use);
  2. portable mode: a `portable.flag` file beside the executable -> `<install>/data-home`;
  3. Windows: `%ProgramData%\\PythonAPIServer` (survives upgrades and uninstall, and is writable
     by the service account without writing under Program Files);
  4. elsewhere (development only): `~/.python-api-server`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DIR_NAME = "PythonAPIServer"


def app_dir() -> Path:
    """Directory holding the shipped binaries (ControlPanel.exe, services/, tools/)."""
    if override := os.environ.get("CP_APP_DIR"):
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def is_portable() -> bool:
    return (app_dir() / "portable.flag").exists()


def home() -> Path:
    if override := os.environ.get("CP_HOME"):
        return Path(override)
    if is_portable():
        return app_dir() / "data-home"
    if sys.platform == "win32":
        base = os.environ.get("PROGRAMDATA") or r"C:\ProgramData"
        return Path(base) / DIR_NAME
    return Path.home() / ".python-api-server"


def config_dir() -> Path:
    return home() / "config"


def secrets_dir() -> Path:
    return config_dir() / "secrets"


def logs_dir() -> Path:
    return home() / "logs"


def runtime_dir() -> Path:
    return home() / "runtime"


def data_dir() -> Path:
    return home() / "data"


def models_dir() -> Path:
    return home() / "models"


def ensure_tree() -> None:
    for directory in (
        config_dir(),
        secrets_dir(),
        logs_dir(),
        runtime_dir(),
        data_dir(),
        models_dir(),
    ):
        directory.mkdir(parents=True, exist_ok=True)
