"""How a ServiceSpec becomes a command line and an environment. Pure functions: testable anywhere."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from . import paths, secrets_store
from .config import ServiceSpec

_SECRET_NAME = re.compile(r"(?i)(key|secret|password|passwd|token|credential)")
SYSTEM_ENV = ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP", "TMPDIR",
              "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "LANG", "LC_ALL")  # fmt: skip


def engine_command() -> list[str]:
    """argv prefix that starts the API engine host: the bundled exe, or `python -m` in development."""
    if exe := os.environ.get("CP_ENGINE_EXE"):
        return [exe]
    if getattr(sys, "frozen", False):
        candidate = paths.app_dir() / "services" / "api-engine" / "fsa-api.exe"
        return [str(candidate)]
    return [sys.executable, "-m", "controlpanel.api_host"]


def command_for(spec: ServiceSpec) -> list[str]:
    if spec.command:
        return list(spec.command)
    return [*engine_command(), "run", "--service", spec.name]


def secret_env_names(env: dict[str, str]) -> list[str]:
    return [k for k in env if _SECRET_NAME.search(k)]


def working_dir(spec: ServiceSpec) -> Path:
    directory = Path(spec.working_dir) if spec.working_dir else paths.data_dir() / spec.name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def build_env(spec: ServiceSpec, *, base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the engine. Starts from a small allow-list of the system's own variables,
    not the panel's whole environment: nothing the panel inherited leaks into the service."""
    source = base if base is not None else os.environ
    env = {k: source[k] for k in SYSTEM_ENV if k in source}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if not getattr(sys, "frozen", False) and not os.environ.get("CP_ENGINE_EXE"):
        env["PYTHONPATH"] = str(
            paths.app_dir()
        )  # development: `python -m controlpanel...` from the repo
    env["PYTHONUTF8"] = "1"
    env["CP_HOME"] = str(paths.home())
    env["CP_SERVICE_NAME"] = spec.name
    # Models are provisioned beforehand; a request must never reach the network for one.
    env["HF_HUB_OFFLINE"] = "1"
    env["FSA_DEBUG"] = "false"  # debug admits keyless requests: the panel never turns it on
    env["FSA_LOG_LEVEL"] = spec.log_level
    env["FSA_API_PREFIX"] = spec.api_prefix
    env["FSA_ENVIRONMENT"] = spec.environment

    if spec.role:
        env["FSA_RUNTIME_ROLE"] = spec.role
        model_dir = spec.model_dir or str(paths.models_dir() / spec.role)
        if spec.role == "face":
            env["FSA_FACE_MODEL_DIR"] = model_dir
            env["FSA_STT_ENABLED"] = "false"
            env["FSA_TTS_ENABLED"] = "false"
        elif spec.role == "speech":
            env["FSA_STT_MODEL_ROOT"] = model_dir
            env["FSA_STT_ENABLED"] = "true"
            env["FSA_TTS_ENABLED"] = "false"  # Edge TTS is an online Microsoft service: opt-in
        elif spec.role == "ocr":
            env["FSA_OCR_ENABLED"] = "true"
            env["FSA_OCR_TESSDATA_DIR"] = str(Path(model_dir) / "tessdata")
            bundled = paths.app_dir() / "tools" / "tesseract" / "tesseract.exe"
            if bundled.exists():
                env["FSA_OCR_TESSERACT_BINARY"] = str(bundled)
            if sys.platform == "win32":
                # The isolated PDF reader polls pipes with `selectors`, which Windows only
                # supports for sockets. In-process PDFium is the supported mode there.
                env["FSA_OCR_PDF_ISOLATION"] = "off"
            elif getattr(sys, "frozen", False) or os.environ.get("CP_ENGINE_EXE"):
                # The PDF reader is a child process; a frozen app has no `python -m` to start it.
                env["FSA_OCR_PDF_WORKER_COMMAND"] = json.dumps([*engine_command(), "pdf-worker"])
    if spec.gpu_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = spec.gpu_device

    for (
        key,
        value,
    ) in spec.env.items():  # non-secret extras; secret-looking names are refused at save
        env[key] = value
    env.update(secrets_store.read(spec.name))  # credentials last, and only from the restricted file
    return env


def secret_values_for(name: str) -> list[str]:
    return secrets_store.secret_values(name)
