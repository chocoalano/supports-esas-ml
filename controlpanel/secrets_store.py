"""Credentials: generated on this machine, kept in an access-restricted file, never in the
installer, the services.json, the panel's UI or its logs.

Each service has `config/secrets/<name>.env` holding `FSA_API_KEYS=label:key,...` and, for Face,
`FSA_CHALLENGE_SECRET`. The panel shows labels only; a new key is shown once, when generated.
"""

from __future__ import annotations

import contextlib
import getpass
import os
import secrets as _secrets
import subprocess
import sys
from pathlib import Path

from . import paths

CREATE_NO_WINDOW = 0x08000000


def secrets_file(name: str) -> Path:
    return paths.secrets_dir() / f"{name}.env"


def restrict(path: Path) -> None:
    """Owner-only. Windows: drop inherited ACEs, grant the current user, SYSTEM and Administrators
    (the service account is one of them under LocalSystem); POSIX: 0600."""
    if sys.platform != "win32":
        path.chmod(0o600)
        return
    user = os.environ.get("USERNAME") or getpass.getuser()
    result = subprocess.run(  # noqa: S603 - fixed argument list
        [
            "icacls",
            str(path),
            "/inheritance:r",
            "/grant:r",
            f"{user}:(F)",
            "SYSTEM:(F)",
            "*S-1-5-32-544:(F)",
        ],  # fmt: skip
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
        check=False,
    )
    if result.returncode != 0:
        raise OSError("could not restrict access to the secrets file (icacls failed)")


def read(name: str) -> dict[str, str]:
    path = secrets_file(name)
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def write(name: str, values: dict[str, str]) -> None:
    path = secrets_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, value in values.items():
        if "\n" in value or "\r" in value or "\x00" in value:
            raise ValueError(f"{key} holds a control character")
    body = "".join(f"{k}={v}\n" for k, v in sorted(values.items()))
    # Created restricted *before* the secret is written, replaced atomically afterwards.
    tmp = path.with_suffix(".tmp")
    tmp.write_text("", encoding="utf-8")
    try:
        restrict(tmp)
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    restrict(path)


def api_key_labels(name: str) -> list[str]:
    raw = read(name).get("FSA_API_KEYS", "")
    return [entry.partition(":")[0].strip() for entry in raw.split(",") if ":" in entry]


def secret_values(name: str) -> list[str]:
    """Every secret value of a service, so logs can be scrubbed of them by exact match."""
    values = read(name)
    out = [v for k, v in values.items() if k != "FSA_API_KEYS" and v]
    for entry in values.get("FSA_API_KEYS", "").split(","):
        if ":" in entry:
            out.append(entry.partition(":")[2].strip())
        elif entry.strip():
            out.append(entry.strip())
    return out


def _check_label(label: str) -> None:
    if not label or not all(c.isalnum() or c in "-_." for c in label):
        raise ValueError("label may use letters, digits, '-', '_' and '.' only")


def add_api_key(name: str, label: str) -> str:
    """Generate a key for `label`, store it, and return it - the only time it is ever shown."""
    _check_label(label)
    values = read(name)
    entries = [e for e in values.get("FSA_API_KEYS", "").split(",") if e.strip()]
    if label in [e.partition(":")[0] for e in entries]:
        raise ValueError(f"label {label!r} already has a key; remove it first")
    key = _secrets.token_urlsafe(32)
    entries.append(f"{label}:{key}")
    values["FSA_API_KEYS"] = ",".join(entries)
    write(name, values)
    return key


def remove_api_key(name: str, label: str) -> bool:
    values = read(name)
    entries = [e for e in values.get("FSA_API_KEYS", "").split(",") if e.strip()]
    kept = [e for e in entries if e.partition(":")[0] != label]
    if len(kept) == len(entries):
        return False
    values["FSA_API_KEYS"] = ",".join(kept)
    write(name, values)
    return True


def ensure_challenge_secret(name: str) -> None:
    values = read(name)
    if not values.get("FSA_CHALLENGE_SECRET"):
        values["FSA_CHALLENGE_SECRET"] = _secrets.token_urlsafe(48)
        write(name, values)
