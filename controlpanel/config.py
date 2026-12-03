"""Service definitions: what the panel manages, validated before anything is applied.

A service is an entry in `config/services.json`. Adding one needs no change to the panel: give it
a `name` and either a `role` (one of the API engine's runtimes) or its own `command`.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from . import paths

ROLES = ("face", "speech", "ocr")
ENVIRONMENTS = ("production", "development")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,31}")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}

#: What the bundled API engine serves. Ports and prefixes are the repository's own defaults
#: (deploy/systemd/*.service, `FSA_API_PREFIX`). Health URLs differ because the OCR runtime's
#: `/health` answers whenever the process is up, while `/ocr/ready` says whether it can read.
BUNDLED = {
    "face": {"port": 8001, "health": "/health", "display": "Face & Liveness API"},
    "speech": {"port": 8002, "health": "/health", "display": "Speech API (STT / TTS)"},
    "ocr": {"port": 8003, "health": "/ocr/ready", "display": "OCR API"},
}


class ConfigError(ValueError):
    """The configuration cannot be applied; `problems` lists every reason, not just the first."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass
class ServiceSpec:
    name: str
    display_name: str = ""
    role: str | None = None  # bundled engine runtime; None when `command` is given
    command: list[str] | None = None  # own executable + args (argument list, never a shell string)
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8001
    workers: int = 1
    environment: str = "production"
    auto_start: bool = False
    auto_restart: bool = True
    restart_delay: float = 5.0
    max_restart_attempts: int = 5
    api_prefix: str = "/api/v1"
    health_path: str = "/health"  # relative to api_prefix; ignored when health_url is set
    health_url: str | None = None
    health_interval: float = 5.0
    startup_timeout: float = 120.0
    shutdown_timeout: float = 30.0
    log_level: str = "INFO"
    working_dir: str | None = None
    model_dir: str | None = None
    gpu_device: str | None = None
    depends_on: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)  # non-secret extra environment
    mode: str = "manual"  # "manual" | "windows-service"

    # -- derived ------------------------------------------------------------------------------
    @property
    def title(self) -> str:
        return self.display_name or self.name

    def effective_health_url(self) -> str:
        if self.health_url:
            return self.health_url
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        host = f"[{host}]" if ":" in host else host
        return f"http://{host}:{self.port}{self.api_prefix}{self.health_path}"

    def base_url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        host = f"[{host}]" if ":" in host else host
        return f"http://{host}:{self.port}{self.api_prefix}"

    def docs_url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}/docs"

    def exposed_to_network(self) -> bool:
        return self.host not in LOOPBACK

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServiceSpec:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError([f"unknown field(s) for service: {', '.join(unknown)}"])
        return cls(**data)


def _is_host(value: str) -> bool:
    if value in LOOPBACK:
        return True
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return bool(re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?", value))


def validate_spec(spec: ServiceSpec) -> list[str]:
    p: list[str] = []
    if not isinstance(spec.name, str) or not NAME_RE.fullmatch(spec.name):
        p.append("name must be 1-32 chars: lowercase letters, digits, '-', starting with a letter")
    if spec.role is None and not spec.command:
        p.append("give either a role or a command")
    if spec.role is not None and spec.role not in ROLES:
        p.append(f"role must be one of {', '.join(ROLES)}")
    if spec.role is not None and spec.command:
        p.append("role and command are mutually exclusive")
    if spec.command is not None and (
        not isinstance(spec.command, list)
        or not spec.command
        or not all(isinstance(c, str) and c for c in spec.command)
    ):
        p.append("command must be a non-empty list of strings (no shell string)")
    if not isinstance(spec.host, str) or not _is_host(spec.host):
        p.append("host is not a valid address")
    if not isinstance(spec.port, int) or isinstance(spec.port, bool) or not 1 <= spec.port <= 65535:
        p.append("port must be 1-65535")
    elif spec.port < 1024:
        p.append("port below 1024 is privileged; choose 1024-65535")
    if not isinstance(spec.workers, int) or not 1 <= spec.workers <= 32:
        p.append("workers must be 1-32")
    if spec.environment not in ENVIRONMENTS:
        p.append(f"environment must be one of {', '.join(ENVIRONMENTS)}")
    if spec.log_level not in LOG_LEVELS:
        p.append(f"log_level must be one of {', '.join(LOG_LEVELS)}")
    for key, low, high in (
        ("restart_delay", 0, 3600),
        ("health_interval", 0.5, 3600),
        ("startup_timeout", 1, 3600),
        ("shutdown_timeout", 1, 3600),
    ):
        value = getattr(spec, key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not low <= value <= high
        ):
            p.append(f"{key} must be a number in {low}..{high}")
    if not isinstance(spec.max_restart_attempts, int) or not 0 <= spec.max_restart_attempts <= 1000:
        p.append("max_restart_attempts must be 0-1000")
    if (
        not spec.api_prefix.startswith("/")
        or spec.api_prefix.endswith("/")
        and spec.api_prefix != "/"
    ):
        p.append("api_prefix must start with '/' and not end with one")
    if spec.health_url is not None and not re.fullmatch(r"https?://[^\s]+", spec.health_url):
        p.append("health_url must be an http(s) URL")
    if spec.gpu_device is not None and not re.fullmatch(r"\d+(,\d+)*", spec.gpu_device):
        p.append("gpu_device must be device indices such as 0 or 0,1")
    if spec.mode not in ("manual", "windows-service"):
        p.append("mode must be manual or windows-service")
    if spec.name in spec.depends_on:
        p.append("a service cannot depend on itself")
    for key, value in spec.env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not isinstance(value, str):
            p.append(f"env entry {key!r} is not a valid NAME=string")
        elif "\x00" in value or "\n" in value:
            p.append(f"env {key} holds a control character")
        elif re.search(r"(?i)(key|secret|password|passwd|token|credential)", key):
            p.append(
                f"env {key} looks like a credential: those live in the restricted secrets file"
            )
    for key in ("working_dir", "model_dir"):
        value = getattr(spec, key)
        if value is not None and (not value or "\x00" in value):
            p.append(f"{key} is not a valid path")
    return p


def validate_all(specs: list[ServiceSpec]) -> list[str]:
    problems: list[str] = []
    names = [s.name for s in specs]
    for name in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"duplicate service name: {name}")
    for spec in specs:
        problems += [f"{spec.name}: {m}" for m in validate_spec(spec)]
    known = set(names)
    for spec in specs:
        for dep in spec.depends_on:
            if dep not in known:
                problems.append(f"{spec.name}: depends on unknown service {dep}")
    seen: dict[tuple[str, int], str] = {}
    for spec in specs:
        key = (spec.host, spec.port)
        if spec.enabled and key in seen:
            problems.append(f"{spec.name}: port {spec.port} is already assigned to {seen[key]}")
        seen.setdefault(key, spec.name)
    if not problems:
        try:
            startup_order(specs)
        except ConfigError as exc:
            problems += exc.problems
    return problems


def startup_order(specs: list[ServiceSpec]) -> list[str]:
    """Names in dependency order (dependencies first); a cycle is a configuration error."""
    by_name = {s.name: s for s in specs}
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            raise ConfigError(["dependency cycle: " + " -> ".join([*trail, name])])
        state[name] = 1
        for dep in by_name[name].depends_on:
            if dep in by_name:
                visit(dep, [*trail, name])
        state[name] = 2
        order.append(name)

    for spec in specs:
        visit(spec.name, [])
    return order


def default_specs() -> list[ServiceSpec]:
    out = []
    for role, meta in BUNDLED.items():
        out.append(
            ServiceSpec(
                name=role,
                display_name=meta["display"],
                role=role,
                port=meta["port"],
                health_path=meta["health"],
                # The OCR engine is a Tesseract child: let it have its own time to say "ready".
                startup_timeout=180.0 if role == "speech" else 120.0,
            )
        )
    return out


def config_path() -> Path:
    return paths.config_dir() / "services.json"


def load(path: Path | None = None) -> list[ServiceSpec]:
    """Read services.json, creating it from the defaults on first run. Invalid file -> ConfigError."""
    path = path or config_path()
    if not path.exists():
        specs = default_specs()
        save(specs, path)
        return specs
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError([f"{path.name} cannot be read: {exc}"]) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("services"), list):
        raise ConfigError([f"{path.name} must be an object with a 'services' list"])
    specs = [ServiceSpec.from_dict(item) for item in raw["services"]]
    if problems := validate_all(specs):
        raise ConfigError(problems)
    return specs


def save(specs: list[ServiceSpec], path: Path | None = None) -> None:
    """Validate, then replace the file atomically: a crash mid-write never leaves half a config."""
    if problems := validate_all(specs):
        raise ConfigError(problems)
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"version": 1, "services": [s.to_dict() for s in specs]}, indent=2)
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=".services-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(body)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
