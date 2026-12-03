"""Port detection and HTTP health checks. Standard library only."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import psutil


def port_free(host: str, port: int) -> bool:
    """True when nothing listens on host:port. Connect-based, so it needs no bind privilege."""
    probe = "127.0.0.1" if host in ("0.0.0.0", "") else ("::1" if host == "::" else host)
    family = socket.AF_INET6 if ":" in probe else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((probe, port)) != 0


def port_owner(port: int) -> tuple[int, str] | None:
    """(pid, process name) of whoever listens on `port`, when the OS lets us see it."""
    try:
        for conn in psutil.net_connections(kind="inet"):
            if (
                conn.status == psutil.CONN_LISTEN
                and conn.laddr
                and conn.laddr.port == port
                and conn.pid
            ):
                try:
                    return conn.pid, psutil.Process(conn.pid).name()
                except psutil.Error:
                    return conn.pid, "?"
    except (psutil.AccessDenied, OSError):
        return None
    return None


@dataclass
class HealthResult:
    ok: bool
    status: int | None
    ms: float
    detail: str
    body: dict[str, Any] | None = None


def http_get(
    url: str, *, timeout: float = 3.0, headers: dict[str, str] | None = None, method: str = "GET"
) -> HealthResult:
    data = b"{}" if method == "POST" else None
    hdrs = {"Content-Type": "application/json", **(headers or {})} if data else (headers or {})
    request = urllib.request.Request(url, data=data, headers=hdrs, method=method)  # noqa: S310
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read(65536)
            status = response.status
    except urllib.error.HTTPError as exc:
        raw, status = exc.read(65536), exc.code
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        ms = (time.perf_counter() - started) * 1000
        return HealthResult(False, None, ms, type(getattr(exc, "reason", exc)).__name__)
    ms = (time.perf_counter() - started) * 1000
    body = None
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        body = parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    return HealthResult(200 <= status < 300, status, ms, f"HTTP {status}", body)


def check_health(url: str, timeout: float = 3.0) -> HealthResult:
    """Healthy means the API answered 2xx - not merely that a process exists."""
    return http_get(url, timeout=timeout)


#: A guarded route per runtime, probed *without* a key to confirm authentication is on.
AUTH_PROBE = {
    "face": ("POST", "/liveness/challenge"),  # the Face runtime has no guarded GET route
    "speech": ("GET", "/speech/capabilities"),
    "ocr": ("GET", "/ocr/extract-fields/capabilities"),
}


def auth_probe(base_url: str, role: str | None) -> tuple[str, str]:
    """(level, message). 401 = enforced; 503 = no keys configured (still closed); 2xx = OPEN."""
    probe = AUTH_PROBE.get(role or "")
    if not probe:
        return "info", "no authenticated route is known for this service"
    method, path = probe
    result = http_get(base_url + path, timeout=3.0, method=method)
    if result.status == 401:
        return "ok", "authentication is enforced (401 without a key)"
    if result.status == 503:
        return "warn", "no API key is configured: the service refuses every request (503)"
    if result.status in (405, 422):
        return "warn", f"route answered {result.status} before authentication; check guard"
    if result.ok:
        return "error", "the route answered WITHOUT a key: authentication is off"
    return "info", result.detail
