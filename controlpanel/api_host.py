"""The process the panel (or a Windows service) actually runs: one API runtime under uvicorn.

    fsa-api run --service <name>      serve the service defined in services.json
    fsa-api pdf-worker <args>         the OCR engine's PDF child (a frozen app has no `python -m`)
    fsa-api version

Only this module imports the API engine, and only inside `serve`, so the panel itself stays light.
It owns what must be true no matter who started it: one instance per service (an OS file lock),
logs that rotate and are scrubbed of credentials, and a stop-request file so it can be asked to
shut down gracefully - Windows has no SIGTERM to send to a process without a console.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Any

import psutil

from controlpanel import __version__, config, launch, logs, netcheck, paths, procs
from controlpanel.sanitize import Sanitizer

EXIT_OK, EXIT_CONFIG, EXIT_RUNNING, EXIT_PORT = 0, 2, 3, 4
_startup = logging.getLogger("controlpanel.startup")


def log_config(name: str, level: str) -> dict[str, Any]:
    """dictConfig for uvicorn: handed over as data so every worker process re-applies it."""
    directory = logs.service_log_dir(name)

    def handler(stream: str, lvl: str = "DEBUG") -> dict[str, Any]:
        return {
            "class": "controlpanel.logs.SafeRotatingFileHandler",
            "filename": str(directory / logs.STREAMS[stream]),
            "maxBytes": logs.MAX_BYTES,
            "backupCount": logs.BACKUPS,
            "encoding": "utf-8",
            "level": lvl,
            "formatter": "plain",
            "filters": ["scrub"],
        }

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {"scrub": {"()": "controlpanel.logs.SanitizingFilter"}},
        "formatters": {
            "plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"},
            "access": {"format": "%(asctime)s %(message)s"},
        },
        "handlers": {
            "app": handler("app"),
            "error": handler("error", "ERROR"),
            "access": {**handler("access"), "formatter": "access"},
            "startup": handler("startup"),
        },
        "loggers": {
            "uvicorn": {"handlers": ["app"], "level": level, "propagate": False},
            "uvicorn.error": {"handlers": ["app", "error"], "level": level, "propagate": False},
            "uvicorn.access": {"handlers": ["access"], "level": "INFO", "propagate": False},
            "controlpanel.startup": {"handlers": ["startup"], "level": "DEBUG", "propagate": False},
        },
        "root": {"handlers": ["app", "error"], "level": level},
    }


def _pump_output(read_fd: int, name: str, sanitizer: Sanitizer) -> None:
    """Everything written to fd 1/2 - native libraries included - into a capped, scrubbed file."""
    handler = logs.make_rotating(logs.service_log_dir(name) / logs.STREAMS["stderr"])
    handler.setFormatter(logging.Formatter("%(message)s"))
    with os.fdopen(read_fd, "rb", buffering=0) as pipe:
        buffer = b""
        while chunk := pipe.read(8192):
            buffer += chunk
            *lines, buffer = buffer.split(b"\n")
            for raw in lines:
                text = sanitizer.clean(raw.decode("utf-8", errors="replace").rstrip("\r"))
                if text.strip():
                    handler.handle(
                        logging.LogRecord("stderr", logging.INFO, "", 0, text, None, None)
                    )


def _capture_fds(name: str, sanitizer: Sanitizer) -> None:
    read_fd, write_fd = os.pipe()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            if stream is not None:
                stream.flush()
    os.dup2(write_fd, 1)
    os.dup2(write_fd, 2)
    os.close(write_fd)
    threading.Thread(
        target=_pump_output, args=(read_fd, name, sanitizer), name="stderr-pump", daemon=True
    ).start()
    if sys.stdout is None or sys.stderr is None:  # windowed build: Python has no console streams
        sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115


def _watch_stop(name: str) -> None:
    """Ask uvicorn to shut down gracefully when the stop-request file appears."""
    while True:
        time.sleep(0.5)
        if procs.stop_requested(name):
            _startup.info("stop requested: shutting down gracefully")
            signal.raise_signal(signal.SIGTERM)
            return


def serve(name: str) -> int:
    paths.ensure_tree()
    try:
        specs = {s.name: s for s in config.load()}
        if name not in specs:
            raise config.ConfigError([f"no service named {name!r} in services.json"])
        spec = specs[name]
        if problems := config.validate_spec(spec):
            raise config.ConfigError(problems)
    except config.ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    lock = procs.InstanceLock(name)
    if not lock.acquire():
        print(f"service {name!r} is already running (manual or Windows service)", file=sys.stderr)
        return EXIT_RUNNING
    mode = os.environ.get("CP_MODE", "manual")
    try:
        sanitizer = Sanitizer(launch.secret_values_for(name))
        os.environ.update(launch.build_env(spec))
        os.chdir(launch.working_dir(spec))
        import logging.config

        cfg = log_config(name, spec.log_level)
        logging.config.dictConfig(cfg)
        _capture_fds(name, sanitizer)
        _startup.info("starting %s v%s role=%s mode=%s", name, __version__, spec.role, mode)
        if not netcheck.port_free(spec.host, spec.port):
            owner = netcheck.port_owner(spec.port)
            _startup.error("port %s:%s is in use by %s", spec.host, spec.port, owner or "unknown")
            return EXIT_PORT
        procs.clear_stop(name)
        procs.write_state(name, psutil.Process(os.getpid()), mode)
        threading.Thread(target=_watch_stop, args=(name,), name="stop-watch", daemon=True).start()

        import uvicorn

        _startup.info("importing the API engine (models load lazily)")
        uvicorn.run(
            "app.main:app",
            host=spec.host,
            port=spec.port,
            workers=spec.workers,
            log_config=cfg,
            log_level=spec.log_level.lower(),
            access_log=True,
            timeout_graceful_shutdown=int(max(1, spec.shutdown_timeout - 2)),
        )
        _startup.info("stopped")
        return EXIT_OK
    except Exception:
        _startup.exception("the service failed to start")
        return 1
    finally:
        procs.clear_state(name)
        procs.clear_stop(name)
        lock.release()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "pdf-worker":  # forwarded verbatim; the worker has its own parser
        from app.services.ocr import pdf_worker

        pdf_worker.main(argv[1:])
        return EXIT_OK
    parser = argparse.ArgumentParser(prog="fsa-api")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--service", required=True)
    stop = sub.add_parser("stop", help="ask a running service to stop and wait for it (WinSW)")
    stop.add_argument("--service", required=True)
    stop.add_argument("--timeout", type=float, default=30.0)
    sub.add_parser("version")
    args = parser.parse_args(argv)
    if args.command == "version":
        print(json.dumps({"host": __version__, "python": sys.version.split()[0]}))
        return EXIT_OK
    if args.command == "stop":
        return stop_service(args.service, args.timeout)
    return serve(args.service)


def stop_service(name: str, timeout: float) -> int:
    """Used as WinSW's stop command: the host exits cleanly on its own once asked."""
    owned = procs.read_owned(name)
    if owned is None:
        return EXIT_OK
    procs.request_stop(name)
    try:
        owned[1].wait(timeout=timeout)
    except psutil.TimeoutExpired:
        procs.kill_tree(owned[1])
    return EXIT_OK


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        import multiprocessing

        multiprocessing.freeze_support()  # uvicorn workers re-enter the exe on Windows
    sys.exit(main())
