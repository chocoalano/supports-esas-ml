#!/usr/bin/env python3
# ruff: noqa: E501
"""Run a piece of the OCR runtime with a record of every network attempt it makes.

Not for production: a verification harness for `scripts/verify_offline.py`. It installs a Python
audit hook (which sees every `socket.connect`, `getaddrinfo`, `sendto` and `urllib` request the
interpreter makes, before the operating system is asked) and then runs one of:

    server   the OCR application under uvicorn, on 127.0.0.1:$FSA_AUDIT_PORT
    worker   the PDF worker (used through FSA_OCR_PDF_WORKER_COMMAND, so the worker is recorded too)
    probe    deliberate attempts to reach the internet, from this process and from a child: the
             negative control that shows the record and the sandbox both work

The hook cannot see network calls made by native code (ONNX Runtime, OpenCV, PDFium, Tesseract):
for those the evidence is the operating-system sandbox the harness runs everything in, which
refuses them. Together they cover Python and native code; neither alone would.
"""

from __future__ import annotations

import json
import os
import sys
import time

LOOPBACK = ("127.", "::1", "localhost", "0.0.0.0")  # noqa: S104 - a name to recognise, not a bind
WATCHED = {
    "socket.bind", "socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.gethostbyaddr", "urllib.Request", "http.client.connect", "http.client.send",
}  # fmt: skip


def _is_external(event: str, args: tuple) -> bool:
    if event == "urllib.Request":
        target = str(args[0])
    elif event == "socket.getaddrinfo" or event in ("socket.gethostbyname", "socket.gethostbyaddr"):
        target = args[0]
    else:
        address = args[1] if len(args) > 1 else None
        if isinstance(address, str):
            return False  # a unix socket path
        target = address[0] if address else None
    if target in (None, b"", ""):
        return False
    text = target.decode() if isinstance(target, bytes) else str(target)

    return not text.startswith(LOOPBACK) and "//127." not in text and "//localhost" not in text


def install(log_path: str) -> None:
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)

    def hook(event: str, args: tuple) -> None:
        if event not in WATCHED:
            return
        try:
            external = _is_external(event, args)
            target = str(args[0] if event in ("socket.getaddrinfo", "urllib.Request") else args[-1])
            line = {"t": round(time.time(), 3), "pid": os.getpid(), "event": event,
                    "target": target[:120], "external": external}  # fmt: skip
            os.write(descriptor, (json.dumps(line) + "\n").encode())
        except Exception:  # noqa: BLE001 - a recorder must never be what breaks the thing it records
            pass

    sys.addaudithook(hook)
    # Proof of coverage: a process that never makes a network call leaves no other trace, and a
    # recorder with nothing in its record is indistinguishable from one that is not running.
    marker = {"t": round(time.time(), 3), "pid": os.getpid(), "event": "hook.installed",
              "target": " ".join(sys.argv[1:2]), "external": False}  # fmt: skip
    os.write(descriptor, (json.dumps(marker) + "\n").encode())


def probe() -> None:
    import socket
    import subprocess

    results = {}

    def attempt(name, action):
        try:
            results[name] = "reached: " + str(action())[:50]
        except Exception as error:  # noqa: BLE001
            results[name] = f"blocked: {type(error).__name__}"

    attempt(
        "tcp 1.1.1.1:443",
        lambda: socket.create_connection(("1.1.1.1", 443), timeout=4).getpeername(),
    )
    attempt("dns example.com", lambda: socket.getaddrinfo("example.com", 80)[0][4])
    attempt(
        "udp 8.8.8.8:53",
        lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("8.8.8.8", 53)),
    )
    import urllib.request

    attempt(
        "urllib https://example.com",
        lambda: urllib.request.urlopen("https://example.com", timeout=4).status,
    )  # noqa: S310
    child = subprocess.run(  # a child process: the sandbox is inherited, the hook is not
        [sys.executable, "-c", "import socket; socket.create_connection(('1.1.1.1', 443), timeout=4); print('reached')"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    results["child process tcp 1.1.1.1:443"] = "reached" if "reached" in child.stdout else "blocked"
    print(json.dumps(results))


MODES = ("server", "worker", "probe")
USAGE = (
    "usage: offline_audit.py {server|worker|probe} [--log FILE] [worker arguments]\n"
    "  server  the application under uvicorn on 127.0.0.1:$FSA_AUDIT_PORT\n"
    "  worker  the PDF worker (through FSA_OCR_PDF_WORKER_COMMAND)\n"
    "  probe   deliberate attempts to reach the internet: the negative control\n"
    "Every network attempt is written to --log FILE, or to $FSA_AUDIT_LOG. A harness for\n"
    "scripts/verify_offline.py and scripts/verify_face_offline.py, not for production."
)


def usage_error(problem: str) -> None:
    """Exit 2, as argparse does for a command line it cannot use."""
    print(f"offline_audit.py: {problem}\n{USAGE}", file=sys.stderr)
    raise SystemExit(2)


def main() -> None:
    if sys.argv[1:2] in (["-h"], ["--help"]):
        print(USAGE)
        return
    if len(sys.argv) < 2 or sys.argv[1] not in MODES:
        problem = "no mode given" if len(sys.argv) < 2 else f"unknown mode {sys.argv[1]!r}"
        usage_error(problem)
    if sys.argv[1] == "server" and not os.environ.get("FSA_AUDIT_PORT", "").isdigit():
        usage_error("server mode needs FSA_AUDIT_PORT, the port to listen on")

    mode, rest = sys.argv[1], sys.argv[2:]
    if rest[:1] == ["--log"]:
        install(rest[1])
        rest = rest[2:]
    elif os.environ.get("FSA_AUDIT_LOG"):
        install(os.environ["FSA_AUDIT_LOG"])

    if mode == "server":
        import uvicorn

        uvicorn.run(
            "app.main:app",
            host="127.0.0.1",
            port=int(os.environ["FSA_AUDIT_PORT"]),
            log_level="warning",
        )
    elif mode == "worker":
        from app.services.ocr.pdf_worker import main as worker_main

        worker_main(rest)
    elif mode == "probe":
        probe()


if __name__ == "__main__":
    main()
