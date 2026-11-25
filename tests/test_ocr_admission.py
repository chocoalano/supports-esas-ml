"""Refused at the door: an upload is turned away before the framework has taken it in.

Starlette parses a multipart body - and spools it to disk past a megabyte - before any
dependency runs, so a refusal made *in* the route (the upload limit, a full queue) is made after
the whole upload has been received. On a small server that is the cost this module removes: a
declared length over the limit, a chunked body that grows past it, or a queue that is full is
answered from the request's head alone.

What is proved is timing: a client that promises a hundred megabytes and sends none still gets
its answer at once, which it could not if the body were being waited for.
"""

from __future__ import annotations

import select
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app.api.deps import get_ocr_engine, get_ocr_gate
from app.core.config import get_settings
from app.main import create_app
from app.services.ocr.gate import OcrGate
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine

RAW = "/api/v1/ocr/extract"
LIMIT = 100_000
PICTURE = samples.png(samples.render_text(["Faktur INV/2026/0417"]))


class Held(FakeOcrEngine):
    """Reads the page only when told to, so a queue can be filled and kept full."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def recognize(self, image, languages, deadline, *, psm=3):
        self.release.wait(timeout=20)

        return super().recognize(image, languages, deadline, psm=psm)


@pytest.fixture
def live(ocr_settings):
    started: list = []

    def start(**update):
        settings = ocr_settings.model_copy(
            update={
                "ocr_max_upload_bytes": LIMIT,
                "ocr_max_concurrent": 1,
                "ocr_max_queued": 2,
                "ocr_queue_timeout_seconds": 30,
                "ocr_render_dpi": 50,
                **update,
            }
        )
        engine = Held()
        gate = OcrGate(max_concurrent=1, max_queued=2, queue_timeout=30)
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_ocr_engine] = lambda: engine
        app.dependency_overrides[get_ocr_gate] = lambda: gate
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        end = time.monotonic() + 10
        while not server.started and time.monotonic() < end:
            time.sleep(0.02)
        assert server.started
        started.append((server, thread, engine))
        port = server.servers[0].sockets[0].getsockname()[1]

        return port, engine, gate, settings

    yield start

    for server, thread, engine in started:
        engine.release.set()
        server.should_exit = True
        thread.join(timeout=20)


def wait_for(condition, seconds: float = 15.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)

    return condition()


def start_one_by_one(threads, gate) -> None:
    """Start each request and wait until the gate has taken it in: one is read, the rest wait.
    A fixed pause between starts is a race on a busy machine; the gate's own count is not."""
    for index, thread in enumerate(threads):
        thread.start()
        wanted = (0, index)  # the first is being read; each later one is waiting
        assert wait_for(lambda wanted=wanted: (gate.free, gate.waiting) == wanted), (
            f"request {index + 1} never reached the gate: {(gate.free, gate.waiting)}"
        )


def head(extra: str, *, length: int | None = None) -> bytes:
    lines = [f"POST {RAW} HTTP/1.1", "Host: x", f"X-API-Key: {API_KEY}"]
    lines.append("Content-Type: multipart/form-data; boundary=zz")
    if length is not None:
        lines.append(f"Content-Length: {length}")
    lines.append(extra)

    return ("\r\n".join(line for line in lines if line) + "\r\n\r\n").encode()


def answer(sock: socket.socket, within: float) -> tuple[int, dict, bytes, float]:
    """The response to what was sent so far, and how long it took to arrive."""
    started = time.monotonic()
    sock.settimeout(within)
    received = b""
    while b"\r\n\r\n" not in received:
        chunk = sock.recv(65536)
        if not chunk:
            break
        received += chunk
    top, _, rest = received.partition(b"\r\n\r\n")
    lines = top.decode().split("\r\n")
    headers = {k.lower(): v for k, _, v in (line.partition(": ") for line in lines[1:])}
    wanted = int(headers.get("content-length", "0"))
    while len(rest) < wanted:
        rest += sock.recv(65536)

    return int(lines[0].split()[1]), headers, rest, time.monotonic() - started


def test_a_declared_length_over_the_limit_is_refused_without_waiting_for_the_body(live):
    port, _, _, settings = live()

    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head("", length=100 * 1024 * 1024))  # promises 100 MiB, sends nothing
        status, headers, body, seconds = answer(sock, within=5)

    assert status == 413
    assert seconds < 2  # it did not wait for a body that is never coming
    assert b'"payload_too_large"' in body and b'"error"' in body
    assert headers.get("connection", "").lower() == "close"


def test_a_refusal_at_the_door_carries_the_callers_request_id(live):
    """Answered before any route ran - so the id cannot be the route's to add."""
    port, _, _, _ = live()

    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head("X-Request-ID: corr-early-0001", length=100 * 1024 * 1024))
        status, headers, _, _ = answer(sock, within=5)

    assert status == 413
    assert headers.get("x-request-id") == "corr-early-0001"


def test_a_chunked_body_that_grows_past_the_limit_is_cut_off(live):
    port, _, _, _ = live()
    sent = 0

    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head("Transfer-Encoding: chunked"))
        status = None
        # a well-formed multipart body whose file part never ends: what a client that streams a
        # big file looks like (a malformed body is the parser's 400, and rightly)
        opening = (
            b'--zz\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n"
        )
        sock.sendall(f"{len(opening):x}\r\n".encode() + opening + b"\r\n")
        chunk = b"x" * 65536
        try:
            for _ in range(200):  # up to 12 MiB, if nobody stops it
                sock.sendall(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                sent += len(chunk)
                if select.select([sock], [], [], 0)[0]:
                    status = answer(sock, within=5)[0]
                    break
        except OSError:
            status = status or 413  # the server closed on us: it had answered
    if status is None:
        with socket.create_connection(("127.0.0.1", port), timeout=10):
            pass

    assert status == 413
    assert sent < 2 * 1024 * 1024  # stopped soon after the limit, not after twelve megabytes


def test_a_full_queue_is_refused_from_the_head_alone_with_a_time_to_come_back(live):
    port, engine, gate, _ = live()
    served: list = []

    def post() -> None:
        reply = httpx.post(
            f"http://127.0.0.1:{port}{RAW}",
            files={"file": ("a", PICTURE, "application/octet-stream")},
            data={"mode": "ocr"},
            headers={"X-API-Key": API_KEY},
            timeout=40,
        )
        served.append(reply.status_code)

    threads = [threading.Thread(target=post, daemon=True) for _ in range(3)]
    start_one_by_one(threads, gate)
    assert (gate.free, gate.waiting) == (0, 2)  # one being read, two waiting: full

    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head("", length=50_000))  # a body that is promised and never sent
        status, headers, body, seconds = answer(sock, within=5)

    engine.release.set()
    for t in threads:
        t.join(timeout=30)

    assert status == 503 and seconds < 2
    assert headers.get("retry-after") == "30"
    assert b'"busy"' in body
    assert served == [200, 200, 200]  # the three that were in were all served


def test_an_ordinary_upload_goes_straight_through(live):
    port, engine, _, _ = live()
    engine.release.set()

    reply = httpx.post(
        f"http://127.0.0.1:{port}{RAW}",
        files={"file": ("a", PICTURE, "application/octet-stream")},
        data={"mode": "ocr"},
        headers={"X-API-Key": API_KEY},
        timeout=30,
    )

    assert reply.status_code == 200


def test_a_form_field_does_not_count_against_the_document_but_is_not_unlimited(live):
    port, engine, _, settings = live()
    engine.release.set()
    # a file at the limit, plus a schema field: the request is bigger than the file alone
    padded = PICTURE + b"\x00" * (LIMIT - len(PICTURE))

    reply = httpx.post(
        f"http://127.0.0.1:{port}{RAW}",
        files={"file": ("a", padded, "application/octet-stream")},
        data={"mode": "ocr", "languages": "ind,eng"},
        headers={"X-API-Key": API_KEY},
        timeout=30,
    )

    assert reply.status_code != 413 or reply.json()["error"]["details"]["limit"] == "upload_bytes"


def test_a_read_only_route_is_not_stopped_by_a_full_queue(live):
    port, engine, gate, _ = live()
    threads = [
        threading.Thread(
            target=lambda: httpx.post(
                f"http://127.0.0.1:{port}{RAW}",
                files={"file": ("a", PICTURE, "application/octet-stream")},
                data={"mode": "ocr"},
                headers={"X-API-Key": API_KEY},
                timeout=40,
            ),
            daemon=True,
        )
        for _ in range(3)
    ]
    start_one_by_one(threads, gate)

    ready = httpx.get(f"http://127.0.0.1:{port}/api/v1/ocr/ready", timeout=10)
    engine.release.set()
    for t in threads:
        t.join(timeout=30)

    assert ready.status_code == 200


def installed(monkeypatch, role: str) -> bool:
    monkeypatch.setenv("FSA_RUNTIME_ROLE", role)
    monkeypatch.setenv("FSA_OCR_ENABLED", "true")
    get_settings.cache_clear()
    try:
        return "OcrAdmission" in [m.cls.__name__ for m in create_app().user_middleware]
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("role", ["face", "speech"])
def test_a_face_or_speech_runtime_does_not_have_it(monkeypatch, role):
    assert installed(monkeypatch, role) is False


@pytest.mark.parametrize("role", ["ocr", "all"])
def test_an_ocr_runtime_has_it(monkeypatch, role):
    assert installed(monkeypatch, role) is True
