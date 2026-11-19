"""`/ocr/extract-fields` on a real server, with a client that leaves.

Two stages, two places a request can be when it goes: waiting its turn (nothing has been read
for it and nothing is) or inside work that cannot be interrupted (the engine's call in hand,
the matching of one object of the schema), which is let finish and then stops at the next safe
point. Whatever happens, the slots are given back exactly once and the directory is removed.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app.api.deps import get_extract_gate, get_ocr_engine, get_ocr_gate
from app.core.config import get_settings
from app.main import create_app
from app.services.ocr.fields import engine as module
from app.services.ocr.gate import OcrGate
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine
from tests.test_ocr_lifecycle import FAKTUR, SlowEngine, small

URL = "/api/v1/ocr/extract-fields"
#: Five pictures and no text layer: every page has to be read by the engine, as `auto` does.
FIVE_SCANS = samples.scanned_pdf(*[samples.render_text(["Faktur"], size=(600, 800))] * 5)
SCHEMA = json.dumps({"nomor": "string"})


class LiveFields:
    def __init__(self, port, engine, ocr_gate, match_gate, server, thread) -> None:
        self.port, self.engine, self.ocr_gate = port, engine, ocr_gate
        self.match_gate, self.server, self.thread = match_gate, server, thread

    def post(self, data: bytes, *, hang_up_after: float | None = None) -> int | None:
        request = httpx.Request(
            "POST",
            f"http://127.0.0.1:{self.port}{URL}",
            files={"file": ("a", data, "application/octet-stream")},
            data={"schema": SCHEMA},
            headers={"X-API-Key": API_KEY},
        )
        body = request.read()
        head = [f"POST {request.url.raw_path.decode()} HTTP/1.1"]
        head += [f"{name}: {value}" for name, value in request.headers.items()]
        head += ["Connection: close", "", ""]

        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as client:
            client.sendall("\r\n".join(head).encode() + body)
            if hang_up_after is not None:
                time.sleep(hang_up_after)
                return None
            received = b""
            while chunk := client.recv(65536):
                received += chunk

        return int(received.split(b"\r\n", 1)[0].split()[1])


def start(settings, engine) -> LiveFields:
    ocr_gate = OcrGate(max_concurrent=2, max_queued=4, queue_timeout=30)
    match_gate = OcrGate(max_concurrent=1, max_queued=2, queue_timeout=30)
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ocr_engine] = lambda: engine
    app.dependency_overrides[get_ocr_gate] = lambda: ocr_gate
    app.dependency_overrides[get_extract_gate] = lambda: match_gate
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 10
    while not server.started and time.monotonic() < end:
        time.sleep(0.02)
    assert server.started

    return LiveFields(
        server.servers[0].sockets[0].getsockname()[1], engine, ocr_gate, match_gate, server, thread
    )


@pytest.fixture
def live(ocr_settings):
    handles: list[LiveFields] = []

    def make(engine=None, **limits):
        handle = start(small(ocr_settings, **limits), engine or SlowEngine(0.3))
        handles.append(handle)
        return handle

    yield make

    for handle in handles:
        handle.server.should_exit = True
        handle.thread.join(timeout=20)


@pytest.fixture
def slow_matching(monkeypatch):
    """Matching a schema takes a while: the call is counted and held for `seconds`."""
    calls = {"started": 0, "seconds": 0.6}
    original = module.FieldEngine.run

    def slow(self, *args, **kwargs):
        calls["started"] += 1
        time.sleep(calls["seconds"])

        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.FieldEngine, "run", slow)

    return calls


def test_a_client_that_hangs_up_while_waiting_to_be_matched_is_never_matched(live, slow_matching):
    server = live(FakeOcrEngine())
    answers: list[int | None] = []
    first = threading.Thread(target=lambda: answers.append(server.post(FAKTUR)))
    first.start()  # holds the one matching slot for about 0.6 s
    time.sleep(0.3)

    server.post(FAKTUR, hang_up_after=0.2)  # read, then waits for the slot - and leaves

    first.join(timeout=30)
    time.sleep(0.9)  # the slot is free; had the abandoned one lived it would start now
    assert answers == [200]
    assert slow_matching["started"] == 1, "the abandoned request reached the matcher"
    assert server.match_gate.free == 1 and server.match_gate.waiting == 0
    assert server.post(FAKTUR) == 200
    assert slow_matching["started"] == 2


def test_a_client_that_hangs_up_between_pages_stops_the_document_before_it_is_matched(
    live, slow_matching
):
    server = live(SlowEngine(0.3))
    server.post(FIVE_SCANS, hang_up_after=0.7)  # five pages of 0.3 s: gone during the second
    time.sleep(2.0)

    assert 1 <= server.engine.started < 5
    assert slow_matching["started"] == 0
    assert server.ocr_gate.free == 2 and server.ocr_gate.waiting == 0
    assert server.match_gate.free == 1


def test_the_working_directory_of_an_abandoned_field_request_is_removed(live, ocr_settings):
    server = live(SlowEngine(0.3))
    server.post(FIVE_SCANS, hang_up_after=0.7)
    time.sleep(2.0)

    assert list(os.scandir(ocr_settings.ocr_temp_dir)) == []


def test_matching_that_outruns_its_deadline_is_a_504_and_the_slots_come_back(live, ocr_settings):
    server = live(FakeOcrEngine(), ocr_extract_deadline_seconds=1e-9)

    assert server.post(FAKTUR) == 504
    assert server.match_gate.free == 1 and server.match_gate.waiting == 0
    assert server.ocr_gate.free == 2
    assert list(os.scandir(ocr_settings.ocr_temp_dir)) == []


def test_shutdown_lets_the_request_in_hand_finish_matching_and_then_stops(live, slow_matching):
    server = live(FakeOcrEngine())
    answers: list[int | None] = []
    working = threading.Thread(target=lambda: answers.append(server.post(FAKTUR)))
    working.start()
    time.sleep(0.4)  # inside the matching call

    server.server.should_exit = True
    working.join(timeout=30)
    server.thread.join(timeout=30)

    assert answers == [200]
    assert not server.thread.is_alive()
    assert server.match_gate.free == 1
