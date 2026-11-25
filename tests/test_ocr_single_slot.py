"""One document at a time, whatever route it came by.

Raw OCR and field extraction used to have a slot each - and field extraction gave its slot back
before the second look at a critical value, which is OCR work: Tesseract, and a second render of
the page. So a plain OCR request could be read while a field request was being verified, and a
host sized for one document was doing two. With `FSA_OCR_SINGLE_SLOT` there is one slot, held
for the whole request.

The proof is a real server and an engine that can be held in the middle of the second look.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
import uvicorn

from app.api.deps import get_ocr_engine, get_ocr_gate
from app.core.config import get_settings
from app.main import create_app
from app.services.ocr.gate import OcrGate
from app.services.ocr.types import RawWord
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine

RAW = "/api/v1/ocr/extract"
FIELDS = "/api/v1/ocr/extract-fields"
PICTURE = samples.png(samples.render_text(["Nomor INV/2026/0417"]))


class Probe(FakeOcrEngine):
    """Reads a line whose critical value is doubtful, and holds the first second look."""

    def __init__(self) -> None:
        super().__init__(self.read)
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.second_look = threading.Event()  # set when the verification has started
        self.release = threading.Event()  # the test lets the verification go on
        self.other_read = threading.Event()  # set when a first reading begins during it

    @staticmethod
    def read(image):
        height, width = image.shape

        def word(text, x, size, confidence):
            return RawWord(
                text,
                confidence,
                round(x * width),
                round(0.06 * height),
                round(size * 0.011 * width),
                round(0.016 * height),
                (1, 1, 1),
            )

        return [
            word("Nomor", 0.08, 5, 0.97),
            word(":", 0.14, 1, 0.97),
            word("INV/2026/0417", 0.17, 13, 0.60),  # doubtful and critical: it is read again
        ]

    def recognize(self, image, languages, deadline, *, psm=3):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if psm == 7 and not self.second_look.is_set():
                self.second_look.set()
                self.release.wait(timeout=15)
            elif psm != 7 and self.second_look.is_set():
                self.other_read.set()

            return super().recognize(image, languages, deadline, psm=psm)
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def live(ocr_settings):
    started: list = []

    def start(**update):
        settings = ocr_settings.model_copy(
            update={
                "ocr_max_concurrent": 1,
                "ocr_max_queued": 2,
                "ocr_queue_timeout_seconds": 30,
                "ocr_render_dpi": 50,
                **update,
            }
        )
        engine = Probe()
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

        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", engine, gate

    yield start

    for server, thread, engine in started:
        engine.release.set()
        server.should_exit = True
        thread.join(timeout=20)


def request(base: str, path: str, results: list, **form) -> threading.Thread:
    def run() -> None:
        reply = httpx.post(
            base + path,
            files={"file": ("a", PICTURE, "application/octet-stream")},
            data=form,
            headers={"X-API-Key": API_KEY},
            timeout=40,
        )
        results.append((path, reply.status_code))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    return thread


def a_field_request_is_being_verified_and_a_raw_request_arrives(base, engine):
    results: list = []
    fields = request(base, FIELDS, results, schema=json.dumps({"nomor": "string"}))
    assert engine.second_look.wait(timeout=15), "the second look never began"
    raw = request(base, RAW, results, mode="ocr")
    engine.other_read.wait(timeout=1.5)  # time for the raw request to be read, if it may be

    return results, fields, raw


def test_with_one_slot_a_raw_request_waits_for_the_verification_of_a_field_request(live):
    base, engine, gate = live(ocr_single_slot=True)

    results, fields, raw = a_field_request_is_being_verified_and_a_raw_request_arrives(base, engine)
    read_during_the_second_look = engine.other_read.is_set()
    engine.release.set()
    fields.join(timeout=30)
    raw.join(timeout=30)

    assert not read_during_the_second_look  # it waited, as one slot says
    assert sorted(results) == [(RAW, 200), (FIELDS, 200)]  # both served, no deadlock
    assert engine.peak == 1
    assert gate.free == 1 and gate.waiting == 0


def test_without_it_the_two_are_read_at_once_which_is_what_this_fixes(live):
    base, engine, _ = live(ocr_single_slot=False)

    results, fields, raw = a_field_request_is_being_verified_and_a_raw_request_arrives(base, engine)
    read_during_the_second_look = engine.other_read.is_set()
    engine.release.set()
    fields.join(timeout=30)
    raw.join(timeout=30)

    assert read_during_the_second_look  # the control: the test can see the overlap
    assert engine.peak == 2


def test_a_field_request_alone_does_not_wait_for_itself(live):
    base, engine, gate = live(ocr_single_slot=True)
    engine.release.set()
    results: list = []

    request(base, FIELDS, results, schema=json.dumps({"nomor": "string"})).join(timeout=30)

    assert results == [(FIELDS, 200)]  # the slot it holds is not asked for a second time
    assert gate.free == 1


def test_the_slot_is_given_back_when_the_field_request_fails_after_reading(live):
    base, engine, gate = live(ocr_single_slot=True)
    engine.release.set()
    results: list = []

    request(base, FIELDS, results, schema="not json").join(timeout=30)
    request(base, RAW, results, mode="ocr").join(timeout=30)

    assert results[0][1] == 422 and results[1] == (RAW, 200)
    assert gate.free == 1 and gate.waiting == 0


def test_the_slot_comes_back_when_the_client_leaves_during_the_second_look(live):
    # Held across the verification, the slot is the thing a departed client must not strand: the
    # next document would wait for a request nobody is waiting for.
    import socket

    base, engine, gate = live(ocr_single_slot=True)
    port = int(base.rsplit(":", 1)[1])
    body = httpx.Request(
        "POST",
        base + FIELDS,
        files={"file": ("a", PICTURE, "application/octet-stream")},
        data={"schema": json.dumps({"nomor": "string"})},
        headers={"X-API-Key": API_KEY},
    )
    payload = body.read()
    head = [f"POST {body.url.raw_path.decode()} HTTP/1.1"]
    head += [f"{name}: {value}" for name, value in body.headers.items()] + ["", ""]

    with socket.create_connection(("127.0.0.1", port), timeout=30) as client:
        client.sendall("\r\n".join(head).encode() + payload)
        assert engine.second_look.wait(timeout=15)  # verification is under way, slot held
        assert gate.free == 0
    engine.release.set()  # the client has gone; the verification runs out

    end = time.monotonic() + 15
    while (gate.free, gate.waiting) != (1, 0) and time.monotonic() < end:
        time.sleep(0.05)

    assert (gate.free, gate.waiting) == (1, 0)
