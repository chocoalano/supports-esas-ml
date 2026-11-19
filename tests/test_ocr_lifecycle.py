"""A document is read inside a request's life: queued, running, abandoned, late, or broken.

What is proved here is what the other services prove for themselves, held to OCR's own
numbers: a queue that is full says so at once and says when to come back; a client that goes
away stops the work at the next page and costs nobody else a slot; a deadline ends a request
as an error and never as a shorter list; nothing is released twice or not at all; and OCR's
capacity is its own.
"""

from __future__ import annotations

import socket
import threading
import time

import anyio
import httpx
import pytest
import uvicorn

from app.api.deps import (
    get_face_engine,
    get_frame_sampler,
    get_inference_limiter,
    get_ocr_engine,
    get_ocr_gate,
    get_stt_limiter,
    get_tts_limiter,
)
from app.core.config import get_settings
from app.core.errors import ServiceBusyError
from app.main import create_app
from app.services.ocr.gate import OcrGate
from tests import ocr_samples as samples
from tests.conftest import API_KEY, FakeFaceEngine, FakeFrameSampler, build_image_files
from tests.ocr_fixtures import EXTRACT, FakeOcrEngine, default_words, make_ocr_client, post_document
from tests.ocr_samples import PdfPage

FAKTUR = samples.png(samples.render_text(["Faktur INV/2026/001", "Total"]))
FIVE_PAGES = samples.build_pdf(
    [PdfPage(text=[f"Halaman {n} berisi teks digital yang cukup panjang"]) for n in range(1, 6)]
)


def small(settings, **limits):
    """Pages render at 50 dpi here: it is the engine's pace under test, not PDFium's."""
    return settings.model_copy(update={"ocr_render_dpi": 50, **limits})


class SlowEngine(FakeOcrEngine):
    """Each page takes `seconds`, and the engine counts what it is doing and how often."""

    def __init__(self, seconds: float = 0.3, *, gate: threading.Event | None = None) -> None:
        super().__init__()
        self.seconds = seconds
        self.hold = gate
        self.active = 0
        self.peak = 0
        self.started = 0
        self._lock = threading.Lock()

    def recognize(self, image, languages, deadline, *, psm=3):
        deadline.checkpoint()
        with self._lock:
            self.active += 1
            self.started += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.hold is not None:
                self.hold.wait(timeout=20)
            time.sleep(self.seconds)
            return default_words(image)
        finally:
            with self._lock:
                self.active -= 1


# -- the gate ------------------------------------------------------------------------------------


def test_a_full_queue_refuses_at_once_with_a_time_to_come_back():
    async def main() -> None:
        gate = OcrGate(max_concurrent=1, max_queued=1, queue_timeout=7)
        order: list[str] = []

        async def hold(name: str) -> None:
            async with gate.slot():
                order.append(name)
                await anyio.sleep(0.3)

        async with anyio.create_task_group() as group:
            group.start_soon(hold, "running")
            await anyio.sleep(0.05)
            group.start_soon(hold, "queued")
            await anyio.sleep(0.05)
            assert gate.waiting == 1 and gate.free == 0

            started = time.perf_counter()
            with pytest.raises(ServiceBusyError) as refusal:
                async with gate.slot():
                    order.append("never")
            assert time.perf_counter() - started < 0.1  # refused, not made to wait
            assert refusal.value.details == {"retry_after_seconds": 7}
            assert refusal.value.headers == {"Retry-After": "7"}

        assert order == [
            "running",
            "queued",
        ]  # the refused one never ran, and did not cost the queued
        assert gate.waiting == 0 and gate.free == 1

    anyio.run(main)


def test_a_request_that_waits_longer_than_the_queue_timeout_is_refused_and_uncounted():
    async def main() -> None:
        gate = OcrGate(max_concurrent=1, max_queued=3, queue_timeout=0.2)

        async def hold() -> None:
            async with gate.slot():
                await anyio.sleep(0.6)

        async with anyio.create_task_group() as group:
            group.start_soon(hold)
            await anyio.sleep(0.05)
            with pytest.raises(ServiceBusyError):
                async with gate.slot():
                    raise AssertionError("ran without a slot")
            assert gate.waiting == 0  # it gave up its place in the count

        assert gate.free == 1

    anyio.run(main)


def test_a_slot_is_given_back_exactly_once_whether_the_work_ends_or_breaks():
    async def main() -> None:
        gate = OcrGate(max_concurrent=2, max_queued=2, queue_timeout=1)

        async with gate.slot():
            assert gate.free == 1
        assert gate.free == 2

        with pytest.raises(RuntimeError):
            async with gate.slot():
                raise RuntimeError("the work failed")
        assert gate.free == 2 and gate.waiting == 0

        async with gate.slot(), gate.slot():  # and it is still all there to be taken
            assert gate.free == 0

    anyio.run(main)


def test_ocr_has_a_semaphore_of_its_own_and_nobody_elses():
    gate = get_ocr_gate()

    assert gate._limiter is not get_inference_limiter()
    assert gate._limiter is not get_stt_limiter()
    assert gate._limiter is not get_tts_limiter()
    assert get_ocr_gate() is gate  # one per process: the capacity is shared by every request


# -- a queue that is full, over HTTP -------------------------------------------------------------


def test_a_third_request_is_told_to_come_back_while_two_are_being_served(ocr_settings):
    release = threading.Event()
    engine = SlowEngine(0.0, gate=release)
    settings = small(
        ocr_settings, ocr_max_concurrent=1, ocr_max_queued=1, ocr_queue_timeout_seconds=9
    )
    answers: list[int] = []

    with make_ocr_client(settings, engine) as client:

        def ask() -> None:
            answers.append(post_document(client, FAKTUR).status_code)

        running, queued = threading.Thread(target=ask), threading.Thread(target=ask)
        running.start()
        deadline = time.monotonic() + 10
        while engine.started < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        queued.start()
        time.sleep(0.4)  # the second one is waiting for the slot

        started = time.perf_counter()
        refused = post_document(client, FAKTUR)
        refused_in = time.perf_counter() - started

        release.set()
        running.join(timeout=20)
        queued.join(timeout=20)

    assert refused.status_code == 503
    assert refused.headers["retry-after"] == "9"
    assert refused.json()["error"]["code"] == "busy"
    assert refused.json()["error"]["details"] == {"retry_after_seconds": 9}
    assert refused_in < 1.0
    assert sorted(answers) == [200, 200]  # both the running and the queued one were served
    assert engine.peak == 1  # never two at the engine when one is the limit


def test_the_queue_wait_is_bounded_and_the_slot_still_belongs_to_the_one_that_has_it(
    ocr_settings,
):
    release = threading.Event()
    engine = SlowEngine(0.0, gate=release)
    settings = small(
        ocr_settings, ocr_max_concurrent=1, ocr_max_queued=3, ocr_queue_timeout_seconds=0.4
    )

    with make_ocr_client(settings, engine) as client:
        first = threading.Thread(target=lambda: post_document(client, FAKTUR))
        first.start()
        while engine.started < 1:
            time.sleep(0.02)

        started = time.perf_counter()
        waited = post_document(client, FAKTUR)
        elapsed = time.perf_counter() - started
        release.set()
        first.join(timeout=20)

    assert waited.status_code == 503 and waited.json()["error"]["code"] == "busy"
    assert 0.3 < elapsed < 3.0  # it waited the queue timeout, not for ever
    assert engine.started == 1  # and was never read


def test_never_more_requests_are_read_at_once_than_the_limit_says(ocr_settings):
    engine = SlowEngine(0.15)
    settings = small(
        ocr_settings, ocr_max_concurrent=2, ocr_max_queued=10, ocr_queue_timeout_seconds=20
    )
    answers: list[int] = []

    with make_ocr_client(settings, engine) as client:
        threads = [
            threading.Thread(
                target=lambda: answers.append(post_document(client, FAKTUR).status_code)
            )
            for _ in range(8)
        ]
        [thread.start() for thread in threads]
        [thread.join(timeout=60) for thread in threads]

    assert answers == [200] * 8
    assert engine.peak == 2


def test_a_burst_of_documents_does_not_take_a_slot_attendance_was_waiting_for(ocr_settings):
    """OCR's gate is full and held; a face check on the same process is answered as usual."""
    engine = SlowEngine(0.0, gate=threading.Event())
    settings = small(ocr_settings, ocr_max_concurrent=1, ocr_max_queued=0)

    with make_ocr_client(settings, engine) as client:
        client.app.dependency_overrides[get_face_engine] = lambda: FakeFaceEngine()
        client.app.dependency_overrides[get_frame_sampler] = lambda: FakeFrameSampler()
        holder = threading.Thread(target=lambda: post_document(client, FAKTUR))
        holder.start()
        while engine.started < 1:
            time.sleep(0.02)
        busy = post_document(client, FAKTUR)
        face = client.post("/api/v1/face/verify-image", files=build_image_files())
        engine.hold.set()
        holder.join(timeout=20)

    assert busy.status_code == 503  # OCR is full
    assert face.status_code == 200  # and Face did not notice


# -- deadline, and the engine breaking ------------------------------------------------------------


def test_a_deadline_that_runs_out_is_an_error_and_never_a_shorter_list(ocr_settings):
    engine = SlowEngine(0.25)
    settings = small(ocr_settings, ocr_processing_deadline_seconds=0.6)

    with make_ocr_client(settings, engine) as client:
        response = post_document(client, FIVE_PAGES, mode="ocr")

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "processing_timeout"
    assert "data" not in response.json()  # no half an answer marked as done
    assert engine.started < 5  # and the pages after the deadline were never started


def test_the_deadline_starts_when_a_slot_is_held_not_when_the_request_arrived(ocr_settings):
    release = threading.Event()
    engine = SlowEngine(0.0, gate=release)
    settings = small(
        ocr_settings,
        ocr_max_concurrent=1,
        ocr_max_queued=2,
        ocr_queue_timeout_seconds=20,
        ocr_processing_deadline_seconds=0.8,
    )
    answers: list[int] = []

    with make_ocr_client(settings, engine) as client:
        first = threading.Thread(
            target=lambda: answers.append(post_document(client, FAKTUR).status_code)
        )
        first.start()
        while engine.started < 1:
            time.sleep(0.02)
        second = threading.Thread(
            target=lambda: answers.append(post_document(client, FAKTUR).status_code)
        )
        second.start()
        time.sleep(1.2)  # longer than the deadline: the second has waited that long in the queue
        release.set()
        first.join(timeout=20)
        second.join(timeout=20)

    assert answers.count(200) == 2  # queue time is not processing time


def test_an_engine_that_breaks_costs_nobody_a_slot(ocr_settings):
    calls = {"n": 0}

    def sometimes(image):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the engine fell over")
        return default_words(image)

    settings = small(ocr_settings, ocr_max_concurrent=1)
    gate = OcrGate(max_concurrent=1, max_queued=1, queue_timeout=2)

    with make_ocr_client(
        settings, FakeOcrEngine(sometimes), gate, raise_server_exceptions=False
    ) as client:
        broken = post_document(client, FAKTUR)
        after = post_document(client, FAKTUR)

    assert broken.status_code == 500
    assert "Traceback" not in broken.text and "fell over" not in broken.text  # nothing internal
    assert after.status_code == 200
    assert gate.free == 1 and gate.waiting == 0


# -- a client that goes away ---------------------------------------------------------------------


class Live:
    """A real uvicorn on a free port, and a client that can hang up on it mid-request."""

    def __init__(self, port: int, engine, gate, server, thread) -> None:
        self.port, self.engine, self.gate, self.server, self.thread = (
            port,
            engine,
            gate,
            server,
            thread,
        )

    def post(self, data: bytes, *, hang_up_after: float | None = None, **form) -> int | None:
        request = httpx.Request(
            "POST",
            f"http://127.0.0.1:{self.port}{EXTRACT}",
            files={"file": ("a", data, "application/octet-stream")},
            data={"mode": "ocr", **form},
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
                return None  # leaving the block closes the socket: the client is gone
            received = b""
            while chunk := client.recv(65536):
                received += chunk

        return int(received.split(b"\r\n", 1)[0].split()[1])


@pytest.fixture
def live(ocr_settings):
    settings = small(
        ocr_settings, ocr_max_concurrent=1, ocr_max_queued=2, ocr_queue_timeout_seconds=30
    )
    engine = SlowEngine(0.3)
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

    yield Live(server.servers[0].sockets[0].getsockname()[1], engine, gate, server, thread)

    server.should_exit = True
    thread.join(timeout=20)


def test_a_client_that_hangs_up_between_pages_stops_the_document_at_the_next_page(live):
    live.post(FIVE_PAGES, hang_up_after=0.7)  # five pages of 0.3 s each; gone during the second
    time.sleep(2.0)  # long enough for all five had it carried on

    assert 1 <= live.engine.started < 5
    assert live.gate.free == 1 and live.gate.waiting == 0  # nothing leaked
    started = live.engine.started
    assert live.post(FAKTUR) == 200  # and the next request is served in full
    assert live.engine.started == started + 1


def test_a_client_that_hangs_up_in_the_queue_is_never_read_and_costs_the_next_none(live):
    answers: list[int | None] = []
    first = threading.Thread(target=lambda: answers.append(live.post(FIVE_PAGES)))
    first.start()  # holds the one slot for about 1.5 s
    time.sleep(0.4)

    live.post(FIVE_PAGES, hang_up_after=0.3)  # queues behind it, then leaves

    first.join(timeout=30)
    time.sleep(0.6)  # the slot is free; had the abandoned one lived it would start now
    assert answers == [200]
    assert live.engine.started == 5, "the abandoned request reached the engine"
    assert live.gate.free == 1 and live.gate.waiting == 0
    assert live.post(FAKTUR) == 200
    assert live.engine.started == 6


def test_the_working_directory_of_an_abandoned_request_is_removed(live, ocr_settings):
    live.post(FIVE_PAGES, hang_up_after=0.7)
    time.sleep(2.0)

    assert list(__import__("os").scandir(ocr_settings.ocr_temp_dir)) == []


def test_shutdown_lets_the_document_in_hand_finish_and_then_stops(live):
    answers: list[int | None] = []
    reading = threading.Thread(target=lambda: answers.append(live.post(FIVE_PAGES)))
    reading.start()
    time.sleep(0.5)  # in the middle of it

    live.server.should_exit = True
    reading.join(timeout=30)
    live.thread.join(timeout=30)

    assert answers == [200]  # the request in hand was read to the end and answered
    assert live.engine.started == 5
    assert not live.thread.is_alive()
    assert live.gate.free == 1


def test_a_page_the_engine_is_in_when_the_client_leaves_is_finished_not_dropped_mid_way(live):
    """The engine call in progress is allowed to end: the slot is released after it, not before."""
    live.post(FAKTUR, hang_up_after=0.1)  # a PNG: one page of 0.3 s, and the client is gone at 0.1
    time.sleep(0.15)
    probe = time.perf_counter()
    assert live.post(FAKTUR) == 200  # has to wait for the page that could not be stopped
    waited = time.perf_counter() - probe

    assert live.engine.peak == 1  # never two at the engine
    assert waited >= 0.15  # the slot was not handed on while the engine was still working
