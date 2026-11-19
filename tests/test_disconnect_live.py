"""The same promises, against a real server and a client that really hangs up.

`tests/test_disconnect.py` pins the mechanism with a scripted request. This is the proof
that it holds where it matters: a real uvicorn, a real socket closed in the middle of a
request, and an engine whose calls take as long as a model's do. Nothing here is mocked
but the model itself.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass

import httpx
import pytest
import uvicorn

from app.api.deps import get_face_engine, get_frame_sampler, get_inference_limiter
from app.core.config import get_settings
from app.main import create_app
from tests.conftest import API_KEY, FakeFaceEngine, FakeFrameSampler, build_image_files

#: One request is six native calls (five reference photos and the capture).
NATIVE_CALLS = 6
#: Slow enough that "stopped part-way" and "ran to the end" are far apart in time.
CALL_SECONDS = 0.25


class SlowEngine(FakeFaceEngine):
    """Every native call takes `CALL_SECONDS`, and is counted when it *starts*."""

    def __init__(self) -> None:
        super().__init__()
        self.started = 0
        self._lock = threading.Lock()

    def detect(self, image):  # noqa: ANN001, ANN201
        with self._lock:
            self.started += 1
        time.sleep(CALL_SECONDS)
        return super().detect(image)


@dataclass
class Live:
    port: int
    engine: SlowEngine
    server: uvicorn.Server
    thread: threading.Thread

    def post(self, *, hang_up_after: float | None = None) -> int | None:
        """POST six photos to /face/verify-image over a raw socket.

        Returns the status line's code, or None when the client hung up after
        `hang_up_after` seconds without waiting for any answer.
        """
        request = httpx.Request(
            "POST",
            f"http://127.0.0.1:{self.port}/api/v1/face/verify-image",
            files=build_image_files(),
            headers={"X-API-Key": API_KEY},
        )
        body = request.read()
        head = [f"POST {request.url.raw_path.decode()} HTTP/1.1"]
        head += [f"{name}: {value}" for name, value in request.headers.items()]
        head += ["Connection: close", "", ""]

        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as client:
            client.sendall("\r\n".join(head).encode() + body)
            if hang_up_after is not None:
                time.sleep(hang_up_after)
                return None  # leaving the `with` closes the socket: the client is gone

            received = b""
            while chunk := client.recv(65536):
                received += chunk

        return int(received.split(b"\r\n", 1)[0].split()[1])


@pytest.fixture
def live(monkeypatch, settings):
    """A real uvicorn on a free port, with one inference slot and the slow engine."""
    monkeypatch.setenv("FSA_MAX_CONCURRENT_INFERENCES", "1")
    get_settings.cache_clear()
    get_inference_limiter.cache_clear()

    engine = SlowEngine()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_face_engine] = lambda: engine
    app.dependency_overrides[get_frame_sampler] = lambda: FakeFrameSampler()

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "the test server did not start"

    yield Live(server.servers[0].sockets[0].getsockname()[1], engine, server, thread)

    server.should_exit = True
    thread.join(timeout=15)
    get_inference_limiter.cache_clear()


def test_a_client_that_hangs_up_mid_inference_stops_the_work_at_the_next_native_call(live):
    """Six calls would take 1.5 s. The client leaves at 0.4 s and the server stops soon after."""
    live.post(hang_up_after=0.4)
    time.sleep(CALL_SECONDS * NATIVE_CALLS + 0.5)  # long enough for all six, had it carried on

    assert 1 <= live.engine.started < NATIVE_CALLS

    # Nothing leaked: the slot is free and the next request is answered in full.
    before = live.engine.started
    assert live.post() == 200
    assert live.engine.started - before == NATIVE_CALLS


def test_a_client_that_hangs_up_in_the_queue_is_never_served_and_costs_the_next_none(live):
    answers: list[int | None] = []
    first = threading.Thread(target=lambda: answers.append(live.post()))
    first.start()  # takes the only slot for ~1.5 s
    time.sleep(0.4)

    live.post(hang_up_after=0.3)  # queues behind it, then leaves

    first.join(timeout=20)
    assert answers == [200]
    time.sleep(0.5)  # the slot is free now; had the abandoned request lived, it would start here
    assert live.engine.started == NATIVE_CALLS, "the abandoned request reached the model"

    started = time.perf_counter()
    assert live.post() == 200
    assert time.perf_counter() - started < CALL_SECONDS * NATIVE_CALLS + 2.0
    assert live.engine.started == 2 * NATIVE_CALLS


def test_shutdown_lets_the_running_request_finish_and_leaves_no_slot_held(live):
    """uvicorn drains in-flight requests before it stops, so an inference that is running
    is finished and answered rather than cut off - and the process ends cleanly after it.

    This is the server's behaviour, measured; the application adds nothing to it.
    """
    answers: list[int | None] = []
    running = threading.Thread(target=lambda: answers.append(live.post()))
    running.start()
    time.sleep(0.4)  # mid-inference

    live.server.should_exit = True
    running.join(timeout=20)
    live.thread.join(timeout=20)

    assert answers == [200]
    assert live.engine.started == NATIVE_CALLS
    assert not live.thread.is_alive(), "the server did not stop after draining"
    assert get_inference_limiter().value == 1
