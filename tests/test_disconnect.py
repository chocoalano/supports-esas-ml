"""A request nobody is waiting for any more is not worked on, and never leaks capacity.

Starlette does not cancel a handler when its client goes away, so an abandoned request
used to wait in the queue, take a slot, run all of its inference, and throw the answer
away - for nobody, while the people still waiting waited longer.

What can be stopped is stopped: a request still in the queue is dropped without taking
a slot, and one already running is stopped before its next native call. What cannot be
interrupted - a native call in progress - is left to finish, and its slot is released
when it has, never earlier. These tests pin each of those, against a real Starlette
`Request` whose client leaves on a schedule.
"""

from __future__ import annotations

import logging
import time

import anyio
import pytest
from anyio import to_thread
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.core.concurrency import bounded_slot
from app.core.disconnect import (
    CancellableFaceEngine,
    tracking,
    until_disconnect,
)
from app.core.errors import (
    ClientDisconnectedError,
    ServiceBusyError,
    register_exception_handlers,
)
from tests.conftest import FakeFaceEngine, solid_image


def request_leaving_after(seconds: float | None) -> Request:
    """A real `Request` whose client disconnects `seconds` from now (never, if None)."""
    created = time.monotonic()

    async def receive() -> dict:
        if seconds is not None and time.monotonic() - created >= seconds:
            return {"type": "http.disconnect"}
        await anyio.sleep(3600)  # nothing to deliver yet; `is_disconnected` cancels this
        return {}

    return Request({"type": "http", "method": "POST", "path": "/", "headers": []}, receive)


# -- the contract with the caller ----------------------------------------------------------------


def test_a_client_that_stays_gets_the_answer():
    async def work() -> int:
        await anyio.sleep(0.05)
        return 42

    async def main() -> int:
        return await until_disconnect(request_leaving_after(None), work, what="test")

    assert anyio.run(main) == 42


def test_a_client_that_leaves_while_the_work_waits_is_dropped_promptly():
    async def work() -> None:
        await anyio.sleep(30)

    async def main() -> float:
        started = time.perf_counter()
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(request_leaving_after(0.1), work, what="test")
        return time.perf_counter() - started

    assert anyio.run(main) < 2.0


def test_the_work_own_errors_arrive_as_they_were_and_not_as_an_exception_group():
    """A task group wraps what it re-raises; `busy` must still be `busy` to the handler."""

    async def busy() -> None:
        raise ServiceBusyError("full", retry_after_seconds=3)

    async def broken() -> None:
        raise RuntimeError("the work failed")

    async def main() -> None:
        with pytest.raises(ServiceBusyError):
            await until_disconnect(request_leaving_after(None), busy, what="test")
        with pytest.raises(RuntimeError, match="the work failed"):
            await until_disconnect(request_leaving_after(None), broken, what="test")

    anyio.run(main)


# -- capacity ------------------------------------------------------------------------------------


def test_a_slot_is_held_until_the_native_call_has_finished_and_released_exactly_once():
    """The client leaves mid-call. The call cannot be interrupted, so the slot is not given
    back until it ends - and it is given back once: not leaked (0), not doubled (2)."""
    limiter = anyio.Semaphore(1)
    native_finished: list[float] = []

    def native() -> None:
        time.sleep(0.4)
        native_finished.append(time.perf_counter())

    async def work() -> None:
        async with bounded_slot(limiter, timeout=5):
            await to_thread.run_sync(native)

    async def main() -> tuple[float, int, int]:
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(request_leaving_after(0.1), work, what="test")
        returned = time.perf_counter()
        held_when_released = limiter.value
        return returned, held_when_released, limiter.value

    returned, _, value = anyio.run(main)

    assert returned >= native_finished[0], "answered before the native call had finished"
    assert value == 1


def test_a_request_dropped_in_the_queue_never_starts_and_costs_the_next_one_nothing():
    limiter = anyio.Semaphore(1)
    started: list[str] = []

    async def holder() -> None:
        async with limiter:
            await to_thread.run_sync(time.sleep, 0.4)

    async def abandoned() -> None:
        async with bounded_slot(limiter, timeout=5):
            started.append("abandoned")

    async def next_in_line() -> float:
        waited = time.perf_counter()
        async with bounded_slot(limiter, timeout=5):
            started.append("next")
        return time.perf_counter() - waited

    async def main() -> float:
        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await anyio.sleep(0.05)  # the holder has the slot
            with pytest.raises(ClientDisconnectedError):
                await until_disconnect(request_leaving_after(0.1), abandoned, what="test")
            group.start_soon(anyio.sleep, 0)  # keep the group open until the holder is done
            waited = await next_in_line()
        return waited

    waited = anyio.run(main)

    assert started == ["next"], "the abandoned request ran, or the next one never did"
    assert waited < 1.0
    assert limiter.value == 1


def test_the_stage_it_was_abandoned_at_is_logged_without_a_payload(caplog):
    limiter = anyio.Semaphore(1)

    async def waiting_for_a_slot() -> None:
        async with bounded_slot(limiter, timeout=5):
            pass

    async def main() -> None:
        async with limiter:
            with pytest.raises(ClientDisconnectedError):
                await until_disconnect(
                    request_leaving_after(0.1), waiting_for_a_slot, what="face.verify-image"
                )

    with caplog.at_level(logging.INFO, logger="app.core.disconnect"):
        anyio.run(main)

    (record,) = [r for r in caplog.records if r.name == "app.core.disconnect"]
    assert "face.verify-image" in record.getMessage()
    assert "stage=queued" in record.getMessage()


# -- cooperative cancellation between native calls ----------------------------------------------


def test_the_engine_stops_before_its_next_native_call_once_the_client_has_left():
    inner = FakeFaceEngine()
    engine = CancellableFaceEngine(inner)
    image = solid_image(1)

    with tracking() as state:
        engine.detect(image)
        state.gone.set()
        with pytest.raises(ClientDisconnectedError):
            engine.detect(image)

    assert inner.calls == 1  # the second call never reached the model


def test_the_engine_is_transparent_for_a_request_nobody_abandoned():
    inner = FakeFaceEngine()
    engine = CancellableFaceEngine(inner)

    assert engine.name == inner.name and engine.is_loaded()
    assert len(engine.detect(solid_image(1))) == 1
    assert engine.detect_primary(solid_image(1)) is not None
    with tracking():
        assert len(engine.detect(solid_image(1))) == 1
    assert inner.calls == 3


# -- what the caller sees ------------------------------------------------------------------------


def test_a_disconnect_is_a_499_with_its_own_code():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/gone")
    async def gone() -> None:
        raise ClientDisconnectedError("The client disconnected.")

    client = TestClient(app)

    assert client.get("/gone").status_code == 499
    assert client.get("/gone").json()["error"]["code"] == "client_disconnected"


def test_an_exception_inside_the_worker_thread_releases_the_slot_exactly_once():
    limiter = anyio.Semaphore(1)

    def native() -> None:
        raise RuntimeError("the model blew up")

    async def work() -> None:
        async with bounded_slot(limiter, timeout=5):
            await to_thread.run_sync(native)

    async def main() -> tuple[int, int]:
        with pytest.raises(RuntimeError, match="the model blew up"):
            await until_disconnect(request_leaving_after(None), work, what="test")
        after_first = limiter.value
        async with bounded_slot(limiter, timeout=1):  # usable again, and only once
            return after_first, limiter.value

    assert anyio.run(main) == (1, 0)


def test_a_slot_wait_that_times_out_is_busy_and_not_a_disconnect():
    """With a client that stays, the queue timeout is still the caller's `503 busy`."""
    limiter = anyio.Semaphore(1)

    async def work() -> None:
        async with bounded_slot(limiter, timeout=0.05):
            pass

    async def main() -> None:
        async with limiter:
            with pytest.raises(ServiceBusyError):
                await until_disconnect(request_leaving_after(None), work, what="test")

    anyio.run(main)
    assert limiter.value == 1


def test_a_running_request_is_not_cancelled_from_outside_so_its_cleanup_can_finish():
    """Cancelling lands in whatever is blocked at that moment - a provider's generator, say -
    and its cleanup then stops at the first await. A request that holds a slot is stopped by
    its own checks instead; until then it runs on, and what it cleans up, it cleans up whole."""
    limiter = anyio.Semaphore(1)
    cleaned_up: list[str] = []

    async def work() -> None:
        async with bounded_slot(limiter, timeout=5):
            try:
                await anyio.sleep(0.3)  # running: the client leaves while this is awaited
            finally:
                await anyio.sleep(0)  # a checkpoint, as closing a socket is
                cleaned_up.append("closed")

    async def main() -> None:
        with pytest.raises(ClientDisconnectedError):
            await until_disconnect(request_leaving_after(0.1), work, what="test")

    anyio.run(main)

    assert cleaned_up == ["closed"]
    assert limiter.value == 1
