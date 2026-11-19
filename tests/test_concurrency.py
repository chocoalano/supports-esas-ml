"""The bounded wait itself: a slot that frees in time, one that does not, and what the caller sees.

Inference, transcription and synthesis are each bounded by a semaphore, and waiting for it had no
limit. A wait is bounded now, and past it the answer is a 503 `busy` that says when to try again.
This file is the same on every branch that has the helper: it tests the helper, not a service.
"""

from __future__ import annotations

import time

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.concurrency import bounded_slot
from app.core.errors import ServiceBusyError, register_exception_handlers

# -- the helper ---------------------------------------------------------------------------


def test_a_slot_that_frees_in_time_is_taken():

    async def main() -> list[float]:
        limiter = anyio.Semaphore(1)
        waited: list[float] = []

        async def holder() -> None:
            async with limiter:
                await anyio.sleep(0.05)

        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await anyio.sleep(0.01)  # the holder has the slot
            started = time.perf_counter()
            async with bounded_slot(limiter, timeout=1.0):
                waited.append(time.perf_counter() - started)

        return waited

    (waited,) = anyio.run(main)

    assert 0.02 < waited < 0.5


def test_a_slot_that_does_not_free_in_time_is_refused_as_busy():

    async def main() -> tuple[float, int]:
        limiter = anyio.Semaphore(1)
        async with limiter:
            started = time.perf_counter()
            with pytest.raises(ServiceBusyError) as refusal:
                async with bounded_slot(limiter, timeout=0.05):
                    raise AssertionError("ran without a slot")

        return time.perf_counter() - started, refusal.value.details["retry_after_seconds"]

    elapsed, retry_after = anyio.run(main)

    assert elapsed < 0.5  # it gave up at the limit, it did not wait for the holder
    assert retry_after >= 1


def test_a_refused_wait_does_not_leak_or_steal_a_slot():
    """The semaphore is exactly as it was: nothing taken, nothing given."""

    async def main() -> tuple[int, int]:
        limiter = anyio.Semaphore(1)
        async with limiter:
            with pytest.raises(ServiceBusyError):
                async with bounded_slot(limiter, timeout=0.02):
                    pass
            held = limiter.value
        return held, limiter.value

    assert anyio.run(main) == (0, 1)


def test_the_slot_is_given_back_when_the_work_fails():

    async def main() -> int:
        limiter = anyio.Semaphore(1)
        with pytest.raises(RuntimeError):
            async with bounded_slot(limiter, timeout=1.0):
                raise RuntimeError("the work failed")
        return limiter.value

    assert anyio.run(main) == 1


def test_a_timeout_of_zero_waits_as_long_as_it_takes():
    """The convention the other limits have: 0 turns the bound off."""

    async def main() -> float:
        limiter = anyio.Semaphore(1)

        async def holder() -> None:
            async with limiter:
                await anyio.sleep(0.1)

        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await anyio.sleep(0.01)
            started = time.perf_counter()
            async with bounded_slot(limiter, timeout=0):
                return time.perf_counter() - started

    assert anyio.run(main) > 0.05


# -- what the caller sees -----------------------------------------------------------------------


def test_busy_is_a_503_that_says_when_to_retry():

    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/busy")
    async def busy() -> None:
        raise ServiceBusyError("Too busy.", retry_after_seconds=7)

    response = TestClient(app).get("/busy")

    assert response.status_code == 503
    assert response.headers["retry-after"] == "7"
    assert response.json()["error"]["code"] == "busy"
    assert response.json()["error"]["details"] == {"retry_after_seconds": 7}
