"""Waiting for a slot, for no longer than a caller would wait for the answer."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio import Semaphore, fail_after

from app.core.disconnect import mark_stage
from app.core.errors import ServiceBusyError


@asynccontextmanager
async def bounded_slot(limiter: Semaphore, *, timeout: float) -> AsyncIterator[None]:
    """Hold one slot of `limiter`, waiting at most `timeout` seconds for it.

    Raises `ServiceBusyError` when none came free - before any work was done, so
    a refused request costs nothing. 0 waits for as long as it takes, which is
    what a plain `async with limiter` always did.

    Only the *wait* is bounded. Once the slot is held the work is the caller's to
    bound (the TTS wall-clock, the audio length cap), and a timeout that cut it
    short would throw away what had already been paid for.
    """
    mark_stage("queued")

    if timeout <= 0:
        async with limiter:
            mark_stage("running")
            yield
        return

    try:
        with fail_after(timeout):
            await limiter.acquire()
    except TimeoutError as exc:
        raise ServiceBusyError(
            "The service is busy; try again shortly.",
            # As long as it just waited: a queue that stayed full that long is
            # unlikely to have emptied a moment later.
            retry_after_seconds=max(1, math.ceil(timeout)),
        ) from exc

    mark_stage("running")
    try:
        yield
    finally:
        limiter.release()
