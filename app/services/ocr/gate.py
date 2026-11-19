"""Admission to OCR: a bounded queue in front of a semaphore that belongs to OCR alone."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio import Semaphore

from app.core.concurrency import bounded_slot
from app.core.errors import ServiceBusyError


class OcrGate:
    """`max_concurrent` requests at once, `max_queued` more allowed to wait, the rest refused.

    Its own semaphore and nobody else's: `get_inference_limiter()` is Face's and the STT/TTS
    limiters are Speech's, so a burst of documents cannot take a slot an attendance check was
    waiting for, nor the other way round.

    A refusal costs nothing: no upload has been read for it, and it says when to try again.
    Everything here runs on the event loop with no `await` between a check and the update it
    guards, so the waiting count needs no lock.
    """

    def __init__(self, *, max_concurrent: int, max_queued: int, queue_timeout: float) -> None:
        self._limiter = Semaphore(max(1, max_concurrent))
        self._max_queued = max_queued
        self._timeout = queue_timeout
        self.waiting = 0

    @property
    def free(self) -> int:
        return self._limiter.value

    @property
    def is_full(self) -> bool:
        """No slot free and no room left in the queue: the next request is refused."""
        return self._limiter.value == 0 and self.waiting >= self._max_queued

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        if self.is_full:
            raise ServiceBusyError(
                "The OCR queue is full; try again shortly.",
                retry_after_seconds=max(1, math.ceil(self._timeout)),
            )

        self.waiting += 1
        counted = True
        try:
            async with bounded_slot(self._limiter, timeout=self._timeout):
                self.waiting -= 1
                counted = False
                yield
        finally:
            if counted:
                self.waiting -= 1
