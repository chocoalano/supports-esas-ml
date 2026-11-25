"""A request nobody is waiting for any more is not worked on.

Starlette does not cancel a handler when its client goes away, so an abandoned request
used to wait in the queue, take a slot, run all of its inference, and throw the answer
away - for nobody, while the people still waiting waited longer.

What is done about it depends on how far the request got:

* waiting for a slot       - dropped at once; it never takes one. The only stage that is
                             cancelled: nothing is running yet, so there is nothing to harm.
* between two native calls - stopped before the next one (`check_abandoned`, which the
                             engine wrapper below calls). Cooperative: the code that
                             would be interrupted agrees to be, at a point where it is safe.
                             A running request is never cancelled from outside: cancellation
                             lands in whatever code is blocked at that moment, and a provider's
                             own cleanup stops at its first await.
* inside a native call     - left to finish. ONNX Runtime and CTranslate2 cannot be
                             interrupted from outside, and killing a thread that is
                             inside one is not safe. Its slot is held until it returns
                             and released then, once; its result is thrown away. Reading
                             a clip is many such calls - one per frame - and is stopped
                             between two of them like everything else.

Nothing here is hard cancellation. A request abandoned inside a native call still costs
that call; the saving is every call after it, and every slot nobody was going to use.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, TypeVar

import anyio

from app.core.errors import ClientDisconnectedError

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from starlette.requests import Request

    from app.services.face_engine import DetectedFace, FaceEngine
    from app.services.video import FrameSampler, SampledVideo

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: How often a request is asked whether its client is still there. A disconnect is
#: noticed within this, and the poll itself is a non-blocking check of the socket.
POLL_SECONDS = 0.25


@dataclass
class Abandonment:
    """Shared by a request's own task, the task watching it, and the worker thread."""

    #: Set when the client has gone. A `threading.Event`, because a worker thread reads it.
    gone: Event = field(default_factory=Event)
    #: Where the request had got to: starting, queued (waiting for a slot) or running.
    stage: str = "starting"


_current: ContextVar[Abandonment | None] = ContextVar("fsa_abandonment", default=None)


@contextmanager
def tracking() -> Iterator[Abandonment]:
    """Make `check_abandoned` and `mark_stage` mean this request, in this context.

    The context is copied into a worker thread by `anyio.to_thread.run_sync`, so
    the thread sees the same `Abandonment` as the task that started it.
    """
    state = Abandonment()
    token = _current.set(state)
    try:
        yield state
    finally:
        _current.reset(token)


def mark_stage(stage: str) -> None:
    if (state := _current.get()) is not None:
        state.stage = stage


def check_abandoned() -> None:
    """Raise `ClientDisconnectedError` if nobody is waiting for this request any more.

    Called where stopping is safe: between native calls, never inside one. A no-op for
    a request that is not being tracked (a script, a test, startup warm-up).
    """
    if (state := _current.get()) is not None and state.gone.is_set():
        raise ClientDisconnectedError("The client disconnected before the answer was ready.")


async def until_disconnect(request: Request, work: Callable[[], Awaitable[T]], *, what: str) -> T:
    """Run `work()` for `request`, and stop it if the client goes away first.

    The result of a request whose client has left is discarded and
    `ClientDisconnectedError` raised in its place. Any other error `work` raises arrives
    as it was, not wrapped in the exception group a task group would make of it.

    `what` names the route in the one log line an abandonment produces. The line carries
    the stage and the time - never the payload.
    """
    started = time.perf_counter()
    result: list[T] = []

    with tracking() as state:
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(_watch, request, state, group.cancel_scope)
                result.append(await work())
                group.cancel_scope.cancel()  # the answer is ready: stop watching
        except BaseException as exc:
            if not state.gone.is_set():
                raise _single(exc) from None

        if state.gone.is_set():
            logger.info(
                "client disconnected: %s abandoned at stage=%s after %.1fs%s",
                what,
                state.stage,
                time.perf_counter() - started,
                " (finished anyway; the result is discarded)" if result else "",
            )
            raise ClientDisconnectedError("The client disconnected before the answer was ready.")

    return result[0]


async def _watch(request: Request, state: Abandonment, scope: anyio.CancelScope) -> None:
    while not await request.is_disconnected():
        await anyio.sleep(POLL_SECONDS)

    state.gone.set()

    # Cancelling is for work that is only waiting. Once it holds a slot it is running,
    # and a cancellation is delivered into whatever code is blocked at that moment -
    # a provider's own generator, say, whose cleanup then stops at its first await and
    # leaves a socket half closed. So a running request is not cancelled: it is stopped
    # by its own checks (`check_abandoned`), at points where stopping is safe.
    if state.stage != "running":
        scope.cancel()


def _single(exc: BaseException) -> BaseException:
    """The one error inside the group a task group raised, if there is only one."""
    while (inner := getattr(exc, "exceptions", None)) is not None and len(inner) == 1:
        exc = inner[0]

    return exc


class CancellableFaceEngine:
    """A `FaceEngine` that asks, before each native call, whether anybody still wants it.

    It wraps the engine instead of changing the services that call it, so the pipeline
    stays exactly as it was: every call it makes goes through here, and the one that
    would have run for nobody is the one that raises.
    """

    def __init__(self, inner: FaceEngine) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    def is_loaded(self) -> bool:
        return self._inner.is_loaded()

    def load(self) -> None:
        self._inner.load()

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        check_abandoned()
        return self._inner.detect(image)

    def detect_primary(self, image: np.ndarray) -> DetectedFace | None:
        check_abandoned()
        return self._inner.detect_primary(image)


class CancellableFrameSampler:
    """A `FrameSampler` that is not started for a client that has already gone.

    This keeps the work from beginning. Once it has begun, it is the sampler's own to
    stop: `OpenCVFrameSampler` reads a clip one frame per native call and asks
    `check_abandoned` between two of them, so what cannot be interrupted is one frame's
    decode, not the clip's.
    """

    def __init__(self, inner: FrameSampler) -> None:
        self._inner = inner

    def sample(self, path: Path, max_frames: int | None = None) -> SampledVideo:
        check_abandoned()
        return self._inner.sample(path, max_frames)
