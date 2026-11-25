"""The process-wide objects are built once, however many requests arrive first.

They were plain `lru_cache` functions, and a sync dependency runs in the thread pool. A cache
does not hold a lock while its function runs: threads that miss together each build their own
object, and all but one are handed something nobody else shares. For the inference limiter
that is a private semaphore - the concurrency cap not applying to the first burst after a
restart, which is when everybody clocks in. For the engine it is the model loaded twice.
"""

from __future__ import annotations

import threading
import time

import pytest

from app.api import deps


def first_calls_from_many_threads(get, threads: int = 8) -> list[object]:
    """What `get()` returns to each of `threads` callers that all arrive before it is built."""
    start = threading.Barrier(threads)
    results: list[object] = []

    def call() -> None:
        start.wait()
        results.append(get())

    workers = [threading.Thread(target=call) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    return results


@pytest.fixture
def slow_to_build(monkeypatch: pytest.MonkeyPatch):
    """Make a constructor take long enough for every thread to be inside it at once."""

    def slow(name: str) -> list[object]:
        built: list[object] = []
        real = getattr(deps, name)

        def construct(*args, **kwargs):
            time.sleep(0.05)
            built.append(real(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(deps, name, construct)
        return built

    return slow


def test_a_burst_of_first_requests_shares_one_inference_limiter(slow_to_build):
    built = slow_to_build("Semaphore")
    deps.get_inference_limiter.cache_clear()

    handed_out = first_calls_from_many_threads(deps.get_inference_limiter)

    assert len({id(limiter) for limiter in handed_out}) == 1
    assert len(built) == 1
    deps.get_inference_limiter.cache_clear()


def test_a_burst_of_first_requests_shares_one_face_engine(slow_to_build):
    built = slow_to_build("OpenCvFaceEngine")
    deps.get_face_engine.cache_clear()

    handed_out = first_calls_from_many_threads(deps.get_face_engine)

    assert len({id(engine) for engine in handed_out}) == 1
    assert len(built) == 1
    deps.get_face_engine.cache_clear()


def test_a_burst_of_first_requests_shares_one_rate_limiter(slow_to_build):
    built = slow_to_build("FixedWindowLimiter")
    deps.limiter_for.cache_clear()

    handed_out = first_calls_from_many_threads(lambda: deps.limiter_for(7))

    assert len({id(limiter) for limiter in handed_out}) == 1
    assert len(built) == 1
    assert deps.limiter_for(8) is not handed_out[0]  # still one per configured rate
    deps.limiter_for.cache_clear()


def test_a_burst_of_first_requests_shares_one_frame_sampler_and_one_challenge_service(
    slow_to_build,
):
    for name, get in (
        ("OpenCVFrameSampler", deps.get_frame_sampler),
        ("ChallengeService", deps.get_challenge_service),
    ):
        built = slow_to_build(name)
        get.cache_clear()

        handed_out = first_calls_from_many_threads(get)

        assert len({id(item) for item in handed_out}) == 1, name
        assert len(built) == 1, name
        get.cache_clear()


def test_the_cache_can_still_be_cleared_and_overridden():
    """Tests rely on both: `cache_clear()`, and the function object as a dependency key."""
    first = deps.get_inference_limiter()
    deps.get_inference_limiter.cache_clear()

    assert deps.get_inference_limiter() is not first
    assert deps.get_inference_limiter() is deps.get_inference_limiter()
    deps.get_inference_limiter.cache_clear()
