"""The fixed-window limiter's memory.

It counts in a dict that lives as long as the process. Without forgetting, every
caller and workspace ever seen is held until restart - one bucket per distinct
`X-Tenant`, each a few hundred bytes - while a bucket past its window already
says nothing: the next hit starts a fresh one.
"""

from __future__ import annotations

import pytest

from app.api.throttle import FixedWindowLimiter, RateLimitedError


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("app.api.throttle.time.monotonic", lambda: now[0])
    return now


def buckets_held(limiter: FixedWindowLimiter) -> int:
    return len(limiter._hits)


def test_buckets_past_their_window_are_forgotten(clock):
    limiter = FixedWindowLimiter(5, window_seconds=60)
    for index in range(1000):
        limiter.hit(f"key|tenant-{index}")
    assert buckets_held(limiter) == 1000

    clock[0] += 61
    limiter.hit("key|a-caller-who-arrives-later")

    assert buckets_held(limiter) == 1


def test_a_bucket_still_inside_its_window_survives_the_sweep(clock):
    """Forgetting must never be a way out of the limit."""
    limiter = FixedWindowLimiter(2, window_seconds=60)
    limiter.hit("early")  # the first hit sweeps, and schedules the next sweep 60s on

    clock[0] += 50
    limiter.hit("busy")
    limiter.hit("busy")

    clock[0] += 11  # 61s on: a sweep is due, and "busy" is 11s into its window
    limiter.hit("somebody-else")

    assert buckets_held(limiter) == 2  # "early" went; "busy" and "somebody-else" stayed
    with pytest.raises(RateLimitedError):
        limiter.hit("busy")


def test_a_caller_over_the_limit_is_free_again_once_its_window_has_passed(clock):
    limiter = FixedWindowLimiter(1, window_seconds=60)
    limiter.hit("caller")
    with pytest.raises(RateLimitedError):
        limiter.hit("caller")

    clock[0] += 60
    limiter.hit("caller")  # does not raise


# -- saying when to come back -------------------------------------------------
#
# A caller that is over its rate was told how long to wait only inside the JSON
# body. `503 busy` carries a `Retry-After` header; the 429 did not, so a client
# - or a proxy - that honours the header retried at once, and stayed refused.


def test_a_refusal_carries_the_seconds_until_the_window_resets_as_a_header(clock):
    limiter = FixedWindowLimiter(1, window_seconds=60)
    limiter.hit("caller")
    clock[0] += 20

    with pytest.raises(RateLimitedError) as refusal:
        limiter.hit("caller")

    assert refusal.value.details["retry_after_seconds"] == 41
    assert refusal.value.headers == {"Retry-After": "41"}


def test_waiting_as_long_as_the_header_says_is_enough(clock):
    limiter = FixedWindowLimiter(1, window_seconds=60)
    limiter.hit("caller")
    clock[0] += 59.5

    with pytest.raises(RateLimitedError) as refusal:
        limiter.hit("caller")

    clock[0] += int(refusal.value.headers["Retry-After"])
    limiter.hit("caller")  # admitted: the header never names a moment that is too early
