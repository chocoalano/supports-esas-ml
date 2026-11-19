"""Face and Liveness give up waiting for the model, and say so, instead of waiting for ever.

Under a burst - everyone clocking in at 08:00 - requests used to queue until the caller's own
timeout gave up on them, and were then run anyway, for nobody. The bounded wait is
`tests/test_concurrency.py`'s; these are the places in Face that use it.
"""

from __future__ import annotations

import anyio
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.errors import ServiceBusyError
from app.services.liveness import LivenessService
from app.services.verification import ReferenceUpload, VerificationService
from tests.conftest import png_bytes

# -- every place that waits ---------------------------------------------------------------------


def references() -> list[ReferenceUpload]:
    return [
        ReferenceUpload(index, f"ref-{index}.png", png_bytes(1, variant=index + 1))
        for index in range(5)
    ]


def test_a_photo_check_waiting_for_the_model_gives_up_without_using_it(settings, engine, sampler):

    patient = settings.model_copy(update={"inference_queue_timeout_seconds": 0.05})
    limiter = anyio.Semaphore(1)
    service = VerificationService(engine=engine, sampler=sampler, settings=patient, limiter=limiter)

    async def main() -> None:
        async with limiter:  # somebody else is using the model
            with pytest.raises(ServiceBusyError):
                await service.verify_image(references(), png_bytes(1, variant=99))

    anyio.run(main)

    assert engine.calls == 0


def test_a_clip_check_waiting_for_the_model_gives_up_without_using_it(
    settings, engine, sampler, tmp_path
):

    patient = settings.model_copy(update={"inference_queue_timeout_seconds": 0.05})
    limiter = anyio.Semaphore(1)
    service = VerificationService(engine=engine, sampler=sampler, settings=patient, limiter=limiter)

    async def main() -> None:
        async with limiter:
            with pytest.raises(ServiceBusyError):
                await service.verify(references(), tmp_path / "clip.webm")

    anyio.run(main)

    assert engine.calls == 0


def test_a_liveness_check_waiting_for_the_model_gives_up_without_using_it(
    settings, engine, sampler, challenges, tmp_path
):

    patient = settings.model_copy(update={"inference_queue_timeout_seconds": 0.05})
    limiter = anyio.Semaphore(1)
    service = LivenessService(engine=engine, sampler=sampler, settings=patient, limiter=limiter)
    challenge, _ = challenges.issue()

    async def main() -> None:
        async with limiter:
            with pytest.raises(ServiceBusyError):
                await service.verify(challenge, tmp_path / "clip.webm")

    anyio.run(main)

    assert engine.calls == 0


# -- the settings --------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_the_face_wait_must_be_a_finite_number_of_seconds_or_zero(value):
    with pytest.raises(ValidationError, match="inference_queue_timeout_seconds"):
        Settings(inference_queue_timeout_seconds=float(value))


def test_zero_turns_the_face_wait_bound_off():
    assert Settings(inference_queue_timeout_seconds=0).inference_queue_timeout_seconds == 0
