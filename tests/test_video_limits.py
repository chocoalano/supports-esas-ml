"""What one clip may cost: the size of its frames, and the time it takes to read them.

A photo has had a pixel cap since a 240 KB PNG took 590 MB to decode. A clip had none, and a
frame is decoded at full size before it is shrunk: an 813 KB mp4 of five 8000 x 8000 frames took
the sampler to 1047 MB (92 MB for an ordinary clip), at 0.16 s a frame - so 1800 of them held
an inference slot for minutes, with nothing to stop it and nobody able to interrupt it.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.core.disconnect import tracking
from app.core.errors import ClientDisconnectedError, PayloadTooLargeError
from app.services.video import OpenCVFrameSampler, VideoDecodeTimeoutError


def write_video(path: Path, *, frames: int, size: tuple[int, int] = (320, 240)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    assert writer.isOpened(), "OpenCV was built without an mp4 writer"
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:, :, 0] = index % 256
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts the frames OpenCV is asked to decode, one entry per `read()`."""
    calls: list[int] = []
    real_read = cv2.VideoCapture.read

    def counted(self, *args):  # noqa: ANN001 - patching an OpenCV method
        calls.append(len(calls))
        return real_read(self, *args)

    monkeypatch.setattr(cv2.VideoCapture, "read", counted)
    return calls


# -- frame size -----------------------------------------------------------------------------


def test_a_clip_of_frames_over_the_cap_is_refused_before_one_is_decoded(
    tmp_path: Path, settings: Settings, reads: list[int]
):
    settings.frame_max_pixels = 320 * 240 - 1
    path = write_video(tmp_path / "big.mp4", frames=10)

    with pytest.raises(PayloadTooLargeError) as refusal:
        OpenCVFrameSampler(settings).sample(path)

    assert reads == []  # the size came from the container, not from a decoded frame
    assert refusal.value.status_code == 413
    assert refusal.value.details == {"width": 320, "height": 240, "max_pixels": 320 * 240 - 1}


def test_frames_exactly_at_the_cap_are_read(tmp_path: Path, settings: Settings):
    settings.frame_max_pixels = 320 * 240
    path = write_video(tmp_path / "edge.mp4", frames=10)

    assert len(OpenCVFrameSampler(settings).sample(path).frames) == 10


def test_a_cap_of_zero_turns_the_check_off(tmp_path: Path, settings: Settings):
    settings.frame_max_pixels = 0
    path = write_video(tmp_path / "any.mp4", frames=10, size=(640, 480))

    assert len(OpenCVFrameSampler(settings).sample(path).frames) == 10


def test_a_container_that_declares_no_size_is_stopped_at_its_first_frame(
    tmp_path: Path, settings: Settings, reads: list[int], monkeypatch: pytest.MonkeyPatch
):
    """The declared size is a claim. What was actually decoded is checked as well."""
    settings.frame_max_pixels = 320 * 240 - 1
    path = write_video(tmp_path / "unmarked.mp4", frames=10)
    real_get = cv2.VideoCapture.get

    def sizeless(self, prop):  # noqa: ANN001 - patching an OpenCV method
        if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            return 0.0
        return real_get(self, prop)

    monkeypatch.setattr(cv2.VideoCapture, "get", sizeless)

    with pytest.raises(PayloadTooLargeError):
        OpenCVFrameSampler(settings).sample(path)

    assert len(reads) == 1


def test_the_default_cap_admits_a_4k_frame_and_not_an_8k_one():
    cap = Settings(_env_file=None).frame_max_pixels

    assert 4096 * 2160 <= cap < 7680 * 4320


# -- time ------------------------------------------------------------------------------------


@pytest.fixture
def slow_reads(monkeypatch: pytest.MonkeyPatch, reads: list[int]) -> list[int]:
    """Every frame takes 20 ms to decode."""
    counted = cv2.VideoCapture.read

    def slow(self, *args):  # noqa: ANN001 - patching an OpenCV method
        time.sleep(0.02)
        return counted(self, *args)

    monkeypatch.setattr(cv2.VideoCapture, "read", slow)
    return reads


def test_a_clip_that_takes_too_long_to_read_is_given_up_on(
    tmp_path: Path, settings: Settings, slow_reads: list[int]
):
    settings.video_decode_budget_seconds = 0.1
    path = write_video(tmp_path / "slow.mp4", frames=100, size=(64, 48))

    with pytest.raises(VideoDecodeTimeoutError) as refusal:
        OpenCVFrameSampler(settings).sample(path)

    assert len(slow_reads) < 50  # stopped part-way, not after the whole clip
    assert (refusal.value.status_code, refusal.value.code) == (504, "processing_timeout")
    assert refusal.value.details == {"stage": "video_decode", "budget_seconds": 0.1}


def test_a_budget_of_zero_lets_a_clip_take_as_long_as_it_takes(
    tmp_path: Path, settings: Settings, slow_reads: list[int]
):
    settings.video_decode_budget_seconds = 0
    path = write_video(tmp_path / "slow.mp4", frames=20, size=(64, 48))

    assert len(OpenCVFrameSampler(settings).sample(path).frames) == 20


def test_an_ordinary_clip_is_nowhere_near_the_default_budget(tmp_path: Path):
    settings = Settings(_env_file=None)
    path = write_video(tmp_path / "ordinary.mp4", frames=150)

    assert len(OpenCVFrameSampler(settings).sample(path).frames) > 0
    assert settings.video_decode_budget_seconds >= 10


# -- a client that left ------------------------------------------------------------------------


def test_reading_stops_between_frames_once_the_client_has_gone(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, reads: list[int]
):
    """A clip is read one frame per native call, so it can be stopped between two of them."""
    path = write_video(tmp_path / "abandoned.mp4", frames=100, size=(64, 48))
    counted = cv2.VideoCapture.read

    with tracking() as state:

        def leaving(self, *args):  # noqa: ANN001 - patching an OpenCV method
            if len(reads) == 3:
                state.gone.set()
            return counted(self, *args)

        monkeypatch.setattr(cv2.VideoCapture, "read", leaving)

        with pytest.raises(ClientDisconnectedError):
            OpenCVFrameSampler(settings).sample(path)

    assert len(reads) == 4  # the read that was under way finished; no other began
