"""Sampling from a real (synthetic) video file, through OpenCV."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import VideoDecodeError
from app.services.video import OpenCVFrameSampler


def write_video(
    path: Path, *, frames: int, fps: int = 30, size: tuple[int, int] = (320, 240)
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), "OpenCV was built without an mp4 writer"
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:, :, 0] = index % 256
        writer.write(frame)
    writer.release()
    return path


def test_sampling_spreads_frames_across_the_clip(tmp_path: Path, settings: Settings):
    settings.max_sampled_frames = 8
    path = write_video(tmp_path / "clip.mp4", frames=120)

    result = OpenCVFrameSampler(settings).sample(path)

    assert len(result.frames) <= 8
    assert result.fps == pytest.approx(30.0)
    assert result.total_frames == 120
    assert result.duration_seconds == pytest.approx(4.0, abs=0.1)
    indices = [frame.index for frame in result.frames]
    assert indices == sorted(indices)
    assert indices[0] < 20 and indices[-1] > 80  # first and last thirds are covered
    assert all(frame.image.shape[2] == 3 for frame in result.frames)


def test_short_clips_are_returned_whole(tmp_path: Path, settings: Settings):
    settings.max_sampled_frames = 24
    path = write_video(tmp_path / "short.mp4", frames=5)

    result = OpenCVFrameSampler(settings).sample(path)

    assert len(result.frames) == 5


def test_large_frames_are_downscaled(tmp_path: Path, settings: Settings):
    settings.frame_max_side = 160
    path = write_video(tmp_path / "big.mp4", frames=10, size=(640, 480))

    result = OpenCVFrameSampler(settings).sample(path)

    assert max(result.frames[0].image.shape[:2]) == 160


def test_long_clips_are_rejected(tmp_path: Path, settings: Settings):
    settings.max_video_seconds = 1.0
    path = write_video(tmp_path / "long.mp4", frames=120)

    with pytest.raises(VideoDecodeError, match="maximum"):
        OpenCVFrameSampler(settings).sample(path)


def test_unreadable_file_raises(tmp_path: Path, settings: Settings):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video at all")

    with pytest.raises(VideoDecodeError):
        OpenCVFrameSampler(settings).sample(path)


# -- the decode cap ------------------------------------------------------------------------
#
# `max_video_seconds` and `max_decoded_frames` are two limits on one clip, and they only
# agree at 30 fps: 60 s x 30 fps is the 1800-frame default. A 60 fps clip of 40 s passes the
# first and is cut off by the second after half of it. Small numbers here, same shape.


def test_a_clip_longer_than_the_decode_cap_is_sampled_across_what_was_decoded(
    tmp_path: Path, settings: Settings
):
    """The stride came from the whole clip, so decoding stopped before it was used up.

    400 frames with a cap of 200 and a target of 10 gave a stride of 40: five frames,
    the last at index 160, not the ten that were asked for. The stride now comes from
    the part that will actually be decoded.
    """
    settings.max_decoded_frames = 200
    settings.max_sampled_frames = 10
    path = write_video(tmp_path / "fast.mp4", frames=400, fps=60, size=(64, 48))

    result = OpenCVFrameSampler(settings).sample(path)

    assert len(result.frames) == 10
    assert 180 <= result.frames[-1].index < 200  # spread to the cap, never past it
    assert result.total_frames == 400  # what the clip is, not what was read


def test_a_clip_cut_off_by_the_decode_cap_is_reported_as_truncated(
    tmp_path: Path, settings: Settings
):
    settings.max_decoded_frames = 200
    path = write_video(tmp_path / "fast.mp4", frames=400, fps=60, size=(64, 48))

    assert OpenCVFrameSampler(settings).sample(path).truncated is True


@pytest.mark.parametrize(
    ("frames", "truncated"),
    [(100, False), (199, False), (200, False), (201, True)],
    ids=["well-inside", "one-under", "exactly-the-cap", "one-over"],
)
def test_truncated_means_there_was_more_to_read_and_not_that_the_cap_was_reached(
    tmp_path: Path, settings: Settings, frames: int, truncated: bool
):
    """A clip of exactly `max_decoded_frames` was read whole; one frame more was not."""
    settings.max_decoded_frames = 200
    path = write_video(tmp_path / "edge.mp4", frames=frames, size=(64, 48))

    assert OpenCVFrameSampler(settings).sample(path).truncated is truncated


def test_an_unmarked_clip_cut_off_by_the_cap_is_reported_too(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    """No frame count in the container - a browser's WebM - and a clip longer than the cap."""
    settings.max_decoded_frames = 200
    path = write_video(tmp_path / "unmarked.mp4", frames=400, fps=60, size=(64, 48))
    real_get = cv2.VideoCapture.get

    def blind(self, prop):  # noqa: ANN001 - patching an OpenCV method
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return real_get(self, prop)

    monkeypatch.setattr(cv2.VideoCapture, "get", blind)

    result = OpenCVFrameSampler(settings).sample(path)

    assert result.truncated is True
    assert len(result.frames) > 0


def test_a_clip_whose_container_reports_no_length_is_still_measured(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    """The documented 60-second limit has to apply to the files this service is sent.

    A WebM written by a browser's MediaRecorder routinely reports neither a frame
    count nor a duration, so the check before decoding saw nothing to check and
    the limit silently stopped applying to exactly those clips. Once the frames
    are decoded the length is known, and it applies again.
    """
    settings.max_video_seconds = 2.0
    settings.max_sampled_frames = 8
    path = write_video(tmp_path / "unmarked.mp4", frames=150, fps=30)

    real_get = cv2.VideoCapture.get

    def blind(self, prop):  # noqa: ANN001 - patching an OpenCV method
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return real_get(self, prop)

    monkeypatch.setattr(cv2.VideoCapture, "get", blind)

    with pytest.raises(VideoDecodeError) as refusal:
        OpenCVFrameSampler(settings).sample(path)

    assert refusal.value.code == "video_decode_failed"
    assert refusal.value.details["duration_seconds"] > 2.0


def test_a_clip_inside_the_limit_still_passes_when_unmarked(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    settings.max_video_seconds = 60.0
    settings.max_sampled_frames = 8
    path = write_video(tmp_path / "short-unmarked.mp4", frames=60, fps=30)

    real_get = cv2.VideoCapture.get

    def blind(self, prop):  # noqa: ANN001 - patching an OpenCV method
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return real_get(self, prop)

    monkeypatch.setattr(cv2.VideoCapture, "get", blind)

    result = OpenCVFrameSampler(settings).sample(path)

    assert len(result.frames) > 0
    assert result.duration_seconds == pytest.approx(2.0, abs=0.2)


# -- a frame rate nobody believes -----------------------------------------------------------
#
# A container with no frame count has one worked out for it: duration x frame rate. A
# Matroska stream with no default frame duration reports its time base as its rate - 1000 -
# so a five-second, 150-frame clip is "4918 frames at 1000 fps". The rate was thrown away
# as implausible and the count that came from it was kept.


def with_container_saying(monkeypatch: pytest.MonkeyPatch, *, fps: float, frames: float) -> None:
    real_get = cv2.VideoCapture.get

    def claimed(self, prop):  # noqa: ANN001 - patching an OpenCV method
        if prop == cv2.CAP_PROP_FPS:
            return fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return frames
        return real_get(self, prop)

    monkeypatch.setattr(cv2.VideoCapture, "get", claimed)


@pytest.mark.parametrize("wanted", [24, 60], ids=["similarity", "liveness"])
def test_a_frame_count_worked_out_from_a_rate_nobody_believes_does_not_set_the_stride(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, wanted: int
):
    """The stride was 1800 // 24 = 75, so 150 real frames gave two samples.

    Two frames is under `min_frames_with_face`: every such clip was `inconclusive`, and with
    a challenge its five samples were `not_enough_frames`, whoever was in it.
    """
    path = write_video(tmp_path / "matroska-like.mp4", frames=150, fps=30, size=(64, 48))
    with_container_saying(monkeypatch, fps=1000.0, frames=4918.0)

    result = OpenCVFrameSampler(settings).sample(path, max_frames=wanted)

    assert len(result.frames) >= 24
    assert result.frames[-1].index > 100  # and they reach the end of the clip
    assert result.fps is None
    assert result.total_frames == 150  # what was read, not what the bad rate implied
    assert result.duration_seconds == pytest.approx(5.0, abs=0.2)


def test_a_clip_whose_rate_is_not_believed_is_still_held_to_the_length_limit(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    """Without a rate there was no duration, and without a duration no limit applied."""
    settings.max_video_seconds = 2.0
    path = write_video(tmp_path / "slow-motion.mp4", frames=150, fps=30, size=(64, 48))
    with_container_saying(monkeypatch, fps=250.0, frames=150.0)

    with pytest.raises(VideoDecodeError) as refusal:
        OpenCVFrameSampler(settings).sample(path)

    assert refusal.value.details["duration_seconds"] == pytest.approx(5.0, abs=0.2)


def test_a_short_clip_whose_rate_is_not_believed_is_read(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    settings.max_video_seconds = 60.0
    path = write_video(tmp_path / "slow-motion.mp4", frames=150, fps=30, size=(64, 48))
    with_container_saying(monkeypatch, fps=250.0, frames=150.0)

    result = OpenCVFrameSampler(settings).sample(path)

    assert len(result.frames) == settings.max_sampled_frames
    assert result.truncated is False
