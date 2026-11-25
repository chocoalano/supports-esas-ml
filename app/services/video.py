"""Frame sampling from an uploaded video clip."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from app.core.config import Settings
from app.core.disconnect import check_abandoned
from app.core.errors import AppError, PayloadTooLargeError, VideoDecodeError
from app.services.media import downscale

logger = logging.getLogger(__name__)


class VideoDecodeTimeoutError(AppError):
    """Reading the clip took longer than a clip is given.

    504 and not 422: nothing says the clip is wrong - a busy host reads an ordinary one
    slowly too - only that the answer would have come after anybody was still waiting.
    """

    code = "processing_timeout"
    status_code = 504


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_seconds: float | None
    image: np.ndarray


@dataclass
class SampledVideo:
    frames: list[SampledFrame] = field(default_factory=list)
    fps: float | None = None
    total_frames: int | None = None
    duration_seconds: float | None = None
    #: The clip had more frames than `max_decoded_frames`, so the rest were never read.
    #: `total_frames` and `duration_seconds` still describe the whole clip when its
    #: container says how long it is. When it does not - a browser's WebM, or a frame
    #: rate that was not believed - they describe the part that was read, which is all
    #: that is known of it.
    truncated: bool = False


#: Boxes an ISO base media file (mp4, mov, 3gp) may start with. `ftyp` on anything
#: recent; QuickTime files from older cameras start with one of the others.
_ISO_MEDIA_BOXES = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
#: How much of a file `container_of` needs: the longest of the signatures below.
CONTAINER_HEAD_BYTES = 12


def container_of(head: bytes) -> str | None:
    """Which supported container starts with these bytes, or None.

    The decoder is not asked. FFmpeg tells what a file is from its content *and* its
    name, and among the things it can take a file for are lists of other files: an HLS
    playlist, a concat script (known by its first line alone), an SDP description. A
    clip that was one of those made the sampler decode whatever it named - a path on
    this server. Every container this service supports starts with fixed bytes, none
    of those formats does, and so only a file that starts like a container is opened.
    """
    if len(head) < CONTAINER_HEAD_BYTES:
        return None
    if head[:4] == b"\x1a\x45\xdf\xa3":  # EBML: Matroska and WebM
        return "matroska"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if head[4:8] in _ISO_MEDIA_BOXES:
        return "iso_media"

    return None


def truncation_warning(sampled: SampledVideo, limit: int) -> str:
    """What to tell the caller about a clip that was only read as far as the decode cap."""
    seconds = f" (about {limit / sampled.fps:.0f}s)" if sampled.fps else ""

    return (
        f"Only the first {limit} frames{seconds} of the clip were examined: it is longer "
        f"than the decode limit (FSA_MAX_DECODED_FRAMES={limit}). Anything that happens "
        "after that point was never looked at."
    )


class FrameSampler(Protocol):
    def sample(self, path: Path, max_frames: int | None = None) -> SampledVideo: ...


class OpenCVFrameSampler:
    """Decodes sequentially and keeps a bounded, evenly spread set of frames.

    Sequential decoding is used instead of frame seeking because seeking is
    unreliable for the VP8/VP9 WebM files produced by browser MediaRecorder.
    Memory stays bounded: whenever the kept list grows past twice the target the
    stride is doubled and every other frame is dropped.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def sample(self, path: Path, max_frames: int | None = None) -> SampledVideo:
        import cv2

        try:
            with path.open("rb") as handle:
                head = handle.read(CONTAINER_HEAD_BYTES)
        except OSError:
            head = b""
        if container_of(head) is None:
            raise VideoDecodeError(
                "The video could not be opened. Supported containers: mp4, webm, mov, mkv, avi.",
                details={"reason": "unrecognised_container"},
            )

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise VideoDecodeError(
                "The video could not be opened. Supported containers: mp4, webm, mov, mkv, avi."
            )

        try:
            # Before the first frame is read: a frame is decoded at its full size and
            # only then shrunk, so this is the last moment the size costs nothing.
            self._enforce_frame_size(
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            )

            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = fps if 0 < fps < 240 else None
            total_frames = total_frames if total_frames > 0 else None
            if fps is None:
                # A container with no frame count gets one worked out for it - duration
                # x frame rate - so a rate that is not believed leaves a count that
                # cannot be either. A Matroska stream with no frame duration reports
                # its time base as its rate: 150 frames in five seconds read as "4918
                # frames at 1000 fps", the stride became 1800 // 24 = 75, and two
                # frames were sampled from a clip that had 150. Without a rate the
                # clip is read as one of unknown length, which is what it is.
                total_frames = None

            duration = total_frames / fps if (fps and total_frames) else None
            self._enforce_duration(duration)

            target = max(1, max_frames or self._settings.max_sampled_frames)
            # The stride is spread over what will be decoded, not over the whole clip:
            # decoding stops at `max_decoded_frames`, so a stride worked out from a
            # clip twice that long used up only half its samples before it did.
            decodable = (
                min(total_frames, self._settings.max_decoded_frames) if total_frames else None
            )
            stride = self._initial_stride(decodable, fps, target)
            kept, truncated, frames_read, seconds_read = self._decode(
                capture, stride=stride, target=target
            )
        finally:
            capture.release()

        if not kept:
            raise VideoDecodeError("No frames could be decoded from the video.")

        frames = evenly_spaced(kept, target)
        if duration is None:
            # Checked twice on purpose. A WebM written by a browser's
            # MediaRecorder routinely reports neither a frame count nor a
            # duration, so the check above sees nothing to check and the
            # documented 60-second limit silently stopped applying to exactly
            # the files this service is sent most. Once the clip has been
            # decoded its length is known, and the limit applies again.
            #
            # From the frame rate when there is one. When there is not - it was
            # missing, or not believed - from the time stamp of the last frame
            # read, which the stream carries whatever the container says about
            # its rate: without that, a clip at 250 fps had no duration at all
            # and the limit did not apply to it.
            duration = (kept[-1].index + 1) / fps if fps else seconds_read
            self._enforce_duration(duration)

        return SampledVideo(
            frames=frames,
            fps=fps,
            total_frames=total_frames or frames_read,
            duration_seconds=round(duration, 3) if duration else None,
            truncated=truncated,
        )

    def _enforce_duration(self, duration: float | None) -> None:
        """Refuse a clip longer than the configured maximum.

        A clip whose container reports neither frame count nor frame rate cannot
        be measured before decoding; `max_decoded_frames` is what bounds that
        case, and it is a bound on work rather than on length.
        """
        if self._settings.max_video_seconds <= 0 or duration is None:
            return

        if duration > self._settings.max_video_seconds:
            raise VideoDecodeError(
                f"The video is {duration:.1f}s long, the maximum is "
                f"{self._settings.max_video_seconds:.0f}s.",
                details={"duration_seconds": round(duration, 2)},
            )

    def _enforce_frame_size(self, width: int, height: int) -> None:
        """Refuse a clip whose frames hold more pixels than `frame_max_pixels`.

        A photo has `image_max_pixels`; a clip had nothing, and `frame_max_side` shrinks
        a frame only after it has been decoded whole. Five 8000 x 8000 frames in an
        813 KB mp4 took this process from 92 MB to 1047 MB. 0 turns the check off, and
        a size the container does not declare (0) is checked on the decoded frame.
        """
        limit = self._settings.frame_max_pixels
        if limit <= 0 or width * height <= limit:
            return

        raise PayloadTooLargeError(
            f"The video's frames are {width} x {height} pixels; the maximum is {limit} pixels.",
            details={"width": width, "height": height, "max_pixels": limit},
        )

    def _initial_stride(self, total_frames: int | None, fps: float | None, target: int) -> int:
        if total_frames:
            return max(1, total_frames // target)
        if fps:
            # Unknown length: start at ~4 fps and let the decimator adapt.
            return max(1, int(round(fps / 4.0)))
        return 5

    def _decode(
        self, capture, *, stride: int, target: int
    ) -> tuple[list[SampledFrame], bool, int, float | None]:
        """The sampled frames, whether the clip had more than the cap allowed to read, how
        many frames were read, and the time stamp of the last of them (None if it has none)."""
        import cv2

        budget = self._settings.video_decode_budget_seconds
        give_up_at = time.monotonic() + budget if budget > 0 else None

        kept: list[SampledFrame] = []
        seconds_read: float | None = None
        index = 0
        while index < self._settings.max_decoded_frames:
            # One `read()` is one native call and cannot be interrupted, but a clip is up
            # to `max_decoded_frames` of them: between two is where a clip that nobody
            # is waiting for, or that is taking longer than a clip may, is put down.
            check_abandoned()
            if give_up_at is not None and time.monotonic() > give_up_at:
                raise VideoDecodeTimeoutError(
                    f"The video was not read within {budget:g}s.",
                    details={"stage": "video_decode", "budget_seconds": budget},
                )

            ok, frame = capture.read()
            if not ok:
                break
            if frame is not None and frame.ndim >= 2:
                # What the container declared was a claim, and a stream may change size
                # part-way: every frame that was actually decoded is held to the cap.
                self._enforce_frame_size(frame.shape[1], frame.shape[0])
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0
            if timestamp > 0:
                seconds_read = timestamp / 1000.0
            if index % stride == 0 and frame is not None and frame.size:
                kept.append(
                    SampledFrame(
                        index=index,
                        timestamp_seconds=round(timestamp / 1000.0, 3) if timestamp else None,
                        image=downscale(frame, max_side=self._settings.frame_max_side),
                    )
                )
                if len(kept) > target * 2:
                    kept = kept[::2]
                    stride *= 2
            index += 1

        # Reaching the cap is not the same as being cut off by it: a clip of exactly
        # `max_decoded_frames` was read whole. One more read says which it was.
        truncated = False
        if index >= self._settings.max_decoded_frames:
            more, _ = capture.read()
            truncated = bool(more)
            if truncated:
                logger.info(
                    "Stopped decoding at the %d frame cap.", self._settings.max_decoded_frames
                )
        return kept, truncated, index, seconds_read


def evenly_spaced(frames: list[SampledFrame], target: int) -> list[SampledFrame]:
    """Reduce `frames` to at most `target` items, evenly spread across the clip."""
    if len(frames) <= target:
        return frames
    step = len(frames) / float(target)
    return [frames[min(len(frames) - 1, int(i * step))] for i in range(target)]
