"""Detecting the challenge actions in a recorded clip.

Everything is measured **relative to the person's own neutral pose** (the median
across the clip) rather than against absolute angles: face shapes and camera
placement vary far too much for fixed thresholds to hold.

Geometry. Head pose is read in the face's own frame, not along the image's axes: the
nose tip, seen from the middle of the eyes, is written as

    nose - eye_midpoint = yaw_ratio * (eye to eye) + pitch_ratio * (eye_midpoint to mouth_midpoint)

* ``yaw_ratio``   = how far the nose sits along the eye line, in eye distances.
  Turning the head towards the person's own left moves the nose tip towards the
  right-hand side of the image, so a turn to their left is a *positive* delta.
* ``pitch_ratio`` = how far the nose sits down the line from the eyes to the mouth, as
  a share of that line. Lifting the chin draws the nose up towards the eyes, so
  looking up is a *negative* delta.
* ``eye_ratio``   = eye aspect ratio; collapses towards 0 when the eyes close.
* ``mouth_ratio`` = inner-lip opening / mouth width.

Why the face's own frame. Measured along the image's axes - nose offset over eye distance
- the two numbers moved whenever the picture of the face did: a printed photograph rolled
33 degrees in its own plane read as a head turn, turned 45 degrees about its vertical
axis as a nod down, tilted 55 degrees about its horizontal axis as a nod up, and a
two-action challenge was passed with a sheet of paper. In the frame of the eye line and
the eye-to-mouth line, any such movement of a *flat* face moves all five points together
and leaves both numbers exactly where they were; they move only when the nose, which
stands out from the face, is seen from another side. For a face looking straight at an
upright camera the two readings are the old ones, bar the unit of the second.

The last two need 68-point landmarks, which only the InsightFace engine provides (and
only with `FSA_ENABLE_LANDMARKS=true`); an engine that gives five keypoints cannot
measure them.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from anyio import Semaphore, to_thread

from app.core.concurrency import bounded_slot
from app.core.config import Settings
from app.services.challenge import ACTION_CATALOGUE, Challenge
from app.services.face_engine import DetectedFace, FaceEngine
from app.services.video import FrameSampler, SampledFrame, truncation_warning

logger = logging.getLogger(__name__)

# Standard iBUG 68-point groups.
RIGHT_EYE = (36, 37, 38, 39, 40, 41)
LEFT_EYE = (42, 43, 44, 45, 46, 47)
NOSE_TIP = 30
INNER_LIPS = (60, 61, 62, 63, 64, 65, 66, 67)
#: The corners of the mouth: the two ends of the inner lip line.
MOUTH_CORNERS = (60, 64)

#: The eye line and the eye-to-mouth line must stand at least this far from parallel
#: (the sine of the angle between them; 0.25 is about 14 degrees). On a face they are
#: near enough at right angles. Closer than this they no longer span a frame, and a
#: nose read in it would be a small error divided by a number near zero.
MIN_FRAME_SINE = 0.25
#: ...and neither may be shorter than this share of the other. A face seen so far from the
#: side, or from so far above, that one of them has all but vanished is past measuring.
MIN_FRAME_ASPECT = 0.2


@dataclass(frozen=True)
class FaceMetrics:
    frame_index: int
    timestamp_seconds: float | None
    yaw_ratio: float
    pitch_ratio: float
    eye_ratio: float | None
    mouth_ratio: float | None


@dataclass
class ActionOutcome:
    action: str
    instruction: str
    performed: bool
    detected_at_seconds: float | None = None
    frame_index: int | None = None
    measured: float | None = None
    baseline: float | None = None
    reason: str | None = None


@dataclass
class LivenessOutcome:
    live: bool
    actions: list[ActionOutcome]
    frames_sampled: int
    frames_with_face: int
    movement_score: float
    warnings: list[str]
    challenge_id: str | None = None


def metrics_from_face(face: DetectedFace, frame: SampledFrame) -> FaceMetrics | None:
    """Reduce one detected face to the four numbers the checks care about."""
    landmarks = face.landmarks_68
    keypoints = face.keypoints

    # In both layouts the first eye is the one on the image's left (the person's own
    # right), which is what makes a turn to the person's left the positive direction.
    if landmarks is not None and len(landmarks) >= 68:
        right_eye = landmarks[list(RIGHT_EYE)]
        left_eye = landmarks[list(LEFT_EYE)]
        eye_centres = (right_eye.mean(axis=0), left_eye.mean(axis=0))
        nose = landmarks[NOSE_TIP]
        mouth = landmarks[list(MOUTH_CORNERS)].mean(axis=0)
        eye_ratio = (_eye_aspect_ratio(right_eye) + _eye_aspect_ratio(left_eye)) / 2.0
        mouth_ratio = _mouth_aspect_ratio(landmarks)
    elif keypoints is not None and len(keypoints) >= 5:
        eye_centres = (keypoints[0], keypoints[1])
        nose = keypoints[2]
        mouth = (keypoints[3] + keypoints[4]) / 2.0
        eye_ratio = None
        mouth_ratio = None
    else:
        return None

    pose = _nose_in_face_frame(eye_centres[0], eye_centres[1], mouth, nose)
    if pose is None:
        return None

    return FaceMetrics(
        frame_index=frame.index,
        timestamp_seconds=frame.timestamp_seconds,
        yaw_ratio=pose[0],
        pitch_ratio=pose[1],
        eye_ratio=eye_ratio,
        mouth_ratio=mouth_ratio,
    )


def _nose_in_face_frame(
    first_eye: np.ndarray, second_eye: np.ndarray, mouth: np.ndarray, nose: np.ndarray
) -> tuple[float, float] | None:
    """Where the nose tip is in the frame the face itself spans: (along the eyes, down to
    the mouth).

    Solves `nose - midpoint = along * eye_line + down * mouth_line` for the two.
    Both lines are taken as they appear in the picture, at whatever angle to each other:
    projecting the nose onto each of them separately is only the same thing while they
    are at right angles, and a sheet rolled and then turned shows them sheared - read
    that way, 45 degrees of roll with 60 of turn was a "head turn" of 0.34.

    None when the points do not span a frame to read anything in.
    """
    eye_line = np.asarray(second_eye, dtype=np.float64) - np.asarray(first_eye, dtype=np.float64)
    midpoint = (np.asarray(first_eye, dtype=np.float64) + second_eye) / 2.0
    mouth_line = np.asarray(mouth, dtype=np.float64) - midpoint
    offset = np.asarray(nose, dtype=np.float64) - midpoint

    eye_distance = float(np.linalg.norm(eye_line))
    face_height = float(np.linalg.norm(mouth_line))
    if min(eye_distance, face_height) < 1e-3:
        return None
    if min(eye_distance, face_height) < MIN_FRAME_ASPECT * max(eye_distance, face_height):
        return None

    spanned = float(eye_line[0] * mouth_line[1] - eye_line[1] * mouth_line[0])
    if abs(spanned) < MIN_FRAME_SINE * eye_distance * face_height:
        return None

    along = float(offset[0] * mouth_line[1] - offset[1] * mouth_line[0]) / spanned
    down = float(eye_line[0] * offset[1] - eye_line[1] * offset[0]) / spanned

    return along, down


def _eye_aspect_ratio(eye: np.ndarray) -> float:
    width = float(np.linalg.norm(eye[3] - eye[0]))
    if width < 1e-6:
        return 0.0
    height = float(np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4]))
    return height / (2.0 * width)


def _mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    width = float(np.linalg.norm(landmarks[64] - landmarks[60]))
    if width < 1e-6:
        return 0.0
    opening = (
        float(np.linalg.norm(landmarks[61] - landmarks[67]))
        + float(np.linalg.norm(landmarks[62] - landmarks[66]))
        + float(np.linalg.norm(landmarks[63] - landmarks[65]))
    )
    return opening / (3.0 * width)


class LivenessAnalyzer:
    """Turns a series of `FaceMetrics` into a per-action verdict."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def analyze(
        self,
        metrics: list[FaceMetrics],
        actions: list[str],
        *,
        frames_sampled: int,
        challenge_id: str | None = None,
    ) -> LivenessOutcome:
        warnings: list[str] = []
        outcomes: list[ActionOutcome] = []

        if len(metrics) < self._settings.liveness_min_frames_with_face:
            warnings.append(
                f"Only {len(metrics)} of {frames_sampled} sampled frames contained a usable "
                f"face (minimum {self._settings.liveness_min_frames_with_face}). Ask for a "
                "longer, better-lit recording."
            )
            return LivenessOutcome(
                live=False,
                actions=[
                    ActionOutcome(
                        action=action,
                        instruction=ACTION_CATALOGUE.get(action, ""),
                        performed=False,
                        reason="not_enough_frames",
                    )
                    for action in actions
                ],
                frames_sampled=frames_sampled,
                frames_with_face=len(metrics),
                movement_score=0.0,
                warnings=warnings,
                challenge_id=challenge_id,
            )

        baselines = self._baselines(metrics)
        movement = self._movement_score(metrics)
        if movement < 0.01:
            warnings.append(
                "The face barely moves across the clip, which is what a photo held up to "
                "the camera looks like."
            )

        # Scanning forward from the previous hit is what enforces the order.
        cursor = 0
        for action in actions:
            outcome = self._find(action, metrics, baselines, start=cursor)
            outcomes.append(outcome)
            if outcome.performed and outcome.frame_index is not None:
                cursor = next(
                    (
                        position
                        for position, item in enumerate(metrics)
                        if item.frame_index == outcome.frame_index
                    ),
                    cursor,
                )
                cursor += 1

        missing_landmarks = [item.reason == "landmarks_unavailable" for item in outcomes]
        if any(missing_landmarks):
            # Two different remedies, and which applies depends on the engine: one
            # switch turns the landmarks on where they exist, and no switch does
            # where the detector gives five keypoints and nothing else.
            warnings.append(
                "Blink and mouth checks need 68-point landmarks, and the face engine gave "
                "none. With the InsightFace engine, enable FSA_ENABLE_LANDMARKS. An engine "
                "that gives five keypoints cannot measure these actions at all: leave "
                "blink and open_mouth out of FSA_CHALLENGE_ACTIONS."
            )

        return LivenessOutcome(
            live=all(outcome.performed for outcome in outcomes) and bool(outcomes),
            actions=outcomes,
            frames_sampled=frames_sampled,
            frames_with_face=len(metrics),
            movement_score=round(movement, 4),
            warnings=warnings,
            challenge_id=challenge_id,
        )

    def _baselines(self, metrics: list[FaceMetrics]) -> dict[str, float | None]:
        def median_of(values: list[float]) -> float | None:
            return statistics.median(values) if values else None

        return {
            "yaw": statistics.median([item.yaw_ratio for item in metrics]),
            "pitch": statistics.median([item.pitch_ratio for item in metrics]),
            "eye": median_of([item.eye_ratio for item in metrics if item.eye_ratio is not None]),
            "mouth": median_of(
                [item.mouth_ratio for item in metrics if item.mouth_ratio is not None]
            ),
        }

    def _movement_score(self, metrics: list[FaceMetrics]) -> float:
        if len(metrics) < 2:
            return 0.0
        yaw = statistics.pstdev([item.yaw_ratio for item in metrics])
        pitch = statistics.pstdev([item.pitch_ratio for item in metrics])
        return float(yaw + pitch)

    def _find(
        self,
        action: str,
        metrics: list[FaceMetrics],
        baselines: dict[str, float | None],
        *,
        start: int,
    ) -> ActionOutcome:
        instruction = ACTION_CATALOGUE.get(action, "")
        settings = self._settings

        if action in {"turn_left", "turn_right"}:
            baseline = baselines["yaw"]
            sign = 1.0 if action == "turn_left" else -1.0
            return self._scan(
                action,
                instruction,
                metrics[start:],
                baseline=baseline,
                value=lambda item: item.yaw_ratio,
                satisfied=lambda value: sign * (value - baseline) >= settings.liveness_yaw_delta,
            )

        if action in {"look_up", "look_down"}:
            baseline = baselines["pitch"]
            sign = -1.0 if action == "look_up" else 1.0
            return self._scan(
                action,
                instruction,
                metrics[start:],
                baseline=baseline,
                value=lambda item: item.pitch_ratio,
                satisfied=lambda value: sign * (value - baseline) >= settings.liveness_pitch_delta,
            )

        if action == "open_mouth":
            baseline = baselines["mouth"]
            if baseline is None:
                return ActionOutcome(action, instruction, False, reason="landmarks_unavailable")
            return self._scan(
                action,
                instruction,
                metrics[start:],
                baseline=baseline,
                value=lambda item: item.mouth_ratio,
                satisfied=lambda value: value - baseline >= settings.liveness_mouth_delta,
            )

        if action == "blink":
            baseline = baselines["eye"]
            if baseline is None:
                return ActionOutcome(action, instruction, False, reason="landmarks_unavailable")
            return self._scan(
                action,
                instruction,
                metrics[start:],
                baseline=baseline,
                value=lambda item: item.eye_ratio,
                satisfied=lambda value: value <= baseline * settings.liveness_blink_ratio,
            )

        return ActionOutcome(action, instruction, False, reason="unsupported_action")

    def _scan(
        self,
        action: str,
        instruction: str,
        metrics: list[FaceMetrics],
        *,
        baseline: float | None,
        value,
        satisfied,
    ) -> ActionOutcome:
        best: tuple[float, FaceMetrics] | None = None
        for item in metrics:
            current = value(item)
            if current is None:
                continue
            if satisfied(current):
                return ActionOutcome(
                    action=action,
                    instruction=instruction,
                    performed=True,
                    detected_at_seconds=item.timestamp_seconds,
                    frame_index=item.frame_index,
                    measured=round(current, 4),
                    baseline=round(baseline, 4) if baseline is not None else None,
                )
            if best is None or abs(current - (baseline or 0.0)) > abs(best[0] - (baseline or 0.0)):
                best = (current, item)

        return ActionOutcome(
            action=action,
            instruction=instruction,
            performed=False,
            measured=round(best[0], 4) if best else None,
            baseline=round(baseline, 4) if baseline is not None else None,
            reason="not_detected",
        )


class LivenessService:
    """Standalone liveness check: no reference photos involved."""

    def __init__(
        self,
        *,
        engine: FaceEngine,
        sampler: FrameSampler,
        settings: Settings,
        limiter: Semaphore | None = None,
    ) -> None:
        self._engine = engine
        self._sampler = sampler
        self._settings = settings
        self._analyzer = LivenessAnalyzer(settings)
        self._limiter = limiter or Semaphore(max(1, settings.max_concurrent_inferences))

    async def verify(self, challenge: Challenge, video_path: Path) -> LivenessOutcome:
        async with bounded_slot(
            self._limiter, timeout=self._settings.inference_queue_timeout_seconds
        ):
            return await to_thread.run_sync(self._run, challenge, video_path)

    def _run(self, challenge: Challenge, video_path: Path) -> LivenessOutcome:
        sampled = self._sampler.sample(
            video_path, max_frames=self._settings.liveness_max_sampled_frames
        )
        metrics: list[FaceMetrics] = []
        for frame in sampled.frames:
            faces = self._engine.detect(frame.image)
            if not faces:
                continue
            entry = metrics_from_face(faces[0], frame)
            if entry is not None:
                metrics.append(entry)

        outcome = self._analyzer.analyze(
            metrics,
            challenge.actions,
            frames_sampled=len(sampled.frames),
            challenge_id=challenge.challenge_id,
        )
        if sampled.truncated:
            outcome.warnings.append(truncation_warning(sampled, self._settings.max_decoded_frames))

        return outcome
