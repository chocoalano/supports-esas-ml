"""A photograph moved about in front of the camera is not a head turning.

Head pose used to be read along the image's own axes: how far the nose sits to the side of,
and below, the middle of the eyes, in eye distances. A flat picture has no nose to speak of,
but moving the whole sheet changes those numbers all the same:

    rolled 33 degrees in its own plane           -> "turn_left" / "turn_right"   (0.31 >= 0.30)
    turned 45 degrees about its vertical axis    -> "look_down" (the eyes draw together)
    tilted 55 degrees about its horizontal axis  -> "look_up"   (the nose draws up to the eyes)

and a two-action challenge was answered with a printed photograph and two wrist movements.

The pose is now read in the face's own frame - along its eye line and along the line from
the eyes to the mouth - where every one of those movements leaves a flat face exactly where
it was, and only a nose that stands out from the face moves.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.core.config import Settings
from app.services.face_engine import DetectedFace
from app.services.liveness import FaceMetrics, LivenessAnalyzer, metrics_from_face
from app.services.video import SampledFrame

#: The five points a frontal face is aligned to (ArcFace's 112 x 112 template, which SFace
#: shares): the eye on the image's left, the one on its right, the nose tip, the mouth corners.
FRONTAL = (
    np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ]
    )
    * 2
    + 100
)

HEAD_ACTIONS = ["turn_left", "turn_right", "look_up", "look_down"]


def moved(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The sheet after a rigid movement, as a camera far enough away sees it."""
    centre = points.mean(axis=0)

    return (points - centre) @ matrix.T + centre


def rolled(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)

    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def turned_about_its_vertical_axis(degrees: float) -> np.ndarray:
    return np.diag([math.cos(math.radians(degrees)), 1.0])


def tilted_about_its_horizontal_axis(degrees: float) -> np.ndarray:
    return np.diag([1.0, math.cos(math.radians(degrees))])


SHEET_MOVEMENTS = {
    "rolled-35-clockwise": rolled(-35),
    "rolled-35-anticlockwise": rolled(35),
    "turned-46-about-the-vertical": turned_about_its_vertical_axis(46),
    "tilted-55-about-the-horizontal": tilted_about_its_horizontal_axis(55),
    # Rolled and then turned: the eye line and the face's own vertical are no longer at right
    # angles in the picture. Reading the nose along each line separately is fooled by this one.
    "rolled-45-then-turned-60": turned_about_its_vertical_axis(60) @ rolled(45),
    "rolled-30-then-tilted-50": tilted_about_its_horizontal_axis(50) @ rolled(-30),
}


def face_of(points: np.ndarray) -> DetectedFace:
    return DetectedFace(
        embedding=np.ones(8, dtype=np.float32),
        bbox=(100, 100, 330, 330),
        det_score=0.95,
        keypoints=points.astype(np.float32),
        landmarks_68=None,
    )


def measured(points: np.ndarray, index: int = 0) -> FaceMetrics:
    frame = SampledFrame(index=index, timestamp_seconds=index / 10.0, image=None)
    metrics = metrics_from_face(face_of(points), frame)
    assert metrics is not None

    return metrics


def clip_of(pose: np.ndarray, rest: np.ndarray = FRONTAL) -> list[FaceMetrics]:
    """Mostly at rest, with `pose` held for four frames in the middle."""
    poses = [rest] * 12 + [pose] * 4 + [rest] * 12

    return [measured(points, index) for index, points in enumerate(poses)]


@pytest.mark.parametrize("movement", list(SHEET_MOVEMENTS))
def test_moving_a_flat_picture_reads_as_no_movement_of_the_head(movement: str):
    at_rest = measured(FRONTAL)
    after = measured(moved(FRONTAL, SHEET_MOVEMENTS[movement]))

    assert after.yaw_ratio == pytest.approx(at_rest.yaw_ratio, abs=1e-4)
    assert after.pitch_ratio == pytest.approx(at_rest.pitch_ratio, abs=1e-4)


@pytest.mark.parametrize("action", HEAD_ACTIONS)
@pytest.mark.parametrize("movement", list(SHEET_MOVEMENTS))
def test_no_movement_of_a_flat_picture_performs_a_head_action(movement: str, action: str):
    metrics = clip_of(moved(FRONTAL, SHEET_MOVEMENTS[movement]))

    outcome = LivenessAnalyzer(Settings(_env_file=None)).analyze(
        metrics, [action], frames_sampled=len(metrics)
    )

    assert outcome.actions[0].performed is False
    assert outcome.live is False


# -- a head, which is not flat ------------------------------------------------------------------
#
# Generic proportions, in thousandths of nothing in particular: x to the image's right, y down,
# z towards the camera. The nose tip stands 135 in front of the eyes and 125 in front of the
# mouth - the one thing a photograph does not have.

HEAD = np.array(
    [
        [-150.0, -170.0, -135.0],  # the eye on the image's left
        [150.0, -170.0, -135.0],  # the eye on its right
        [0.0, 0.0, 0.0],  # nose tip
        [-110.0, 150.0, -125.0],  # mouth corners
        [110.0, 150.0, -125.0],
    ]
)


def head(*, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """The five points of a head turned `yaw` to its own left and nodded `pitch` downwards."""
    y, p = math.radians(yaw), math.radians(pitch)
    about_vertical = np.array(
        [[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]]
    )
    about_horizontal = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p), math.sin(p)], [0.0, -math.sin(p), math.cos(p)]]
    )
    seen = (HEAD @ about_horizontal.T @ about_vertical.T)[:, :2]

    return moved(seen, rolled(roll)) + 400.0


@pytest.mark.parametrize(
    ("action", "pose"),
    [
        ("turn_left", {"yaw": 40}),
        ("turn_right", {"yaw": -40}),
        ("look_down", {"pitch": 35}),
        ("look_up", {"pitch": -35}),
    ],
)
def test_a_head_that_turns_or_nods_still_performs_the_action(action: str, pose: dict):
    metrics = clip_of(head(**pose), rest=head())

    outcome = LivenessAnalyzer(Settings(_env_file=None)).analyze(
        metrics, [action], frames_sampled=len(metrics)
    )

    assert outcome.actions[0].performed is True, outcome.actions[0]


@pytest.mark.parametrize("action", HEAD_ACTIONS)
def test_tilting_the_head_towards_a_shoulder_is_not_a_turn_or_a_nod(action: str):
    """It read as a turn before: 33 degrees of ear-to-shoulder cleared the yaw threshold."""
    metrics = clip_of(head(roll=35), rest=head())

    outcome = LivenessAnalyzer(Settings(_env_file=None)).analyze(
        metrics, [action], frames_sampled=len(metrics)
    )

    assert outcome.actions[0].performed is False


def test_a_turn_reads_the_same_with_the_head_tilted_as_with_it_upright():
    upright, tilted = measured(head(yaw=40)), measured(head(yaw=40, roll=25))

    assert tilted.yaw_ratio == pytest.approx(upright.yaw_ratio, abs=1e-4)
    assert tilted.pitch_ratio == pytest.approx(upright.pitch_ratio, abs=1e-4)


def test_the_sign_of_a_turn_is_the_persons_own_left():
    assert measured(head(yaw=40)).yaw_ratio > measured(head()).yaw_ratio
    assert measured(head(pitch=-35)).pitch_ratio < measured(head()).pitch_ratio  # chin up


def test_points_that_do_not_span_a_face_are_not_measured():
    """Eyes and mouth on one line have no frame to read a nose in."""
    collapsed = FRONTAL.copy()
    collapsed[3:, 1] = collapsed[0, 1]  # the mouth on the eye line
    frame = SampledFrame(index=0, timestamp_seconds=0.0, image=None)

    assert metrics_from_face(face_of(collapsed), frame) is None
