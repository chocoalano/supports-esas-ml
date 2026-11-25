"""Liveness on what the OpenCV provider gives: five keypoints, and nothing else.

YuNet has no 68-point landmark model, so under it `landmarks_68` is None and the analyzer falls
back to the five keypoints it already knew how to read: head turns and nods from where the nose is
between the eyes, and no blink and no mouth. This is what that costs and what it does not:

* turning left or right and looking up or down are detected, in order, and a clip of a face that
  does not move is not live - the same as with 68 points;
* `blink` and `open_mouth` cannot be performed at all (`landmarks_unavailable`), which is why the
  provider refuses a challenge pool that contains them (see `tests/test_face_provider_settings.py`);
* the challenge space is smaller: two axes instead of the three of the legacy default pool. That
  is a loss of liveness strength and is written down as one in the README, not hidden here.

The geometry is synthetic (`landmarks_for`, built so that the analyzer's own formulas read the
pose they were built from). That the real detector's keypoints behave like this on real faces is
checked in `tests/test_face_opencv_real.py`; that a *recorded head turn* is read right is not
something this repository has a recording to test.
"""

from __future__ import annotations

import itertools

import pytest

from app.core.config import Settings
from app.services.challenge import ACTION_AXES
from app.services.liveness import FaceMetrics, LivenessAnalyzer, metrics_from_face
from app.services.video import SampledFrame
from tests.conftest import FakeFaceEngine, solid_image

HEAD_ACTIONS = ["turn_left", "turn_right", "look_up", "look_down"]


@pytest.fixture
def five_points() -> FakeFaceEngine:
    return FakeFaceEngine(with_landmarks=False)


def metrics(state: str, engine: FakeFaceEngine, index: int) -> FaceMetrics:
    frame = SampledFrame(
        index=index, timestamp_seconds=index / 10.0, image=solid_image(1, state=state)
    )
    result = metrics_from_face(engine.detect(frame.image)[0], frame)
    assert result is not None

    return result


def clip(states: list[str], engine: FakeFaceEngine) -> list[FaceMetrics]:
    return [metrics(state, engine, index) for index, state in enumerate(states)]


def settings() -> Settings:
    return Settings(_env_file=None, face_provider="opencv_sface")


def around(action: str, neutral_before: int = 14, hold: int = 4, neutral_after: int = 10):
    return ["neutral"] * neutral_before + [action] * hold + ["neutral"] * neutral_after


@pytest.mark.parametrize("action", HEAD_ACTIONS)
def test_each_head_movement_is_seen_from_five_keypoints_alone(action, five_points):
    series = clip(around(action), five_points)

    outcome = LivenessAnalyzer(settings()).analyze(series, [action], frames_sampled=len(series))

    assert outcome.live is True and outcome.actions[0].performed is True


@pytest.mark.parametrize("action", HEAD_ACTIONS)
def test_the_five_keypoint_reading_is_the_same_number_as_the_landmark_reading(action):
    # the thresholds were set against the first and are used with the second: they have to agree
    for state in ("neutral", action):
        five = metrics(state, FakeFaceEngine(with_landmarks=False), 0)
        full = metrics(state, FakeFaceEngine(with_landmarks=True), 0)

        assert five.yaw_ratio == pytest.approx(full.yaw_ratio, abs=0.02)
        assert five.pitch_ratio == pytest.approx(full.pitch_ratio, abs=0.02)
        assert five.eye_ratio is None and five.mouth_ratio is None


def test_two_movements_on_different_axes_are_found_in_the_order_asked(five_points):
    states = (
        ["neutral"] * 8 + ["turn_left"] * 4 + ["neutral"] * 8 + ["look_up"] * 4 + ["neutral"] * 8
    )
    series = clip(states, five_points)

    right_order = LivenessAnalyzer(settings()).analyze(
        series, ["turn_left", "look_up"], frames_sampled=len(series)
    )
    wrong_order = LivenessAnalyzer(settings()).analyze(
        series, ["look_up", "turn_left"], frames_sampled=len(series)
    )

    assert right_order.live is True
    assert wrong_order.live is False  # the order is what a replayed recording cannot know


@pytest.mark.parametrize("action", HEAD_ACTIONS)
def test_a_face_that_never_moves_is_not_live_and_is_called_a_photograph(action, five_points):
    series = clip(["neutral"] * 30, five_points)

    outcome = LivenessAnalyzer(settings()).analyze(series, [action], frames_sampled=len(series))

    assert outcome.live is False
    assert any("photo" in warning for warning in outcome.warnings)


@pytest.mark.parametrize("action", ["blink", "open_mouth"])
def test_an_eye_or_a_mouth_cannot_be_performed_on_five_keypoints(action, five_points):
    series = clip(around(action), five_points)

    outcome = LivenessAnalyzer(settings()).analyze(series, [action], frames_sampled=len(series))

    assert outcome.live is False
    assert outcome.actions[0].reason == "landmarks_unavailable"


def test_the_challenge_space_is_two_axes_and_not_three():
    five_point_pool = [a for a in ACTION_AXES if a in HEAD_ACTIONS]
    full_pool = list(ACTION_AXES)

    def ordered_pairs_on_different_axes(pool):
        return sum(
            1 for a, b in itertools.permutations(pool, 2) if ACTION_AXES[a] != ACTION_AXES[b]
        )

    assert len({ACTION_AXES[a] for a in five_point_pool}) == 2
    assert len({ACTION_AXES[a] for a in full_pool}) == 4
    # a pair of actions: 8 distinct challenges instead of 16 on the old default pool (5 actions)
    assert ordered_pairs_on_different_axes(five_point_pool) == 8
    legacy_default = ["turn_left", "turn_right", "look_up", "look_down", "open_mouth"]
    assert ordered_pairs_on_different_axes(legacy_default) == 16
