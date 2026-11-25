"""The default provider, through the HTTP routes.

The suite's `settings` fixture names the engine this service shipped with, so every route-level
test of a verdict or of liveness ran on that engine's numbers (0.38 / 0.38 / 0.03, no floor) and
on its 68 landmarks. The provider a deployment actually gets by default - YuNet + SFace: 0.35 /
0.35 / 0.02, a floor of 0.285 under what a caller may ask for, five keypoints and no mouth or
eye to measure - had tests of its settings and of its engine, and none of what a caller sees.

The engine here is still a fake (the weights are not in the repository): it gives five
keypoints and no landmarks, as the real one does, and a face whose similarity to the enrolment
can be dialled to the hundredth, which is what a threshold has to be tested with.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from app.api.deps import get_face_engine
from app.core.config import FACE_OPENCV_DEFAULTS, FaceConfigError, Settings, get_settings
from app.main import create_app
from app.services.challenge import ChallengeService
from app.services.face_engine import DetectedFace, normalise
from app.services.video import SampledFrame, SampledVideo
from tests.conftest import (
    API_KEY,
    MAIN_BBOX,
    STATE_ORDER,
    build_files,
    build_image_files,
    clip_states,
    embedding_for,
    landmarks_for,
    solid_image,
    video_payload,
)

VERIFY = "/api/v1/face/verify"
VERIFY_IMAGE = "/api/v1/face/verify-image"
CHALLENGE = "/api/v1/liveness/challenge"
LIVENESS = "/api/v1/liveness/verify"

HEAD_ACTIONS = {"turn_left", "turn_right", "look_up", "look_down"}

MATCH, BAND, FLOOR = 0.35, 0.02, 0.285


class FiveKeypointEngine:
    """What the default engine hands the pipeline: an embedding and five keypoints, no landmarks.

    Pixel (0, 0) blue names the person and pixel (0, 1) blue the pose, as in the suite's own
    fake. Pixel (0, 2) green - zero in every picture the suite's helpers make - dials the
    face's cosine similarity to that person's enrolment when set: value - 1 hundredths.
    """

    name = "five-keypoint-fake"

    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        person = int(image[0, 0, 0])
        if not person:
            return []

        enrolled = embedding_for(person)
        dial = int(image[0, 2, 1])
        embedding = enrolled if not dial else at_similarity(enrolled, (dial - 1) / 100.0)
        keypoints, _ = landmarks_for(STATE_ORDER[int(image[0, 1, 0])])

        return [
            DetectedFace(
                embedding=embedding,
                bbox=MAIN_BBOX,
                det_score=0.97,
                keypoints=keypoints,
                landmarks_68=None,
            )
        ]

    def detect_primary(self, image: np.ndarray) -> DetectedFace | None:
        faces = self.detect(image)
        return faces[0] if faces else None


def at_similarity(enrolled: np.ndarray, similarity: float) -> np.ndarray:
    """A unit vector whose cosine with `enrolled` is exactly `similarity`."""
    other = embedding_for(250).astype(np.float64)
    enrolled = enrolled.astype(np.float64)
    apart = normalise(other - float(other @ enrolled) * enrolled)

    return (similarity * enrolled + np.sqrt(1.0 - similarity**2) * apart).astype(np.float32)


def face_at(similarity: float, state: str = "neutral") -> np.ndarray:
    image = solid_image(1, state=state)
    image[0, 2, 1] = round(similarity * 100) + 1

    return image


def png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


class DialSampler:
    """A clip written as the similarity of each frame, in hundredths: `40|40|36`.

    Anything else is read as the suite's own fake clips are, so the liveness tests can use those.
    """

    def __init__(self, fallback) -> None:
        self._fallback = fallback

    def sample(self, path, max_frames=None):
        text = path.read_text().strip()
        if not text.startswith("dial:"):
            return self._fallback.sample(path, max_frames)

        frames = [
            SampledFrame(
                index=position * 5,
                timestamp_seconds=round(position * 5 / 30.0, 3),
                image=face_at(int(value) / 100.0),
            )
            for position, value in enumerate(text[5:].split("|"))
        ]

        return SampledVideo(
            frames=frames, fps=30.0, total_frames=len(frames) * 5, duration_seconds=len(frames) / 6
        )


@pytest.fixture
def settings() -> Settings:
    """The suite's settings without the line that names the old engine: the default provider."""
    return Settings(
        _env_file=None,
        warm_up_on_startup=False,
        allowed_video_types=["video/webm", "video/mp4", "text/plain"],
        challenge_secret="test-secret-key",
        api_keys=[f"test:{API_KEY}"],
        rate_limit_per_minute=0,
    )


@pytest.fixture
def engine() -> FiveKeypointEngine:
    return FiveKeypointEngine()


@pytest.fixture
def sampler(sampler) -> DialSampler:
    return DialSampler(sampler)


def still(client, similarity: float, **form) -> dict:
    files = build_image_files()
    files[-1] = ("image", ("capture.png", png(face_at(similarity)), "image/png"))
    response = client.post(VERIFY_IMAGE, files=files, data=form)
    assert response.status_code == 200, response.text

    return response.json()


def clip(client, similarities: list[float], **form) -> dict:
    files = build_files()[:-1]
    payload = "dial:" + "|".join(str(round(value * 100)) for value in similarities)
    files.append(("video", ("clip.webm", payload.encode(), "video/webm")))
    response = client.post(VERIFY, files=files, data=form)
    assert response.status_code == 200, response.text

    return response.json()


# --- the numbers a verdict is made with ---------------------------------------------------------


def test_the_fixture_is_the_default_provider(settings: Settings):
    assert settings.face_provider == "opencv_sface"
    assert "face_provider" not in settings.model_fields_set  # nobody named it
    assert (settings.match_threshold, settings.frame_match_threshold) == (MATCH, MATCH)
    assert (settings.inconclusive_band, settings.min_match_threshold) == (BAND, FLOOR)
    assert FACE_OPENCV_DEFAULTS["match_threshold"] == MATCH


def test_a_still_is_judged_and_reported_at_the_default_providers_thresholds(client):
    thresholds = still(client, 0.60)["thresholds"]

    assert thresholds["match_threshold"] == pytest.approx(MATCH)
    assert thresholds["reference_match_threshold"] == pytest.approx(MATCH)
    assert thresholds["inconclusive_band"] == pytest.approx(BAND)


def test_a_clip_is_judged_and_reported_at_the_default_providers_thresholds(client):
    thresholds = clip(client, [0.60] * 6)["thresholds"]

    assert thresholds["match_threshold"] == pytest.approx(MATCH)
    assert thresholds["frame_match_threshold"] == pytest.approx(MATCH)
    assert thresholds["inconclusive_band"] == pytest.approx(BAND)


@pytest.mark.parametrize(
    ("similarity", "decision", "passed"),
    [
        (0.60, "match", True),
        (0.38, "match", True),  # under the old engine's numbers this was `inconclusive`
        (0.36, "inconclusive", False),  # within 0.02 above the threshold
        (0.34, "inconclusive", False),  # within 0.02 below it
        (0.32, "no_match", False),
        (0.05, "no_match", False),
    ],
)
def test_where_a_still_falls_around_the_threshold(client, similarity, decision, passed):
    body = still(client, similarity)

    assert body["score"] == pytest.approx(similarity, abs=1e-3)
    assert (body["decision"], body["passed"]) == (decision, passed)
    assert body["match"] is passed


@pytest.mark.parametrize(
    ("similarity", "decision"),
    [(0.38, "match"), (0.36, "inconclusive"), (0.34, "inconclusive"), (0.32, "no_match")],
)
def test_where_a_clip_falls_around_the_threshold(client, similarity, decision):
    body = clip(client, [similarity] * 6)

    assert body["score"] == pytest.approx(similarity, abs=1e-3)
    assert body["decision"] == decision
    assert body["passed"] is (decision == "match")


def test_a_frame_counts_as_matched_at_the_same_035(client):
    body = clip(client, [0.60, 0.60, 0.60, 0.36, 0.34, 0.34])

    assert body["video"]["frames_matched"] == 4  # 0.36 is over the frame threshold; 0.34 is not
    assert body["decision"] == "match"  # four of six is over the 60% that must match


def test_a_still_needs_three_references_over_the_frame_threshold(client, settings: Settings):
    assert settings.min_reference_matches == 3
    assert still(client, 0.38)["capture"]["matched_references"] == 5
    assert still(client, 0.34)["capture"]["matched_references"] == 0


# --- the floor under what a caller may ask for ---------------------------------------------------


def test_a_caller_asking_for_less_than_the_floor_is_judged_at_the_floor(client):
    body = still(client, 0.32, match_threshold="0.10")

    assert body["thresholds"]["match_threshold"] == pytest.approx(FLOOR)
    assert body["thresholds"]["reference_match_threshold"] == pytest.approx(FLOOR)
    assert body["decision"] == "match"  # 0.32 is clear of 0.285 + 0.02 ...


def test_and_what_the_floor_keeps_out_stays_out(client):
    body = still(client, 0.25, match_threshold="-1")

    assert body["thresholds"]["match_threshold"] == pytest.approx(FLOOR)
    assert (body["decision"], body["passed"]) == ("no_match", False)  # ... and 0.25 is not


def test_the_floor_holds_for_a_clip_too(client):
    body = clip(client, [0.25] * 6, match_threshold="-1", min_match_ratio="0")

    assert body["thresholds"]["match_threshold"] == pytest.approx(FLOOR)
    assert body["thresholds"]["frame_match_threshold"] == pytest.approx(FLOOR)
    assert body["passed"] is False


def test_a_stricter_threshold_than_the_floor_is_honoured_as_asked(client):
    body = still(client, 0.45, match_threshold="0.50")

    assert body["thresholds"]["match_threshold"] == pytest.approx(0.50)
    assert body["passed"] is False


# --- liveness on five keypoints ------------------------------------------------------------------


def test_a_challenge_only_ever_asks_for_head_movements(client):
    drawn = set()
    for _ in range(40):
        actions = client.post(CHALLENGE, json={}).json()["actions"]
        assert len(actions) == 2
        drawn |= {item["action"] for item in actions}

    assert drawn == HEAD_ACTIONS


def test_asking_for_more_actions_than_there_are_axes_gets_two(client):
    actions = client.post(CHALLENGE, json={"action_count": 6}).json()["actions"]

    assert len(actions) == 2  # yaw and pitch: there is no third axis without landmarks


def test_a_recording_of_the_actions_is_live_on_five_keypoints(client, challenges):
    challenge, token = challenges.issue(action_count=2)
    payload = video_payload(1, states=clip_states(*challenge.actions))

    response = client.post(
        LIVENESS, data={"token": token}, files={"video": ("clip.webm", payload, "video/webm")}
    )

    body = response.json()
    assert response.status_code == 200, response.text
    assert body["live"] is True
    assert [item["performed"] for item in body["actions"]] == [True, True]
    assert all(item["measured"] is not None for item in body["actions"])


def test_a_recording_of_other_actions_is_not_live(client, challenges):
    challenge, token = challenges.issue(action_count=1)
    wrong = "look_up" if challenge.actions[0].startswith("turn") else "turn_left"
    payload = video_payload(1, states=clip_states(wrong))

    body = client.post(
        LIVENESS, data={"token": token}, files={"video": ("clip.webm", payload, "video/webm")}
    ).json()

    assert body["live"] is False
    assert body["actions"][0]["reason"] == "not_detected"


def test_a_clip_that_matches_and_performs_the_challenge_passes(client, challenges):
    challenge, token = challenges.issue(action_count=2)
    files = build_files(video_states=clip_states(*challenge.actions))

    body = client.post(VERIFY, files=files, data={"challenge_token": token}).json()

    assert body["passed"] is True
    assert body["liveness"]["live"] is True
    assert body["thresholds"]["match_threshold"] == pytest.approx(MATCH)


def test_a_clip_that_matches_and_sits_still_does_not(client, challenges):
    _, token = challenges.issue(action_count=1)
    files = build_files(video_states=["neutral"] * 12)

    body = client.post(VERIFY, files=files, data={"challenge_token": token}).json()

    assert body["match"] is True
    assert (body["liveness"]["live"], body["passed"]) == (False, False)


def test_a_token_from_a_sibling_still_on_the_old_engine_cannot_be_performed(client, settings):
    """Two runtimes sharing a secret during a migration: the old one's pool has a mouth to open."""
    old = Settings(
        _env_file=None, face_provider="insightface", challenge_secret=settings.challenge_secret
    )
    # Three actions from a pool of three axes: one of them is always `open_mouth`.
    challenge, token = ChallengeService(old).issue(action_count=3)
    assert "open_mouth" in challenge.actions
    payload = video_payload(1, states=clip_states(*challenge.actions))

    body = client.post(
        LIVENESS, data={"token": token}, files={"video": ("clip.webm", payload, "video/webm")}
    ).json()

    assert body["live"] is False
    by_action = {item["action"]: item for item in body["actions"]}
    assert by_action["open_mouth"]["reason"] == "landmarks_unavailable"
    assert any("FSA_CHALLENGE_ACTIONS" in warning for warning in body["warnings"])


# --- what the default provider will not boot with ------------------------------------------------


@pytest.fixture
def environment(monkeypatch, tmp_path_factory):
    monkeypatch.chdir(tmp_path_factory.mktemp("no-dotenv"))

    def configure(**env):
        for key in [k for k in list(os.environ) if k.startswith("FSA_")]:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(f"FSA_{key}", value)
        get_settings.cache_clear()
        get_face_engine.cache_clear()

    yield configure
    get_settings.cache_clear()
    get_face_engine.cache_clear()


@pytest.mark.parametrize("action", ["blink", "open_mouth"])
def test_naming_the_provider_and_a_mouth_or_an_eye_stops_the_application_from_starting(
    environment, action
):
    environment(
        RUNTIME_ROLE="face",
        FACE_PROVIDER="opencv_sface",
        CHALLENGE_ACTIONS=f"turn_left,look_up,{action}",
    )

    with pytest.raises(FaceConfigError, match=action):
        create_app()


@pytest.mark.parametrize("action", ["blink", "open_mouth"])
def test_the_same_pool_under_the_old_engine_starts(environment, action):
    environment(
        RUNTIME_ROLE="face",
        FACE_PROVIDER="insightface",
        CHALLENGE_ACTIONS=f"turn_left,look_up,{action}",
        WARM_UP_ON_STARTUP="false",
    )

    assert create_app() is not None
