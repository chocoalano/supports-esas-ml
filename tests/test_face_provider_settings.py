"""Choosing the face engine: the defaults that come with it, the refusals, and no way back.

Two engines can serve this API and their embeddings are not comparable, so everything here is about
making a mix-up impossible to do by accident:

* the OpenCV provider is the default, and under it the numbers that decide a verdict are its own -
  the cosine scale of SFace is not that of the model this service shipped with;
* the engine this service shipped with is built only when it is named, and is never a fallback;
* a challenge pool that asks for what five keypoints cannot show is refused, not silently shortened;
* the similarity threshold a caller may ask for has a floor.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.api import deps
from app.api.deps import get_face_engine
from app.core.config import (
    FACE_OPENCV_DEFAULTS,
    LANDMARK_ACTIONS,
    FaceConfigError,
    Settings,
    face_provider_overrides,
    get_settings,
)
from app.main import create_app
from app.services import face_models
from app.services.face_engine import InsightFaceEngine
from app.services.face_opencv import OpenCvFaceEngine
from tests.conftest import API_KEY, build_image_files


def make(**settings) -> Settings:
    return Settings(_env_file=None, **settings)


# --- the defaults that come with the provider ------------------------------------------------


def test_the_opencv_provider_is_the_default():
    assert make().face_provider == "opencv_sface"


def test_under_it_the_numbers_that_decide_a_verdict_are_its_own_calibration():
    s = make()

    for name, value in FACE_OPENCV_DEFAULTS.items():
        assert getattr(s, name) == value, name


def test_and_the_pool_is_the_four_head_movements_that_five_keypoints_can_show():
    pool = make().challenge_actions

    assert set(pool) == {"turn_left", "turn_right", "look_up", "look_down"}
    assert not LANDMARK_ACTIONS & set(pool)


def test_the_engine_this_service_shipped_with_keeps_exactly_the_numbers_it_shipped_with():
    legacy = make(face_provider="insightface")

    assert (legacy.match_threshold, legacy.frame_match_threshold) == (0.38, 0.38)
    assert legacy.inconclusive_band == 0.03 and legacy.min_det_score == 0.55
    assert "open_mouth" in legacy.challenge_actions
    assert legacy.min_match_threshold is None


def test_a_value_the_operator_gave_beats_the_providers_default():
    s = make(match_threshold=0.5, inconclusive_band=0.08)

    assert (s.match_threshold, s.inconclusive_band) == (0.5, 0.08)


def test_what_beats_the_calibration_is_named_with_what_it_beat():
    s = make(match_threshold=FACE_OPENCV_DEFAULTS["match_threshold"] + 0.1, min_det_score=0.55)

    over = face_provider_overrides(s)

    assert set(over) == {"match_threshold", "min_det_score"}
    assert over["min_det_score"] == (0.55, FACE_OPENCV_DEFAULTS["min_det_score"])


def test_nothing_is_named_when_the_calibration_stands_and_nothing_for_the_other_engine():
    assert face_provider_overrides(make()) == {}
    assert face_provider_overrides(make(face_provider="insightface", match_threshold=0.9)) == {}


def test_a_dotenv_copied_from_the_old_example_would_have_carried_its_numbers_across(tmp_path):
    env = tmp_path / ".env"
    env.write_text("FSA_MATCH_THRESHOLD=0.38\nFSA_MIN_DET_SCORE=0.55\n")

    s = Settings(_env_file=str(env))

    assert s.min_det_score == 0.55  # explicit wins, as it must ...
    assert "min_det_score" in face_provider_overrides(s)  # ... and the engine says so at load


# --- the frame threshold follows the match threshold ------------------------------------------
#
# A request that sends `match_threshold` moves the per-frame cut-off with it: left behind, a
# stricter score would still have every frame counted as a match and `match_ratio` would stop
# meaning anything. A threshold set in the environment did not: FSA_MATCH_THRESHOLD=0.38 gave
# match 0.38 with frames still counted at the provider's own 0.35.


def test_a_match_threshold_the_operator_gave_takes_the_frame_threshold_with_it():
    s = make(match_threshold=0.45)

    assert (s.match_threshold, s.frame_match_threshold) == (0.45, 0.45)


def test_it_does_from_the_environment_too(monkeypatch):
    monkeypatch.setenv("FSA_MATCH_THRESHOLD", "0.45")

    assert make().frame_match_threshold == 0.45


def test_a_frame_threshold_the_operator_gave_is_the_operators():
    s = make(match_threshold=0.45, frame_match_threshold=0.4)

    assert (s.match_threshold, s.frame_match_threshold) == (0.45, 0.4)


def test_a_frame_threshold_given_alone_moves_nothing_else():
    s = make(frame_match_threshold=0.4)

    assert s.match_threshold == FACE_OPENCV_DEFAULTS["match_threshold"]


def test_a_frame_threshold_that_only_followed_is_not_named_as_a_second_override():
    """The warning at load lists what the operator gave. It gave one number."""
    assert set(face_provider_overrides(make(match_threshold=0.45))) == {"match_threshold"}
    assert set(face_provider_overrides(make(match_threshold=0.45, frame_match_threshold=0.4))) == {
        "match_threshold",
        "frame_match_threshold",
    }


def test_the_engine_this_service_shipped_with_is_left_as_it_shipped():
    """Not carried over to it: a deployment that names it gets the verdicts it always got."""
    legacy = make(face_provider="insightface", match_threshold=0.5)

    assert (legacy.match_threshold, legacy.frame_match_threshold) == (0.5, 0.38)


# --- what it will not be asked for -----------------------------------------------------------


@pytest.mark.parametrize("action", sorted(LANDMARK_ACTIONS))
def test_naming_the_provider_and_asking_it_for_a_mouth_or_an_eye_is_refused_at_boot(action):
    with pytest.raises(FaceConfigError, match=action):
        make(face_provider="opencv_sface", challenge_actions=["turn_left", action])


def test_the_legacy_engine_may_still_be_asked_for_them():
    s = make(face_provider="insightface", challenge_actions=["turn_left", "open_mouth", "blink"])

    assert "blink" in s.challenge_actions


def test_a_runtime_that_does_not_serve_face_does_not_judge_the_face_settings():
    s = make(runtime_role="speech", face_provider="opencv_sface", challenge_actions=["open_mouth"])

    assert s.runtime_role.value == "speech"


def test_one_thread_for_the_engine_is_a_setting_not_a_surprise():
    assert make().face_engine_threads == 0
    assert make(face_engine_threads=1).face_engine_threads == 1
    with pytest.raises(ValueError):
        make(face_engine_threads=-1)


# --- which engine is built, and that nothing stands in for the other -------------------------


@pytest.fixture
def fresh(monkeypatch, tmp_path_factory):
    # Read from a directory with no `.env`: the developer's own lists `FSA_CHALLENGE_ACTIONS` with a
    # mouth to open, which is the migration this file is about and not what each test is about.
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


def test_by_default_it_is_the_opencv_engine_that_is_built(fresh, monkeypatch):
    built = []
    monkeypatch.setattr(deps, "InsightFaceEngine", lambda settings: built.append(settings))
    fresh(RUNTIME_ROLE="face")

    assert isinstance(get_face_engine(), OpenCvFaceEngine)
    assert built == []


def test_the_old_engine_is_built_only_when_it_is_named(fresh):
    fresh(RUNTIME_ROLE="face", FACE_PROVIDER="insightface")

    assert isinstance(get_face_engine(), InsightFaceEngine)


def test_the_name_in_every_response_is_the_pair_that_scored_it(fresh):
    fresh(RUNTIME_ROLE="face")

    assert get_face_engine().name == face_models.MODEL_ID != InsightFaceEngine(make()).name


def test_a_face_runtime_whose_models_cannot_load_answers_503_and_builds_nothing_else(
    fresh, monkeypatch
):
    constructed = []
    monkeypatch.setattr(deps, "InsightFaceEngine", lambda settings: constructed.append(1))
    fresh(
        RUNTIME_ROLE="face",
        API_KEYS=f"t:{API_KEY}",
        RATE_LIMIT_PER_MINUTE="0",
        WARM_UP_ON_STARTUP="false",
    )

    with TestClient(create_app(), headers={"X-API-Key": API_KEY}) as client:
        health = client.get("/api/v1/health")
        verdict = client.post("/api/v1/face/verify-image", files=build_image_files())

    assert health.status_code == 200
    assert health.json()["model"] == face_models.MODEL_ID and health.json()["model_loaded"] is False
    assert verdict.status_code == 503
    assert verdict.json()["error"]["code"] == "engine_unavailable"
    assert verdict.json()["error"]["details"]["reason"] == "model_license_unverified"
    assert constructed == []  # no quiet turn to the engine that is still installed


def test_acknowledged_but_unprovisioned_says_which_file_is_not_there(fresh, tmp_path):
    fresh(
        RUNTIME_ROLE="face",
        API_KEYS=f"t:{API_KEY}",
        RATE_LIMIT_PER_MINUTE="0",
        WARM_UP_ON_STARTUP="false",
        FACE_MODEL_LICENSE_ACK=face_models.LICENSE_ACK,
        FACE_MODEL_DIR=str(tmp_path),
    )

    with TestClient(create_app(), headers={"X-API-Key": API_KEY}) as client:
        verdict = client.post("/api/v1/face/verify-image", files=build_image_files())

    assert verdict.status_code == 503
    assert verdict.json()["error"]["details"]["reason"] == "detector_file_missing"


# --- the floor under the threshold a caller may ask for --------------------------------------


def _threshold_used(client, **form) -> float:
    response = client.post("/api/v1/face/verify-image", files=build_image_files(), data=form)
    assert response.status_code == 200, response.text

    return response.json()["thresholds"]["match_threshold"]


def test_a_request_below_the_floor_is_judged_at_the_floor_and_the_response_says_so(
    client, settings
):
    settings.min_match_threshold = 0.5

    assert _threshold_used(client, match_threshold="0.3") == pytest.approx(0.5)


def test_a_request_above_the_floor_is_judged_as_asked(client, settings):
    settings.min_match_threshold = 0.5

    assert _threshold_used(client, match_threshold="0.7") == pytest.approx(0.7)


def test_with_no_floor_the_caller_decides_as_it_always_did(client, settings):
    settings.min_match_threshold = None

    assert _threshold_used(client, match_threshold="0.3") == pytest.approx(0.3)


def test_the_floor_moves_the_frame_threshold_with_it(client, settings):
    settings.min_match_threshold = 0.5

    body = client.post(
        "/api/v1/face/verify-image", files=build_image_files(), data={"match_threshold": "0.3"}
    ).json()

    assert body["thresholds"]["reference_match_threshold"] == pytest.approx(0.5)


def test_no_request_at_all_uses_the_configured_threshold_and_the_floor_is_not_involved(
    client, settings
):
    settings.min_match_threshold = 0.9

    assert _threshold_used(client) == pytest.approx(settings.match_threshold)
