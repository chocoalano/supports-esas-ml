"""An upgrade that left the face engine unable to load says so - all of it, once, at boot.

The outage this is about: a `.env` written for the engine this service shipped with names no
provider, so after the upgrade it means `opencv_sface`. The process starts, `/health` answers,
and the first clock-in gets a 503 for the missing acknowledgement. The operator sets it, and
the next 503 is for the challenge pool; then for the model directory. One reason per restart,
found by the people at the door - and while it lasts every request re-reads 38 MB to hash it
and logs the acknowledgement warning again.

Everything that stands in the way is now collected by one function that loads nothing,
written to the boot log as one line, carried in full by every 503, and available to a check
that runs before the restart.
"""

from __future__ import annotations

import logging
import os

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_face_engine
from app.core.config import Settings, get_settings
from app.core.errors import EngineUnavailableError
from app.main import create_app
from app.services import face_models, face_opencv, face_readiness
from app.services.face_opencv import OpenCvFaceEngine
from app.services.face_readiness import FaceProblem, describe, face_startup_problems
from tests.conftest import API_KEY, build_image_files

ACK = face_models.LICENSE_ACK


def make(**settings) -> Settings:
    return Settings(_env_file=None, **settings)


def codes(problems: list[FaceProblem]) -> list[str]:
    return [problem.code for problem in problems]


def a_directory_with(tmp_path, *, detector: str = "right", recognizer: str = "right"):
    """A model directory whose files are `missing`, the `wrong-size`, or the right size with
    the `wrong-bytes` (sparse: nothing is written for the 38 MB one)."""
    for model, state in ((face_models.YUNET, detector), (face_models.SFACE, recognizer)):
        path = tmp_path / model.filename
        if state == "missing":
            continue
        with path.open("wb") as handle:
            handle.truncate(model.size if state != "wrong-size" else 11)

    return str(tmp_path)


# --- everything that stands in the way, at once --------------------------------------------


def test_an_env_from_before_the_engine_was_replaced_is_told_everything_in_one_answer():
    old_env = make(model_pack="buffalo_l", challenge_actions=["turn_left", "open_mouth"])

    problems = face_startup_problems(old_env)

    assert codes(problems) == [
        "model_license_unverified",
        "challenge_actions_need_landmarks",
        "model_dir_not_set",
        "legacy_engine_settings_without_provider",
    ]


def test_each_problem_names_the_variables_that_settle_it():
    old_env = make(model_pack="buffalo_l", ctx_id=-1, challenge_actions=["turn_left", "blink"])

    by_code = {problem.code: problem for problem in face_startup_problems(old_env)}

    assert by_code["model_license_unverified"].variables == ("FSA_FACE_MODEL_LICENSE_ACK",)
    assert by_code["challenge_actions_need_landmarks"].variables == ("FSA_CHALLENGE_ACTIONS",)
    assert by_code["model_dir_not_set"].variables == ("FSA_FACE_MODEL_DIR",)
    assert by_code["legacy_engine_settings_without_provider"].variables == (
        "FSA_FACE_PROVIDER",
        "FSA_MODEL_PACK",
        "FSA_CTX_ID",
    )
    for problem in by_code.values():
        assert all(variable in problem.message for variable in problem.variables[:1])


def test_what_keeps_the_engine_from_loading_is_told_apart_from_what_only_explains_it():
    """Leftover settings of the old engine do not stop the new one. They are why it is the
    new one that is being asked to load, which is the first thing an operator has to learn."""
    problems = face_startup_problems(make(model_pack="buffalo_l"))

    blocking = {problem.code: problem.blocking for problem in problems}
    assert blocking["legacy_engine_settings_without_provider"] is False
    assert blocking["model_license_unverified"] is True
    assert blocking["model_dir_not_set"] is True


def test_every_file_that_is_wrong_is_named_not_only_the_first(tmp_path):
    directory = a_directory_with(tmp_path, detector="wrong-size", recognizer="missing")

    problems = face_startup_problems(make(face_model_license_ack=ACK, face_model_dir=directory))

    assert codes(problems) == ["detector_size_mismatch", "recognizer_file_missing"]


def test_files_of_the_right_size_and_the_wrong_content_are_both_caught(tmp_path):
    directory = a_directory_with(tmp_path, detector="wrong-bytes", recognizer="wrong-bytes")

    problems = face_startup_problems(make(face_model_license_ack=ACK, face_model_dir=directory))

    assert codes(problems) == ["detector_hash_mismatch", "recognizer_hash_mismatch"]


def test_a_check_that_may_not_read_38_megabytes_can_skip_the_hashes(tmp_path, monkeypatch):
    directory = a_directory_with(tmp_path, detector="wrong-bytes", recognizer="wrong-bytes")
    monkeypatch.setattr(face_models, "sha256_of", lambda path: pytest.fail("hashed"))

    settings = make(face_model_license_ack=ACK, face_model_dir=directory)

    assert face_startup_problems(settings, deep=False) == []


def test_a_directory_that_is_not_there_is_one_problem_and_not_one_per_file(tmp_path):
    settings = make(face_model_license_ack=ACK, face_model_dir=str(tmp_path / "nowhere"))

    assert codes(face_startup_problems(settings)) == ["model_dir_missing"]


def test_a_provider_that_was_chosen_is_not_second_guessed():
    chosen = make(face_provider="opencv_sface", model_pack="buffalo_l")

    assert "legacy_engine_settings_without_provider" not in codes(face_startup_problems(chosen))


def test_the_engine_this_service_shipped_with_has_none_of_these_gates(monkeypatch):
    monkeypatch.setattr(face_readiness, "_is_installed", lambda package: True)
    legacy = make(face_provider="insightface", challenge_actions=["open_mouth"])

    assert face_startup_problems(legacy) == []


def test_naming_the_old_engine_without_installing_it_is_found_before_the_first_request(
    monkeypatch,
):
    """It lives in requirements-legacy-insightface.txt now; a fresh install does not have it."""
    monkeypatch.setattr(face_readiness, "_is_installed", lambda package: False)

    (problem,) = face_startup_problems(make(face_provider="insightface"))

    assert problem.code == "insightface_not_installed" and problem.blocking
    assert "requirements-legacy-insightface.txt" in problem.message


def test_nothing_is_loaded_and_nothing_is_fetched_to_find_all_this_out(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_engine_imports(name, *args, **kwargs):
        if name.split(".")[0] in {"cv2", "insightface", "onnxruntime"}:
            raise AssertionError(f"imported {name} to answer a question about configuration")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_engine_imports)

    assert face_startup_problems(make())  # the default, unprovisioned: problems, and no import


def test_one_line_says_all_of_it():
    old_env = make(model_pack="buffalo_l", challenge_actions=["turn_left", "open_mouth"])

    line = describe(face_startup_problems(old_env))

    assert "\n" not in line
    for expected in (
        "model_license_unverified",
        "challenge_actions_need_landmarks",
        "model_dir_not_set",
        "legacy_engine_settings_without_provider",
        "FSA_FACE_MODEL_LICENSE_ACK",
        "FSA_CHALLENGE_ACTIONS",
        "FSA_FACE_MODEL_DIR",
        "FSA_FACE_PROVIDER",
    ):
        assert expected in line


# --- the engine refuses with the whole list ----------------------------------------------------


def refusal_of(engine: OpenCvFaceEngine) -> EngineUnavailableError:
    with pytest.raises(EngineUnavailableError) as caught:
        engine.load()

    return caught.value


def test_a_refused_load_carries_every_reason_and_not_only_the_first():
    engine = OpenCvFaceEngine(make(challenge_actions=["turn_left", "open_mouth"]))

    details = refusal_of(engine).details

    assert details["reason"] == "model_license_unverified"  # the first, as callers already read
    assert details["reasons"] == [
        "model_license_unverified",
        "challenge_actions_need_landmarks",
        "model_dir_not_set",
    ]
    assert len(details["problems"]) == 3


def test_what_only_explains_is_listed_beside_the_reasons_not_among_them():
    details = refusal_of(OpenCvFaceEngine(make(model_pack="buffalo_l"))).details

    assert "legacy_engine_settings_without_provider" not in details["reasons"]
    assert details["notes"] == ["legacy_engine_settings_without_provider"]


# --- while it cannot load, it does not keep trying at every request -----------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(face_opencv.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def hashed(monkeypatch) -> list[str]:
    read: list[str] = []
    real = face_models.sha256_of

    def counting(path):
        read.append(path.name)
        return real(path)

    monkeypatch.setattr(face_models, "sha256_of", counting)
    return read


def test_a_load_that_was_just_refused_is_not_attempted_again_for_every_request(
    tmp_path, clock, hashed
):
    """It was: each request read both files again - 38 MB - to learn what it knew already."""
    directory = a_directory_with(tmp_path, detector="wrong-bytes", recognizer="wrong-bytes")
    engine = OpenCvFaceEngine(make(face_model_license_ack=ACK, face_model_dir=directory))

    first = refusal_of(engine)
    assert len(hashed) == 2

    for _ in range(20):
        clock[0] += 1
        again = refusal_of(engine)

    assert len(hashed) == 2  # twenty more requests, and not one more byte read
    assert again.details == first.details and again is not first


def test_it_looks_again_after_a_while_so_a_fix_does_not_need_a_restart(tmp_path, clock, hashed):
    directory = a_directory_with(tmp_path, detector="wrong-bytes", recognizer="wrong-bytes")
    engine = OpenCvFaceEngine(make(face_model_license_ack=ACK, face_model_dir=directory))
    refusal_of(engine)

    clock[0] += face_opencv.FAILED_LOAD_RECHECK_SECONDS + 1
    (tmp_path / face_models.SFACE.filename).unlink()  # something changed on disk meanwhile

    assert refusal_of(engine).details["reasons"] == [
        "recognizer_file_missing",
        "detector_hash_mismatch",
    ]


def test_the_acknowledgement_is_logged_once_not_once_per_refused_request(tmp_path, clock, caplog):
    directory = a_directory_with(tmp_path, detector="missing", recognizer="missing")
    engine = OpenCvFaceEngine(make(face_model_license_ack=ACK, face_model_dir=directory))

    with caplog.at_level(logging.WARNING, logger="app.services.face_opencv"):
        for _ in range(5):
            clock[0] += face_opencv.FAILED_LOAD_RECHECK_SECONDS + 1  # five real attempts
            refusal_of(engine)

    # It is said when the models are about to run under it. These never were; what matters
    # here is that five refused attempts did not say it five times.
    acknowledgements = [r for r in caplog.records if "operator acknowledgement" in r.getMessage()]
    assert len(acknowledgements) <= 1


# --- at boot, and at the door ---------------------------------------------------------------------


@pytest.fixture
def boot(monkeypatch, tmp_path_factory):
    """A Face runtime started from exactly these environment variables and no `.env`."""
    monkeypatch.chdir(tmp_path_factory.mktemp("no-dotenv"))

    def start(**env):
        for key in [k for k in list(os.environ) if k.startswith("FSA_")]:
            monkeypatch.delenv(key, raising=False)
        base = {"RUNTIME_ROLE": "face", "API_KEYS": f"t:{API_KEY}", "RATE_LIMIT_PER_MINUTE": "0"}
        for key, value in {**base, **env}.items():
            monkeypatch.setenv(f"FSA_{key}", value)
        get_settings.cache_clear()
        get_face_engine.cache_clear()

        return TestClient(create_app(), headers={"X-API-Key": API_KEY})

    yield start
    get_settings.cache_clear()
    get_face_engine.cache_clear()


OLD_ENV = {
    "MODEL_PACK": "buffalo_l",
    "MIN_DET_SCORE": "0.55",
    "MATCH_THRESHOLD": "0.38",
    "CHALLENGE_ACTIONS": "turn_left,turn_right,look_up,look_down,open_mouth",
}


def test_the_boot_log_has_one_error_line_that_lists_everything(boot, caplog):
    with caplog.at_level(logging.WARNING), boot(**OLD_ENV):
        pass

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1, [r.getMessage() for r in errors]
    (error,) = errors
    line = error.getMessage()
    assert error.exc_info is None  # a sentence for an operator, not a traceback
    assert "\n" not in line
    for expected in (
        "FSA_FACE_MODEL_LICENSE_ACK",
        "FSA_CHALLENGE_ACTIONS",
        "FSA_FACE_MODEL_DIR",
        "FSA_FACE_PROVIDER",
        "503",
    ):
        assert expected in line, expected


def test_an_old_env_still_boots_and_health_still_answers(boot):
    with boot(**OLD_ENV) as client:
        health = client.get("/api/v1/health")

    assert health.status_code == 200
    assert health.json()["model_loaded"] is False


def test_the_503_at_the_door_carries_the_same_list(boot):
    with boot(**OLD_ENV) as client:
        refused = client.post("/api/v1/face/verify-image", files=build_image_files())

    assert refused.status_code == 503
    error = refused.json()["error"]
    assert error["code"] == "engine_unavailable"
    assert error["details"]["reason"] == "model_license_unverified"
    assert error["details"]["reasons"] == [
        "model_license_unverified",
        "challenge_actions_need_landmarks",
        "model_dir_not_set",
    ]
    assert error["details"]["notes"] == ["legacy_engine_settings_without_provider"]


def test_leftovers_alone_are_a_warning_and_not_a_refusal(boot, caplog, monkeypatch, tmp_path):
    """Acknowledged and provisioned: the operator has plainly chosen the new engine, and a
    line of the old one still in the file is something to tidy, not a reason to refuse."""
    monkeypatch.setattr(face_models, "model_dir_problems", lambda directory, deep=True: [])

    with caplog.at_level(logging.WARNING), boot(
        MODEL_PACK="buffalo_l",
        WARM_UP_ON_STARTUP="false",
        FACE_MODEL_LICENSE_ACK=ACK,
        FACE_MODEL_DIR=str(tmp_path),
    ):
        pass

    about_it = [r for r in caplog.records if "legacy_engine_settings" in r.getMessage()]
    assert [r.levelno for r in about_it] == [logging.WARNING]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
