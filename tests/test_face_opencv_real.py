"""YuNet and SFace for real: real weights, real photographs, through the engine and through HTTP.

Skipped unless the models are provisioned and pointed at - the weights are not in Git:

    scripts/provision_face_models.py --dir <dir>
    FSA_TEST_FACE_MODEL_DIR=<dir> pytest tests/test_face_opencv_real.py

The photographs are the samples that ship inside the `insightface` package (a group photograph of
six people and a head-and-shoulders crop of one), used here only to run the models on real faces;
they are not copied anywhere. They cannot say how accurate the pair is on a workforce -
`scripts/evaluate_face_lfw.py` measures that - only that detection, alignment, embedding and the API
above them work on real input and tell the same person from another.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_face_engine, get_frame_sampler
from app.core.config import Settings, get_settings
from app.main import create_app
from app.services import face_models
from app.services.face_opencv import OpenCvFaceEngine
from app.services.liveness import LivenessAnalyzer, metrics_from_face
from app.services.video import SampledFrame
from tests.conftest import API_KEY

MODEL_DIR = os.environ.get("FSA_TEST_FACE_MODEL_DIR")
pytestmark = pytest.mark.skipif(
    not MODEL_DIR or face_models.model_dir_problem(MODEL_DIR) is not None,
    reason="the face models are not provisioned (FSA_TEST_FACE_MODEL_DIR)",
)


def _sample(name: str) -> np.ndarray:
    insightface = pytest.importorskip("insightface")
    path = Path(insightface.__file__).parent / "data" / "images" / name
    image = cv2.imread(str(path))
    if image is None:
        pytest.skip(f"{name} is not shipped with this insightface")

    return image


def make_engine(**settings) -> OpenCvFaceEngine:
    return OpenCvFaceEngine(
        Settings(
            _env_file=None,
            face_model_dir=MODEL_DIR,
            face_model_license_ack=face_models.LICENSE_ACK,
            **settings,
        )
    )


@pytest.fixture(scope="module")
def engine() -> OpenCvFaceEngine:
    loaded = make_engine()
    loaded.load()

    return loaded


@pytest.fixture(scope="module")
def group() -> np.ndarray:
    return _sample("t1.jpg")


@pytest.fixture(scope="module")
def person() -> np.ndarray:
    return _sample("Tom_Hanks_54745.png")


def cosine(a, b) -> float:
    return float(np.dot(a.embedding, b.embedding))


def test_the_pinned_files_load_and_the_engine_says_so(engine):
    assert engine.is_loaded() and engine.name == face_models.MODEL_ID


def test_every_face_in_a_group_photograph_is_found_with_a_unit_128_vector(engine, group):
    faces = engine.detect(group)

    assert len(faces) == 6
    for face in faces:
        assert face.det_score >= 0.85
        assert face.embedding.shape == (128,) and face.embedding.dtype == np.float32
        assert float(np.linalg.norm(face.embedding)) == pytest.approx(1.0, abs=1e-4)
        assert face.keypoints.shape == (5, 2) and face.landmarks_68 is None
    assert [f.area for f in faces] == sorted((f.area for f in faces), reverse=True)


def test_different_people_in_one_photograph_are_far_apart(engine, group):
    faces = engine.detect(group)

    worst = max(cosine(a, b) for i, a in enumerate(faces) for b in faces[i + 1 :])
    assert worst < 0.45


def test_the_same_picture_twice_gives_the_same_embedding(engine, person):
    first, second = engine.detect(person)[0], engine.detect(person)[0]

    assert cosine(first, second) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    ("name", "least"),
    [
        ("smaller", 0.75),
        ("recompressed", 0.80),
        ("darker", 0.85),
        ("mirrored", 0.85),
    ],
)
def test_the_same_person_photographed_differently_is_close(engine, person, name, least):
    base = engine.detect(person)[0]
    variant = {
        "smaller": cv2.resize(person, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        "recompressed": cv2.imdecode(
            cv2.imencode(".jpg", person, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], cv2.IMREAD_COLOR
        ),
        "darker": np.clip(person.astype(np.float32) * 0.45, 0, 255).astype(np.uint8),
        "mirrored": cv2.flip(person, 1),
    }[name]

    (found,) = engine.detect(variant)

    assert cosine(base, found) >= least


def test_a_stranger_is_far_from_the_person(engine, person, group):
    base = engine.detect(person)[0]

    assert max(cosine(base, face) for face in engine.detect(group)) < 0.30


@pytest.mark.parametrize("kind", ["blank", "noise", "grey"])
def test_a_picture_without_a_face_has_no_faces(engine, kind):
    images = {
        "blank": np.zeros((300, 300, 3), np.uint8),
        "noise": np.random.RandomState(1).randint(0, 255, (300, 300, 3)).astype(np.uint8),
        "grey": np.full((300, 300, 3), 127, np.uint8),
    }

    assert engine.detect(images[kind]) == []


def test_several_threads_may_ask_at_once_and_none_reads_anothers_picture(engine, group, person):
    answers: list[int] = []

    def ask(image, count):
        for _ in range(3):
            answers.append((len(engine.detect(image)), count))

    threads = [
        threading.Thread(target=ask, args=(image, count))
        for image, count in ((group, 6), (person, 1)) * 2
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(answers) == 12 and all(found == expected for found, expected in answers)


def test_one_thread_is_enough_to_load_and_to_answer(group):
    previous = cv2.getNumThreads()
    try:
        single = make_engine(face_engine_threads=1)

        assert len(single.detect(group)) == 6
    finally:
        cv2.setNumThreads(previous)


def test_a_huge_picture_is_detected_downscaled_and_still_aligned_from_its_own_pixels(engine, group):
    # 4x the pixels of the sample: found at 640 on the long side, embedded from the full picture
    huge = cv2.resize(group, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    small_engine = make_engine(det_size=640)

    found = small_engine.detect(huge)
    reference = engine.detect(group)

    assert len(found) == len(reference) == 6
    for b in reference:
        # the same face, found again 2.5x larger: nearest by where it stands, not by its rank
        a = min(
            found, key=lambda f: abs(f.bbox[0] - 2.5 * b.bbox[0]) + abs(f.bbox[1] - 2.5 * b.bbox[1])
        )
        assert cosine(a, b) > 0.9
        assert abs(a.bbox[0] - 2.5 * b.bbox[0]) < 0.08 * (a.bbox[2] - a.bbox[0])


# --- the five keypoints, as liveness reads them ----------------------------------------------


def _pose(engine, image):
    (face,) = engine.detect(image)
    frame = SampledFrame(index=0, timestamp_seconds=0.0, image=image)
    metrics = metrics_from_face(face, frame)
    assert metrics is not None

    return metrics


def test_keypoint_zero_is_the_eye_on_the_left_of_the_picture_and_the_nose_is_below_the_eyes(
    engine, group
):
    # liveness reads keypoints[0], [1] as the eyes and [2] as the nose, and takes yaw from the
    # signed offset of the nose: swapped eyes would flip every head turn into its opposite
    faces = engine.detect(group)

    assert len(faces) == 6
    for face in faces:
        left_eye, right_eye, nose = face.keypoints[0], face.keypoints[1], face.keypoints[2]
        assert left_eye[0] < right_eye[0]
        assert nose[1] > max(left_eye[1], right_eye[1])


def test_a_mirrored_picture_turns_the_head_the_other_way_and_does_not_nod(engine, person):
    plain = _pose(engine, person)
    mirrored = _pose(engine, cv2.flip(person, 1))

    assert mirrored.yaw_ratio < plain.yaw_ratio
    assert abs(plain.yaw_ratio + mirrored.yaw_ratio) < 0.15  # symmetric to within half a turn
    assert abs(plain.pitch_ratio - mirrored.pitch_ratio) < 0.10


def test_a_frontal_portrait_is_well_inside_the_turn_threshold(engine, person):
    assert abs(_pose(engine, person).yaw_ratio) < 0.5 * Settings(_env_file=None).liveness_yaw_delta


def test_a_photograph_held_to_the_camera_is_not_a_head_turn_through_the_real_detector(
    engine, person
):
    # thirty "frames" of one picture, each re-encoded differently as a camera's noise would
    clip = []
    for index in range(30):
        quality = 60 + (index % 5) * 8
        frame_image = cv2.imdecode(
            cv2.imencode(".jpg", person, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR
        )
        clip.append(
            metrics_from_face(
                engine.detect(frame_image)[0],
                SampledFrame(index=index, timestamp_seconds=index / 10.0, image=frame_image),
            )
        )

    outcome = LivenessAnalyzer(Settings(_env_file=None)).analyze(
        clip, ["turn_left"], frames_sampled=len(clip)
    )

    assert outcome.live is False and outcome.actions[0].performed is False
    # refused for the right reason - a face that does not move - and not because nothing was found
    assert any("photo" in warning for warning in outcome.warnings)


# --- through HTTP, with the real engine ------------------------------------------------------


def _png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def http(engine):
    settings = Settings(
        _env_file=None,
        face_model_dir=MODEL_DIR,
        face_model_license_ack=face_models.LICENSE_ACK,
        warm_up_on_startup=False,
        api_keys=[f"test:{API_KEY}"],
        rate_limit_per_minute=0,
        challenge_secret="test-secret-key",
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_face_engine] = lambda: engine
    app.dependency_overrides[get_frame_sampler] = lambda: None
    with TestClient(app, headers={"X-API-Key": API_KEY}) as client:
        yield client
    app.dependency_overrides.clear()


def _verify(http, references, capture):
    files = [("images", (f"r{i}.png", _png(r), "image/png")) for i, r in enumerate(references)]
    files.append(("image", ("c.png", _png(capture), "image/png")))

    return http.post("/api/v1/face/verify-image", files=files)


def _enrolment(person):
    return [
        person,
        cv2.flip(person, 1),
        np.clip(person.astype(np.float32) * 0.7, 0, 255).astype(np.uint8),
        cv2.GaussianBlur(person, (0, 0), 1.2),
        cv2.imdecode(cv2.imencode(".jpg", person, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1),
    ]


def test_the_enrolled_person_is_a_match_over_http(http, person):
    capture = np.clip(person.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)

    body = _verify(http, _enrolment(person), capture).json()

    assert body["decision"] == "match" and body["passed"] is True
    assert body["model"] == face_models.MODEL_ID
    assert body["capture"]["matched_references"] == 5


def test_a_stranger_is_not_a_match_over_http(http, person, group):
    face = engine_crop(group)

    body = _verify(http, _enrolment(person), face).json()

    assert body["decision"] == "no_match" and body["passed"] is False
    assert body["capture"]["matched_references"] == 0


def engine_crop(group: np.ndarray) -> np.ndarray:
    """One face of the group photograph, with some room around it: a different person's picture."""
    x1, y1, x2, y2 = 463, 266, 576, 416
    return group[max(0, y1 - 40) : y2 + 40, max(0, x1 - 40) : x2 + 40].copy()


def test_a_capture_with_no_face_is_refused_by_name_and_reports_the_cut_off_that_was_used(
    http, person
):
    response = _verify(http, _enrolment(person), np.zeros((200, 200, 3), np.uint8))

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "no_face_detected"
    assert error["details"]["min_det_score"] == pytest.approx(0.85)  # YuNet's, not another's
