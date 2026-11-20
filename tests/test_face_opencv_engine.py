"""The OpenCV engine's own logic, with the two OpenCV models replaced by stand-ins.

What is checked here is everything the engine does *around* a model: the coordinates it hands to
the detector and takes back, which pixels it aligns from, what it refuses to call a face, and the
gates in front of loading. That a real YuNet finds faces and a real SFace tells people apart is not
a claim a stand-in can make; `tests/test_face_opencv_real.py` makes it with the real files.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import EngineUnavailableError
from app.services import face_models
from app.services.face_opencv import OpenCvFaceEngine


def row(x=100, y=80, w=120, h=150, score=0.95, *, keypoints=None):
    """A detection row: x, y, w, h, two eyes, nose, two mouth corners (x, y each), score."""
    if keypoints is None:
        keypoints = [
            (x + 0.30 * w, y + 0.38 * h),
            (x + 0.70 * w, y + 0.38 * h),
            (x + 0.50 * w, y + 0.58 * h),
            (x + 0.34 * w, y + 0.80 * h),
            (x + 0.66 * w, y + 0.80 * h),
        ]

    return [x, y, w, h, *[c for point in keypoints for c in point], score]


class FakeDetector:
    def __init__(self, rows):
        self.rows = rows
        self.input_size = None
        self.seen = []

    def setInputSize(self, size):  # noqa: N802 - OpenCV's name
        self.input_size = size

    def detect(self, image):
        self.seen.append(image.shape)
        if self.rows is None:
            return 0, None

        return len(self.rows), np.array(self.rows, dtype=np.float32)


class FakeRecognizer:
    """Gives each aligned face the next vector of the script, one per call."""

    def __init__(self, vectors=None):
        self.vectors = list(vectors or [])
        self.aligned_from = []
        self.rows = []

    def alignCrop(self, image, face_row):  # noqa: N802
        self.aligned_from.append(image.shape)
        self.rows.append(np.array(face_row))

        return np.zeros((112, 112, 3), dtype=np.uint8)

    def feature(self, aligned):
        vector = self.vectors.pop(0) if self.vectors else np.arange(1, 129, dtype=np.float32)

        return np.asarray(vector, dtype=np.float32).reshape(1, -1)


def engine_with(rows, vectors=None, **settings):
    engine = OpenCvFaceEngine(Settings(_env_file=None, **settings))
    engine._detector, engine._recognizer, engine._cv2 = (
        FakeDetector(rows),
        FakeRecognizer(vectors),
        cv2,
    )

    return engine


def photo(width=400, height=300):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_a_face_comes_back_as_a_detected_face_with_a_unit_embedding_and_five_keypoints():
    engine = engine_with([row()])

    (face,) = engine.detect(photo())

    assert face.bbox == (100, 80, 220, 230)
    assert face.det_score == pytest.approx(0.95)
    assert face.keypoints.shape == (5, 2) and face.keypoints.dtype == np.float32
    assert face.landmarks_68 is None  # YuNet has five points, and this engine does not invent 68
    assert face.embedding.shape == (face_models.EMBEDDING_DIM,)
    assert float(np.linalg.norm(face.embedding)) == pytest.approx(1.0)


def test_the_engine_names_the_pair_of_models_that_produced_a_score():
    assert engine_with([]).name == face_models.MODEL_ID


def test_nothing_found_is_an_empty_list():
    assert engine_with(None).detect(photo()) == []


def test_a_large_photo_is_detected_downscaled_and_aligned_from_the_original_pixels():
    big = photo(2000, 1000)
    # found at 640 wide (scale 0.32): the detector reports in its own coordinates
    scale = 640 / 2000
    engine = engine_with([row(x=160 * scale, y=100 * scale, w=300 * scale, h=380 * scale)])

    (face,) = engine.detect(big)

    assert engine._detector.input_size == (640, 320)
    assert engine._detector.seen == [(320, 640, 3)]
    # ... and what comes back, and what is aligned, is in the coordinates of the real photo
    assert face.bbox == (
        pytest.approx(160, abs=1),
        pytest.approx(100, abs=1),
        pytest.approx(460, abs=1),
        pytest.approx(480, abs=1),
    )
    assert engine._recognizer.aligned_from == [(1000, 2000, 3)]
    assert engine._recognizer.rows[0][0] == pytest.approx(160, abs=1)


def test_a_small_photo_is_detected_at_its_own_size():
    engine = engine_with([row()])

    engine.detect(photo(400, 300))

    assert engine._detector.input_size == (400, 300)
    assert engine._detector.seen == [(300, 400, 3)]


def test_the_largest_face_comes_first():
    engine = engine_with([row(x=10, y=10, w=60, h=70), row(x=150, y=60, w=140, h=170)])

    faces = engine.detect(photo())

    assert [f.bbox[0] for f in faces] == [150, 10]
    assert engine.detect_primary(photo()).bbox[0] == 150


def test_no_primary_face_when_there_is_no_face():
    assert engine_with(None).detect_primary(photo()) is None


def test_a_face_smaller_than_the_minimum_is_not_used():
    engine = engine_with([row(x=10, y=10, w=30, h=36)], min_face_pixels=40)

    assert engine.detect(photo()) == []


def test_a_box_hanging_off_the_image_is_clipped_to_it():
    engine = engine_with([row(x=-20, y=40, w=160, h=300)])

    (face,) = engine.detect(photo(400, 300))

    assert face.bbox == (0, 40, 140, 300)


def test_a_box_with_nothing_inside_the_image_is_not_a_face():
    assert engine_with([row(x=500, y=10, w=100, h=100)]).detect(photo(400, 300)) == []


@pytest.mark.parametrize(
    "vector",
    [
        np.full(128, np.nan),
        np.full(128, np.inf),
        np.zeros(128),
        np.arange(1, 65),  # a different model's length
        np.arange(1, 513),
    ],
    ids=["nan", "inf", "zero", "64-d", "512-d"],
)
def test_an_embedding_that_is_not_one_is_not_a_face(vector):
    engine = engine_with([row()], vectors=[vector])

    assert engine.detect(photo()) == []


def test_keypoints_that_are_not_where_the_face_is_are_not_a_face():
    stray = [(900.0, 900.0)] * 5
    engine = engine_with([row(keypoints=stray)])

    assert engine.detect(photo()) == []


def test_a_detection_with_a_non_finite_number_is_dropped():
    bad = row()
    bad[2] = float("nan")

    assert engine_with([bad]).detect(photo()) == []


@pytest.mark.parametrize(
    "image",
    [
        None,
        "not an image",
        np.zeros((50, 50), dtype=np.uint8),  # grey
        np.zeros((50, 50, 4), dtype=np.uint8),  # BGRA
        np.zeros((50, 50, 3), dtype=np.float32),
        np.zeros((0, 50, 3), dtype=np.uint8),
    ],
)
def test_what_is_not_a_bgr_picture_has_no_faces_and_costs_nothing(image):
    engine = engine_with([row()])

    assert engine.detect(image) == []
    assert engine._detector.seen == []


def test_two_faces_are_embedded_one_after_the_other_never_together():
    engine = engine_with([row(x=10, y=10, w=80, h=100), row(x=200, y=60, w=100, h=130)])

    engine.detect(photo())

    assert len(engine._recognizer.rows) == 2  # one alignCrop per face, under one lock


# --- what stands in front of loading --------------------------------------------------------------


def unloaded(**settings):
    return OpenCvFaceEngine(Settings(_env_file=None, **settings))


def test_it_is_not_loaded_until_it_is():
    assert unloaded().is_loaded() is False
    assert engine_with([]).is_loaded() is True


def test_the_models_do_not_load_until_the_operator_has_acknowledged_the_licence_position():
    engine = unloaded(face_model_dir="/does/not/matter")

    with pytest.raises(EngineUnavailableError) as caught:
        engine.load()

    assert caught.value.details["reason"] == "model_license_unverified"
    assert engine.is_loaded() is False


@pytest.mark.parametrize("wrong", ["true", "1", "yes", face_models.LICENSE_ACK + "x", "yunet"])
def test_nothing_but_the_exact_sentence_counts_as_an_acknowledgement(wrong):
    with pytest.raises(EngineUnavailableError) as caught:
        unloaded(face_model_license_ack=wrong).load()

    assert caught.value.details["reason"] == "model_license_unverified"


def test_asking_to_detect_before_loading_goes_through_the_same_gate():
    with pytest.raises(EngineUnavailableError) as caught:
        unloaded().detect(photo())

    assert caught.value.details["reason"] == "model_license_unverified"


def test_acknowledged_but_without_files_the_reason_is_the_missing_directory():
    engine = unloaded(face_model_license_ack=face_models.LICENSE_ACK)

    with pytest.raises(EngineUnavailableError) as caught:
        engine.load()

    assert caught.value.details["reason"] == "model_dir_not_set"


def test_acknowledged_with_files_that_are_not_the_pinned_ones_is_refused(tmp_path):
    for model in face_models.MODEL_FILES:
        (tmp_path / model.filename).write_bytes(b"not a model")
    engine = unloaded(face_model_license_ack=face_models.LICENSE_ACK, face_model_dir=str(tmp_path))

    with pytest.raises(EngineUnavailableError) as caught:
        engine.load()

    assert caught.value.details["reason"] == "detector_size_mismatch"


def test_a_challenge_pool_that_cannot_be_measured_stops_the_load_with_the_reason():
    engine = unloaded(
        face_model_license_ack=face_models.LICENSE_ACK,
        challenge_actions=["turn_left", "open_mouth"],
    )

    with pytest.raises(EngineUnavailableError) as caught:
        engine.load()

    assert caught.value.details["reason"] == "challenge_actions_need_landmarks"
    assert "open_mouth" in caught.value.details["problems"][0]
