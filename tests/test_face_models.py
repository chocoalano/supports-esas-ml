"""The pinned face model files: what the runtime will and will not run.

A model is a file. Everything the engine is willing to load is pinned by SHA-256 in
`app/services/face_models.py`, and a directory that differs from the pins - missing, truncated,
swapped, half-downloaded - is refused with a reason before OpenCV sees a byte of it.
"""

from __future__ import annotations

import json

import pytest

from app.services import face_models as fm


def make_dir(tmp_path, *, yunet_bytes=None, sface_bytes=None):
    """A directory with files of exactly the pinned sizes (sparse zeros), or the bytes given."""
    for model, payload in ((fm.YUNET, yunet_bytes), (fm.SFACE, sface_bytes)):
        path = tmp_path / model.filename
        if payload is None:
            with path.open("wb") as handle:
                handle.truncate(model.size)
        else:
            path.write_bytes(payload)

    return tmp_path


def test_the_pins_are_immutable_references_and_not_names():
    assert len(fm.OPENCV_ZOO_REVISION) == 40 and set(fm.OPENCV_ZOO_REVISION) <= set(
        "0123456789abcdef"
    )
    for model in fm.MODEL_FILES:
        assert len(model.sha256) == 64 and model.size > 0
        assert fm.OPENCV_ZOO_REVISION in model.url and model.url.startswith("https://")
        assert "main" not in model.url.split("/")  # a commit, never a branch


def test_the_embedding_is_the_size_the_pinned_recognizer_gives():
    assert fm.EMBEDDING_DIM == 128
    assert fm.MODEL_ID == "yunet-2023mar+sface-2021dec"


def test_commercial_use_is_stated_as_unverified_and_not_as_anything_kinder():
    assert fm.COMMERCIAL_USE == "unverified"
    assert "unverified" in fm.describe()["commercial_use"]
    for model in fm.MODEL_FILES:
        assert model.provenance  # what is known, and what is not, travels with the file


def test_the_acknowledgement_is_a_fixed_sentence_that_names_the_model():
    assert fm.MODEL_ID in fm.LICENSE_ACK and "unverified" in fm.LICENSE_ACK
    assert fm.LICENSE_ACK != "true" and fm.LICENSE_ACK != "1"  # not something set by habit


@pytest.mark.parametrize("value", [None, "", "   "])
def test_a_directory_that_is_not_set_is_a_reason(value):
    assert fm.model_dir_problem(value) == "model_dir_not_set"


def test_a_directory_that_does_not_exist_is_a_reason(tmp_path):
    assert fm.model_dir_problem(tmp_path / "nowhere") == "model_dir_missing"


def test_each_missing_file_names_which_one(tmp_path):
    assert fm.model_dir_problem(tmp_path) == "detector_file_missing"
    (tmp_path / fm.YUNET.filename).write_bytes(b"x")
    assert fm.model_dir_problem(tmp_path) == "detector_size_mismatch"


def test_a_truncated_file_is_refused_by_size_before_it_is_read(tmp_path):
    root = make_dir(tmp_path)
    (root / fm.SFACE.filename).write_bytes(b"\x00" * (fm.SFACE.size - 1))

    assert fm.model_dir_problem(root) == "recognizer_size_mismatch"
    assert fm.model_dir_problem(root, deep=False) == "recognizer_size_mismatch"


def test_a_file_of_the_right_size_with_the_wrong_bytes_is_refused_by_hash(tmp_path):
    root = make_dir(tmp_path)  # sparse zeros: the right sizes, not the right files

    assert fm.model_dir_problem(root) == "detector_hash_mismatch"
    # a probe that only looks at presence and size is not fooled into saying more than it knows
    assert fm.model_dir_problem(root, deep=False) is None


def test_the_digest_is_of_the_bytes(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")

    assert fm.sha256_of(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_the_manifest_records_what_is_and_is_not_established():
    record = fm.describe()

    assert record["model_id"] == fm.MODEL_ID
    assert record["opencv_zoo_revision"] == fm.OPENCV_ZOO_REVISION
    assert [f["role"] for f in record["files"]] == ["detector", "recognizer"]
    assert json.loads(json.dumps(record)) == record  # plain data: it is written to disk
    assert record["similarity"].startswith("cosine")
