"""The face models this service may load: exactly which files, from where, and on what terms.

A model is not a name, it is a file. Everything the engine is willing to run is pinned here by
SHA-256, and `scripts/provision_face_models.py` is the only code that fetches anything - from the
revision named below, never "latest". The runtime checks the files it is handed against these
pins before OpenCV sees them, so a directory that was swapped, truncated or half-downloaded is
refused with a reason instead of being run.

Nothing in this module imports OpenCV or touches the network.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

#: Immutable: a commit of https://github.com/opencv/opencv_zoo, not a branch.
OPENCV_ZOO_REVISION = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
MANIFEST_NAME = "model_manifest.json"

#: What one embedding looks like. A different length means a different model.
EMBEDDING_DIM = 128


@dataclass(frozen=True)
class ModelFile:
    role: str
    filename: str
    sha256: str
    size: int
    #: Path inside the zoo repository at `OPENCV_ZOO_REVISION`.
    zoo_path: str
    license_id: str
    #: Where the weights themselves come from, and what is known about what trained them.
    provenance: str

    @property
    def url(self) -> str:
        """Where Git LFS serves this exact file (the repository holds a pointer, not the bytes)."""
        return (
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
            f"{OPENCV_ZOO_REVISION}/{self.zoo_path}"
        )


#: Face detection and the five landmarks used to align a face. The fixed-input-shape export:
#: OpenCV 4.x runs it on the exact size it is given (`setInputSize`). The 2026may export has
#: symbolic height/width dimensions for the OpenCV 5.x ONNX Runtime engine and is not what this
#: runtime is pinned to.
YUNET = ModelFile(
    role="detector",
    filename="face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    size=232_589,
    zoo_path="models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    license_id="MIT",
    provenance=(
        "ShiqiYu/libfacedetection.train commit a61a428929148171b488f024b5d6774f93cdbc13, "
        "trained on WIDER FACE (dataset terms: CC BY-NC-ND, stated on the dataset's own page); "
        "code BSD-3-Clause, zoo directory MIT"
    ),
)

#: Face embedding: 128 floats, compared by cosine similarity.
SFACE = ModelFile(
    role="recognizer",
    filename="face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    size=38_696_353,
    zoo_path="models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    license_id="Apache-2.0 (zoo directory)",
    provenance=(
        "zhongyy/SFace (MobileFaceNet, SFace loss), converted by the OpenCV Zoo contributors; the "
        "upstream repository carries no license file; the paper trains on CASIA-WebFace, VGGFace2 "
        "and MS-Celeb-1M; no source states which dataset produced this exact file (open questions "
        "opencv/opencv_zoo#313 and #318, unanswered)"
    ),
)

MODEL_FILES = (YUNET, SFACE)

#: What responses call the pair, in the `model` field the callers already store.
MODEL_ID = "yunet-2023mar+sface-2021dec"

#: What is established about using these weights commercially. `verified` would need a primary
#: statement from the weights' owners covering the exact files; there is none.
COMMERCIAL_USE = "unverified"

#: The sentence an operator sets in `FSA_FACE_MODEL_LICENSE_ACK` to run the pair anyway. Fixed text,
#: so that it cannot be set by accident or by habit: it names the model and says what is being
#: accepted. It records a decision; it does not make the weights licensed.
LICENSE_ACK = f"{MODEL_ID}:training-data-terms-unverified-i-accept-the-risk"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def model_dir_problem(directory: Path | str | None, *, deep: bool = True) -> str | None:
    """Why this directory cannot be run - the first reason - or None."""
    problems = model_dir_problems(directory, deep=deep)

    return problems[0] if problems else None


def model_dir_problems(directory: Path | str | None, *, deep: bool = True) -> list[str]:
    """Every reason this directory cannot be run; empty when it can.

    All of them, because an operator told only the first provisions one file, restarts, and
    is told the second. `deep` reads every byte of the files that are there and the right
    size and compares the digests - about 80 ms - which is what the engine does at load.
    Without it only presence and size are checked, which is what a probe can afford often.
    """
    if directory is None or not str(directory).strip():
        return ["model_dir_not_set"]

    root = Path(directory).expanduser()
    if not root.is_dir():
        return ["model_dir_missing"]

    # Everything that can be told without reading a byte is told first.
    problems: list[str] = []
    intact: list[ModelFile] = []
    for model in MODEL_FILES:
        path = root / model.filename
        if not path.is_file():
            problems.append(f"{model.role}_file_missing")
        elif path.stat().st_size != model.size:
            problems.append(f"{model.role}_size_mismatch")
        else:
            intact.append(model)

    if deep:
        problems.extend(
            f"{model.role}_hash_mismatch"
            for model in intact
            if sha256_of(root / model.filename) != model.sha256
        )

    return problems


def manifest(directory: Path | str) -> dict:
    """The record `scripts/provision_face_models.py` leaves next to the files."""
    return json.loads((Path(directory).expanduser() / MANIFEST_NAME).read_text())


def describe() -> dict:
    """What the pinned pair is, for a manifest and for the licence notes."""
    return {
        "model_id": MODEL_ID,
        "opencv_zoo_revision": OPENCV_ZOO_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "similarity": "cosine of L2-normalised embeddings",
        "commercial_use": COMMERCIAL_USE,
        "files": [
            {
                "role": m.role,
                "filename": m.filename,
                "sha256": m.sha256,
                "size": m.size,
                "url": m.url,
                "license": m.license_id,
                "provenance": m.provenance,
            }
            for m in MODEL_FILES
        ],
    }
