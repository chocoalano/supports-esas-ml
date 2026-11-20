"""Face detection and embedding with OpenCV: YuNet to find a face, SFace to say whose it is.

A `FaceEngine` like the one this service started with - same interface, same `DetectedFace` - so the
decision logic, liveness and the API above it do not know which one they are talking to.

    image --resize--> YuNet --box, 5 keypoints, score--> alignCrop (on the *original* pixels)
          --112x112--> SFace --128 floats--> checked, L2-normalised --> DetectedFace

What differs from the engine it replaces, and why it matters here:

* **Five keypoints, no 68-point landmarks.** `landmarks_68` is always None. Head turns and nods are
  measured on the keypoints (see `metrics_from_face`); blinks and an open mouth cannot be, which is
  why the Face settings refuse them under this provider instead of letting them fail every clip.
* **A different embedding.** 128 floats, not 512, and a different cosine scale. Embeddings of the
  two models are never compared and thresholds are never carried over: `model` in every response
  names the pair that produced the score.
* **Nothing is downloaded, and nothing runs unverified.** The files are pinned by SHA-256
  (`face_models.py`), checked before OpenCV reads them, and the engine will not load at all until
  the operator has acknowledged that the weights' commercial terms are unverified.
* **One call at a time.** OpenCV's detector keeps its input size between `setInputSize` and
  `detect`, so two threads sharing it would read each other's size. The lock costs nothing at the
  concurrency this service is sized for (one inference on the 1 vCPU target).

OpenCV is imported inside `load`, as the other engine's dependencies are, so the application, its
OpenAPI schema and the test-suite run without it being the thing under test.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from app.core.config import Settings, face_config_problems, face_provider_overrides
from app.core.errors import EngineUnavailableError
from app.services import face_models
from app.services.face_engine import DetectedFace, normalise

logger = logging.getLogger(__name__)

#: A keypoint may sit this far outside its own box, as a share of the box's size, and still be a
#: face. Beyond it the detector's output is not a face's geometry.
KEYPOINT_MARGIN = 0.35
#: Embeddings shorter than this have no direction to speak of.
MIN_EMBEDDING_NORM = 1e-6


class OpenCvFaceEngine:
    """`FaceEngine` backed by OpenCV's `FaceDetectorYN` and `FaceRecognizerSF`."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detector = None
        self._recognizer = None
        self._cv2 = None
        self._load_lock = threading.Lock()
        #: Serialises every call into OpenCV's models.
        self._call_lock = threading.Lock()
        self.name = face_models.MODEL_ID

    def is_loaded(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    # -- loading --------------------------------------------------------------------------------

    def load(self) -> None:
        if self.is_loaded():
            return
        with self._load_lock:
            if self.is_loaded():
                return

            self._require_license_acknowledgement()
            self._require_measurable_challenges()
            self._say_what_overrides_the_calibration()
            problem = face_models.model_dir_problem(self._settings.face_model_dir)
            if problem is not None:
                raise EngineUnavailableError(
                    "The face models are not available on this server.",
                    details={"reason": problem},
                )

            try:
                import cv2
            except ImportError as exc:  # pragma: no cover - environment issue
                raise EngineUnavailableError(
                    "OpenCV is not installed. Run `pip install -r requirements.txt`.",
                    details={"reason": "opencv_not_installed", "import_error": str(exc)},
                ) from exc

            if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
                raise EngineUnavailableError(
                    "This OpenCV has no FaceDetectorYN / FaceRecognizerSF (4.5.4 or newer needed).",
                    details={"reason": "opencv_too_old", "version": cv2.__version__},
                )
            if self._settings.face_engine_threads:
                cv2.setNumThreads(self._settings.face_engine_threads)

            root = Path(self._settings.face_model_dir).expanduser()
            try:
                detector = cv2.FaceDetectorYN.create(
                    str(root / face_models.YUNET.filename),
                    "",
                    (320, 320),
                    self._settings.min_det_score,
                    self._settings.yunet_nms_threshold,
                    self._settings.yunet_top_k,
                )
                recognizer = cv2.FaceRecognizerSF.create(str(root / face_models.SFACE.filename), "")
                self._self_test(cv2, detector, recognizer)
            except EngineUnavailableError:
                raise
            except Exception as exc:  # pragma: no cover - depends on the local OpenCV build
                raise EngineUnavailableError(
                    "Failed to initialise the face engine.",
                    details={"reason": "model_incompatible_runtime", "error": str(exc)[:200]},
                ) from exc

            self._cv2, self._detector, self._recognizer = cv2, detector, recognizer
            logger.info(
                "Face engine ready: %s (OpenCV %s, zoo revision %s).",
                face_models.MODEL_ID,
                cv2.__version__,
                face_models.OPENCV_ZOO_REVISION[:12],
            )

    def _require_license_acknowledgement(self) -> None:
        """The pinned weights have no verified commercial licence; running them is the operator's
        recorded decision, and it is logged on every start so that it is never forgotten."""
        if self._settings.face_model_license_ack != face_models.LICENSE_ACK:
            raise EngineUnavailableError(
                "The face models' commercial terms are unverified, so they are not loaded until "
                "the operator acknowledges that (FSA_FACE_MODEL_LICENSE_ACK; see the README).",
                details={"reason": "model_license_unverified"},
            )

        logger.warning(
            "Face models run under an operator acknowledgement: the weights' training-data terms "
            "(commercial_use=%s) are unverified. This is not a licence.",
            face_models.COMMERCIAL_USE,
        )

    def _require_measurable_challenges(self) -> None:
        """A challenge pool with `open_mouth`/`blink` can never be satisfied on five keypoints."""
        if problems := face_config_problems(self._settings):
            raise EngineUnavailableError(
                "The liveness challenge pool asks for what this provider cannot measure.",
                details={"reason": "challenge_actions_need_landmarks", "problems": problems},
            )

    def _say_what_overrides_the_calibration(self) -> None:
        if overridden := face_provider_overrides(self._settings):
            logger.warning(
                "%d Face setting(s) were given explicitly and differ from the OpenCV provider's "
                "calibrated defaults, so they - not the calibration - decide verdicts: %s. A .env "
                "copied from an older .env.example does this.",
                len(overridden),
                ", ".join(
                    f"{k}={now} (calibrated: {want})" for k, (now, want) in overridden.items()
                ),
            )

    @staticmethod
    def _self_test(cv2, detector, recognizer) -> None:  # noqa: ANN001
        """Both models answer, and the embedding is what the rest of the service expects."""
        detector.setInputSize((64, 64))
        detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        feature = np.asarray(recognizer.feature(np.zeros((112, 112, 3), dtype=np.uint8)))
        if feature.size != face_models.EMBEDDING_DIM or not np.isfinite(feature).all():
            raise EngineUnavailableError(
                "The recognition model does not give the embedding this service expects.",
                details={"reason": "embedding_shape_mismatch", "size": int(feature.size)},
            )

    # -- detection ------------------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        self.load()
        assert self._detector is not None and self._recognizer is not None

        if not _is_bgr(image):
            return []

        height, width = image.shape[:2]
        scale = min(1.0, self._settings.det_size / max(height, width))
        small = image
        if scale < 1.0:
            small = self._cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=self._cv2.INTER_AREA,
            )

        with self._call_lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._detector.detect(small)
            if rows is None:
                return []

            faces: list[DetectedFace] = []
            for row in rows:
                face = self._embed(image, _to_original(row, scale), (width, height))
                if face is not None:
                    faces.append(face)

        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def detect_primary(self, image: np.ndarray) -> DetectedFace | None:
        faces = self.detect(image)
        return faces[0] if faces else None

    def _embed(
        self, image: np.ndarray, row: np.ndarray, size: tuple[int, int]
    ) -> DetectedFace | None:
        """One detected face as a `DetectedFace`, or None if it is not one we can stand behind."""
        box = _clamped_box(row, size)
        if box is None:
            return None

        x1, y1, x2, y2 = box
        if min(x2 - x1, y2 - y1) < self._settings.min_face_pixels:
            return None

        keypoints = row[4:14].reshape(5, 2).astype(np.float32)
        if not _keypoints_belong_to(keypoints, box):
            return None

        # Aligned from the original pixels, not from the downscaled detection copy.
        aligned = self._recognizer.alignCrop(image, row.astype(np.float32))
        feature = np.asarray(self._recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        if feature.size != face_models.EMBEDDING_DIM or not np.isfinite(feature).all():
            return None
        if float(np.linalg.norm(feature)) < MIN_EMBEDDING_NORM:
            return None

        return DetectedFace(
            embedding=normalise(feature),
            bbox=box,
            det_score=float(row[14]),
            keypoints=keypoints,
            landmarks_68=None,
        )


def _is_bgr(image: object) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
    )


def _to_original(row: np.ndarray, scale: float) -> np.ndarray:
    """A detection row (x, y, w, h, 5 x (x, y), score) in the coordinates of the unscaled image."""
    mapped = np.asarray(row, dtype=np.float64).copy()
    mapped[:14] /= scale

    return mapped


def _clamped_box(row: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The detection's box inside the image, or None if nothing of it is left."""
    if not np.isfinite(row).all():
        return None

    width, height = size
    x1, y1 = max(0, int(round(row[0]))), max(0, int(round(row[1])))
    x2, y2 = min(width, int(round(row[0] + row[2]))), min(height, int(round(row[1] + row[3])))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None

    return x1, y1, x2, y2


def _keypoints_belong_to(keypoints: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """All five keypoints lie in (or close around) the face box they were reported with."""
    x1, y1, x2, y2 = box
    margin_x, margin_y = KEYPOINT_MARGIN * (x2 - x1), KEYPOINT_MARGIN * (y2 - y1)

    return bool(
        np.isfinite(keypoints).all()
        and (keypoints[:, 0] >= x1 - margin_x).all()
        and (keypoints[:, 0] <= x2 + margin_x).all()
        and (keypoints[:, 1] >= y1 - margin_y).all()
        and (keypoints[:, 1] <= y2 + margin_y).all()
    )
