"""Face and Liveness for real: the configured face engine on real photographs, over HTTP.

Speaks only HTTP to `app.main:app`, so it runs unchanged against any revision -
and its `cases` output, compared between two revisions *of the same engine*, is the
Face regression check: same photographs, same model, same scores, or something moved.
Scores of two different engines are not comparable and are not meant to be.

It needs two photographs, and the repository holds none - no pictures of people are kept in
it. Point `FSA_SMOKE_IMAGES` at a directory holding

    Tom_Hanks_54745.png (or .jpg)   a portrait of one person: the one who is enrolled
    t1.jpg (or .png)                a photograph with other people in it: the impostor is
                                    cut from it

The names are those of the two samples that ship inside the insightface package, which is
where they used to be taken from. That package is the legacy provider's and is no longer part
of the default install; when it happens to be installed and the variable is not set, the
samples are still found there. Otherwise the script stops at once and says so. Variants of the
portrait stand in for five enrolment shots and a capture.

    FSA_SMOKE_IMAGES=<dir> FSA_FACE_MODEL_DIR=<dir> FSA_FACE_MODEL_LICENSE_ACK=<sentence> \
        .venv/bin/python scripts/smoke_face.py --output face.json [--preimport av]

Also measures the Face runtime's memory: idle, engine loaded, peak while
verifying, and after.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path


def rss_mb() -> float:
    statm = Path("/proc/self/statm")
    if statm.exists():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024**2
    import subprocess

    command = ["ps", "-o", "rss=", "-p", str(os.getpid())]
    return int(subprocess.run(command, capture_output=True, text=True).stdout.strip()) / 1024


class PeakRss:
    def __init__(self) -> None:
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> PeakRss:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, rss_mb())
        self.peak = max(self.peak, rss_mb())


# -- the photographs: lazy imports, so --preimport decides what loads first ----------


def png(image) -> bytes:  # noqa: ANN001 - np.ndarray, imported lazily
    import cv2

    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def portrait(image, size: int = 320):  # noqa: ANN001, ANN201
    """A tight aligned crop, given the margin a detector expects."""
    import cv2

    padded = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    return cv2.resize(padded, (size, size), interpolation=cv2.INTER_CUBIC)


def variant(image, *, angle=0.0, brightness=0, flip=False, zoom=1.0):  # noqa: ANN001, ANN201
    import cv2

    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, zoom)
    out = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=1.0, beta=brightness)
    return cv2.flip(out, 1) if flip else out


def clip(image, frames: int = 40) -> bytes:  # noqa: ANN001
    import cv2
    import numpy as np

    path = Path(tempfile.mkdtemp()) / "clip.mp4"
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
    for index in range(frames):
        shift = np.float32([[1, 0, 3 * np.sin(index / 4)], [0, 1, 2 * np.cos(index / 5)]])
        frame = cv2.warpAffine(image, shift, (width, height), borderMode=cv2.BORDER_REPLICATE)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


#: The photographs every Face smoke test, profile and offline check is built from, and what
#: each is for. Named after the insightface samples they once were.
SAMPLE_IMAGES = {
    "Tom_Hanks_54745": "a portrait of one person - the one who is enrolled",
    "t1": "a photograph with other people in it - the impostor is cut from it",
}
EXTENSIONS = (".png", ".jpg")


def legacy_samples_available() -> bool:
    """Whether the insightface package, which ships the two samples, is installed. Not imported:
    this is asked before anything is loaded."""
    try:
        return importlib.util.find_spec("insightface") is not None
    except (ImportError, ValueError):
        return False


def sample_path(directory: str, name: str) -> Path | None:
    for extension in EXTENSIONS:
        path = Path(directory) / f"{name}{extension}"
        if path.is_file():
            return path

    return None


def images_problem() -> str | None:
    """Why the photographs cannot be had, as one paragraph an operator can act on - or None.

    A directory that was named is the one that is used: a file missing from it is an error even
    where the insightface package could have supplied it, so that what a run was measured on is
    never a guess.
    """
    wanted = "; ".join(
        f"{name}{EXTENSIONS[0]} (or {EXTENSIONS[1]}): {purpose}"
        for name, purpose in SAMPLE_IMAGES.items()
    )
    directory = os.environ.get("FSA_SMOKE_IMAGES")
    if directory:
        absent = [name for name in SAMPLE_IMAGES if sample_path(directory, name) is None]
        if not absent:
            return None

        return (
            f"FSA_SMOKE_IMAGES={directory} does not hold every photograph this needs. It needs "
            f"two - {wanted} - and is missing: "
            + ", ".join(f"{name}{'/'.join(EXTENSIONS)}" for name in absent)
            + "."
        )

    if legacy_samples_available():
        return None

    return (
        "This needs two photographs of faces, and the repository ships none. Set "
        f"FSA_SMOKE_IMAGES to a directory holding {wanted}. (They are the two samples of the "
        "insightface package and used to be read from it; that package is the legacy provider's "
        "and is not in the default install. With `pip install -r "
        "requirements-legacy-insightface.txt` they are found there without the variable.)"
    )


def require_images() -> None:
    """Stop now, with what to do about it, rather than after a model has been loaded."""
    if problem := images_problem():
        raise SystemExit(problem)


def get_image(name: str):  # noqa: ANN201
    """A sample photograph, BGR: from `FSA_SMOKE_IMAGES`, else the insightface package."""
    require_images()
    directory = os.environ.get("FSA_SMOKE_IMAGES")
    if directory:
        import cv2

        path = sample_path(directory, name)
        image = cv2.imread(str(path)) if path is not None else None
        if image is None:
            raise SystemExit(f"{path or name} in FSA_SMOKE_IMAGES={directory} is not a picture.")

        return image

    from insightface.data import get_image as shipped

    return shipped(name)


def enrolled_person():  # noqa: ANN201
    """(portrait, five enrolment shots, one capture) of the person in the sample photo."""
    person = portrait(get_image("Tom_Hanks_54745"))
    enrolment = [
        variant(person),
        variant(person, flip=True),
        variant(person, brightness=25),
        variant(person, angle=6),
        variant(person, zoom=0.9, brightness=-15),
    ]
    return person, enrolment, variant(person, angle=-5, brightness=10)


def still_fixtures() -> tuple[list[tuple[str, tuple[str, bytes, str]]], bytes]:
    """Multipart reference parts and a capture, ready for /face/verify-image."""
    _, enrolment, capture = enrolled_person()
    refs = [
        ("images", (f"ref{index}.png", png(image), "image/png"))
        for index, image in enumerate(enrolment)
    ]
    return refs, png(capture)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preimport", help="Import this module first (e.g. av).")
    args = parser.parse_args()
    require_images()

    if args.preimport:
        __import__(args.preimport)

    os.environ.setdefault("FSA_API_KEYS", "smoke:smoke-key")
    os.environ.setdefault("FSA_CHALLENGE_SECRET", "smoke-secret")
    os.environ.setdefault("FSA_RUNTIME_ROLE", "face")  # ignored by revisions without roles
    os.environ["FSA_WARM_UP_ON_STARTUP"] = "true"

    import cv2
    import numpy as np
    from fastapi.testclient import TestClient

    from app.api.deps import get_face_engine
    from app.main import app

    memory = {"rss_idle_mb": round(rss_mb(), 1)}

    person, enrolment, capture = enrolled_person()

    headers = {"X-API-Key": os.environ["FSA_API_KEYS"].split(",")[0].split(":", 1)[-1]}
    results: dict = {}

    with TestClient(app, headers=headers) as client:  # lifespan loads the engine
        memory["rss_model_loaded_mb"] = round(rss_mb(), 1)

        group = get_image("t1")
        faces = get_face_engine().detect(group)
        x1, y1, x2, y2 = faces[0].bbox
        margin = int(0.4 * (x2 - x1))
        stranger = cv2.resize(
            group[max(0, y1 - margin) : y2 + margin, max(0, x1 - margin) : x2 + margin],
            (320, 320),
            interpolation=cv2.INTER_CUBIC,
        )
        refs = [
            ("images", (f"ref{index}.png", png(image), "image/png"))
            for index, image in enumerate(enrolment)
        ]

        def still(name: str, image: np.ndarray) -> None:
            response = client.post(
                "/api/v1/face/verify-image",
                files=[*refs, ("image", ("capture.png", png(image), "image/png"))],
            )
            assert response.status_code == 200, response.text
            body = response.json()
            results[name] = {
                "decision": body["decision"],
                "passed": body["passed"],
                "score": round(body["score"], 6),
                "similarities": [
                    None if s is None else round(s, 6)
                    for s in (i["capture_similarity"] for i in body["reference"]["images"])
                ],
            }

        def video(name: str, image: np.ndarray, token: str | None = None) -> None:
            data = {"challenge_token": token} if token else {}
            response = client.post(
                "/api/v1/face/verify",
                files=[*refs, ("video", ("clip.mp4", clip(image), "video/mp4"))],
                data=data,
            )
            assert response.status_code == 200, response.text
            body = response.json()
            results[name] = {
                "decision": body["decision"],
                "passed": body["passed"],
                "score": round(body["score"], 6),
                "frames_with_face": body["video"]["frames_with_face"],
                "match_ratio": round(body["video"]["match_ratio"], 6),
                # Action names are drawn at random; whether they were performed is not.
                "live": (body.get("liveness") or {}).get("live"),
            }

        with PeakRss() as peak:
            started = time.perf_counter()
            still("image_same_person", capture)
            still("image_impostor", stranger)
            video("video_same_person", person)
            video("video_impostor", stranger)

            challenge = client.post("/api/v1/liveness/challenge", json={}).json()
            response = client.post(
                "/api/v1/liveness/verify",
                data={"token": challenge["token"]},
                files={"video": ("clip.mp4", clip(person), "video/mp4")},
            )
            assert response.status_code == 200, response.text
            results["liveness_static_clip"] = {
                "live": response.json()["live"],
                "frames_with_face": response.json()["frames_with_face"],
            }
            token = client.post("/api/v1/liveness/challenge", json={}).json()["token"]
            video("video_with_challenge", person, token=token)
            memory["verify_seconds_total"] = round(time.perf_counter() - started, 1)

        memory["rss_peak_verifying_mb"] = round(peak.peak, 1)
        memory["rss_after_mb"] = round(rss_mb(), 1)

    expectations = {
        "image_same_person": results["image_same_person"]["decision"] == "match",
        "image_impostor": results["image_impostor"]["decision"] == "no_match",
        "video_same_person": results["video_same_person"]["decision"] == "match",
        "video_impostor": results["video_impostor"]["decision"] == "no_match",
        # A still photograph moved around performs no action.
        "liveness_static_clip": results["liveness_static_clip"]["live"] is False,
        "video_with_challenge": results["video_with_challenge"]["passed"] is False,
    }
    report = {
        "cases": results,
        "expectations": expectations,
        "memory": memory,
        "preimported": args.preimport,
        "modules": sorted(m for m in ("av", "cv2", "insightface") if m in sys.modules),
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not all(expectations.values()):
        raise SystemExit(f"unexpected outcome: {expectations}")


if __name__ == "__main__":
    main()
