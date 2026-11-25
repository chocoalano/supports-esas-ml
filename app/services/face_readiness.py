"""Everything that stands between this configuration and a face engine that loads.

One question, answered in one place and all at once, because it used to be answered one
reason at a time by the people at the door. A `.env` written for the engine this service
shipped with names no provider, so after the engine was replaced it means `opencv_sface`:
the process started, `/health` answered, and the first clock-in got a 503 for the missing
acknowledgement; with that set, the next 503 was for the challenge pool; then for the model
directory. Three restarts to learn three things that were all knowable before the first.

`face_startup_problems` loads no model, imports no engine and touches no network: it reads
the settings and, at most, the two model files (to hash them). The engine refuses to load
on what it returns, the application logs it as one line at boot, every 503 carries it, and a
check run before a restart can call it with the settings the restart would use.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from app.core.config import Settings, face_config_problems
from app.services import face_models

#: Settings only the engine this service shipped with reads. Seen in a configuration that
#: names no provider, they say the file was written for that engine.
LEGACY_ENGINE_SETTINGS = ("model_pack", "model_root", "ctx_id", "enable_landmarks")


@dataclass(frozen=True)
class FaceProblem:
    """One thing an operator has to settle, in the operator's words."""

    #: Stable and machine-readable: what `details.reason` / `details.reasons` carry.
    code: str
    #: What is wrong and what to do about it. Names environment variables, never values.
    message: str
    #: The variables that settle it, the one to set first in front.
    variables: tuple[str, ...]
    #: False for what explains the situation without causing it: the engine loads anyway.
    blocking: bool = True


def face_startup_problems(settings: Settings, *, deep: bool = True) -> list[FaceProblem]:
    """Why the face engine of `settings` would not load - every reason, not the first.

    Blocking problems first, in the order the engine used to trip over them one by one, then
    what merely explains. Empty when nothing stands in the way *as far as configuration and
    files can tell*: the model can still fail to initialise in the local OpenCV build, which
    only loading it shows.

    `deep` hashes the model files (about 80 ms); without it only their presence and size
    are checked, which is what a probe called often can afford.
    """
    if settings.face_provider == "insightface":
        return _legacy_engine_problems()

    problems: list[FaceProblem] = []

    if settings.face_model_license_ack != face_models.LICENSE_ACK:
        problems.append(
            FaceProblem(
                code="model_license_unverified",
                message=(
                    "FSA_FACE_MODEL_LICENSE_ACK is not the acknowledgement sentence. The face "
                    "models' commercial terms are unverified, so they are not loaded until the "
                    "operator acknowledges that (the sentence is in the README, \"Face engine\")"
                ),
                variables=("FSA_FACE_MODEL_LICENSE_ACK",),
            )
        )

    # A pool that asks for a mouth or an eye: five keypoints cannot show either.
    problems.extend(
        FaceProblem(
            code="challenge_actions_need_landmarks",
            message=message,
            variables=("FSA_CHALLENGE_ACTIONS",),
        )
        for message in face_config_problems(settings)
    )

    problems.extend(
        FaceProblem(code=code, message=_model_dir_advice(code), variables=("FSA_FACE_MODEL_DIR",))
        for code in face_models.model_dir_problems(settings.face_model_dir, deep=deep)
    )

    if "face_provider" not in settings.model_fields_set:
        leftovers = [name for name in LEGACY_ENGINE_SETTINGS if name in settings.model_fields_set]
        if leftovers:
            named = ", ".join(f"FSA_{name.upper()}" for name in leftovers)
            problems.append(
                FaceProblem(
                    code="legacy_engine_settings_without_provider",
                    message=(
                        f"FSA_FACE_PROVIDER is not set, so this runtime uses opencv_sface, yet "
                        f"{named} {'is a setting' if len(leftovers) == 1 else 'are settings'} "
                        "of the InsightFace engine: this configuration was written before the "
                        "engine was replaced. To keep the old engine set "
                        "FSA_FACE_PROVIDER=insightface (its weights are non-commercial; install "
                        "requirements-legacy-insightface.txt); to use the new one set "
                        "FSA_FACE_PROVIDER=opencv_sface and remove what is left of the old"
                    ),
                    variables=("FSA_FACE_PROVIDER", *(f"FSA_{name.upper()}" for name in leftovers)),
                    blocking=False,
                )
            )

    return problems


def blocking(problems: list[FaceProblem]) -> list[FaceProblem]:
    """The ones that keep the engine from loading."""
    return [problem for problem in problems if problem.blocking]


def describe(problems: list[FaceProblem]) -> str:
    """All of it on one line, for a log: `[code] what and what to do | [code] ...`."""
    return " | ".join(f"[{problem.code}] {problem.message}" for problem in problems)


def _legacy_engine_problems() -> list[FaceProblem]:
    """The engine this service shipped with has no gates of its own - only a package that a
    fresh install no longer brings."""
    if _is_installed("insightface"):
        return []

    return [
        FaceProblem(
            code="insightface_not_installed",
            message=(
                "FSA_FACE_PROVIDER=insightface, but the insightface package is not installed: "
                "it is no longer part of requirements.txt. Run "
                "`pip install -r requirements-legacy-insightface.txt`, or use the default "
                "provider"
            ),
            variables=("FSA_FACE_PROVIDER",),
        )
    ]


def _is_installed(package: str) -> bool:
    """Whether `package` could be imported, without importing it."""
    return importlib.util.find_spec(package) is not None


def _model_dir_advice(code: str) -> str:
    if code == "model_dir_not_set":
        return (
            "FSA_FACE_MODEL_DIR is not set. Point it at the directory "
            "scripts/provision_face_models.py filled"
        )
    if code == "model_dir_missing":
        return (
            "FSA_FACE_MODEL_DIR names a directory that does not exist. Run "
            "scripts/provision_face_models.py, or correct the path"
        )

    role, _, what = code.partition("_")
    filename = next(model.filename for model in face_models.MODEL_FILES if model.role == role)
    wrong = {
        "file_missing": "is missing",
        "size_mismatch": "is not the size of the pinned file (truncated, or another model)",
        "hash_mismatch": "does not match the pinned SHA-256",
    }[what]

    return (
        f"{filename} in FSA_FACE_MODEL_DIR {wrong}. Run scripts/provision_face_models.py "
        "again; the files are never downloaded by a request"
    )
