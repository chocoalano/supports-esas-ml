#!/usr/bin/env python3
"""Read an env file the way the service will, and say everything that is wrong with it - at once.

    sudo -u faceapi /opt/face-api/venv/bin/python /opt/face-api/app/scripts/check_deploy_env.py \\
        --env-file /opt/face-api/app/.env --role face

Run it BEFORE a restart, after every change to an env file and after every update of the code.
The service itself tells an operator what is wrong one thing at a time, and only when asked: it
boots, answers `/health` with 200, and refuses the first request with one reason; fix that, restart,
and the next reason appears. After the Face engine changed, an env file written for the old one
needed three such rounds. This prints all of them in one run and starts nothing.

What it does:

  * reads the file as systemd reads an `EnvironmentFile=` (whole-line comments only, no shell
    expansion), applies the unit's `Environment=` defaults under it and the variables the unit
    pins on its command line over it - the precedence the running process really sees;
  * builds the application's `Settings` from that and nothing else: no `.env` of the directory it
    is run from, no variable of the shell it is run in;
  * reports every value that does not parse, every problem the role's own boot checks would
    report, and every reason the role's engine would refuse to load - checked on disk, with the
    checks the application already has;
  * reports what the application would silently ignore: a key it does not know (a typo, or a
    setting of an older version), and Face settings written for the previous engine.

What it does not do: load a model, open a network connection, start the service, or print a
secret - the values of FSA_API_KEYS and FSA_CHALLENGE_SECRET never appear in its output.

Exit status: 0 when nothing would stop the role from serving (warnings are printed and do not
count), 1 when something would, 2 when the file cannot be read.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import importlib.util
import json
import os
import re
import shlex
import stat
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ROLES = ("face", "speech", "ocr")
#: Values that must never be printed, whatever message they end up in.
SECRETS = ("FSA_API_KEYS", "FSA_CHALLENGE_SECRET")
#: What the example files put where a key belongs.
PLACEHOLDER = "GANTI-DENGAN"
#: Settings only the legacy provider (InsightFace `buffalo_l`) reads.
LEGACY_FACE_KEYS = ("FSA_MODEL_PACK", "FSA_MODEL_ROOT", "FSA_CTX_ID", "FSA_ENABLE_LANDMARKS")
#: The decision numbers `buffalo_l` shipped with. Under the OpenCV provider they are another
#: model's cut-offs: accepted, logged, and not what the calibration measured.
LEGACY_NUMBERS = {
    "match_threshold": 0.38,
    "frame_match_threshold": 0.38,
    "inconclusive_band": 0.03,
    "min_det_score": 0.55,
}
#: Variables an env file may hold that are not this application's, and who reads them.
NOT_OURS = {
    "WEB_CONCURRENCY": "uvicorn (worker processes)",
    "HF_HUB_OFFLINE": "huggingface_hub",
    "HF_HOME": "huggingface_hub",
    "OMP_NUM_THREADS": "OpenMP",
    "PATH": "the process",
    "LANG": "the process",
    "TZ": "the process",
}
#: Of those, the ones this application or its libraries act on: never inherited from the shell
#: the check is run in.
SCRUBBED = ("WEB_CONCURRENCY", "HF_HUB_OFFLINE", "HF_HOME")
#: The one directory the OCR unit can write besides its private /tmp (its StateDirectory).
OCR_STATE_TMP = "/var/lib/fsa-ocr/tmp"


@dataclass
class Report:
    role: str
    env_file: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Secret values seen while reading, replaced wherever they would be printed.
    secrets: list[str] = field(default_factory=list, repr=False)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def warn(self, text: str) -> None:
        self.warnings.append(text)

    def note(self, text: str) -> None:
        self.notes.append(text)

    def redact(self, text: str) -> str:
        """Longest first, so a secret that contains another is not left half-printed."""
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, "***")

        return text

    def render(self) -> str:
        lines = [f"{self.env_file} as the {self.role} runtime will read it:"]
        for label, items in (
            ("ERROR", self.errors),
            ("WARN ", self.warnings),
            ("note ", self.notes),
        ):
            lines += [f"  {label}  {item}" for item in items]
        if self.errors:
            lines.append(
                f"{len(self.errors)} error(s), {len(self.warnings)} warning(s): this role would "
                "not serve as configured. Nothing was started or changed."
            )
        else:
            lines.append(
                f"no errors, {len(self.warnings)} warning(s): nothing here would stop the role "
                "from serving."
            )

        return self.redact("\n".join(lines))

    def as_json(self) -> str:
        payload = {
            "role": self.role,
            "env_file": self.env_file,
            "errors": self.errors,
            "warnings": self.warnings,
            "notes": self.notes,
        }

        return self.redact(json.dumps(payload, indent=2, ensure_ascii=False))


# --- reading the files as systemd reads them ----------------------------------------------------


def read_env_file(path: Path, report: Report) -> dict[str, str]:
    """`NAME=value` lines as `EnvironmentFile=` takes them, with what it would do differently
    from what the line appears to say."""
    values: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("export "):
            report.warn(
                f"line {number}: `export` is shell syntax; systemd does not read this line as an "
                "assignment. Write NAME=value."
            )
            continue
        name, separator, value = line.partition("=")
        name = name.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            report.warn(f"line {number}: not NAME=value; systemd ignores it.")
            continue
        value = value.strip()
        quoted = len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'"
        if quoted:
            value = value[1:-1]
        elif re.search(r"\s#", value):
            report.warn(
                f"line {number} ({name}): the text after `#` is part of the value - systemd has "
                "no comments at the end of a line. Put the comment on a line of its own."
            )
        if name in values:
            report.warn(f"line {number}: {name} is set more than once; the last one counts.")
        values[name] = value

    return values


def unit_settings(path: Path) -> list[tuple[str, str]]:
    """`Key=Value` lines of a unit or drop-in, continuation lines joined."""
    settings: list[tuple[str, str]] = []
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith(("#", ";", "["))):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        key, _, value = (pending + line).partition("=")
        settings.append((key.strip(), value.strip()))
        pending = ""

    return settings


def unit_environment(paths: list[Path]) -> tuple[dict[str, str], dict[str, str]]:
    """(defaults, pins) of a unit and its drop-ins.

    Defaults are `Environment=` lines: an EnvironmentFile replaces them. Pins are what env(1)
    sets on the `ExecStart=` command line, inside the process, after both.
    """
    defaults: dict[str, str] = {}
    pins: dict[str, str] = {}
    for path in paths:
        for key, value in unit_settings(path):
            if key == "Environment":
                for word in shlex.split(value):
                    name, _, text = word.partition("=")
                    defaults[name] = text
            elif key == "ExecStart" and value:
                command = shlex.split(value)
                pins = {}
                if command and command[0].endswith("/env"):
                    for word in command[1:]:
                        name, separator, text = word.partition("=")
                        if not separator or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
                            break
                        pins[name] = text

    return defaults, pins


@contextlib.contextmanager
def process_environment(environment: dict[str, str]) -> Iterator[None]:
    """`os.environ` holding `environment` and no setting of this application from anywhere else."""
    saved = dict(os.environ)
    try:
        for name in list(os.environ):
            if name.upper().startswith("FSA_") or name in SCRUBBED:
                del os.environ[name]
        os.environ.update(environment)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


# --- the application's own view ------------------------------------------------------------------


def variable(field_name: str) -> str:
    return "FSA_" + field_name.upper()


def load_settings(environment: dict[str, str], role: str, report: Report):  # noqa: ANN201
    """The `Settings` the process would build, and every reason it could not.

    A value that does not parse is reported and set aside so that the rest is still read; a
    refusal of a role's boot check is reported in full by `role_problems`, from a `Settings`
    built without that check, so that one problem never hides the others.
    """
    from pydantic import ValidationError

    from app.core.config import (
        FaceConfigError,
        OcrConfigError,
        RuntimeRole,
        Settings,
        SpeechConfigError,
    )

    environment = dict(environment)
    for _ in range(len(environment) + 1):
        try:
            with process_environment(environment):
                return Settings(_env_file=None)
        except ValidationError as exc:
            # Never `str(exc)`: pydantic repeats the input, and the input holds the API keys.
            dropped = False
            for error in exc.errors(include_url=False, include_context=False, include_input=False):
                name = variable(str(error["loc"][0])) if error["loc"] else "(settings)"
                report.error(f"{name} does not parse: {error['msg']}.")
                for key in [k for k in environment if k.upper() == name]:
                    del environment[key]
                    dropped = True
            if not dropped:
                return None
        except (FaceConfigError, SpeechConfigError, OcrConfigError) as refusal:
            # The same file under a role that does not run this check; the role is put back.
            for neutral in (r for r in ("face", "speech", "ocr") if r != role):
                try:
                    with process_environment({**environment, "FSA_RUNTIME_ROLE": neutral}):
                        settings = Settings(_env_file=None)
                except Exception:  # noqa: BLE001, S112 - any failure: try the next role
                    continue
                settings.runtime_role = RuntimeRole(role)
                return settings

            report.error(str(refusal))
            return None

    return None


def face_blockers(settings) -> list[str]:  # noqa: ANN001
    """Every reason the Face engine would refuse to load, none of them needing the model.

    The application reports these one at a time, at load (`OpenCvFaceEngine.load`). When it gains
    one function that returns all of them, this body becomes a call to it.
    """
    from app.core.config import face_config_problems
    from app.services import face_models

    if settings.face_provider == "insightface":
        if importlib.util.find_spec("insightface") is None:
            return [
                "FSA_FACE_PROVIDER=insightface, but the insightface package is not installed "
                "here (pip install -r requirements-legacy-insightface.txt): every Face request "
                "would be a 503."
            ]
        return []

    blockers: list[str] = []
    acknowledgement = settings.face_model_license_ack
    if acknowledgement != face_models.LICENSE_ACK:
        state = "is empty" if not acknowledgement else "is not the acknowledgement sentence"
        blockers.append(
            f"FSA_FACE_MODEL_LICENSE_ACK {state}: the default Face models are not loaded and "
            "every Face request is a 503 (model_license_unverified). Setting it is the "
            "operator's decision, not a default - README, 'Face engine'."
        )
    blockers += [f"{problem}." for problem in face_config_problems(settings)]
    if problem := face_models.model_dir_problem(settings.face_model_dir):
        blockers.append(
            f"FSA_FACE_MODEL_DIR: {problem}. The two model files are put there by "
            "scripts/provision_face_models.py --dir <dir>; a request never downloads them."
        )

    return blockers


def check_access(settings, report: Report) -> None:  # noqa: ANN001
    labels = settings.malformed_api_keys
    if labels:
        report.error(
            "FSA_API_KEYS has entries with no usable key, which are ignored: " + ", ".join(labels)
        )
    keys = settings.api_key_map
    if any(PLACEHOLDER in key for key in keys.values()):
        report.error(
            "FSA_API_KEYS still holds the placeholder of the example file. Generate a key: "
            'python3 -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    if not keys and settings.debug:
        report.error(
            "FSA_API_KEYS is empty and FSA_DEBUG is on: every request is admitted without a key."
        )
    elif not keys:
        report.error("FSA_API_KEYS is empty: every request is refused with 503.")
    elif settings.debug:
        report.warn("FSA_DEBUG is on. It is the local-development switch; turn it off here.")


def check_face(settings, given: set[str], report: Report) -> None:  # noqa: ANN001
    from app.core.config import FACE_OPENCV_DEFAULTS, face_provider_overrides

    explicit = "FSA_FACE_PROVIDER" in given
    legacy = sorted(key for key in LEGACY_FACE_KEYS if key in given)
    if legacy and not explicit:
        report.error(
            "FSA_FACE_PROVIDER is not set, and this file sets " + ", ".join(legacy) + " - "
            "settings of the previous engine (InsightFace buffalo_l). The default engine is now "
            "OpenCV YuNet + SFace and reads none of them. Choose: FSA_FACE_PROVIDER=opencv_sface "
            "(and provision its models), or FSA_FACE_PROVIDER=insightface to stay on the old one. "
            "There is no automatic fallback."
        )
    elif not explicit:
        report.warn(
            "FSA_FACE_PROVIDER is not set: the engine is the default, opencv_sface. Write it "
            "down, so that the choice is in the file and the boot checks apply to it."
        )
    if settings.face_provider == "insightface":
        report.warn(
            "FSA_FACE_PROVIDER=insightface is the legacy engine: its weights are licensed for "
            "non-commercial use, and its scores are not comparable with the default engine's."
        )

    for blocker in face_blockers(settings):
        report.error(blocker)

    overrides = face_provider_overrides(settings)
    # The runtime deliberately does not repeat a frame threshold that was derived from
    # FSA_MATCH_THRESHOLD. The migration checker still reports every legacy number that was
    # explicitly written in the env file, so an operator can remove all stale settings at once.
    for name, legacy in LEGACY_NUMBERS.items():
        if (
            variable(name) in given
            and name not in overrides
            and getattr(settings, name) == legacy
        ):
            overrides[name] = (legacy, FACE_OPENCV_DEFAULTS[name])

    for name, (in_force, calibrated) in overrides.items():
        if name == "challenge_actions":
            continue  # an unmeasurable pool is an error above; a narrower one is a choice
        inherited = LEGACY_NUMBERS.get(name) == in_force
        report.warn(
            f"{variable(name)}={in_force} replaces the calibrated value of the OpenCV provider "
            f"({calibrated})"
            + (
                ": it is the number the previous engine shipped with, on another model's score "
                "scale. Remove the line unless it was calibrated on this engine."
                if inherited
                else ". An explicit value wins; keep it only if it was measured on this engine."
            )
        )

    if not settings.challenge_secret:
        report.warn(
            "FSA_CHALLENGE_SECRET is empty: liveness tokens are signed with a key made at start, "
            "so they fail after a restart and on another worker. Harmless only where nothing "
            "calls /liveness/challenge."
        )
    report.note(
        "/health answers 200 whether or not the engine can load; `model_loaded` in it is per "
        "worker and false until that worker has loaded the models. It does not say why."
    )


def check_speech(settings, report: Report) -> None:  # noqa: ANN001
    from app.core.config import speech_config_problems

    for problem in speech_config_problems(settings):
        report.error(f"{problem}.")
    if not settings.stt_enabled and not settings.tts_enabled:
        report.error(
            "FSA_STT_ENABLED and FSA_TTS_ENABLED are both off: every Speech request is a 503."
        )
    if settings.stt_enabled:
        from app.services.speech.providers import stt_provisioning_problem

        if problem := stt_provisioning_problem(settings):
            report.error(
                f"Speech-to-text cannot load as configured: {problem}. See "
                "scripts/provision_stt_model.py; a request never downloads the model."
            )
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            report.warn(
                "HF_HUB_OFFLINE is not 1: a model that is missing would be downloaded by the "
                "first request instead of being refused. The shipped unit pins it."
            )
    if settings.tts_enabled:
        report.note(
            "Text-to-speech is on: the text to speak is sent to an online provider. "
            "FSA_TTS_ENABLED=false turns it off."
        )


def check_ocr(settings, report: Report, *, probe_engine: bool) -> None:  # noqa: ANN001
    from app.core.config import ocr_config_problems, ocr_profile_overrides
    from app.services.ocr.factory import library_problem

    for problem in ocr_config_problems(settings):
        report.error(f"{problem}.")
    if not settings.ocr_enabled:
        report.error("FSA_OCR_ENABLED is off: every OCR request is a 503 (ocr_disabled).")

    if overridden := ocr_profile_overrides(settings):
        report.warn(
            "FSA_OCR_PROFILE=low_resource, but these were set explicitly and differ from it, so "
            "the server is not sized as the profile says: "
            + ", ".join(
                f"{variable(k)}={now} (profile: {want})" for k, (now, want) in overridden.items()
            )
            + ". Start from deploy/env/ocr-low-resource.env.example, not from .env.example."
        )
    if settings.ocr_temp_dir and settings.ocr_temp_dir.rstrip("/") != OCR_STATE_TMP:
        report.warn(
            f"FSA_OCR_TEMP_DIR={settings.ocr_temp_dir}: the shipped unit can write only its "
            f"private /tmp and {OCR_STATE_TMP}. Elsewhere, every request fails to make its "
            "working directory unless the unit is given the path (ReadWritePaths=)."
        )

    if problem := library_problem():
        report.error(f"OCR cannot read documents here: {problem}.")
    elif probe_engine and settings.ocr_enabled:
        from app.services.ocr.factory import build_ocr_engine

        status = build_ocr_engine(settings).readiness()
        if not status.ready:
            report.error(
                f"The OCR engine is not ready: {status.reason}. Tesseract comes from the "
                "operating system, its language data from scripts/provision_ocr_languages.py."
            )

    if settings.ocr_semantic_enabled:
        from app.services.ocr.fields.semantic import semantic_problem

        if problem := semantic_problem(settings):
            report.warn(
                f"FSA_OCR_SEMANTIC_ENABLED is on but the model cannot be used ({problem}): field "
                "extraction runs on the lexicon alone. See scripts/provision_semantic_model.py."
            )


def check_keys(given: dict[str, str], report: Report) -> None:
    """What the application would not read: `extra="ignore"` drops an unknown key in silence."""
    from app.core.config import Settings

    known = {variable(name) for name in Settings.model_fields}
    for name in given:
        upper = name.upper()
        if upper in known:
            continue
        if upper.startswith("FSA_"):
            near = difflib.get_close_matches(upper, sorted(known), n=1, cutoff=0.8)
            hint = f" Did you mean {near[0]}?" if near else " A setting of an older version?"
            report.error(f"{name} is not a setting of this application and is ignored.{hint}")
        elif upper not in NOT_OURS:
            report.note(f"{name} is not read by the application (it is passed to the process).")


def secret_values(given: dict[str, str]) -> list[str]:
    """Every string that must not be printed: the keys themselves, not the labels beside them.

    `FSA_API_KEYS` is `label:key,label:key` (or a JSON list of the same): the label is what the
    logs are allowed to show, and what a message about a broken entry has to name.
    """
    found: set[str] = set()
    for name, value in given.items():
        if name.upper() not in SECRETS or not value:
            continue
        found.add(value)
        if name.upper() == "FSA_API_KEYS":
            for entry in re.split(r"[,\[\]\"\s]+", value):
                _label, separator, key = entry.partition(":")
                found.add(key if separator else entry)

    return [secret for secret in found if len(secret) >= 4]


def check(
    env_file: Path,
    role: str,
    *,
    units: list[Path] | None = None,
    probe_engine: bool = True,
) -> Report:
    """Everything that is wrong with `env_file` for `role`. Starts nothing, changes nothing."""
    report = Report(role=role, env_file=str(env_file))
    given = read_env_file(env_file, report)
    report.secrets = secret_values(given)

    mode = stat.S_IMODE(env_file.stat().st_mode)
    if mode & 0o077:
        report.warn(
            f"the file is mode {mode:o}: it holds the API keys and should be readable by its "
            "owner alone (chmod 600)."
        )

    defaults, pins = unit_environment(units or [])
    for name, value in pins.items():
        if name in given and given[name] != value:
            report.warn(
                f"{name}={given[name]} in the file has no effect: the unit sets {name}={value} "
                "on its command line, after the file."
            )
    declared = given.get("FSA_RUNTIME_ROLE")
    if "FSA_RUNTIME_ROLE" not in pins and declared not in (None, role):
        report.error(
            f"FSA_RUNTIME_ROLE={declared} in the file, but it is checked for the {role} runtime "
            "and no unit pins the role: this process would start as another runtime."
        )

    environment = {**defaults, **given, **pins, "FSA_RUNTIME_ROLE": role}
    check_keys(given, report)

    settings = load_settings(environment, role, report)
    if settings is None:
        report.error("The settings could not be built, so the checks below this were not run.")
        return report

    names = {name.upper() for name in given}
    with process_environment(environment):
        check_access(settings, report)
        if role == "face":
            check_face(settings, names, report)
        elif role == "speech":
            check_speech(settings, report)
        else:
            check_ocr(settings, report, probe_engine=probe_engine)

    return report


def default_units(role: str) -> list[Path]:
    template = ROOT / "deploy" / "systemd" / f"fsa-{role}.service"

    return [template] if template.is_file() else []


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--env-file", type=Path, required=True, help="The file to check.")
    parser.add_argument("--role", choices=ROLES, required=True, help="The runtime that reads it.")
    parser.add_argument(
        "--unit",
        type=Path,
        action="append",
        help="The systemd unit that starts the runtime, then its drop-ins, in order (repeat the\n"
        "option). Default: the template deploy/systemd/fsa-<role>.service of this checkout.",
    )
    parser.add_argument(
        "--no-unit",
        action="store_true",
        help="The file is not read under a systemd unit (development): no defaults, no pins.",
    )
    parser.add_argument(
        "--no-engine-probe",
        action="store_true",
        help="OCR only: do not run `tesseract --list-langs` to see which languages are installed.",
    )
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    args = parser.parse_args()

    if not args.env_file.is_file():
        print(f"check_deploy_env.py: {args.env_file} is not a file", file=sys.stderr)
        raise SystemExit(2)
    try:
        args.env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"check_deploy_env.py: cannot read {args.env_file}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    units = [] if args.no_unit else (args.unit or default_units(args.role))
    report = check(args.env_file, args.role, units=units, probe_engine=not args.no_engine_probe)
    print(report.as_json() if args.json else report.render())
    raise SystemExit(1 if report.errors else 0)


if __name__ == "__main__":
    main()
