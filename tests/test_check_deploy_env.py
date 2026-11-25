"""`scripts/check_deploy_env.py`: everything that is wrong with an env file, in one run.

The service says what is wrong one thing at a time and only to a request: an env file written
for the previous Face engine boots, answers `/health` with 200, and then needs three rounds of
fix-and-restart to find its three problems. The check has to find all of them at once, start
nothing, and never print a key.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_deploy_env.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_deploy_env  # noqa: E402

KEY = "Zx9-not-a-real-key-Qw4"
SECRET = "hmac-secret-value-77"
UNIT = {
    role: [ROOT / "deploy" / "systemd" / f"fsa-{role}.service"]
    for role in ("face", "speech", "ocr")
}

#: A Face `.env` as deployments had it before the engine changed: no provider named, the old
#: model's settings and numbers, and a challenge pool with a mouth in it.
BEFORE_THE_REPLACEMENT = f"""
FSA_API_KEYS=tenancy-app:{KEY}
FSA_CHALLENGE_SECRET={SECRET}
FSA_MODEL_PACK=buffalo_l
FSA_MODEL_ROOT=/opt/face-api/models
FSA_CTX_ID=-1
FSA_ENABLE_LANDMARKS=true
FSA_MIN_DET_SCORE=0.55
FSA_MATCH_THRESHOLD=0.38
FSA_FRAME_MATCH_THRESHOLD=0.38
FSA_INCONCLUSIVE_BAND=0.03
FSA_CHALLENGE_ACTIONS=turn_left,turn_right,look_up,look_down,open_mouth
"""


def write(tmp_path: Path, text: str, name: str = "service.env") -> Path:
    path = tmp_path / name
    path.write_text(text.lstrip())
    path.chmod(0o600)

    return path


def example(tmp_path: Path, source: str, *, extra: str = "") -> Path:
    """An example file with a real key in place of its placeholder."""
    text = (ROOT / source).read_text()
    text = text.replace("GANTI-DENGAN-KUNCI-ACAK", KEY)
    text = text.replace("FSA_API_KEYS=\n", f"FSA_API_KEYS=label:{KEY}\n")

    return write(tmp_path, text + "\n" + extra)


def run(path: Path, role: str, **options):
    options.setdefault("units", UNIT[role])
    options.setdefault("probe_engine", False)

    return check_deploy_env.check(path, role, **options)


def said(items: list[str], *fragments: str) -> bool:
    """One message that holds every fragment."""
    return any(all(fragment in item for fragment in fragments) for item in items)


# --- the file a deployment has when it updates ---------------------------------------------------


def test_an_env_file_of_the_previous_engine_is_told_everything_at_once(tmp_path):
    report = run(write(tmp_path, BEFORE_THE_REPLACEMENT), "face")

    # What the service would have revealed in three restarts, and what it would never have said.
    assert said(report.errors, "FSA_FACE_PROVIDER is not set", "FSA_MODEL_PACK")
    assert said(report.errors, "FSA_FACE_MODEL_LICENSE_ACK")
    assert said(report.errors, "open_mouth")
    assert said(report.errors, "FSA_FACE_MODEL_DIR", "model_dir_not_set")
    for name, number in (
        ("FSA_MATCH_THRESHOLD", "0.38"),
        ("FSA_FRAME_MATCH_THRESHOLD", "0.38"),
        ("FSA_INCONCLUSIVE_BAND", "0.03"),
        ("FSA_MIN_DET_SCORE", "0.55"),
    ):
        assert said(report.warnings, f"{name}={number}", "previous engine"), name


def test_the_shipped_face_example_needs_exactly_what_it_says_the_operator_must_decide(tmp_path):
    report = run(example(tmp_path, ".env.example"), "face")

    assert len(report.errors) == 2, report.errors
    assert said(report.errors, "FSA_FACE_MODEL_LICENSE_ACK")
    assert said(report.errors, "FSA_FACE_MODEL_DIR")
    # The calibrated numbers are not written in the example, so nothing overrides them.
    assert not said(report.warnings, "replaces the calibrated value")


def test_the_licence_acknowledgement_is_never_supplied_by_the_check(tmp_path):
    from app.services import face_models

    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_FACE_PROVIDER=opencv_sface\n")
    report = run(path, "face")

    assert said(report.errors, "FSA_FACE_MODEL_LICENSE_ACK is empty", "operator's decision")
    assert face_models.LICENSE_ACK not in report.render()


def test_a_legacy_provider_named_on_purpose_is_a_warning_not_an_error(tmp_path):
    pytest.importorskip("insightface")
    path = write(
        tmp_path,
        f"FSA_API_KEYS=a:{KEY}\nFSA_CHALLENGE_SECRET={SECRET}\n"
        "FSA_FACE_PROVIDER=insightface\nFSA_MODEL_PACK=buffalo_l\n",
    )
    report = run(path, "face")

    assert report.errors == []
    assert said(report.warnings, "legacy engine", "non-commercial")


# --- what the application would ignore in silence ------------------------------------------------


def test_a_key_the_application_does_not_know_is_named_with_the_one_that_was_meant(tmp_path):
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_MATCH_TRESHOLD=0.4\nFSA_STT_ENABLED=false\n")
    report = run(path, "speech")

    assert said(report.errors, "FSA_MATCH_TRESHOLD", "FSA_MATCH_THRESHOLD")


def test_a_variable_that_is_not_this_applications_is_not_an_error(tmp_path):
    path = write(
        tmp_path,
        f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false\nWEB_CONCURRENCY=2\nMY_NOTE=1\n",
    )
    report = run(path, "speech")

    assert report.errors == []
    assert said(report.notes, "MY_NOTE")


def test_a_value_that_does_not_parse_does_not_hide_the_problems_after_it(tmp_path):
    text = BEFORE_THE_REPLACEMENT + "FSA_RATE_LIMIT_PER_MINUTE=sixty\nFSA_MAX_SAMPLED_FRAMES=many\n"
    report = run(write(tmp_path, text), "face")

    assert said(report.errors, "FSA_RATE_LIMIT_PER_MINUTE does not parse")
    assert said(report.errors, "FSA_MAX_SAMPLED_FRAMES does not parse")
    assert said(report.errors, "open_mouth")
    assert said(report.errors, "FSA_FACE_MODEL_LICENSE_ACK")


def test_a_boot_check_that_refuses_does_not_hide_the_problems_after_it(tmp_path):
    """Named explicitly, the OpenCV provider with `open_mouth` stops the boot itself. The other
    two reasons the engine would not load are still reported."""
    text = BEFORE_THE_REPLACEMENT + "FSA_FACE_PROVIDER=opencv_sface\n"
    report = run(write(tmp_path, text), "face")

    assert said(report.errors, "open_mouth")
    assert said(report.errors, "FSA_FACE_MODEL_LICENSE_ACK")
    assert said(report.errors, "FSA_FACE_MODEL_DIR")
    assert not said(report.errors, "FSA_FACE_PROVIDER is not set")


def test_a_comment_at_the_end_of_a_line_is_part_of_the_value_under_systemd(tmp_path):
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false   # off for now\n")
    report = run(path, "speech")

    assert said(report.warnings, "FSA_STT_ENABLED", "part of the value")
    assert said(report.errors, "FSA_STT_ENABLED does not parse")


# --- access ---------------------------------------------------------------------------------------


def test_no_secret_is_printed_whatever_is_wrong_with_the_file(tmp_path):
    text = (
        f"FSA_API_KEYS=tenancy-app:{KEY},broken:\n"
        f"FSA_CHALLENGE_SECRET={SECRET}\n"
        "FSA_RATE_LIMIT_PER_MINUTE=sixty\n"
        "FSA_CORS_ORIGINS=[not json\n"
    )
    report = run(write(tmp_path, text), "face")
    printed = report.render() + report.as_json()

    assert KEY not in printed
    assert SECRET not in printed
    # The label is what a log may show, and what the message has to name.
    assert said(report.errors, "no usable key", "broken")


def test_the_placeholder_of_the_example_file_is_not_a_key(tmp_path):
    path = write(tmp_path, (ROOT / "deploy/env/speech.env.example").read_text())
    report = run(path, "speech")

    assert said(report.errors, "placeholder")


def test_no_key_at_all_is_an_error_and_with_debug_a_worse_one(tmp_path):
    closed = run(write(tmp_path, "FSA_STT_ENABLED=false\n", "a.env"), "speech")
    opened = run(write(tmp_path, "FSA_STT_ENABLED=false\nFSA_DEBUG=true\n", "b.env"), "speech")

    assert said(closed.errors, "FSA_API_KEYS is empty", "503")
    assert said(opened.errors, "admitted without a key")


def test_a_file_others_can_read_is_said_so(tmp_path):
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false\n")
    path.chmod(0o644)

    assert said(run(path, "speech").warnings, "chmod 600")


# --- the unit above the file ----------------------------------------------------------------------


def test_a_role_in_the_file_is_reported_as_having_no_effect_under_the_unit(tmp_path):
    path = example(tmp_path, "deploy/env/ocr.env.example", extra="FSA_RUNTIME_ROLE=face\n")
    report = run(path, "ocr")

    assert said(report.warnings, "FSA_RUNTIME_ROLE=face", "no effect")
    assert report.errors == []


def test_without_a_unit_a_role_in_the_file_that_is_another_role_is_an_error(tmp_path):
    path = example(tmp_path, "deploy/env/ocr.env.example", extra="FSA_RUNTIME_ROLE=face\n")
    report = run(path, "ocr", units=[])

    assert said(report.errors, "FSA_RUNTIME_ROLE=face", "another runtime")


def test_the_unit_defaults_apply_under_the_file_as_systemd_applies_them(tmp_path):
    """`Environment=FSA_OCR_ENABLED=true` in the unit; the file may say false, and then it is."""
    on = run(example(tmp_path, "deploy/env/ocr-low-resource.env.example"), "ocr")
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_OCR_ENABLED=false\n", "off.env")
    off = run(path, "ocr")

    assert on.errors == []
    assert said(off.errors, "FSA_OCR_ENABLED is off")


# --- the other two roles ------------------------------------------------------------------------


def test_the_shipped_ocr_examples_have_nothing_wrong_with_them(tmp_path):
    for source in ("deploy/env/ocr.env.example", "deploy/env/ocr-low-resource.env.example"):
        report = run(example(tmp_path, source), "ocr")

        assert report.errors == [], source
        assert not said(report.warnings, "FSA_OCR_PROFILE=low_resource"), source


def test_a_low_resource_profile_beaten_by_a_copied_example_is_said_so(tmp_path):
    path = example(
        tmp_path, ".env.example", extra="FSA_OCR_PROFILE=low_resource\nFSA_OCR_ENABLED=true\n"
    )
    report = run(path, "ocr")

    assert said(report.warnings, "FSA_OCR_PROFILE=low_resource", "FSA_OCR_MAX_CONCURRENT=2")


def test_an_ocr_temp_dir_the_unit_cannot_write_is_said_so(tmp_path):
    path = example(
        tmp_path, "deploy/env/ocr.env.example", extra="FSA_OCR_TEMP_DIR=/var/lib/fsa/tmp\n"
    )

    assert said(run(path, "ocr").warnings, "FSA_OCR_TEMP_DIR", "/var/lib/fsa-ocr/tmp")


def test_ocr_problems_of_the_boot_check_are_all_listed(tmp_path):
    extra = "FSA_OCR_MAX_PDF_PAGES=0\nFSA_OCR_DEFAULT_LANGUAGES=xx\n"
    report = run(example(tmp_path, "deploy/env/ocr.env.example", extra=extra), "ocr")

    assert said(report.errors, "FSA_OCR_MAX_PDF_PAGES")
    assert said(report.errors, "FSA_OCR_DEFAULT_LANGUAGES")


def test_a_speech_runtime_with_both_halves_off_serves_nothing(tmp_path):
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false\nFSA_TTS_ENABLED=false\n")

    assert said(run(path, "speech").errors, "both off")


def test_speech_problems_of_the_boot_check_are_all_listed(tmp_path):
    path = write(
        tmp_path,
        f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false\n"
        "FSA_TTS_DEFAULT_VOICE=nobody\nFSA_TTS_DEFAULT_RATE=fast\n",
    )
    report = run(path, "speech")

    assert said(report.errors, "FSA_TTS_DEFAULT_VOICE")
    assert said(report.errors, "FSA_TTS_DEFAULT_RATE")


# --- as a program ---------------------------------------------------------------------------------


def program(*arguments: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=cwd,
        env={"PATH": "/usr/bin:/bin", "FSA_API_KEYS": "from-the-shell:must-not-be-read"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_program_exits_1_on_errors_and_prints_them_all(tmp_path):
    path = write(tmp_path, BEFORE_THE_REPLACEMENT)
    # A stray `.env` in the directory it is run from is not the file that was asked about.
    (tmp_path / ".env").write_text("FSA_FACE_MODEL_LICENSE_ACK=whatever\nFSA_DEBUG=true\n")
    done = program("--env-file", str(path), "--role", "face", cwd=tmp_path)

    assert done.returncode == 1
    for expected in ("FSA_FACE_PROVIDER is not set", "FSA_FACE_MODEL_LICENSE_ACK is empty",
                     "open_mouth", "FSA_FACE_MODEL_DIR"):  # fmt: skip
        assert expected in done.stdout
    assert KEY not in done.stdout + done.stderr
    assert "FSA_DEBUG is on" not in done.stdout


def test_the_program_exits_0_when_nothing_would_stop_the_role(tmp_path):
    path = write(tmp_path, f"FSA_API_KEYS=a:{KEY}\nFSA_STT_ENABLED=false\n")
    done = program("--env-file", str(path), "--role", "speech", cwd=tmp_path)

    assert done.returncode == 0, done.stdout
    assert "no errors" in done.stdout


def test_the_program_exits_2_for_a_file_that_is_not_there(tmp_path):
    done = program("--env-file", str(tmp_path / "missing.env"), "--role", "face", cwd=tmp_path)

    assert done.returncode == 2
    assert "Traceback" not in done.stderr
