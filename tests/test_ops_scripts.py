"""The operational scripts, as far as they can be exercised without a server, a model or Linux.

They are run rarely and by hand, usually on a host nobody can log into twice, so what breaks in
them is found at the worst moment. What is pure in them is tested here.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


# --- smoke_deploy: what a running unit was really started with --------------------------------


def test_the_role_check_reads_the_environment_of_the_process_not_of_the_unit_file():
    """`systemctl show -p Environment` prints the unit's `Environment=` lines and nothing else:
    not the EnvironmentFile that replaces them, and not what env(1) set on the command line. A
    check built on it passed whatever the process had really been given."""
    import smoke_deploy

    raw = b"PATH=/usr/bin\0FSA_RUNTIME_ROLE=speech\0HF_HUB_OFFLINE=1\0FSA_API_KEYS=a:b=c\0\0"

    assert smoke_deploy.parse_environ(raw) == {
        "PATH": "/usr/bin",
        "FSA_RUNTIME_ROLE": "speech",
        "HF_HUB_OFFLINE": "1",
        "FSA_API_KEYS": "a:b=c",
    }


def test_a_process_whose_environment_cannot_be_read_fails_the_check_instead_of_passing(tmp_path):
    import smoke_deploy

    assert smoke_deploy.process_environment("0", proc=tmp_path) == {}
    assert smoke_deploy.process_environment("", proc=tmp_path) == {}

    (tmp_path / "41").mkdir()
    (tmp_path / "41" / "environ").write_bytes(b"FSA_RUNTIME_ROLE=ocr\0")
    assert smoke_deploy.process_environment("41", proc=tmp_path) == {"FSA_RUNTIME_ROLE": "ocr"}


# --- make fmt: what the formatter is allowed to rewrite -----------------------------------------

#: SPEECH_MODULE_PLAN §B.3: a change to one of these is a requirement violation, and a
#: reformatting is a change.
PROTECTED = [
    "app/services/verification.py",
    "app/services/liveness.py",
    "app/services/challenge.py",
    "app/services/face_engine.py",
    "app/services/video.py",
    "app/services/media.py",
    "app/api/security.py",
    "app/api/throttle.py",
    "app/schemas/verification.py",
    "app/schemas/liveness.py",
]
#: Ground truth written before the engine was run against it; rewriting it afterwards, even
#: its whitespace, makes "frozen" a matter of trust.
FROZEN = sorted(str(path.relative_to(ROOT)) for path in SCRIPTS.glob("field_corpus*.py"))


def ruff_format_check(*paths: str) -> subprocess.CompletedProcess:
    pytest.importorskip("ruff")

    return subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "--output-format", "concise", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_make_fmt_formats_the_tree_the_formatter_is_checked_on():
    makefile = (ROOT / "Makefile").read_text()
    recipe = makefile[makefile.index("\nfmt:") :].split("\n\n")[0]

    assert "ruff format ." in recipe


def test_the_formatter_leaves_protected_and_frozen_files_alone():
    """`make fmt` ran `ruff format .` over everything. Twice that rewrote `verification.py` and
    `media.py` by accident and had to be undone by hand; the rule against it lived in a
    document. It lives in the formatter's own configuration now."""
    result = ruff_format_check(".")
    would_touch = {line.split(":", 1)[0] for line in result.stdout.splitlines() if ":" in line}

    assert would_touch & {*PROTECTED, *FROZEN} == set(), result.stdout


def test_naming_a_protected_file_to_the_formatter_does_not_get_it_reformatted():
    """An editor or a hook passes the file by name, which skips `exclude` unless the
    configuration says otherwise."""
    result = ruff_format_check(*PROTECTED, *FROZEN)

    assert "would be reformatted" not in result.stdout + result.stderr
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_frozen_corpora_are_the_four_the_evaluations_name():
    assert len(FROZEN) == 4


# --- the two photographs the Face smoke tests are built from -----------------------------------


def write_samples(directory: Path, *names: str) -> None:
    for name in names:
        (directory / name).write_bytes(b"not decoded here")


def without_insightface(monkeypatch: pytest.MonkeyPatch) -> None:
    import smoke_face

    monkeypatch.setattr(smoke_face, "legacy_samples_available", lambda: False)


def test_without_the_photographs_the_smoke_test_says_which_files_to_provide(monkeypatch):
    """They came from inside the insightface package, which the default install no longer has.
    What an operator saw on a freshly installed server was `No module named 'insightface'`."""
    import smoke_face

    without_insightface(monkeypatch)
    monkeypatch.delenv("FSA_SMOKE_IMAGES", raising=False)

    problem = smoke_face.images_problem()

    assert problem is not None
    for expected in ("FSA_SMOKE_IMAGES", "Tom_Hanks_54745", "t1", "insightface"):
        assert expected in problem
    with pytest.raises(SystemExit) as stopped:
        smoke_face.require_images()
    assert "FSA_SMOKE_IMAGES" in str(stopped.value)


def test_a_directory_with_both_photographs_is_enough(monkeypatch, tmp_path):
    import smoke_face

    without_insightface(monkeypatch)
    write_samples(tmp_path, "Tom_Hanks_54745.png", "t1.jpg")
    monkeypatch.setenv("FSA_SMOKE_IMAGES", str(tmp_path))

    assert smoke_face.images_problem() is None


def test_a_directory_missing_one_photograph_names_the_one_that_is_missing(monkeypatch, tmp_path):
    import smoke_face

    # Installed or not: a directory that was named is the one that is used.
    monkeypatch.setattr(smoke_face, "legacy_samples_available", lambda: True)
    write_samples(tmp_path, "Tom_Hanks_54745.png")
    monkeypatch.setenv("FSA_SMOKE_IMAGES", str(tmp_path))

    problem = smoke_face.images_problem()

    assert problem is not None and "t1" in problem and str(tmp_path) in problem
    assert "Tom_Hanks_54745.png/.jpg" not in problem.split("missing:")[-1]


def test_the_legacy_package_is_a_fallback_when_it_happens_to_be_installed(monkeypatch):
    import smoke_face

    monkeypatch.setattr(smoke_face, "legacy_samples_available", lambda: True)
    monkeypatch.delenv("FSA_SMOKE_IMAGES", raising=False)

    assert smoke_face.images_problem() is None


def test_the_smoke_test_stops_before_it_loads_anything_when_a_photograph_is_missing(tmp_path):
    """Early: before the application is imported and a model loaded, and with nothing written."""
    output = tmp_path / "face.json"
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "smoke_face.py"), "--output", str(output)],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "FSA_SMOKE_IMAGES": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode != 0
    assert "Tom_Hanks_54745" in done.stderr and "Traceback" not in done.stderr
    assert not output.exists()


# --- provisioning: a model file the service user can read ---------------------------------------


class _Download:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __enter__(self) -> _Download:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._data


def test_the_semantic_model_is_installed_readable_by_the_service_user(monkeypatch, tmp_path):
    """`mkstemp` makes a file only its owner can read, and a rename keeps that. Provisioned by
    one user and read by another - root and the service account - the model was on disk, the
    script had just said it loads, and the service could not open it."""
    import hashlib

    import provision_semantic_model as provision

    data = b"model bytes"
    monkeypatch.setattr(provision.urllib.request, "urlopen", lambda *a, **k: _Download(data))

    provision.fetch("model.onnx", "onnx/model.onnx", hashlib.sha256(data).hexdigest(), tmp_path)

    assert (tmp_path / "model.onnx").read_bytes() == data
    assert (tmp_path / "model.onnx").stat().st_mode & 0o777 == 0o644
    assert [path.name for path in tmp_path.iterdir()] == ["model.onnx"]


def test_a_semantic_download_that_does_not_match_its_pin_leaves_nothing_behind(
    monkeypatch, tmp_path
):
    import provision_semantic_model as provision

    monkeypatch.setattr(provision.urllib.request, "urlopen", lambda *a, **k: _Download(b"other"))

    with pytest.raises(SystemExit):
        provision.fetch("model.onnx", "onnx/model.onnx", "0" * 64, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_the_face_models_are_installed_readable_by_the_service_user(monkeypatch, tmp_path):
    import hashlib
    from dataclasses import replace

    import provision_face_models as provision

    from app.services import face_models

    data = b"onnx bytes"
    model = replace(face_models.YUNET, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    monkeypatch.setattr(provision.urllib.request, "urlopen", lambda *a, **k: _Download(data))

    provision.fetch(model, tmp_path)

    assert (tmp_path / model.filename).stat().st_mode & 0o777 == 0o644


# --- every script answers --help, from anywhere --------------------------------------------------

#: The frozen corpora are data, not programs.
RUNNABLE = sorted(
    path.name for path in SCRIPTS.glob("*.py") if not path.name.startswith("field_corpus")
)


def run_script(name: str, *arguments: str, cwd: Path) -> subprocess.CompletedProcess:
    """From a directory that is not the repository, with nothing on PYTHONPATH: the way a script
    is run on a server, by somebody who was told only its path."""
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *arguments],
        cwd=cwd,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("name", RUNNABLE)
def test_a_script_says_how_it_is_used_from_any_directory(name, tmp_path):
    done = run_script(name, "--help", cwd=tmp_path)

    assert done.returncode == 0, done.stderr[-600:]
    assert "usage" in done.stdout.lower()
    assert list(tmp_path.iterdir()) == []  # asking for help creates nothing


def test_the_audit_harness_without_a_mode_says_which_modes_there_are(tmp_path):
    done = run_script("offline_audit.py", cwd=tmp_path)

    assert done.returncode == 2
    assert "Traceback" not in done.stderr
    for mode in ("server", "worker", "probe"):
        assert mode in done.stderr


def test_the_audit_harness_refuses_a_mode_it_does_not_have(tmp_path):
    done = run_script("offline_audit.py", "serve", cwd=tmp_path)

    assert done.returncode == 2
    assert "Traceback" not in done.stderr


# --- smoke_deploy: three runtimes, and everything the application serves without a key ---------


def test_the_smoke_test_checks_every_keyless_page_the_application_serves(monkeypatch, settings):
    """`/redoc` was not on the list. Derived from the application, so a page added there is a
    page nginx is checked for."""
    import smoke_deploy

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setenv("FSA_RUNTIME_ROLE", "all")
    get_settings.cache_clear()
    try:
        app = create_app()
    finally:
        get_settings.cache_clear()
    prefix = settings.api_prefix
    pages = {
        route.path
        for route in app.routes
        if getattr(route, "path", "").startswith("/") and not route.path.startswith(prefix)
    }

    assert {"/", "/demo", "/docs", "/redoc", "/openapi.json"} <= pages
    assert pages <= set(smoke_deploy.BLOCKED_PATHS)


def test_the_smoke_test_knows_a_route_of_each_runtime_that_the_others_must_not_have():
    import smoke_deploy

    assert set(smoke_deploy.OWN_ROUTES) == {"face", "speech", "ocr"}
    for role, routes in smoke_deploy.OWN_ROUTES.items():
        assert routes, role
        for _method, path in routes:
            assert path.startswith("/api/v1/")
    assert ("GET", "/api/v1/ocr/ready") in smoke_deploy.OWN_ROUTES["ocr"]


def test_the_smoke_test_takes_the_ocr_runtime_or_is_told_there_is_none(tmp_path):
    done = run_script("smoke_deploy.py", "--help", cwd=tmp_path)

    for option in ("--ocr-upstream", "--ocr-key", "--skip-ocr"):
        assert option in done.stdout


# --- profile_models: the engine that is configured, named for what it is ------------------------


def test_the_model_profile_measures_the_default_face_engine_and_names_the_legacy_one(tmp_path):
    """It built `InsightFaceEngine` directly and reported it as "face": after the default engine
    changed, the figure everybody quoted for Face was the legacy model's."""
    import profile_models

    done = run_script("profile_models.py", "--help", cwd=tmp_path)

    assert "--face-provider" in done.stdout
    assert "OpenCvFaceEngine" in profile_models.FACE["opencv_sface"]
    assert "InsightFaceEngine" in profile_models.FACE["insightface"]
    assert "InsightFaceEngine" not in profile_models.FACE["opencv_sface"]
