"""The STT model on disk is the model that was provisioned - checked, not assumed.

`scripts/provision_stt_model.py` writes `model_manifest.json` beside the model: every file,
its size and its SHA-256, and the revision it was fetched at. The service refuses a model
directory without one, or one whose files no longer match it. Sizes are compared whenever
the model is looked at; contents are hashed once per process - at boot - and never by a
request that finds them already verified.

Without this, a model was whatever happened to be in the directory: a copy cut short, a
file replaced, a newer upstream revision - each one a model that loads, or half loads, and
transcribes differently from the one that was measured.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import SpeechConfigError, get_settings
from app.core.errors import SpeechEngineUnavailableError
from app.main import create_app
from app.services.speech import model_manifest
from app.services.speech.providers.faster_whisper import (
    FasterWhisperEngine,
    provisioning_problem,
)
from tests import audio_samples
from tests.conftest import API_KEY
from tests.speech_stubs import MODEL_FILES, install_faster_whisper

REVISION = "536b0662742c02347bc0e980a01041f333bce120"
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def speech_runtime(monkeypatch, **env: str) -> TestClient:
    monkeypatch.setenv("FSA_RUNTIME_ROLE", "speech")
    monkeypatch.setenv("FSA_STT_ENABLED", "true")
    monkeypatch.setenv("FSA_API_KEYS", f"test:{API_KEY}")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return TestClient(create_app(), headers={"X-API-Key": API_KEY})


def transcribe(client: TestClient):
    return client.post(
        "/api/v1/speech/transcribe",
        files={"audio": ("clip.wav", audio_samples.wav(), "audio/wav")},
    )


def reason(response) -> str:
    return response.json()["error"]["details"]["reason"]


# -- the manifest itself ------------------------------------------------------------------------


def test_a_manifest_lists_every_file_by_size_and_digest(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_bytes(b"{}")

    model_manifest.write(
        tmp_path, model_manifest.build(tmp_path, model="small", repository="r/m", revision=REVISION)
    )

    written = json.loads((tmp_path / model_manifest.MANIFEST_FILE).read_text())
    assert written["model"] == "small"
    assert written["source"] == {"repository": "r/m", "revision": REVISION}
    assert written["artifacts"] == {
        "model.bin": {"sha256": hashlib.sha256(b"weights").hexdigest(), "size": 7},
        "tokenizer.json": {"sha256": hashlib.sha256(b"{}").hexdigest(), "size": 2},
    }
    # Written again over itself, it does not list itself.
    model_manifest.write(
        tmp_path, model_manifest.build(tmp_path, model="small", repository="r/m", revision=REVISION)
    )
    assert set(json.loads((tmp_path / model_manifest.MANIFEST_FILE).read_text())["artifacts"]) == {
        "model.bin",
        "tokenizer.json",
    }


def test_a_manifest_follows_the_links_a_download_cache_is_made_of(tmp_path):
    """The HuggingFace cache is a directory of symlinks into `blobs/`: what is recorded is
    the file a load would read, not the link."""
    blob = tmp_path / "blobs" / "abc"
    blob.parent.mkdir()
    blob.write_bytes(b"weights")
    snapshot = tmp_path / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    os.symlink(blob, snapshot / "model.bin")

    built = model_manifest.build(snapshot, model="small", repository=None, revision=None)

    assert built["artifacts"]["model.bin"] == {
        "sha256": hashlib.sha256(b"weights").hexdigest(),
        "size": 7,
    }


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"artifacts": {"a": {"size": 1}}}'])
def test_a_manifest_that_cannot_be_read_is_not_a_manifest(tmp_path, content):
    (tmp_path / model_manifest.MANIFEST_FILE).write_text(content)

    assert model_manifest.read(tmp_path) == "model_manifest_invalid"


# -- the service against it ---------------------------------------------------------------------


def test_a_model_without_a_manifest_is_refused_and_the_boot_log_says_what_to_run(
    monkeypatch, caplog
):
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / model_manifest.MANIFEST_FILE).unlink()

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch) as client:
        response = transcribe(client)

    assert response.status_code == 503
    assert reason(response) == "model_not_verified"
    assert whisper.attempts == 0
    assert any("provision_stt_model.py" in record.message for record in caplog.records)
    # The caller is told that, and not where the model lives.
    assert whisper.model_dir not in response.text


def test_a_file_cut_short_after_provisioning_is_noticed_without_hashing(monkeypatch, settings):
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "model.bin").write_bytes(b"wei")
    monkeypatch.setattr(model_manifest, "sha256_of", must_not_hash)

    assert "model.bin" in provisioning_problem(settings)


def must_not_hash(path: Path) -> str:
    raise AssertionError(f"hashed {path.name} where only sizes are compared")


def test_a_file_replaced_by_one_of_the_same_size_is_noticed_at_boot(monkeypatch, settings, caplog):
    """Sizes cannot see it. The boot check reads the contents, once."""
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "model.bin").write_bytes(b"WEIGHTS")

    assert provisioning_problem(settings) is None  # names and sizes: nothing to see
    assert "model.bin" in provisioning_problem(settings, verify_contents=True)

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch) as client:
        response = transcribe(client)

    assert any("does not match" in record.message for record in caplog.records)
    assert response.status_code == 503
    assert reason(response) == "model_not_verified"
    assert whisper.attempts == 0


def test_a_file_that_appeared_after_provisioning_is_not_loaded(monkeypatch, settings):
    """`vocabulary.txt` dropped beside a provisioned `vocabulary.json`: the library would
    read whichever it prefers, and nobody provisioned this one."""
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "vocabulary.txt").write_text("extra")

    assert "vocabulary.txt" in provisioning_problem(settings)


def test_contents_are_hashed_once_per_process_not_once_per_request(monkeypatch):
    whisper = install_faster_whisper(monkeypatch)
    hashed: list[str] = []
    real = model_manifest.sha256_of

    def counting(path: Path) -> str:
        hashed.append(path.name)
        return real(path)

    monkeypatch.setattr(model_manifest, "sha256_of", counting)

    with speech_runtime(monkeypatch) as client:
        for _ in range(3):
            assert transcribe(client).status_code == 200

    assert sorted(hashed) == sorted(MODEL_FILES)  # at boot, and never again
    assert whisper.attempts == 1


def test_an_engine_nobody_checked_at_boot_checks_for_itself_once(monkeypatch, settings):
    """A script, a test, a worker that skipped the boot check: the first load verifies."""
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "model.bin").write_bytes(b"WEIGHTS")

    with pytest.raises(SpeechEngineUnavailableError) as refusal:
        FasterWhisperEngine(settings).load()

    assert refusal.value.details == {"reason": "model_not_verified"}
    assert whisper.attempts == 0


# -- the revision ---------------------------------------------------------------------------------


def test_a_pinned_revision_is_the_snapshot_that_is_looked_up(monkeypatch, settings):
    whisper = install_faster_whisper(monkeypatch, revision=REVISION)
    pinned = settings.model_copy(update={"stt_model_revision": REVISION})

    assert provisioning_problem(pinned) is None
    assert whisper.revisions == [REVISION]


def test_a_model_provisioned_at_another_revision_than_the_pinned_one_is_refused(
    monkeypatch, settings
):
    install_faster_whisper(monkeypatch, revision="0" * 40)
    pinned = settings.model_copy(update={"stt_model_revision": REVISION})

    problem = provisioning_problem(pinned)

    assert "revision" in problem and REVISION in problem


@pytest.mark.parametrize("value", ["main", "v1", "536b066", REVISION.upper(), REVISION + "0"])
def test_a_pin_that_can_move_is_not_a_pin(tmp_path, value):
    """A branch or a tag names whatever the publisher last pushed. Only a commit is a pin."""
    env_file = tmp_path / ".env"
    env_file.write_text(f"FSA_RUNTIME_ROLE=speech\nFSA_STT_MODEL_REVISION={value}\n")

    from app.core.config import Settings

    with pytest.raises(SpeechConfigError, match="FSA_STT_MODEL_REVISION"):
        Settings(_env_file=str(env_file))


def test_no_pin_and_a_full_commit_both_boot(tmp_path, monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("FSA_RUNTIME_ROLE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("FSA_RUNTIME_ROLE=speech\nFSA_STT_MODEL_REVISION=\n")
    assert Settings(_env_file=str(env_file)).stt_model_revision is None

    env_file.write_text(f"FSA_RUNTIME_ROLE=speech\nFSA_STT_MODEL_REVISION={REVISION}\n")
    assert Settings(_env_file=str(env_file)).stt_model_revision == REVISION


# -- the provisioning script: what it can check without a table of hashes -------------------------


@pytest.fixture
def provision(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("provision_stt_model", None)
    import provision_stt_model

    yield provision_stt_model
    sys.modules.pop("provision_stt_model", None)


def hub_snapshot(tmp_path: Path, files: dict[str, tuple[str, bytes]]) -> Path:
    """A HuggingFace cache: `snapshots/<commit>/<name>` linking to `blobs/<digest>`."""
    blobs = tmp_path / "models--x--y" / "blobs"
    snapshot = tmp_path / "models--x--y" / "snapshots" / REVISION
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for name, (digest, content) in files.items():
        (blobs / digest).write_bytes(content)
        os.symlink(blobs / digest, snapshot / name)

    return snapshot


def git_blob(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()  # noqa: S324


def test_the_script_checks_a_download_against_the_names_the_hub_stored_it_under(
    provision, tmp_path
):
    """The cache names every blob by its digest - SHA-256 for the weights, git's blob hash
    for small files. A download that does not hash to its own name was damaged on the way."""
    weights, config = b"weights" * 100, b'{"a": 1}'
    good = hub_snapshot(
        tmp_path / "good",
        {
            "model.bin": (hashlib.sha256(weights).hexdigest(), weights),
            "config.json": (git_blob(config), config),
        },
    )
    bad = hub_snapshot(
        tmp_path / "bad",
        {"model.bin": (hashlib.sha256(weights).hexdigest(), weights[:-1] + b"X")},
    )

    assert provision.upstream_mismatches(good) == []
    assert provision.upstream_mismatches(bad) == ["model.bin"]


def test_the_script_reads_the_commit_a_download_resolved_to(provision, tmp_path):
    snapshot = hub_snapshot(tmp_path, {"model.bin": (hashlib.sha256(b"w").hexdigest(), b"w")})

    assert provision.resolved_revision(snapshot) == REVISION
    assert provision.resolved_revision(tmp_path) is None  # a plain directory has none
