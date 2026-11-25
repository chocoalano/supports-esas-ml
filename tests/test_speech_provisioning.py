"""The STT model is provisioned before the Speech runtime starts - never fetched by a request.

Measured: a first transcription that has to download `small` takes ~80 seconds, holding
the only STT slot while it does. So the service never asks for a download - not "not when
HF_HUB_OFFLINE=1 is set", which is a property of one systemd unit, but not at all: a model
that is not on disk makes a transcription fail at once and say why, and the boot log says
it first. Only `scripts/provision_stt_model.py` reaches the network.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.errors import SpeechEngineUnavailableError
from app.main import create_app
from app.services.speech.providers import faster_whisper as faster_whisper_module
from app.services.speech.providers.faster_whisper import (
    FasterWhisperEngine,
    provisioning_problem,
)
from app.services.speech.stt import TranscribeOptions
from tests import audio_samples
from tests.conftest import API_KEY
from tests.speech_stubs import (
    a_second_of_audio,
    block_imports,
    install_faster_whisper,
    write_model_files,
)


class Clock:
    """The provider's monotonic clock, moved by hand."""

    def __init__(self, monkeypatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(faster_whisper_module.time, "monotonic", lambda: self.now)

    def advance(self, seconds: float) -> None:
        self.now += seconds


def speech_runtime(monkeypatch, **env: str) -> TestClient:
    """A Speech runtime booted from the environment, as systemd would start it."""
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


# -- a request against a model that is not there -----------------------------------------


def test_a_missing_model_is_a_fast_clear_503(monkeypatch):
    whisper = install_faster_whisper(monkeypatch, missing=True)

    with speech_runtime(monkeypatch, FSA_STT_MODEL_ROOT="/var/lib/fsa/models") as client:
        response = transcribe(client)

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "speech_engine_unavailable"
    assert error["details"] == {"reason": "model_not_provisioned"}
    # The operator's details go to the log, not to the caller.
    assert "/var/lib/fsa" not in response.text
    assert whisper.constructed == []


def test_a_model_name_is_never_read_as_a_directory_in_the_working_directory(
    monkeypatch, settings, tmp_path
):
    """`WhisperModel("small")` loads ./small when it exists. Ours never asks it to."""
    whisper = install_faster_whisper(monkeypatch)
    (tmp_path / "small").mkdir()
    monkeypatch.chdir(tmp_path)

    FasterWhisperEngine(settings).transcribe(a_second_of_audio(), TranscribeOptions(language=None))

    assert whisper.resolved == [("small", True, None)]
    ((model, _),) = whisper.constructed
    assert model == whisper.model_dir


def test_a_request_never_asks_for_a_download_whatever_the_environment_says(monkeypatch):
    """HF_HUB_OFFLINE is not set here - as under `make serve`, a container, or a unit whose
    env file overrode it. The lookup a request makes is local-only by its own argument."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    whisper = install_faster_whisper(monkeypatch)

    with speech_runtime(monkeypatch) as client:
        assert transcribe(client).status_code == 200

    assert whisper.resolved, "the model was never looked up"
    assert all(local_only for _, local_only, _ in whisper.resolved), whisper.resolved


def test_an_absolute_path_is_a_local_model(monkeypatch, settings, tmp_path):
    whisper = install_faster_whisper(monkeypatch)
    write_model_files(tmp_path)
    local = settings.model_copy(update={"stt_model": str(tmp_path)})

    FasterWhisperEngine(local).transcribe(a_second_of_audio(), TranscribeOptions(language=None))

    assert whisper.resolved == []
    assert whisper.constructed[0][0] == str(tmp_path)


def test_a_failed_load_is_retried_once_its_interval_has_passed(monkeypatch, settings):
    """Provisioning the model fixes the running service; no restart needed - within
    FSA_STT_LOAD_RETRY_SECONDS, not on the very next request."""
    clock = Clock(monkeypatch)
    install_faster_whisper(monkeypatch, missing=True)
    engine = FasterWhisperEngine(settings.model_copy(update={"stt_load_retry_seconds": 30.0}))

    with pytest.raises(SpeechEngineUnavailableError):
        engine.load()

    whisper = install_faster_whisper(monkeypatch)  # the operator provisions it
    clock.advance(29)
    with pytest.raises(SpeechEngineUnavailableError):
        engine.load()
    assert whisper.attempts == 0

    clock.advance(2)
    engine.load()

    assert engine.is_loaded()
    assert len(whisper.constructed) == 1


def test_a_retry_interval_of_zero_tries_again_every_time(monkeypatch, settings):
    install_faster_whisper(monkeypatch, missing=True)
    engine = FasterWhisperEngine(settings.model_copy(update={"stt_load_retry_seconds": 0.0}))

    with pytest.raises(SpeechEngineUnavailableError):
        engine.load()

    whisper = install_faster_whisper(monkeypatch)
    engine.load()

    assert engine.is_loaded() and whisper.attempts == 1


def test_a_model_that_cannot_load_is_not_loaded_again_for_every_request(monkeypatch):
    """A load is the most expensive thing this runtime does, and it happens while the
    request holds the STT slot. A model that fails to load used to be loaded again by
    every request that arrived - a broken deployment under traffic spent its one slot
    reading the same broken file, over and over."""
    whisper = install_faster_whisper(monkeypatch, broken=True)

    with speech_runtime(monkeypatch) as client:
        answers = [transcribe(client) for _ in range(4)]

    assert [answer.status_code for answer in answers] == [503] * 4
    assert {answer.json()["error"]["details"]["reason"] for answer in answers} == {
        "engine_failed_to_load"
    }
    assert whisper.attempts == 1


def test_each_refusal_of_a_remembered_failure_is_its_own_error(monkeypatch, settings):
    """Not the first exception raised again: one object raised in many threads grows one
    traceback, and its details are a dict a handler is free to add to."""
    install_faster_whisper(monkeypatch, broken=True)
    engine = FasterWhisperEngine(settings)
    refusals = []

    for _ in range(3):
        with pytest.raises(SpeechEngineUnavailableError) as refusal:
            engine.load()
        refusals.append(refusal.value)

    assert len({id(refusal) for refusal in refusals}) == 3
    assert all(refusal.details == {"reason": "engine_failed_to_load"} for refusal in refusals)


# -- the boot check -------------------------------------------------------------------------


def test_the_boot_check_looks_on_disk_only(monkeypatch, settings):
    whisper = install_faster_whisper(monkeypatch)

    assert provisioning_problem(settings) is None
    assert whisper.resolved == [("small", True, None)]
    assert whisper.constructed == []


def test_the_boot_check_names_what_is_missing(monkeypatch, settings):
    install_faster_whisper(monkeypatch, missing=True)
    configured = settings.model_copy(update={"stt_model_root": "/var/lib/fsa/models"})

    problem = provisioning_problem(configured)

    assert "'small'" in problem
    assert "/var/lib/fsa/models" in problem


def test_the_boot_check_notices_a_model_without_weights(monkeypatch, settings):
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "model.bin").unlink()

    assert "model.bin" in provisioning_problem(settings)


@pytest.mark.parametrize(
    ("absent", "named"),
    [
        (["tokenizer.json"], "tokenizer.json"),
        (["vocabulary.json"], "vocabulary"),
    ],
)
def test_the_boot_check_notices_a_model_missing_a_file_the_library_needs(
    monkeypatch, settings, absent, named
):
    """`model.bin` alone is not a model. Without `tokenizer.json` the library does not fail:
    it fetches a tokenizer from the hub - a network call, on the request path."""
    whisper = install_faster_whisper(monkeypatch)
    for name in absent:
        (Path(whisper.model_dir) / name).unlink()

    assert named in provisioning_problem(settings)


def test_the_boot_check_notices_an_empty_file(monkeypatch, settings):
    """What an interrupted copy leaves behind: the name, and nothing in it."""
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "model.bin").write_bytes(b"")

    assert "model.bin" in provisioning_problem(settings)


def test_an_incomplete_model_is_refused_before_the_library_can_reach_for_the_network(
    monkeypatch,
):
    whisper = install_faster_whisper(monkeypatch)
    (Path(whisper.model_dir) / "tokenizer.json").unlink()

    with speech_runtime(monkeypatch) as client:
        response = transcribe(client)

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": "model_not_provisioned"}
    assert whisper.attempts == 0


def test_the_boot_check_notices_a_missing_library(monkeypatch, settings):
    block_imports(monkeypatch, "faster_whisper", "faster_whisper.utils")

    assert "not installed" in provisioning_problem(settings)


def test_a_speech_runtime_says_at_boot_that_its_model_is_missing(monkeypatch, caplog):
    whisper = install_faster_whisper(monkeypatch, missing=True)

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch):
        pass

    assert any("cannot load as configured" in record.message for record in caplog.records)
    assert whisper.constructed == []


def test_a_speech_runtime_with_its_model_boots_quietly(monkeypatch, caplog):
    whisper = install_faster_whisper(monkeypatch)

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch):
        pass

    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    # Checked, not loaded: the model still loads on the first transcription.
    assert whisper.constructed == []


def test_the_boot_check_is_skipped_when_stt_is_off(monkeypatch):
    whisper = install_faster_whisper(monkeypatch, missing=True)

    with speech_runtime(monkeypatch, FSA_STT_ENABLED="false"):
        pass

    assert whisper.resolved == []


# -- the device and compute type, as configured ---------------------------------------


def test_concurrency_is_real_parallelism_in_the_engine(monkeypatch, settings, tmp_path):
    """FSA_STT_MAX_CONCURRENT=4 means four transcriptions run, not three wait."""
    whisper = install_faster_whisper(monkeypatch)
    wide = settings.model_copy(update={"stt_max_concurrent": 4, "stt_cpu_threads": 2})

    FasterWhisperEngine(wide).transcribe(a_second_of_audio(), TranscribeOptions(language=None))

    ((_, kwargs),) = whisper.constructed
    assert kwargs["num_workers"] == 4
    assert kwargs["cpu_threads"] == 2


@pytest.mark.parametrize(
    ("device", "compute_type", "cuda_devices", "complaint"),
    [
        ("cuda", "float16", 0, "no CUDA device"),
        ("cpu", "float16", 0, "FSA_STT_COMPUTE_TYPE=float16 is not supported on cpu"),
        ("cpu", "int8_float16", 0, "supported: float32, int8, int8_float32"),
    ],
)
def test_a_device_or_compute_type_this_host_lacks_is_named_at_boot(
    monkeypatch, settings, device, compute_type, cuda_devices, complaint
):
    whisper = install_faster_whisper(monkeypatch, cuda_devices=cuda_devices)
    configured = settings.model_copy(
        update={"stt_device": device, "stt_compute_type": compute_type}
    )

    assert complaint in provisioning_problem(configured)
    assert whisper.constructed == []


@pytest.mark.parametrize(
    ("device", "compute_type", "cuda_devices"),
    [
        ("cpu", "int8", 0),
        ("cpu", "default", 0),
        ("auto", "int8", 0),
        ("cuda", "float16", 1),
        ("auto", "int8_float16", 1),
    ],
)
def test_supported_configurations_pass_the_boot_check(
    monkeypatch, settings, device, compute_type, cuda_devices
):
    """A GPU deployment is a configuration change, and the check agrees with it."""
    install_faster_whisper(monkeypatch, cuda_devices=cuda_devices)
    configured = settings.model_copy(
        update={"stt_device": device, "stt_compute_type": compute_type}
    )

    assert provisioning_problem(configured) is None
