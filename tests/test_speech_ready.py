"""`GET /speech/ready`: whether this runtime could transcribe and synthesise right now.

`/health` on a Speech runtime answers for the Face contract and says nothing about Speech;
`/speech/capabilities` answers from configuration, so it said `enabled: true` for a runtime
whose model was not on disk. Nothing a load balancer could ask told it that every
transcription was about to be a 503.

The probe is open, like `/health` and `/ocr/ready` - a probe has no key - and so it is
cheap and it is quiet: configuration and a few `stat` calls, no model load, no hashing, no
network, and a reason code with no path and no library's words in it.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services.speech import model_manifest
from tests import audio_samples
from tests.conftest import API_KEY, MP3_FRAME, make_speech_client
from tests.speech_stubs import block_imports, install_edge_tts, install_faster_whisper

READY = "/api/v1/speech/ready"


def speech_runtime(monkeypatch, **env: str) -> TestClient:
    """A Speech runtime booted from the environment, with no key on the client: a probe."""
    monkeypatch.setenv("FSA_RUNTIME_ROLE", "speech")
    monkeypatch.setenv("FSA_STT_ENABLED", "true")
    monkeypatch.setenv("FSA_TTS_ENABLED", "true")
    monkeypatch.setenv("FSA_API_KEYS", f"test:{API_KEY}")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return TestClient(create_app())


@pytest.fixture
def libraries(monkeypatch):
    """Both providers' libraries present, and a provisioned model."""
    whisper = install_faster_whisper(monkeypatch)
    install_edge_tts(monkeypatch, chunks=[{"type": "audio", "data": MP3_FRAME}])
    return whisper


def feature(enabled: bool, ready: bool, reason: str | None) -> dict:
    return {"enabled": enabled, "ready": ready, "reason": reason}


# -- ready ----------------------------------------------------------------------------------------


def test_a_runtime_that_can_serve_says_so_to_a_caller_with_no_key(monkeypatch, libraries):
    with speech_runtime(monkeypatch) as client:
        response = client.get(READY)

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "stt": feature(True, True, None),
        "tts": feature(True, True, None),
    }


def test_the_probe_loads_no_model_reads_no_weights_and_opens_no_socket(monkeypatch, libraries):
    with speech_runtime(monkeypatch) as client:  # the boot check has read the files by now

        def forbidden(*args, **kwargs):
            raise AssertionError("the readiness probe did more than look")

        monkeypatch.setattr(model_manifest, "sha256_of", forbidden)
        monkeypatch.setattr("socket.socket.connect", forbidden)
        monkeypatch.setattr("socket.create_connection", forbidden)

        for _ in range(3):
            assert client.get(READY).status_code == 200

    assert libraries.attempts == 0


def test_a_feature_that_is_off_is_reported_as_off_and_does_not_make_the_runtime_unready(
    monkeypatch, libraries
):
    with speech_runtime(monkeypatch, FSA_TTS_ENABLED="false") as client:
        response = client.get(READY)

    assert response.status_code == 200
    assert response.json()["tts"] == feature(False, False, "disabled")
    assert response.json()["stt"] == feature(True, True, None)


def test_a_feature_that_is_off_is_not_looked_at(monkeypatch):
    """Neither library is installed and the model is nowhere: with both features off there
    is nothing to find out, and nothing is built to find it."""
    block_imports(monkeypatch, "faster_whisper", "faster_whisper.utils", "edge_tts")
    built: list[str] = []
    monkeypatch.setattr("app.api.deps.build_stt_engine", lambda settings: built.append("stt"))
    monkeypatch.setattr("app.api.deps.build_tts_engine", lambda settings: built.append("tts"))

    with speech_runtime(monkeypatch, FSA_STT_ENABLED="false", FSA_TTS_ENABLED="false") as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "stt": feature(False, False, "disabled"),
        "tts": feature(False, False, "disabled"),
    }
    assert built == []


# -- not ready, and why ---------------------------------------------------------------------------


def test_a_model_that_is_not_on_disk(monkeypatch):
    install_faster_whisper(monkeypatch, missing=True)
    install_edge_tts(monkeypatch)

    with speech_runtime(monkeypatch, FSA_STT_MODEL_ROOT="/var/lib/fsa/models") as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["stt"] == feature(True, False, "model_not_provisioned")
    assert response.json()["tts"] == feature(True, True, None)
    # A reason, to anyone who asks - and nothing about where this server keeps things.
    assert "/var/lib/fsa" not in response.text


def test_a_model_that_is_not_the_one_that_was_provisioned(monkeypatch, libraries):
    (Path(libraries.model_dir) / "model.bin").write_bytes(b"wei")  # cut short

    with speech_runtime(monkeypatch) as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["stt"] == feature(True, False, "model_not_verified")
    assert libraries.model_dir not in response.text


def test_a_device_this_host_does_not_have(monkeypatch, libraries):
    with speech_runtime(monkeypatch, FSA_STT_DEVICE="cuda") as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["stt"] == feature(True, False, "device_unavailable")


def test_a_library_that_is_not_installed(monkeypatch, caplog):
    block_imports(monkeypatch, "faster_whisper", "faster_whisper.utils", "edge_tts")

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch) as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["stt"] == feature(True, False, "engine_not_installed")
    assert response.json()["tts"] == feature(True, False, "engine_not_installed")
    # Which library it is, is the operator's business: in the log, not in the answer.
    assert "whisper" not in response.text.lower() and "edge" not in response.text.lower()


def test_a_missing_tts_library_is_said_at_boot_not_found_out_by_the_first_synthesis(
    monkeypatch, caplog
):
    """STT had a boot check and TTS had none: a runtime without edge-tts started without a
    word, and said so one 503 at a time."""
    install_faster_whisper(monkeypatch)
    block_imports(monkeypatch, "edge_tts")

    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch):
        pass

    assert any(
        "Text-to-speech is enabled but cannot serve" in record.message for record in caplog.records
    )


def test_a_tts_library_that_is_there_boots_quietly(monkeypatch, libraries, caplog):
    with caplog.at_level(logging.ERROR, logger="app.main"), speech_runtime(monkeypatch):
        pass

    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_a_model_that_failed_to_load_makes_the_runtime_unready_while_that_is_remembered(
    monkeypatch,
):
    """Everything on disk checks out, and the library cannot load it - which only a load
    can find out. Once a request has, the probe says so instead of sending the next one."""
    install_faster_whisper(monkeypatch, broken=True)
    install_edge_tts(monkeypatch)

    with speech_runtime(monkeypatch) as client:
        assert client.get(READY).status_code == 200  # nothing has tried yet

        refused = client.post(
            "/api/v1/speech/transcribe",
            files={"audio": ("clip.wav", audio_samples.wav(), "audio/wav")},
            headers={"X-API-Key": API_KEY},
        )
        assert refused.status_code == 503

        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["stt"] == feature(True, False, "engine_failed_to_load")


# -- how it is served -----------------------------------------------------------------------------


def test_the_probe_asks_the_engines_off_the_event_loop(speech_settings, stt_engine, tts_engine):
    """What an engine looks at to answer is the filesystem. That is not the event loop's
    to wait for: every request in flight would wait with it."""
    seen: list[bool] = []

    def problem() -> None:
        try:
            asyncio.get_running_loop()
            seen.append(True)
        except RuntimeError:
            seen.append(False)

    stt_engine.problem = problem
    tts_engine.problem = problem

    with make_speech_client(speech_settings, stt_engine, tts_engine, api_key=None) as client:
        assert client.get(READY).status_code == 200

    assert seen == [False, False]


def test_what_the_engines_say_is_what_the_probe_answers(speech_settings, stt_engine, tts_engine):
    stt_engine.unready = "model_not_provisioned"

    with make_speech_client(speech_settings, stt_engine, tts_engine, api_key=None) as client:
        response = client.get(READY)

    assert response.status_code == 503
    assert response.json()["stt"] == feature(True, False, "model_not_provisioned")
    assert response.json()["tts"] == feature(True, True, None)


@pytest.mark.parametrize("role", ["face", "ocr"])
def test_a_runtime_that_serves_no_speech_has_no_speech_probe(monkeypatch, role):
    monkeypatch.setenv("FSA_RUNTIME_ROLE", role)
    monkeypatch.setenv("FSA_WARM_UP_ON_STARTUP", "false")
    get_settings.cache_clear()

    with TestClient(create_app()) as client:
        assert client.get(READY).status_code == 404


def test_the_probe_is_in_the_schema_with_both_of_its_answers(monkeypatch, libraries):
    with speech_runtime(monkeypatch) as client:
        operation = client.app.openapi()["paths"][READY]["get"]

    assert set(operation["responses"]) == {"200", "503"}
    assert "security" not in operation
