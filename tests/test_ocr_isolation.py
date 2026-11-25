"""OCR is a service of its own: its routes, its libraries, its capacity - and its absence.

The process-level claims are checked in a fresh interpreter, because `sys.modules` is the one
honest witness to what a runtime loaded. An OCR runtime must not load a Face or Speech model
(or the audio stack); a Face or Speech runtime must not load the PDF reader or the image
library; and any of them must boot when the libraries OCR needs are not installed at all.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_ocr_engine, get_ocr_gate
from app.core.config import get_settings
from app.main import create_app
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client, post_document
from tests.speech_stubs import block_imports
from tests.test_ocr_engine import FAKE
from tests.test_speech_isolation import role_client, run_python

OCR = {
    "/api/v1/ocr/extract",
    "/api/v1/ocr/ready",
    "/api/v1/ocr/extract-fields",
    "/api/v1/ocr/extract-fields/capabilities",
}
FACE = {
    "/api/v1/face/verify",
    "/api/v1/face/verify-image",
    "/api/v1/liveness/challenge",
    "/api/v1/liveness/verify",
}
SPEECH = {
    "/api/v1/speech/transcribe",
    "/api/v1/speech/synthesize",
    "/api/v1/speech/voices",
    "/api/v1/speech/capabilities",
    "/api/v1/speech/ready",
}
HEALTH = {"/api/v1/health"}


def paths_for(monkeypatch, role: str, settings) -> set[str]:
    monkeypatch.setenv("FSA_RUNTIME_ROLE", role)
    get_settings.cache_clear()

    return set(create_app().openapi()["paths"])


# -- which routes a role mounts ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("face", HEALTH | FACE),
        ("speech", HEALTH | SPEECH),
        ("ocr", HEALTH | OCR),
        ("all", HEALTH | FACE | SPEECH | OCR),
    ],
)
def test_each_role_mounts_its_own_routes_and_nobody_elses(monkeypatch, settings, role, expected):
    assert paths_for(monkeypatch, role, settings) == expected


def test_a_request_routed_to_the_wrong_runtime_is_a_404_not_a_model_loading(monkeypatch, settings):
    engine = FakeOcrEngine()
    with role_client(monkeypatch, "face", settings, get_ocr_engine=engine) as client:
        wrong = client.post("/api/v1/ocr/extract", files={"file": ("a.png", b"x", "image/png")})
    with role_client(monkeypatch, "ocr", settings) as client:
        face = client.post("/api/v1/face/verify")
        speech = client.get("/api/v1/speech/capabilities")

    assert (wrong.status_code, face.status_code, speech.status_code) == (404, 404, 404)
    assert engine.reads == []


def test_the_face_and_speech_routes_still_answer_beside_ocr_in_the_one_process_role(
    monkeypatch, settings, ocr_settings
):
    from tests.conftest import FakeFaceEngine

    engine = FakeOcrEngine()
    with role_client(monkeypatch, "all", ocr_settings, get_ocr_engine=engine) as client:
        client.app.dependency_overrides[get_ocr_gate] = lambda: __import__(
            "app.services.ocr.gate", fromlist=["OcrGate"]
        ).OcrGate(max_concurrent=1, max_queued=1, queue_timeout=2)
        ocr = post_document(client, samples.png(samples.render_text(["Faktur INV/2026/001"])))
        speech = client.get("/api/v1/speech/capabilities")
        face = client.post("/api/v1/liveness/challenge", json={})

    assert (ocr.status_code, speech.status_code, face.status_code) == (200, 200, 200)
    del FakeFaceEngine


# -- what a process loads ------------------------------------------------------------------------


def stand_in_binary(folder: Path) -> Path:
    script = folder / "tesseract"
    script.write_text(FAKE.format(python=sys.executable))
    script.chmod(0o755)
    (folder / "mode").write_text("eng,ind,osd")

    return script


def test_an_ocr_runtime_reads_a_pdf_without_loading_any_face_or_speech_library(tmp_path):
    binary = stand_in_binary(tmp_path)
    document = tmp_path / "doc.pdf"
    document.write_bytes(samples.digital_pdf(["Nomor: INV/2026/001", "Total Rp 1.250.000,00"]))

    result = run_python(
        f"""
        import json, sys
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, headers={{"X-API-Key": "suite-key"}}) as client:
            ready = client.get("/api/v1/ocr/ready").status_code
            with open({str(document)!r}, "rb") as handle:
                answer = client.post("/api/v1/ocr/extract", files={{"file": ("a.pdf", handle)}})
            face = client.post("/api/v1/face/verify").status_code
        forbidden = (
            "insightface", "onnxruntime", "faster_whisper", "ctranslate2", "edge_tts", "av",
        )
        print(json.dumps({{
            "ready": ready, "status": answer.status_code, "face": face,
            "method": answer.json()["data"][0]["method"],
            "loaded": [m for m in forbidden if m in sys.modules],
            "pdf_reader": "pypdfium2" in sys.modules,
        }}))
        """,
        tmp_path,
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSERACT_BINARY=str(binary),
        FSA_OCR_TEMP_DIR=str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {
        "ready": 200,
        "status": 200,
        "face": 404,
        "method": "native",
        "loaded": [],  # no Face model, no Speech model, no audio decoder
        # PDFium is in the worker, not in this process: a parser bug reaches the child only
        "pdf_reader": False,
    }


def test_with_isolation_off_the_pdf_reader_is_loaded_in_the_service_process_itself(tmp_path):
    binary = stand_in_binary(tmp_path)
    document = tmp_path / "doc.pdf"
    document.write_bytes(samples.digital_pdf(["Nomor: INV/2026/001", "Total Rp 1.250.000,00"]))

    result = run_python(
        f"""
        import json, sys
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, headers={{"X-API-Key": "suite-key"}}) as client:
            with open({str(document)!r}, "rb") as handle:
                answer = client.post("/api/v1/ocr/extract", files={{"file": ("a.pdf", handle)}})
        loaded = "pypdfium2" in sys.modules
        print(json.dumps({{"status": answer.status_code, "pdf_reader": loaded}}))
        """,
        tmp_path,
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSERACT_BINARY=str(binary),
        FSA_OCR_TEMP_DIR=str(tmp_path),
        FSA_OCR_PDF_ISOLATION="off",
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"status": 200, "pdf_reader": True}


@pytest.mark.parametrize("role", ["face", "speech"])
def test_face_and_speech_runtimes_never_load_the_pdf_reader_or_the_image_library(tmp_path, role):
    result = run_python(
        """
        import json, sys
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, headers={"X-API-Key": "suite-key"}) as client:
            status = client.get("/api/v1/health").status_code
            ocr = client.post("/api/v1/ocr/extract").status_code
        print(json.dumps({
            "health": status, "ocr": ocr,
            "loaded": [m for m in ("pypdfium2", "PIL", "app.services.ocr.tesseract")
                       if m in sys.modules],
        }))
        """,
        tmp_path,
        FSA_RUNTIME_ROLE=role,
        FSA_WARM_UP_ON_STARTUP="false",
        FSA_OCR_ENABLED="true",
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"health": 200, "ocr": 404, "loaded": []}


def test_a_service_that_does_not_serve_ocr_ignores_how_ocr_is_configured(tmp_path):
    result = run_python(
        """
        from app.core.config import get_settings
        s = get_settings()
        print(s.runtime_role.value, s.ocr_max_pdf_pages, s.ocr_default_languages)
        """,
        tmp_path,
        FSA_RUNTIME_ROLE="face",
        FSA_OCR_MAX_PDF_PAGES="a lot",
        FSA_OCR_DEFAULT_LANGUAGES="[not json",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["face", "30", "['ind',", "'eng']"]  # the defaults


# -- when what OCR needs is not installed --------------------------------------------------------


def test_a_runtime_boots_and_serves_when_the_ocr_libraries_are_not_installed_at_all(
    monkeypatch, settings
):
    block_imports(monkeypatch, "pypdfium2", "PIL")

    with role_client(monkeypatch, "face", settings) as client:
        assert client.get("/api/v1/health").status_code == 200


def test_without_the_pdf_reader_a_pdf_is_a_503_that_says_so_and_a_png_is_still_read(
    monkeypatch, ocr_settings
):
    # the reader that runs inside this process: blocking its import is what this simulates
    ocr_settings = ocr_settings.model_copy(update={"ocr_pdf_isolation": "off"})
    block_imports(monkeypatch, "pypdfium2")
    engine = FakeOcrEngine()
    page = samples.png(samples.render_text(["Faktur INV/2026/001"]))

    with make_ocr_client(ocr_settings, engine) as client:
        pdf = post_document(client, samples.digital_pdf(["Nomor: INV/2026/001 dan seterusnya"]))
        png = post_document(client, page)
        ready = client.get("/api/v1/ocr/ready", headers={"X-API-Key": ""})

    assert pdf.status_code == 503
    assert pdf.json()["error"]["details"] == {"reason": "pdf_reader_not_installed"}
    assert png.status_code == 200
    assert ready.status_code == 503 and ready.json()["reason"] == "pdf_reader_not_installed"


def test_without_the_image_library_a_png_is_a_503_that_says_so(monkeypatch, ocr_settings):
    document = samples.png(samples.render_text(["Faktur INV/2026/001"]))  # built before PIL goes
    block_imports(monkeypatch, "PIL")

    with make_ocr_client(ocr_settings, FakeOcrEngine()) as client:
        png = post_document(client, document)

    assert png.status_code == 503
    assert png.json()["error"]["details"] == {"reason": "image_library_not_installed"}


def test_a_missing_engine_is_a_503_at_the_request_and_not_a_failure_to_boot(
    monkeypatch, settings, tmp_path
):
    """The real engine class, pointed at a program that does not exist."""
    missing = settings.model_copy(
        update={
            "ocr_enabled": True,
            "ocr_tesseract_binary": str(tmp_path / "no-such-tesseract"),
        }
    )
    monkeypatch.setenv("FSA_RUNTIME_ROLE", "ocr")
    monkeypatch.setenv("FSA_OCR_ENABLED", "true")
    monkeypatch.setenv("FSA_OCR_TESSERACT_BINARY", str(tmp_path / "no-such-tesseract"))
    get_settings.cache_clear()
    get_ocr_engine.cache_clear()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: missing

    with TestClient(app, headers={"X-API-Key": API_KEY}) as client:  # boots: only logs the problem
        ready = client.get("/api/v1/ocr/ready")
        answer = post_document(client, samples.png(samples.render_text(["Faktur"])))
        health = client.get("/api/v1/health")

    get_ocr_engine.cache_clear()
    assert ready.status_code == 503 and ready.json()["reason"] == "engine_not_installed"
    assert answer.status_code == 503
    assert answer.json()["error"]["details"] == {"reason": "engine_not_installed"}
    assert health.status_code == 200
    assert str(tmp_path) not in ready.text + answer.text  # no path in what an outsider sees


def test_the_boot_log_says_what_is_wrong_with_ocr_in_words_an_operator_can_act_on(
    monkeypatch, caplog, tmp_path
):
    monkeypatch.setenv("FSA_RUNTIME_ROLE", "ocr")
    monkeypatch.setenv("FSA_OCR_ENABLED", "true")
    monkeypatch.setenv("FSA_OCR_TESSERACT_BINARY", str(tmp_path / "no-such-tesseract"))
    get_settings.cache_clear()
    get_ocr_engine.cache_clear()

    with caplog.at_level("ERROR", logger="app.main"), TestClient(create_app()):
        pass

    get_ocr_engine.cache_clear()
    assert "OCR is enabled but cannot read documents: engine_not_installed" in caplog.text
    assert "scripts/provision_ocr_languages.py" in caplog.text
