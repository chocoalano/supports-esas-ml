"""The OCR service is self-hosted, offline-capable and has nothing to pay: these tests keep it so.

A policy that lives in a document is broken by the next convenient `import requests`. These fail
instead: no network-capable import in the OCR packages, no setting through which an external
provider could be configured, no download or network call on the request path, and the only
network-capable import left in the whole application is the one that is a known, reported
blocker (Speech's online TTS), so that a new one cannot arrive unannounced.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
#: Anything that can reach another machine, or fetch a model, or talk to a hosted service.
NETWORK = {
    "requests", "httpx", "urllib3", "aiohttp", "websockets", "websocket", "huggingface_hub",
    "socket", "ssl", "http", "urllib", "ftplib", "smtplib", "telnetlib", "xmlrpc", "grpc",
    "boto3", "botocore", "openai", "anthropic", "google", "azure", "edge_tts", "pycurl",
    "paramiko", "sentry_sdk", "posthog", "mixpanel", "segment", "datadog", "newrelic",
}  # fmt: skip
OCR_FILES = [
    *sorted((APP / "services" / "ocr").rglob("*.py")),
    APP / "api/routes/ocr.py",
    APP / "api/routes/ocr_fields.py",
    APP / "schemas/ocr.py",
    APP / "schemas/ocr_fields.py",
]


def imports_of(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])

    return found


@pytest.mark.parametrize("path", OCR_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_ocr_module_imports_anything_that_can_reach_the_network(path):
    assert imports_of(path) & NETWORK == set()


def test_the_only_network_capable_import_in_the_whole_application_is_the_known_one():
    # Speech's online TTS (edge-tts). It is reported as an external runtime dependency; this keeps
    # the list at one, so a second cannot be added without this test - and its author - noticing.
    found = {
        str(path.relative_to(ROOT)) for path in APP.rglob("*.py") if imports_of(path) & NETWORK
    }

    assert found == {"app/services/speech/providers/edge.py"}


def test_no_ocr_module_builds_a_url_or_a_pretrained_model_name():
    for path in OCR_FILES:
        text = path.read_text(encoding="utf-8")
        for needle in ("from_pretrained", "hf_hub_download", "snapshot_download", "urlopen("):
            assert needle not in text, f"{path.name} mentions {needle}"


def test_the_ocr_settings_have_no_place_to_put_an_external_provider():
    names = [name for name in Settings.model_fields if name.startswith("ocr_")]
    suspicious = ("url", "endpoint", "api_key", "apikey", "token", "provider", "host", "proxy",
                  "remote", "secret", "credential", "region", "account")  # fmt: skip

    assert [n for n in names if any(word in n for word in suspicious)] == []


@pytest.mark.parametrize("engine", ["google_vision", "azure", "textract", "openai", "http://x"])
def test_the_ocr_engine_cannot_be_set_to_a_hosted_one(engine):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ocr_engine=engine)


def test_an_extract_fields_request_makes_no_network_call_and_needs_no_download(tmp_path):
    """A hook that refuses every non-local network event, then a whole request, model and all."""
    script = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(ROOT)!r})
        seen = []

        def hook(event, args):
            if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request"):
                named = event in ("socket.getaddrinfo", "urllib.Request")
                target = str(args[0] if named else args[-1])
                if not target.startswith(("('127.", "127.", "localhost", "::1", "/")):
                    seen.append((event, target[:60]))
                    raise RuntimeError("network attempt: " + event)

        sys.addaudithook(hook)
        from tests.test_ocr_fields_api import (
            PERSON, SCHEMA, FakeOcrEngine, make_ocr_client, post, reader_for,
        )
        from app.core.config import RuntimeRole, Settings

        settings = Settings(_env_file=None, runtime_role=RuntimeRole.OCR, ocr_enabled=True,
            api_keys="t:suite-key", ocr_pdf_isolation="off", ocr_semantic_enabled=True,
            ocr_semantic_model_dir={str(tmp_path / "absent")!r})
        client = make_ocr_client(settings, FakeOcrEngine(reader_for(PERSON)))
        response = post(client, SCHEMA, options={{"semantic": "auto"}})
        print(json.dumps({{"status": response.status_code,
            "semantic": response.json()["meta"]["semantic"]["status"], "attempts": seen}}))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT, timeout=120
    )

    assert out.returncode == 0, out.stderr[-1500:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report == {"status": 200, "semantic": "unavailable", "attempts": []}
