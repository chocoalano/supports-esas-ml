"""What does not leak, and what does not load: two tenants at once, and the optional model.

Nothing in field extraction is kept between requests - not the document, not the schema, not
the values, not a vector of a label. These tests ask the same running application for two
companies' documents at the same time and check each answer holds only its own; and check that
the runtime that does not use the semantic model never loads it, and that one that does not
have it still starts.
"""

from __future__ import annotations

import json
import threading

from app.api.deps import get_extract_gate, get_semantic_scorer
from app.services.ocr.gate import OcrGate
from app.services.ocr.types import RawWord
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.test_ocr_fields_api import URL, form
from tests.test_ocr_isolation import run_python, stand_in_binary


def company_reader(image):
    """Which company's page this is, from the picture's own size - then that company's form."""
    height, width = image.shape
    company = "A" if width == 1600 else "B"
    rows = form(
        ("Nama", f"PT RAHASIA {company}"),
        ("NIK", "1111111111111111" if company == "A" else "2222222222222222"),
        (f"Catatan {company}", f"hanya milik {company}"),
    )

    words = []
    for index, cells in enumerate(rows):
        for x, text in cells:
            cursor = x
            for token in text.split():
                w = len(token) * 0.011
                top = round((0.06 + index * 0.032) * height)
                words.append(
                    RawWord(
                        token, 0.97, round(cursor * width), top,
                        round(w * width), round(0.016 * height), (1, 1, index + 1),
                    )
                )  # fmt: skip
                cursor += w + 0.0088

    return words


def page_for(company: str) -> bytes:
    size = (1600, 900) if company == "A" else (1500, 800)

    return samples.png(samples.render_text(["x"], size=size))


def test_two_companies_asking_at_the_same_time_each_get_only_their_own_document(ocr_settings):
    # capacity for all six at once: what is being tested is isolation, not the queue
    roomy = OcrGate(max_concurrent=6, max_queued=6, queue_timeout=30)
    client = make_ocr_client(ocr_settings, FakeOcrEngine(company_reader), gate=roomy)
    client.app.dependency_overrides[get_extract_gate] = lambda: roomy
    schema = {"name": "string", "nik": "string", "catatan_a": "string", "catatan_b": "string"}
    wrong: list[str] = []

    def ask(company: str, tenant: str, rounds: int) -> None:
        for _ in range(rounds):
            response = client.post(
                URL,
                files={"file": ("d.png", page_for(company), "application/octet-stream")},
                data={
                    "schema": json.dumps(schema),
                    "options": json.dumps({"evidence": "detailed"}),
                },
                headers={"X-API-Key": API_KEY, "X-Tenant": tenant},
            )
            text = response.text
            other = "B" if company == "A" else "A"
            if (
                response.status_code != 200
                or f"RAHASIA {other}" in text
                or f"milik {other}" in text
            ):
                wrong.append(f"{tenant}: {response.status_code} {text[:120]}")
            elif f"PT RAHASIA {company}" not in text:
                wrong.append(f"{tenant}: lost its own answer")

    threads = [
        threading.Thread(target=ask, args=(company, f"tenant-{company}-{n}", 5))
        for company in "AB"
        for n in range(3)
    ]
    [t.start() for t in threads]
    [t.join(60) for t in threads]

    assert wrong == []


def test_the_scorer_keeps_nothing_a_later_request_could_read(ocr_settings):
    """The embedding model is handed the short phrases of each page - labels and values alike -
    in this process's memory, for this request. Nothing of one request may be in the next."""
    seen: list[list[str]] = []

    class Spy:
        name = "spy"

        def embed(self, texts):
            import numpy as np

            seen.append(list(texts))

            return np.ones((len(texts), 2), dtype=np.float32) / 2**0.5

    spy = Spy()
    client = make_ocr_client(ocr_settings, FakeOcrEngine(company_reader))
    client.app.dependency_overrides[get_semantic_scorer] = lambda: spy

    def ask(company: str) -> None:
        client.post(
            URL,
            files={"file": ("d.png", page_for(company), "application/octet-stream")},
            data={"schema": json.dumps({"name": "string"})},
        )

    ask("A")
    first = len(seen)
    ask("B")
    second = " ".join(" ".join(batch) for batch in seen[first:])

    assert not [v for v in vars(spy).values() if isinstance(v, (list, dict, set)) and v]
    assert "RAHASIA B" in second  # the second request's own page was embedded...
    assert "RAHASIA A" not in second and "milik A" not in second  # ...and nothing of the first


# --- the optional model and the runtime it lives in ------------------------------------------


def test_a_runtime_asked_for_the_model_it_does_not_have_still_starts_and_reads(tmp_path):
    binary = stand_in_binary(tmp_path)
    result = run_python(
        """
        import json, sys
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, headers={"X-API-Key": "suite-key"}) as client:
            ready = client.get("/api/v1/ocr/ready").status_code
            caps = client.get("/api/v1/ocr/extract-fields/capabilities").json()["semantic"]
        print(json.dumps({
            "ready": ready, "semantic": caps["status"], "reason": caps["reason"],
            "loaded": [m for m in ("onnxruntime", "tokenizers") if m in sys.modules],
        }))
        """,
        tmp_path,
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSERACT_BINARY=str(binary),
        FSA_OCR_SEMANTIC_ENABLED="true",
        FSA_OCR_SEMANTIC_MODEL_DIR=str(tmp_path / "nothing-here"),
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"ready": 200, "semantic": "unavailable", "reason": "model_files_missing",
                      "loaded": []}  # fmt: skip


def test_an_ocr_runtime_that_does_not_use_the_model_never_loads_its_libraries(tmp_path):
    binary = stand_in_binary(tmp_path)
    result = run_python(
        """
        import json, sys
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, headers={"X-API-Key": "suite-key"}) as client:
            client.get("/api/v1/ocr/extract-fields/capabilities")
        heavy = ("onnxruntime", "tokenizers", "insightface")
        print(json.dumps([m for m in heavy if m in sys.modules]))
        """,
        tmp_path,
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSERACT_BINARY=str(binary),
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_face_and_speech_runtimes_do_not_mount_extract_fields_or_load_its_modules(tmp_path):
    for role in ("face", "speech"):
        result = run_python(
            """
            import json, sys
            from fastapi.testclient import TestClient
            from app.main import app

            with TestClient(app, headers={"X-API-Key": "suite-key"}) as client:
                status = client.post("/api/v1/ocr/extract-fields").status_code
            print(json.dumps({"status": status, "loaded": [m for m in sys.modules
                  if m in ("onnxruntime.capi", "tokenizers") or m.startswith("pypdfium2")]}))
            """,
            tmp_path,
            FSA_RUNTIME_ROLE=role,
        )
        report = json.loads(result.stdout.strip().splitlines()[-1])

        assert result.returncode == 0, result.stderr
        assert report["status"] == 404 and "pypdfium2" not in report["loaded"], role
