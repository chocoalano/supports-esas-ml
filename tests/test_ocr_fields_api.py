"""`POST /ocr/extract-fields` over HTTP: the envelope, the refusals, the lifecycle.

The OCR engine is a stand-in that "reads" a form whose words sit where the test put them;
PDFium, Pillow, OpenCV and the whole matching stage are real. What a real engine reads from a
real picture is measured by `scripts/verify_fields.py`.
"""

from __future__ import annotations

import json

import pytest

from app.api.deps import get_extract_gate, get_semantic_scorer
from app.services.ocr.gate import OcrGate
from app.services.ocr.types import RawWord
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.ocr_layouts import CHAR_W, ROW_H, form

URL = "/api/v1/ocr/extract-fields"


def reader_for(rows):
    """An engine that reads exactly `rows`, laid out in pixels of whatever picture it is given."""

    def read(image):
        height, width = image.shape
        words: list[RawWord] = []
        for row_index, cells in enumerate(rows):
            top = 0.06 + row_index * 0.032
            for x, text in cells:
                cursor = x
                for token in text.split():
                    w = len(token) * CHAR_W
                    words.append(
                        RawWord(
                            token,
                            0.95,
                            round(cursor * width),
                            round(top * height),
                            round(w * width),
                            round(ROW_H * height),
                            (1, 1, row_index + 1),
                        )
                    )
                    cursor += w + CHAR_W * 0.8

        return words

    return read


PERSON = form(
    ("Nama", "ANDI PRATAMA"),
    ("Tempat/Tgl Lahir", "JAKARTA, 14-05-1990"),
    ("NIK", "0012345678901234"),
)
SCHEMA = {
    "name": "string",
    "tempat_lahir": "string",
    "tanggal_lahir": "date",
    "nik": "string",
    "npwp": "string",
}


@pytest.fixture
def client(ocr_settings):
    return make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))


def png():
    return samples.png(samples.render_text(["x"]))


def post(client, schema=SCHEMA, *, options=None, data=None, file=None, headers=None, **form_extra):
    # a string is sent as written - that is how a caller sends something that is not JSON
    body = {"schema": schema if isinstance(schema, str) else json.dumps(schema), **form_extra}
    if options is not None:
        body["options"] = json.dumps(options) if not isinstance(options, str) else options
    body.update(data or {})

    return client.post(
        URL,
        files={"file": ("doc", file or png(), "application/octet-stream")},
        data=body,
        headers=headers,
    )


def test_a_document_and_a_schema_give_exactly_those_fields_and_the_story_of_each(client):
    response = post(client)
    body = response.json()

    assert response.status_code == 200
    assert body["success"] is True and len(response.headers["X-Request-ID"]) >= 8
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert body["data"] == {
        "name": "ANDI PRATAMA",
        "tempat_lahir": "JAKARTA",
        "tanggal_lahir": "1990-05-14",
        "nik": "0012345678901234",
        "npwp": None,
    }

    meta = body["meta"]
    assert (meta["status"], meta["requested_fields"], meta["extracted_fields"]) == (
        "partial",
        5,
        4,
    )
    assert (meta["derived_fields"], meta["unresolved_fields"], meta["review_required"]) == (
        0,
        1,
        True,
    )
    results = meta["field_results"]
    assert results["tanggal_lahir"]["status"] == "extracted"
    assert results["tanggal_lahir"]["source_text"] == "14-05-1990"
    assert results["tanggal_lahir"]["confidence"] is None  # never a made-up figure
    assert results["tanggal_lahir"]["ocr_confidence"] == 0.95
    assert results["npwp"] == {
        "status": "not_found",
        "review_required": True,
        "reason": "no_matching_label",
        "ocr_confidence": None,
        "confidence": None,
    }
    assert meta["document"]["file_type"] == "png" and meta["document"]["methods"] == {"ocr": 1}
    assert meta["semantic"] == {
        "requested": "auto",
        "status": "unavailable",
        "model": None,
        "reason": "disabled",
    }
    assert meta["coverage"]["complete"] is True
    timings = meta["timings"]
    assert timings["total_ms"] >= timings["ocr_ms"] >= 0 and timings["match_ms"] >= 0


def test_a_caller_supplied_correlation_id_comes_back(client):
    response = post(client, headers={"X-Request-ID": "corr-1234567890"})

    assert response.headers["X-Request-ID"] == "corr-1234567890"
    assert response.json()["request_id"] == "corr-1234567890"


def test_a_complete_answer_is_completed_and_needs_no_review(ocr_settings):
    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    meta = post(client, {"name": "string", "nik": "string"}).json()["meta"]

    assert (meta["status"], meta["review_required"], meta["unresolved_fields"]) == (
        "completed",
        False,
        0,
    )


def test_nothing_found_is_no_match_and_still_a_200(ocr_settings):
    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    response = post(client, {"npwp": "string", "iban": "string"})

    assert response.status_code == 200
    assert response.json()["data"] == {"npwp": None, "iban": None}
    assert response.json()["meta"]["status"] == "no_match"


def test_evidence_levels_choose_how_much_of_the_story_is_told(client):
    minimal = post(client, options={"evidence": "minimal"}).json()["meta"]["field_results"]
    standard = post(client).json()["meta"]["field_results"]
    detailed = post(client, options={"evidence": "detailed"}).json()["meta"]["field_results"]

    assert set(minimal["name"]) == {"status", "review_required"}
    assert "source_text" in standard["name"] and "bounding_box" not in standard["name"]
    assert detailed["name"]["bounding_box"]["x"] > 0
    assert detailed["name"]["evidence_refs"][0]["page"] == 1
    # whatever the level, an unresolved field still says it needs a person
    assert minimal["npwp"] == {
        "status": "not_found",
        "review_required": True,
        "reason": "no_matching_label",
    }


def test_an_ambiguous_field_shows_its_candidates_when_asked(ocr_settings):
    rows = form(("Nama", "ANDI"), ("Name", "BUDI"))
    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(rows)))
    body = post(client, {"name": "string"}, options={"evidence": "detailed"}).json()

    assert body["data"] == {"name": None}
    field = body["meta"]["field_results"]["name"]
    assert (field["status"], field["review_required"]) == ("ambiguous", True)
    assert sorted(c["source_text"] for c in field["candidates"]) == ["ANDI", "BUDI"]
    assert body["meta"]["status"] == "review_required"


def test_nested_objects_and_rows_come_back_in_the_shape_asked_for(ocr_settings):
    rows = [
        [(0.08, "No"), (0.14, "Nama Barang"), (0.50, "Qty")],
        [(0.08, "1"), (0.14, "Kertas A4"), (0.50, "10")],
        [(0.08, "2"), (0.14, "Tinta"), (0.50, "2")],
    ]
    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(rows)))
    body = post(client, {"items": [{"product_name": "string", "quantity": "int"}]}).json()

    assert body["data"] == {
        "items": [
            {"product_name": "Kertas A4", "quantity": 10},
            {"product_name": "Tinta", "quantity": 2},
        ]
    }
    results = body["meta"]["field_results"]
    assert results["items[1].quantity"]["source_text"] == "2"
    assert results["items"]["status"] == "extracted"
    assert body["meta"]["requested_fields"] == 1


def test_a_pdf_with_a_text_layer_is_matched_on_its_real_positions(ocr_settings):
    pdf = samples.digital_pdf(
        ["Nama : ANDI PRATAMA", "Tempat Lahir : Bandung", "Tanggal Lahir : 14 Mei 1990"]
    )
    client = make_ocr_client(ocr_settings, FakeOcrEngine())
    body = post(
        client,
        {"name": "string", "tempat_lahir": "string", "tanggal_lahir": "date"},
        file=pdf,
    ).json()

    assert body["data"] == {
        "name": "ANDI PRATAMA",
        "tempat_lahir": "Bandung",
        "tanggal_lahir": "1990-05-14",
    }
    assert body["meta"]["document"]["methods"] == {"native": 1}
    assert body["meta"]["field_results"]["name"]["ocr_confidence"] is None


# --- refusals ---------------------------------------------------------------------------------


def test_a_request_without_a_key_is_refused_before_anything_is_read(ocr_settings):
    engine = FakeOcrEngine(reader_for(PERSON))
    client = make_ocr_client(ocr_settings, engine)
    client.headers.pop("X-API-Key")

    assert post(client).status_code == 401
    assert engine.reads == []


@pytest.mark.parametrize(
    ("schema", "reason", "path"),
    [
        ("not json", "not_json", ""),
        ({"a": "uuid"}, "unsupported_type", "a"),
        ({"a": {"type": "string", "$ref": "x"}}, "unsupported_keyword", "a"),
        ({"a": [["string"]]}, "nested_array", "a[]"),
    ],
)
def test_an_invalid_schema_is_refused_with_where_and_why_and_never_read_back(
    client, schema, reason, path
):
    response = post(client, schema)
    body = response.json()

    assert response.status_code == 422
    assert body["error"]["code"] == "invalid_schema"
    assert body["error"]["details"] == {"reason": reason, "path": path}
    assert "uuid" not in response.text and "$ref" not in response.text


def test_an_invalid_schema_costs_no_reading(ocr_settings):
    engine = FakeOcrEngine(reader_for(PERSON))
    client = make_ocr_client(ocr_settings, engine)

    assert post(client, {"a": "uuid"}).status_code == 422
    assert engine.reads == []


def test_schema_limits_follow_the_servers_configuration(ocr_settings):
    tight = ocr_settings.model_copy(update={"ocr_schema_max_fields": 2})
    client = make_ocr_client(tight, FakeOcrEngine(reader_for(PERSON)))
    response = post(client, {"a": "string", "b": "string", "c": "string"})

    assert response.status_code == 422
    assert response.json()["error"]["details"]["reason"] == "too_many_fields"


@pytest.mark.parametrize("options", ["nope", {"evidence": "everything"}, {"surprise": 1}])
def test_unknown_or_malformed_options_are_refused(client, options):
    response = post(client, options=options)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_options"


def test_a_form_field_the_contract_does_not_have_is_refused(client):
    response = post(client, data={"template": "ktp"})

    assert response.status_code == 422


def test_semantic_required_without_the_model_is_a_503_that_says_why(ocr_settings):
    engine = FakeOcrEngine(reader_for(PERSON))
    client = make_ocr_client(ocr_settings, engine)
    response = post(client, options={"semantic": "required"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ocr_semantic_unavailable"
    assert response.json()["error"]["details"]["reason"] == "disabled"
    assert engine.reads == []


def test_a_derivation_that_needs_a_date_nobody_gave_is_refused(client):
    schema = {
        "tanggal_lahir": "date",
        "umur": {"type": "int", "derive": {"operation": "age_in_years", "from": "tanggal_lahir"}},
    }
    response = post(client, schema)

    assert response.status_code == 422
    assert response.json()["error"]["details"]["reason"] == "reference_date_required"
    assert (
        post(client, schema, options={"reference_date": "2026-11-19"}).json()["data"]["umur"] == 36
    )


def test_ocr_disabled_refuses_the_route_like_the_others(ocr_settings):
    off = ocr_settings.model_copy(update={"ocr_enabled": False})
    client = make_ocr_client(off, FakeOcrEngine(reader_for(PERSON)))

    assert post(client).status_code == 503
    assert post(client).json()["error"]["code"] == "ocr_disabled"


def test_more_text_than_the_matcher_takes_is_refused_not_cut(ocr_settings):
    small = ocr_settings.model_copy(update={"ocr_extract_max_chars": 20})
    client = make_ocr_client(small, FakeOcrEngine(reader_for(PERSON)))
    response = post(client)

    assert response.status_code == 413
    assert response.json()["error"]["details"]["limit"] == "extract_chars"


def test_an_answer_larger_than_the_output_limit_is_refused(ocr_settings):
    small = ocr_settings.model_copy(update={"ocr_extract_max_output_bytes": 300})
    client = make_ocr_client(small, FakeOcrEngine(reader_for(PERSON)))
    response = post(client)

    assert response.status_code == 413
    assert response.json()["error"]["details"]["limit"] == "extract_output_bytes"


def test_a_full_matching_queue_is_a_503_with_retry_after(ocr_settings, monkeypatch):
    import threading

    from app.services.ocr.fields import engine as module

    entered, release = threading.Event(), threading.Event()
    original = module.FieldEngine.run

    def slow(self, *args, **kwargs):
        entered.set()
        release.wait(10)

        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.FieldEngine, "run", slow)
    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    one_slot_no_queue = OcrGate(max_concurrent=1, max_queued=0, queue_timeout=7)
    client.app.dependency_overrides[get_extract_gate] = lambda: one_slot_no_queue

    first: list = []
    worker = threading.Thread(target=lambda: first.append(post(client)))
    worker.start()
    try:
        assert entered.wait(10)  # the first request is inside the matching stage, holding the slot
        second = post(client)
    finally:
        release.set()
        worker.join(10)

    assert second.status_code == 503
    assert second.json()["error"]["code"] == "busy"
    assert second.headers["Retry-After"] == "7"
    assert first[0].status_code == 200  # and the one that held the slot is not hurt by it


# --- nothing is remembered --------------------------------------------------------------------


def test_one_request_leaves_nothing_for_the_next_whoever_asks(ocr_settings):
    first = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    assert post(first).json()["data"]["name"] == "ANDI PRATAMA"

    # the very same process, another document that does not contain the name at all
    other = [[(0.08, "Pekerjaan :"), (0.34, "Guru")]]
    first.app.dependency_overrides.clear()
    second = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(other)))
    body = post(second, {"name": "string", "pekerjaan": "string"}).json()

    assert body["data"] == {"name": None, "pekerjaan": "Guru"}
    assert "ANDI" not in json.dumps(body)


def test_the_log_line_has_counts_and_no_content(ocr_settings, caplog):
    import logging

    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    with caplog.at_level(logging.INFO, logger="app.api.routes.ocr_fields"):
        post(client)

    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "ocr.extract_fields" in text and "extracted=4" in text
    for secret in ("ANDI", "PRATAMA", "0012345678901234", "JAKARTA", "tempat_lahir", API_KEY):
        assert secret not in text


# --- what it accepts --------------------------------------------------------------------------


def test_capabilities_list_the_vocabulary_and_limits_from_configuration(client):
    body = client.get(URL + "/capabilities").json()

    assert "decimal" in body["types"] and "int" in body["types"]
    assert {"aliases", "derive", "pattern"} <= set(body["keywords"])
    assert "age_in_years" in body["derive_operations"]
    assert body["limits"]["fields"] == 200
    assert body["semantic"]["status"] == "unavailable"


def test_the_scorer_dependency_is_overridable_so_a_provisioned_model_can_be_swapped_in(
    ocr_settings,
):
    class Scorer:
        name = "stub"

        def embed(self, texts):
            import numpy as np

            return np.ones((len(texts), 2), dtype=np.float32) / 2**0.5

    client = make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(PERSON)))
    client.app.dependency_overrides[get_semantic_scorer] = lambda: Scorer()
    meta = post(client).json()["meta"]

    assert meta["semantic"] == {
        "requested": "auto",
        "status": "used",
        "model": "stub",
        "reason": None,
    }


# --- reading a critical value again, over HTTP ------------------------------------------------


class ReadingsEngine(FakeOcrEngine):
    """Reads the page one way, and a single value read again (psm 7) by language model."""

    def __init__(self, page_reader, answers):
        super().__init__(page_reader)
        self.answers = answers
        self.crops: list[tuple] = []

    def recognize(self, image, languages, deadline, *, psm=3):
        if psm != 7:
            return super().recognize(image, languages, deadline, psm=psm)

        self.crops.append((languages, image.shape))
        text = self.answers(languages, len(self.crops))
        if not text:
            return []
        height, width = image.shape

        return [RawWord(text, 0.9, 10, 10, width - 20, height - 20, (1, 1, 1))]


def unsure_reader(rows, text, confidence):
    """`reader_for`, with one word read at a confidence of its own."""
    base = reader_for(rows)

    def read(image):
        return [
            RawWord(w.text, confidence if w.text == text else w.confidence, w.left, w.top,
                    w.width, w.height, w.group)
            for w in base(image)
        ]  # fmt: skip

    return read


LETTER = form(("Nomor Surat", "045/SK/111/2026"))


def test_readings_that_disagree_hold_a_value_back_and_the_response_says_what_each_saw(
    ocr_settings,
):
    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78),
        lambda languages, n: "045/SK/III/2026" if languages == ("eng",) else "045/SK/111/2026",
    )
    client = make_ocr_client(ocr_settings, engine)
    body = post(client, {"nomor_surat": "string"}, options={"evidence": "detailed"}).json()
    field = body["meta"]["field_results"]["nomor_surat"]

    assert body["data"] == {"nomor_surat": None}
    assert (field["status"], field["reason"]) == ("low_confidence", "readings_disagree")
    seen = sorted(c["value"] for c in field["candidates"] if c["reason"] == "reread")
    assert seen == ["045/SK/111/2026", "045/SK/III/2026"]
    assert body["meta"]["verification"] == {
        "rereads": 2, "verified": 0, "disagreed": 1, "inconclusive": 0,
    }  # fmt: skip
    assert [c[0] for c in engine.crops] == [("ind",), ("eng",)]
    # one value, as a small picture of its own - not the page - once per model
    assert all(shape[0] < 200 and shape[1] < 600 for _, shape in engine.crops)
    assert 3 in engine.psms and len(engine.crops) == 2
    assert body["meta"]["status"] == "review_required"


def test_readings_that_agree_let_a_less_than_certain_value_through_and_say_so(ocr_settings):
    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78), lambda languages, n: "045/SK/111/2026"
    )
    client = make_ocr_client(ocr_settings, engine)
    body = post(client, {"nomor_surat": "string"}).json()

    assert body["data"] == {"nomor_surat": "045/SK/111/2026"}
    assert "verified_by_reread" in body["meta"]["field_results"]["nomor_surat"]["normalization"]
    assert body["meta"]["verification"]["verified"] == 1


def test_a_value_read_with_confidence_is_never_read_again(client):
    response = post(client)

    assert response.json()["meta"]["verification"] == {
        "rereads": 0, "verified": 0, "disagreed": 0, "inconclusive": 0,
    }  # fmt: skip


def test_verification_can_be_switched_off_and_then_the_first_reading_decides(ocr_settings):
    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78), lambda languages, n: "045/SK/III/2026"
    )
    off = ocr_settings.model_copy(update={"ocr_verify_retry": False})
    body = post(make_ocr_client(off, engine), {"nomor_surat": "string"}).json()

    assert body["data"] == {"nomor_surat": "045/SK/111/2026"}
    assert engine.crops == []


def test_a_scanned_pdf_page_is_rendered_again_to_read_a_value_on_it(ocr_settings):
    page = samples.render_text(["x"], size=(1700, 2200))
    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78),
        lambda languages, n: "045/SK/III/2026" if languages == ("eng",) else "045/SK/111/2026",
    )
    body = post(
        make_ocr_client(ocr_settings, engine), {"nomor_surat": "string"},
        file=samples.scanned_pdf(page),
    ).json()  # fmt: skip

    assert body["meta"]["field_results"]["nomor_surat"]["reason"] == "readings_disagree"
    assert body["meta"]["document"]["methods"] == {"ocr": 1}


def test_the_re_reads_a_request_may_cause_are_capped_by_configuration(ocr_settings):
    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78), lambda languages, n: "045/SK/111/2026"
    )
    capped = ocr_settings.model_copy(update={"ocr_verify_max_rereads": 1})
    body = post(make_ocr_client(capped, engine), {"nomor_surat": "string"}).json()

    assert len(engine.crops) == 1
    assert body["meta"]["verification"]["rereads"] == 1


def test_the_working_directory_is_gone_after_a_request_that_read_values_again(ocr_settings):
    from pathlib import Path

    engine = ReadingsEngine(
        unsure_reader(LETTER, "045/SK/111/2026", 0.78), lambda languages, n: "045/SK/111/2026"
    )
    post(make_ocr_client(ocr_settings, engine), {"nomor_surat": "string"})

    assert list(Path(ocr_settings.ocr_temp_dir).iterdir()) == []
