"""`POST /api/v1/ocr/extract`: what the contract promises, with an engine whose answers are known.

The engine is `FakeOcrEngine` (see `tests/ocr_fixtures.py`) and its answers are worked out by hand
there. PDFium, Pillow and OpenCV are real, and so is every PDF and PNG: built by
`tests/ocr_samples.py` to hold exactly what each test says.
"""

from __future__ import annotations

import json
import os
import re
import stat

import numpy as np
import pytest

from app.api.deps import get_ocr_engine
from app.core.errors import ClientDisconnectedError
from app.services.ocr.types import RawWord, RotationEstimate
from tests import ocr_samples as samples
from tests.conftest import API_KEY
from tests.ocr_fixtures import EXTRACT, FakeOcrEngine, make_ocr_client, post_document
from tests.ocr_samples import PdfPage

FAKTUR = samples.png(samples.render_text(["Faktur INV/2026/001", "Total"]))
NATIVE_LINES = ["Nomor: INV/2026/001", "Total Rp 1.250.000,00 (lunas)"]
NATIVE_PDF = samples.digital_pdf(NATIVE_LINES)
SCAN = samples.render_text(["Faktur INV/2026/001", "Total"], size=(1700, 2200), font_px=52)


def error_of(response) -> dict:
    return response.json()["error"]


# -- the answer ----------------------------------------------------------------------------------


def test_a_png_is_one_page_with_its_lines_and_the_engines_own_figures(ocr_client, ocr_engine):
    response = post_document(ocr_client, FAKTUR, "faktur.png", "image/png")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert re.fullmatch(r"[0-9a-f]{32}", body["request_id"])
    assert response.headers["x-request-id"] == body["request_id"]

    (page,) = body["data"]
    assert page["page"] == 1 and page["method"] == "ocr" and page["status"] == "completed"
    assert page["text"] == "Faktur INV/2026/001\nTotal"
    assert page["confidence"] == pytest.approx(0.8)  # (0.90 + 0.80 + 0.70) / 3
    assert page["warnings"] == [] and page["rotation_applied"] == 0

    first, second = page["lines"]
    assert first["index"] == 0 and first["text"] == "Faktur INV/2026/001"
    assert first["confidence"] == pytest.approx(0.85)  # (0.90 + 0.80) / 2
    assert first["bounding_box"] == pytest.approx(
        {"x": 0.1, "y": 0.1, "width": 0.55, "height": 0.05}
    )
    assert second["index"] == 1 and second["text"] == "Total"
    assert second["confidence"] == pytest.approx(0.7)
    assert "words" not in first  # `detail=line` does not carry them


def test_the_meta_says_what_was_run_and_with_what(ocr_client, ocr_engine):
    meta = post_document(ocr_client, FAKTUR).json()["meta"]

    assert meta["schema_version"] == "1.0"
    assert (meta["file_type"], meta["total_pages"], meta["processed_pages"]) == ("png", 1, 1)
    assert (meta["page_from"], meta["page_to"]) == (1, 1)
    assert meta["languages"] == ["ind", "eng"]
    assert (meta["detail"], meta["mode"], meta["status"]) == ("line", "auto", "completed")
    assert (meta["engine"], meta["engine_version"]) == ("fake-ocr", "0.0-test")
    assert isinstance(meta["processing_time_ms"], int) and meta["processing_time_ms"] >= 0


def test_word_detail_carries_each_word_with_its_figure_and_box(ocr_client):
    page = post_document(ocr_client, FAKTUR, detail="word").json()["data"][0]

    words = page["lines"][0]["words"]
    assert [w["text"] for w in words] == ["Faktur", "INV/2026/001"]
    assert [w["index"] for w in words] == [0, 1]
    assert [w["confidence"] for w in words] == [0.9, 0.8]
    assert words[0]["bounding_box"] == pytest.approx(
        {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.05}
    )
    assert words[1]["bounding_box"] == pytest.approx(
        {"x": 0.35, "y": 0.1, "width": 0.3, "height": 0.05}
    )


def test_page_detail_is_the_text_alone(ocr_client):
    page = post_document(ocr_client, FAKTUR, detail="page").json()["data"][0]

    assert page["text"] == "Faktur INV/2026/001\nTotal" and page["lines"] == []


def test_an_empty_document_is_an_answer_not_an_error(ocr_client):
    blank = samples.png(samples.render_text([]))

    response = post_document(ocr_client, blank)

    assert response.status_code == 200
    (page,) = response.json()["data"]
    assert page["text"] == "" and page["lines"] == [] and page["confidence"] is None
    assert page["status"] == "no_text"
    assert response.json()["meta"]["status"] == "no_text"


def test_what_the_engine_did_not_read_is_not_made_up(ocr_settings):
    engine = FakeOcrEngine(lambda image: [])

    with make_ocr_client(ocr_settings, engine) as client:
        page = post_document(client, FAKTUR).json()["data"][0]

    assert page["text"] == "" and page["lines"] == [] and page["status"] == "no_text"


def test_a_figure_that_is_missing_stays_missing_and_is_never_counted_as_one_or_zero(ocr_settings):
    def reader(image):
        return [
            RawWord("Satu", 0.9, 10, 10, 50, 20, (1, 1, 1)),
            RawWord("Dua", None, 70, 10, 50, 20, (1, 1, 1)),
            RawWord("Tiga", None, 10, 50, 50, 20, (1, 1, 2)),
        ]

    with make_ocr_client(ocr_settings, FakeOcrEngine(reader)) as client:
        page = post_document(client, FAKTUR, detail="word").json()["data"][0]

    first, second = page["lines"]
    assert first["confidence"] == 0.9  # the one figure there is, not (0.9 + 0) / 2
    assert second["confidence"] is None  # no figure at all
    assert page["confidence"] == 0.9
    assert first["words"][1]["confidence"] is None


def test_an_engine_figure_that_is_not_a_number_never_reaches_the_json(ocr_settings):
    def reader(image):
        return [
            RawWord("Satu", float("nan"), 10, 10, 50, 20, (1, 1, 1)),
            RawWord("Dua", float("inf"), 70, 10, 50, 20, (1, 1, 1)),
        ]

    with make_ocr_client(ocr_settings, FakeOcrEngine(reader)) as client:
        response = post_document(client, FAKTUR, detail="word")

    assert response.status_code == 200
    assert not re.search(r"\b(NaN|Infinity)\b", response.text)
    assert json.loads(response.text)["data"][0]["confidence"] is None


def test_the_callers_request_id_is_kept_when_sane_and_replaced_when_not(ocr_client):
    files = {"file": ("a.png", FAKTUR, "image/png")}

    kept = ocr_client.post(EXTRACT, files=files, headers={"X-Request-ID": "trace-0001.abc"})
    junk = ocr_client.post(EXTRACT, files=files, headers={"X-Request-ID": "no good\nheader"})

    assert kept.json()["request_id"] == "trace-0001.abc"
    assert kept.headers["x-request-id"] == "trace-0001.abc"
    assert re.fullmatch(r"[0-9a-f]{32}", junk.json()["request_id"])


# An answer that is an error is the one a caller most needs to match with a log line - and it
# was the one without the id: the header was set on a response object that an exception throws
# away. Measured: a 422 sent with `X-Request-ID: corr-12345678` came back with no such header,
# while the log said `request_id=corr-12345678`.

BAD_DOCUMENT = {"file": ("a.png", b"not a document at all", "image/png")}


def test_a_refusal_carries_the_request_id_the_log_line_has(ocr_client, caplog):
    with caplog.at_level("INFO", logger="app.api.routes.ocr"):
        refused = ocr_client.post(
            EXTRACT, files=BAD_DOCUMENT, headers={"X-Request-ID": "corr-12345678"}
        )

    assert refused.status_code == 422
    assert refused.headers["x-request-id"] == "corr-12345678"
    assert "request_id=corr-12345678" in caplog.text


def test_a_refusal_with_no_id_from_the_caller_carries_the_one_this_service_made(
    ocr_client, caplog
):
    with caplog.at_level("INFO", logger="app.api.routes.ocr"):
        refused = ocr_client.post(EXTRACT, files=BAD_DOCUMENT)

    made = refused.headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", made)
    assert f"request_id={made}" in caplog.text


@pytest.mark.parametrize(
    ("headers", "data", "status"),
    [
        ({"X-API-Key": "not-the-key"}, {}, 401),  # refused by the guard, before the route
        ({}, {"detail": "everything"}, 422),  # refused by the form's own validation
        ({}, {"languages": "xyz"}, 422),  # refused by the route, before the document
    ],
    ids=["unknown-key", "invalid-form", "unknown-language"],
)
def test_every_kind_of_refusal_carries_a_request_id(ocr_client, headers, data, status):
    refused = ocr_client.post(
        EXTRACT,
        files={"file": ("a.png", FAKTUR, "image/png")},
        data=data,
        headers={"X-Request-ID": "corr-87654321", **headers},
    )

    assert refused.status_code == status
    assert refused.headers["x-request-id"] == "corr-87654321"


def test_a_request_id_that_is_not_sane_is_never_echoed_back(ocr_client):
    refused = ocr_client.post(EXTRACT, files=BAD_DOCUMENT, headers={"X-Request-ID": "a b c"})

    assert re.fullmatch(r"[0-9a-f]{32}", refused.headers["x-request-id"])


def test_field_extraction_refusals_carry_the_request_id_by_the_same_means(ocr_client):
    """Not a line in that route: every answer under /ocr/ gets its id in one place."""
    refused = ocr_client.post(
        "/api/v1/ocr/extract-fields",
        files=BAD_DOCUMENT,
        data={"schema": "this is not json"},
        headers={"X-Request-ID": "corr-fields-01"},
    )

    assert refused.status_code == 422
    assert refused.headers["x-request-id"] == "corr-fields-01"


def test_a_route_that_is_not_ocr_is_given_no_request_id(ocr_client):
    assert "x-request-id" not in ocr_client.get("/api/v1/health").headers


# -- languages -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asked", "reads_as"),
    [
        (None, ("ind", "eng")),  # the configured default
        ("eng", ("eng",)),
        ("ind+eng", ("ind", "eng")),
        (" ENG , ind ", ("eng", "ind")),
        ("eng,eng,ind", ("eng", "ind")),  # said twice, read once
    ],
)
def test_languages_are_normalised_and_handed_to_the_engine(ocr_client, ocr_engine, asked, reads_as):
    form = {"languages": asked} if asked else {}

    response = post_document(ocr_client, FAKTUR, **form)

    assert response.status_code == 200
    assert ocr_engine.reads[0][0] == reads_as
    assert response.json()["meta"]["languages"] == list(reads_as)


@pytest.mark.parametrize("asked", ["deu", "fra,eng", "ind; touch /tmp/x", "../../etc", "eng ind"])
def test_a_language_outside_the_allow_list_is_refused_before_any_work(
    ocr_client, ocr_engine, asked
):
    response = post_document(ocr_client, FAKTUR, languages=asked)

    assert response.status_code == 422
    assert error_of(response)["code"] == "language_not_supported"
    assert ocr_engine.reads == []


def test_too_many_languages_is_a_bad_request(ocr_client):
    response = post_document(ocr_client, FAKTUR, languages="ind,eng,deu,fra,spa")

    assert response.status_code == 422


def test_an_allowed_language_whose_data_is_not_installed_is_a_503_that_names_it(
    ocr_settings,
):
    engine = FakeOcrEngine(installed=("eng", "osd"))  # no Indonesian

    with make_ocr_client(ocr_settings, engine) as client:
        response = post_document(client, FAKTUR)

    assert response.status_code == 503
    assert error_of(response)["code"] == "ocr_language_data_missing"
    assert error_of(response)["details"]["languages"] == ["ind"]
    assert engine.reads == []


# -- parameters ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "form",
    [
        {"mode": "everything"},
        {"detail": "paragraph"},
        {"page_from": "0"},
        {"page_to": "-1"},
        {"page_from": "abc"},
        {"surprise": "yes"},  # an unknown field is told, not ignored
    ],
)
def test_a_parameter_outside_its_contract_is_a_422(ocr_client, ocr_engine, form):
    response = post_document(ocr_client, FAKTUR, **form)

    assert response.status_code == 422
    assert ocr_engine.reads == []


def test_a_request_without_a_file_is_a_422(ocr_client):
    assert ocr_client.post(EXTRACT, data={"detail": "line"}).status_code == 422


def test_a_page_range_that_runs_backwards_is_refused(ocr_client):
    response = post_document(ocr_client, NATIVE_PDF, page_from="2", page_to="1")

    assert response.status_code == 422 and error_of(response)["code"] == "invalid_request"


# -- who may ask ---------------------------------------------------------------------------------


def test_no_key_and_a_wrong_key_are_both_refused(ocr_settings, ocr_engine):
    with make_ocr_client(ocr_settings, ocr_engine) as client:
        files = {"file": ("a.png", FAKTUR, "image/png")}

        missing = client.post(EXTRACT, files=files, headers={"X-API-Key": ""})
        wrong = client.post(EXTRACT, files=files, headers={"X-API-Key": "nope"})

    assert (missing.status_code, wrong.status_code) == (401, 401)
    assert ocr_engine.reads == []


def test_a_workspace_has_its_own_allowance_inside_the_one_key(ocr_settings, ocr_engine):
    from app.api.deps import limiter_for

    limiter_for.cache_clear()
    limited = ocr_settings.model_copy(update={"rate_limit_per_minute": 1})

    with make_ocr_client(limited, ocr_engine) as client:

        def ask(tenant: str) -> int:
            return client.post(
                EXTRACT,
                files={"file": ("a.png", FAKTUR, "image/png")},
                headers={"X-API-Key": API_KEY, "X-Tenant": tenant},
            ).status_code

        assert (ask("acme"), ask("acme"), ask("globex")) == (200, 429, 200)

    limiter_for.cache_clear()


def test_a_disabled_ocr_refuses_before_its_engine_is_so_much_as_built(ocr_settings):
    def must_not_build():
        raise AssertionError("the engine was built for a feature that is off")

    off = ocr_settings.model_copy(update={"ocr_enabled": False})
    with make_ocr_client(off, FakeOcrEngine()) as client:
        client.app.dependency_overrides[get_ocr_engine] = must_not_build
        response = post_document(client, FAKTUR)

    assert response.status_code == 503 and error_of(response)["code"] == "ocr_disabled"


# -- what a file is ------------------------------------------------------------------------------


def test_the_bytes_decide_what_a_file_is_not_its_name_or_its_declared_type(ocr_client):
    as_png = post_document(ocr_client, FAKTUR, "statement.pdf", "application/pdf")
    as_pdf = post_document(ocr_client, NATIVE_PDF, "photo.png", "image/png")

    assert as_png.json()["meta"]["file_type"] == "png"
    assert as_pdf.json()["meta"]["file_type"] == "pdf"


@pytest.mark.parametrize(
    ("data", "status", "code"),
    [
        (b"", 422, "invalid_upload"),
        (b"just some text, not a document", 422, "invalid_upload"),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 64, 415, "unsupported_media_type"),  # a JPEG
        (b"GIF89a" + b"\x00" * 64, 415, "unsupported_media_type"),
        (samples.PNG_SIGNATURE_FOR_TESTS + b"junk", 422, "document_decode_failed"),
        (FAKTUR[:300], 422, "document_decode_failed"),  # a PNG cut short
        (b"%PDF-1.4\nnot really a pdf\n", 422, "document_decode_failed"),
        (NATIVE_PDF[:80], 422, "document_decode_failed"),  # a PDF cut short
        (samples.PASSWORD_PROTECTED_PDF, 422, "pdf_password_protected"),
    ],
)
def test_a_file_that_cannot_be_read_is_refused_in_a_way_that_says_why(
    ocr_client, ocr_engine, data, status, code
):
    response = post_document(ocr_client, data)

    assert response.status_code == status
    assert error_of(response)["code"] == code
    assert ocr_engine.reads == []


def test_a_declared_type_that_is_not_png_or_pdf_is_refused_without_reading_the_file(
    ocr_client, ocr_engine
):
    response = post_document(ocr_client, FAKTUR, "a.png", "image/jpeg")

    assert response.status_code == 415 and ocr_engine.reads == []


# -- limits --------------------------------------------------------------------------------------


def limited(ocr_settings, **limits):
    return ocr_settings.model_copy(update=limits)


def test_an_upload_over_the_byte_limit_is_refused_as_it_is_copied(ocr_settings, ocr_engine):
    with make_ocr_client(limited(ocr_settings, ocr_max_upload_bytes=1000), ocr_engine) as client:
        response = post_document(client, FAKTUR)

    assert response.status_code == 413
    assert error_of(response)["details"] == {"limit": "upload_bytes", "max": 1000}
    assert ocr_engine.reads == []


def test_an_image_declaring_too_many_pixels_is_refused_with_the_figures(ocr_settings, ocr_engine):
    with make_ocr_client(
        limited(ocr_settings, ocr_max_image_pixels=1_000_000), ocr_engine
    ) as client:
        response = post_document(client, FAKTUR)  # 1600 x 900 = 1.44 MP

    assert response.status_code == 413
    assert error_of(response)["details"] == {
        "limit": "image_pixels",
        "width": 1600,
        "height": 900,
        "max": 1_000_000,
    }


def test_more_pages_than_one_request_may_read_is_refused_and_a_range_gets_around_it(
    ocr_settings, ocr_engine
):
    five = samples.digital_pdf(
        *[[f"Halaman nomor {n} dengan teks yang cukup panjang"] for n in range(1, 6)]
    )

    with make_ocr_client(limited(ocr_settings, ocr_max_pdf_pages=3), ocr_engine) as client:
        refused = post_document(client, five)
        allowed = post_document(client, five, page_from="2", page_to="4")

    assert refused.status_code == 413
    assert error_of(refused)["details"] == {"limit": "pdf_pages", "max": 3}
    assert allowed.status_code == 200
    assert [p["page"] for p in allowed.json()["data"]] == [2, 3, 4]  # numbered as in the document
    meta = allowed.json()["meta"]
    assert (meta["total_pages"], meta["processed_pages"], meta["page_from"], meta["page_to"]) == (
        5,
        3,
        2,
        4,
    )


def test_a_page_that_would_render_too_large_is_refused_and_never_rendered_smaller(
    ocr_settings, ocr_engine
):
    with make_ocr_client(
        limited(ocr_settings, ocr_max_rendered_page_pixels=1_000_000), ocr_engine
    ) as client:
        scan = post_document(client, samples.scanned_pdf(SCAN))  # 8.4 MP at 300 dpi
        text = post_document(client, NATIVE_PDF)  # a text layer is not rendered at all

    assert scan.status_code == 413
    assert error_of(scan)["details"]["limit"] == "rendered_pixels"
    assert ocr_engine.reads == []
    assert text.status_code == 200


def test_the_pixels_of_all_the_pages_together_are_limited_too(ocr_settings, ocr_engine):
    two = samples.scanned_pdf(SCAN, SCAN)
    settings = limited(
        ocr_settings, ocr_max_cumulative_rendered_pixels=10_000_000
    )  # one page is 8.4 MP

    with make_ocr_client(settings, ocr_engine) as client:
        response = post_document(client, two)

    assert response.status_code == 413
    assert error_of(response)["details"]["limit"] == "cumulative_rendered_pixels"
    assert len(ocr_engine.reads) == 1  # the first page was read; the second was refused unrendered


def test_an_answer_larger_than_the_limit_is_an_error_not_a_cut_down_answer(
    ocr_settings, ocr_engine
):
    with make_ocr_client(limited(ocr_settings, ocr_max_response_bytes=400), ocr_engine) as client:
        response = post_document(client, FAKTUR, detail="word")

    assert response.status_code == 413
    assert error_of(response)["details"] == {"limit": "response_bytes", "max": 400}


def test_the_answer_limit_is_in_bytes_as_its_name_says_not_in_characters(
    ocr_settings, ocr_engine
):
    """The limit was compared with the length of a string. Text outside ASCII is two to four
    bytes a character on the wire: measured, a 3000-"byte" limit let 4531 bytes through."""
    accented = samples.digital_pdf(["\xe9\xe8\xea\xeb " * 12] * 20)  # 960 two-byte characters

    with make_ocr_client(ocr_settings, ocr_engine) as client:
        free = post_document(client, accented, detail="page", mode="native")
    characters, on_the_wire = len(free.text), len(free.content)
    assert free.status_code == 200 and on_the_wire > characters + 500

    between = (characters + on_the_wire) // 2  # more than its characters, fewer than its bytes
    with make_ocr_client(limited(ocr_settings, ocr_max_response_bytes=between), ocr_engine) as c:
        refused = post_document(c, accented, detail="page", mode="native")
    with make_ocr_client(
        limited(ocr_settings, ocr_max_response_bytes=on_the_wire + 16), ocr_engine
    ) as c:
        allowed = post_document(c, accented, detail="page", mode="native")

    assert refused.status_code == 413
    assert error_of(refused)["details"] == {"limit": "response_bytes", "max": between}
    assert allowed.status_code == 200
    assert len(allowed.content) <= on_the_wire + 16  # what was measured is what was sent
    assert allowed.headers["content-type"] == "application/json"
    assert allowed.headers["x-request-id"] == allowed.json()["request_id"]


# -- reading a PDF -------------------------------------------------------------------------------


def test_a_page_with_a_real_text_layer_is_never_run_through_the_engine(ocr_client, ocr_engine):
    response = post_document(ocr_client, NATIVE_PDF)

    (page,) = response.json()["data"]
    assert page["method"] == "native" and page["status"] == "completed"
    assert page["text"] == "\n".join(NATIVE_LINES)
    assert page["confidence"] is None  # a text layer has no such figure - and is not 1.0
    assert all(line["confidence"] is None for line in page["lines"])
    assert ocr_engine.reads == [] and ocr_engine.rotation_checks == 0


def test_native_text_has_positions_in_the_page_as_displayed(ocr_client):
    page = post_document(ocr_client, NATIVE_PDF, detail="word").json()["data"][0]

    first = page["lines"][0]["bounding_box"]
    assert first["x"] == pytest.approx(72 / 612, abs=0.004)
    assert first["y"] == pytest.approx((792 - 710) / 792, abs=0.012)
    assert [w["text"] for w in page["lines"][0]["words"]] == ["Nomor:", "INV/2026/001"]


def test_a_scanned_page_is_rendered_at_the_configured_resolution_and_read(ocr_client, ocr_engine):
    response = post_document(ocr_client, samples.scanned_pdf(SCAN))

    (page,) = response.json()["data"]
    assert page["method"] == "ocr" and page["text"] == "Faktur INV/2026/001\nTotal"
    # 792 x 612 pt at 300 dpi is 3300 x 2550; the library rounds up in floating point, so it may
    # be a pixel more - which matters to nobody, and is the same figure the limits are checked on.
    assert ocr_engine.reads[0][1] == pytest.approx((3300, 2550), abs=1)


def test_native_mode_does_not_quietly_become_ocr_when_there_is_no_text_layer(
    ocr_client, ocr_engine
):
    response = post_document(ocr_client, samples.scanned_pdf(SCAN), mode="native")

    (page,) = response.json()["data"]
    assert page["method"] == "native" and page["status"] == "no_text" and page["text"] == ""
    assert any("no text layer" in warning for warning in page["warnings"])
    assert ocr_engine.reads == []


def test_ocr_mode_reads_the_picture_even_when_the_page_has_a_text_layer(ocr_client, ocr_engine):
    page = post_document(ocr_client, NATIVE_PDF, mode="ocr").json()["data"][0]

    assert page["method"] == "ocr" and page["text"] == "Faktur INV/2026/001\nTotal"
    assert len(ocr_engine.reads) == 1


@pytest.mark.parametrize("mode", ["native"])
def test_native_mode_is_for_pdf_only(ocr_client, mode):
    response = post_document(ocr_client, FAKTUR, mode=mode)

    assert response.status_code == 422 and error_of(response)["details"]["field"] == "mode"


def test_a_document_of_text_and_scans_is_read_page_by_page_in_order(ocr_client, ocr_engine):
    data = samples.build_pdf(
        [
            PdfPage(text=NATIVE_LINES),
            PdfPage(image=SCAN),
            PdfPage(text=["Halaman ketiga dengan teks digital yang cukup"]),
        ]
    )

    pages = post_document(ocr_client, data).json()["data"]

    assert [(p["page"], p["method"]) for p in pages] == [(1, "native"), (2, "ocr"), (3, "native")]
    assert len(ocr_engine.reads) == 1  # only the scan was read


def test_one_character_is_not_a_text_layer(ocr_client, ocr_engine):
    """A page number on a scan is text, and the page is still a picture."""
    data = samples.build_pdf([PdfPage(text=["No. 12"], image=SCAN)])

    (page,) = post_document(ocr_client, data).json()["data"]

    assert page["method"] == "ocr"
    assert any("5 visible characters" in warning for warning in page["warnings"])


def test_a_page_with_nothing_on_it_is_read_and_comes_back_empty(ocr_client, ocr_engine):
    (page,) = post_document(ocr_client, samples.build_pdf([PdfPage()])).json()["data"]

    assert page["status"] == "no_text" and page["text"] == "" and page["lines"] == []
    assert len(ocr_engine.reads) == 1  # it had to be looked at to know


def test_a_page_turned_by_the_pdf_is_read_as_displayed(ocr_client, ocr_engine):
    data = samples.build_pdf([PdfPage(image=SCAN, rotate=90)])

    post_document(ocr_client, data)

    # Displayed landscape - 792 pt wide, 612 tall - so wider than tall.
    assert ocr_engine.reads[0][1] == pytest.approx((2550, 3300), abs=1)


@pytest.mark.parametrize("size", [(1, 2000), (2000, 1), (5, 9000)])
def test_a_picture_that_is_all_length_is_a_page_with_no_text_not_a_500(ocr_client, size):
    """A 101-byte PNG one pixel wide used to take the request down with OpenCV's assertion."""
    strip = np.full(size[::-1], 255, np.uint8)

    response = post_document(ocr_client, samples.png(strip), "strip.png", "image/png")

    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["status"] == "no_text"


# -- text inside pictures on a page that also has text ------------------------------------------


def hybrid_pdf(picture) -> bytes:
    return samples.build_pdf(
        [PdfPage(text=NATIVE_LINES, image=picture, image_box=(72, 200, 400, 225))]
    )


def test_pictures_on_a_text_page_are_read_without_reading_the_text_twice(ocr_client, ocr_engine):
    picture = samples.render_text(["Faktur INV/2026/001", "Total"], size=(1600, 900))

    (page,) = post_document(ocr_client, hybrid_pdf(picture), detail="word").json()["data"]

    assert page["method"] == "hybrid"
    texts = [line["text"] for line in page["lines"]]
    assert sorted(texts) == sorted([*NATIVE_LINES, "Faktur INV/2026/001", "Total"])
    assert len(texts) == len(set(texts))  # nothing said twice
    ys = [line["bounding_box"]["y"] for line in page["lines"]]
    assert ys == sorted(ys)  # one reading order, top to bottom
    assert [line["index"] for line in page["lines"]] == [0, 1, 2, 3]
    assert page["confidence"] == pytest.approx(0.8)  # the engine's words only; native has none


def test_the_text_layer_is_painted_out_before_the_pictures_are_read(ocr_client, ocr_engine):
    import tempfile
    from pathlib import Path

    from app.services.ocr.pdf import PdfFile

    picture = samples.render_text(["Faktur INV/2026/001", "Total"], size=(1600, 900))
    data = hybrid_pdf(picture)

    post_document(ocr_client, data)

    work = Path(tempfile.mkdtemp()) / "document"
    work.write_bytes(data)
    with PdfFile(work) as pdf:
        box = pdf.native(0, with_words=False).lines[0].box
        plain = pdf.render_gray(0, 300)
    given = ocr_engine.images[0]
    height, width = given.shape
    region = (
        slice(int(box.y * height), int((box.y + box.height) * height)),
        slice(int(box.x * width), int((box.x + box.width) * width)),
    )
    assert plain[region].min() < 100  # the text was there in the page
    assert given[region].min() == 255  # and is gone from what the engine was given
    assert given.min() < 100  # but the picture's ink is still there to be read


def test_an_emoji_in_the_text_layer_does_not_stop_the_text_being_painted_out(
    ocr_client, ocr_engine
):
    """One character outside the basic plane used to leave the page without a single box: there
    was nothing to paint out, and the engine read the whole text layer a second time."""
    import tempfile
    from pathlib import Path

    from app.services.ocr.pdf import PdfFile

    picture = samples.render_text(["Faktur INV/2026/001", "Total"], size=(1600, 900))
    lines = [NATIVE_LINES[0], NATIVE_LINES[1] + " *"]
    box_of = (72, 200, 400, 225)
    data = samples.build_pdf(
        [PdfPage(text=lines, image=picture, image_box=box_of, to_unicode={"*": "\U0001f600"})]
    )
    twin = samples.build_pdf([PdfPage(text=lines, image=picture, image_box=box_of)])

    (page,) = post_document(ocr_client, data).json()["data"]

    # Where the first line stands, taken from the same page without the emoji.
    work = Path(tempfile.mkdtemp()) / "document"
    work.write_bytes(twin)
    with PdfFile(work) as pdf:
        box = pdf.native(0, with_words=False).lines[0].box
    given = ocr_engine.images[0]
    height, width = given.shape
    region = (
        slice(int(box.y * height), int((box.y + box.height) * height)),
        slice(int(box.x * width), int((box.x + box.width) * width)),
    )
    assert given[region].min() == 255  # the text layer is gone from what the engine was given
    assert page["method"] == "hybrid"
    assert not any("Positions are unavailable" in w for w in page["warnings"])


def test_a_text_layer_without_positions_is_never_read_again_as_a_picture(
    ocr_settings, ocr_engine, monkeypatch
):
    """With no box to paint out, reading the pictures means reading the page - and every line
    of its text layer a second time. The pictures are left unread and the page says so."""
    from app.services.ocr import pdf as pdf_module

    real = pdf_module.PdfFile.native

    def without_boxes(self, index, *, with_words):
        page = real(self, index, with_words=with_words)
        for line in page.lines:
            line.box = None
            for word in line.words:
                word.box = None
        page.boxes_available = False
        return page

    monkeypatch.setattr(pdf_module.PdfFile, "native", without_boxes)
    picture = samples.render_text(["Faktur INV/2026/001", "Total"], size=(1600, 900))

    with make_ocr_client(limited(ocr_settings, ocr_pdf_isolation="off"), ocr_engine) as client:
        (page,) = post_document(client, hybrid_pdf(picture)).json()["data"]

    assert ocr_engine.reads == []  # the engine was not given the page at all
    assert page["method"] == "native"
    assert page["text"] == "\n".join(NATIVE_LINES)
    assert any("Pictures on this page were not read" in w for w in page["warnings"])
    assert any("Positions are unavailable" in w for w in page["warnings"])


def test_a_picture_with_nothing_readable_in_it_leaves_the_page_native(ocr_settings):
    noise = FakeOcrEngine(lambda image: [RawWord("x", 0.2, 5, 5, 20, 20, (1, 1, 1))])
    picture = samples.render_text(["Faktur"], size=(1600, 900))

    with make_ocr_client(ocr_settings, noise) as client:
        (page,) = post_document(client, hybrid_pdf(picture)).json()["data"]

    assert page["method"] == "native"  # a low-confidence scrap is not text, and not claimed
    assert page["text"] == "\n".join(NATIVE_LINES)


def test_pictures_that_cannot_be_read_for_want_of_budget_are_said_not_to_have_been(
    ocr_settings, ocr_engine
):
    picture = samples.render_text(["Faktur"], size=(1600, 900))
    settings = limited(ocr_settings, ocr_max_rendered_page_pixels=1_000_000)

    with make_ocr_client(settings, ocr_engine) as client:
        response = post_document(client, hybrid_pdf(picture))

    assert response.status_code == 200  # the page has its text; that is not a reason to refuse
    (page,) = response.json()["data"]
    assert page["method"] == "native"
    assert any("Pictures on this page were not read" in w for w in page["warnings"])


# -- turning, straightening, and where things are -----------------------------------------------


def test_a_page_the_engine_says_is_on_its_side_is_turned_and_boxes_follow_the_turned_page(
    ocr_settings,
):
    engine = FakeOcrEngine(
        lambda image: [RawWord("A", 0.9, 100, 200, 50, 20, (1, 1, 1))],
        rotation=RotationEstimate(90, 5.0),
    )

    with make_ocr_client(ocr_settings, engine) as client:
        (page,) = post_document(client, FAKTUR, detail="word").json()["data"]

    assert engine.reads[0][1] == (1600, 900)  # 900 x 1600 turned a quarter: now taller than wide
    assert page["rotation_applied"] == 90
    # In the turned page (900 wide, 1600 tall): 100/900 across, 200/1600 down.
    assert page["lines"][0]["bounding_box"] == pytest.approx(
        {"x": 100 / 900, "y": 200 / 1600, "width": 50 / 900, "height": 20 / 1600}, abs=1e-5
    )


def test_turning_is_off_when_the_setting_says_so(ocr_settings):
    engine = FakeOcrEngine(rotation=RotationEstimate(90, 5.0))

    with make_ocr_client(limited(ocr_settings, ocr_auto_rotate=False), engine) as client:
        page = post_document(client, FAKTUR).json()["data"][0]

    assert engine.rotation_checks == 0 and page["rotation_applied"] == 0


def test_a_tilted_page_is_straightened_for_the_engine_and_answered_where_it_was(ocr_settings):
    """The engine reports a word at the centre of whatever it is shown. Turning about the centre
    keeps the centre where it is, so on the page as it was uploaded that word is at (0.5, 0.5)."""

    def centre(image):
        height, width = image.shape
        return [RawWord("A", 0.9, width // 2 - 10, height // 2 - 5, 20, 10, (1, 1, 1))]

    tilted = samples.png(
        samples.rotated(
            samples.render_text(["Faktur INV/2026/001", "Total Rp 1.250.000,00", "Terima kasih"]),
            5.0,
        )
    )
    engine = FakeOcrEngine(centre)

    with make_ocr_client(ocr_settings, engine) as client:
        (page,) = post_document(client, tilted).json()["data"]

    box = page["lines"][0]["bounding_box"]
    assert engine.images[0].shape != (900, 1600)  # it was shown a page of a different size
    assert box["x"] + box["width"] / 2 == pytest.approx(0.5, abs=0.01)
    assert box["y"] + box["height"] / 2 == pytest.approx(0.5, abs=0.01)
    assert 0.004 < box["width"] < 0.03 and 0.004 < box["height"] < 0.03  # around a 20 x 10 word


def test_every_box_in_an_answer_is_inside_the_page(ocr_settings):
    def wild(image):
        height, width = image.shape
        return [
            RawWord("edge", 0.9, width - 5, height - 5, 400, 400, (1, 1, 1)),
            RawWord("flat", 0.9, 10, 10, 0, 0, (1, 1, 2)),
        ]

    with make_ocr_client(ocr_settings, FakeOcrEngine(wild)) as client:
        page = post_document(client, FAKTUR, detail="word").json()["data"][0]

    for line in page["lines"]:
        for box in [line["bounding_box"], *[w["bounding_box"] for w in line["words"]]]:
            if box is not None:
                assert 0 <= box["x"] <= 1 and 0 <= box["y"] <= 1
                assert box["x"] + box["width"] <= 1.000001 and box["y"] + box["height"] <= 1.000001
    flat = page["lines"][1]
    assert flat["bounding_box"] is None  # a box with no area is no box


# -- the private working directory ---------------------------------------------------------------


def test_a_request_works_in_a_directory_of_its_own_and_leaves_nothing_behind(
    ocr_settings, tmp_path
):
    work = tmp_path / "ocr-temp"
    seen: list[dict] = []

    def watch(image):
        for entry in work.iterdir():
            seen.append(
                {
                    "dir": entry.name,
                    "dir_mode": stat.S_IMODE(entry.stat().st_mode),
                    "files": {f.name: stat.S_IMODE(f.stat().st_mode) for f in entry.iterdir()},
                }
            )
        return []

    with make_ocr_client(ocr_settings, FakeOcrEngine(watch)) as client:
        post_document(client, FAKTUR, "payroll_Budi_Santoso.png", "image/png")
        post_document(client, samples.scanned_pdf(SCAN), "slip gaji rahasia.pdf")

    assert len(seen) == 2
    assert seen[0]["dir"] != seen[1]["dir"]  # one working directory per request
    for entry in seen:
        assert entry["dir"].startswith("fsa-ocr-")
        assert entry["dir_mode"] == 0o700
        assert entry["files"] == {
            "document": 0o600
        }  # a name this service chose, readable by it alone
        assert (
            "payroll" not in entry["dir"]
            and "Budi" not in entry["dir"]
            and "slip" not in entry["dir"]
        )
    assert list(work.iterdir()) == []


@pytest.mark.parametrize(
    ("data", "form"),
    [
        (b"not a document", {}),
        (FAKTUR[:300], {}),
        (samples.PASSWORD_PROTECTED_PDF, {}),
        (FAKTUR, {"languages": "deu"}),
        (samples.digital_pdf(["x"]), {"page_to": "9"}),
    ],
    ids=[
        "not-a-document",
        "cut-short-png",
        "password-pdf",
        "unknown-language",
        "page-out-of-range",
    ],
)
def test_nothing_is_left_behind_when_a_request_is_refused(ocr_client, ocr_settings, data, form):
    post_document(ocr_client, data, **form)

    assert list(os.scandir(ocr_settings.ocr_temp_dir)) == []


def test_nothing_is_left_behind_when_the_engine_breaks_in_the_middle(ocr_settings):
    def break_(image):
        raise RuntimeError("the engine fell over")

    with make_ocr_client(
        ocr_settings, FakeOcrEngine(break_), raise_server_exceptions=False
    ) as client:
        response = post_document(client, FAKTUR)

    assert response.status_code == 500
    assert list(os.scandir(ocr_settings.ocr_temp_dir)) == []


# -- privacy -------------------------------------------------------------------------------------


def test_what_a_document_says_never_reaches_the_log(ocr_settings, caplog):
    secrets = ["3174010101010001", "09.254.294.3-407.000", "15.000.000", "Budi Santoso"]
    pdf = samples.digital_pdf(
        [f"NIK {secrets[0]} NPWP {secrets[1]} gaji Rp {secrets[2]} a.n. {secrets[3]}"]
    )
    refused = samples.PASSWORD_PROTECTED_PDF

    with caplog.at_level("DEBUG"), make_ocr_client(ocr_settings, FakeOcrEngine()) as client:
        ok = post_document(client, pdf, "slip_gaji_Budi_Santoso.pdf", "application/pdf")
        post_document(client, refused, "rahasia_Budi.pdf")
        post_document(client, FAKTUR, "faktur.png", languages="deu")

    assert ok.status_code == 200 and secrets[0] in ok.text  # the answer has it; the log must not
    for value in [*secrets, "slip_gaji", "rahasia_Budi", "Faktur INV"]:
        assert value not in caplog.text
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("ocr.extract"))
    assert ok.json()["request_id"] in line
    assert "file_type=pdf" in line and "pages_read=1" in line and "methods=native:1" in line


# -- the contract is published -------------------------------------------------------------------


def test_the_openapi_document_describes_the_route_and_every_way_it_can_fail(ocr_client):
    spec = ocr_client.get("/openapi.json").json()

    post = spec["paths"]["/api/v1/ocr/extract"]["post"]
    assert {"200", "401", "413", "415", "422", "429", "499", "500", "503", "504"} <= set(
        post["responses"]
    )
    assert "/api/v1/ocr/ready" in spec["paths"]
    schemas = spec["components"]["schemas"]
    assert {"OcrResponse", "PageOut", "LineOut", "WordOut", "BoxOut", "MetaOut"} <= set(schemas)
    assert set(schemas["PageOut"]["properties"]["method"]["enum"]) == {"native", "ocr", "hybrid"}


def test_the_readiness_probe_needs_no_key_and_says_only_whether_and_why_not(ocr_settings):
    class NotReady(FakeOcrEngine):
        def readiness(self):
            from app.services.ocr.engine import EngineReadiness

            return EngineReadiness(False, "language_data_missing")

    with make_ocr_client(ocr_settings, FakeOcrEngine()) as client:
        ready = client.get("/api/v1/ocr/ready", headers={"X-API-Key": ""})
    with make_ocr_client(ocr_settings, NotReady()) as client:
        broken = client.get("/api/v1/ocr/ready", headers={"X-API-Key": ""})
    off = ocr_settings.model_copy(update={"ocr_enabled": False})
    with make_ocr_client(off, FakeOcrEngine()) as client:
        disabled = client.get("/api/v1/ocr/ready", headers={"X-API-Key": ""})

    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "engine": "fake-ocr",
        "engine_version": "0.0-test",
        "reason": None,
    }
    assert (broken.status_code, broken.json()["reason"]) == (503, "language_data_missing")
    assert (disabled.status_code, disabled.json()["reason"]) == (503, "disabled")
    assert "/" not in json.dumps(broken.json())  # no path, no library message


def test_the_readiness_probe_asks_the_engine_from_a_thread_not_from_the_event_loop(ocr_settings):
    """The engine's answers are child processes (`--version`, `--list-langs`, 10 and 15 seconds
    of timeout). Asked from the event loop they stopped every other request for as long as they
    took - measured: a 2 s `--list-langs` held a concurrent /health for 1.8 s - on a route that
    needs no key."""
    import asyncio

    seen: list[tuple[str, str]] = []

    class Watching(FakeOcrEngine):
        def _note(self, what: str) -> None:
            try:
                asyncio.get_running_loop()
                seen.append((what, "event loop"))
            except RuntimeError:
                seen.append((what, "thread"))

        def version(self):
            self._note("version")
            return super().version()

        def readiness(self):
            self._note("readiness")
            return super().readiness()

    with make_ocr_client(ocr_settings, Watching()) as client:
        assert client.get("/api/v1/ocr/ready").status_code == 200

    assert {what for what, _ in seen} == {"version", "readiness"}
    assert {where for _, where in seen} == {"thread"}


def test_probes_that_arrive_together_are_answered_one_at_a_time(ocr_settings):
    """Nobody needs a key to probe. Eight at once must not be eight threads waiting on eight
    child processes: one asks, the others wait on the loop and find the answer cached."""
    import threading
    import time

    import anyio
    import httpx

    inside = {"now": 0, "most": 0}
    guard = threading.Lock()

    class Slow(FakeOcrEngine):
        def readiness(self):
            with guard:
                inside["now"] += 1
                inside["most"] = max(inside["most"], inside["now"])
            time.sleep(0.05)
            with guard:
                inside["now"] -= 1
            return super().readiness()

    app = make_ocr_client(ocr_settings, Slow()).app
    codes: list[int] = []

    async def probe(client: httpx.AsyncClient) -> None:
        codes.append((await client.get("/api/v1/ocr/ready")).status_code)

    async def main() -> None:
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://ocr") as client,
            anyio.create_task_group() as group,
        ):
            for _ in range(8):
                group.start_soon(probe, client)

    anyio.run(main)

    assert codes == [200] * 8
    assert inside["most"] == 1


# A wrong FSA_OCR_TEMP_DIR - a directory that is not there, or one the unit's sandbox made
# read-only - used to leave the probe saying "ready" while every request was a plain-text 500.


@pytest.fixture(params=["missing", "a_file", "read_only"])
def unusable_temp_dir(request, tmp_path):
    if request.param == "missing":
        return tmp_path / "not" / "there"
    if request.param == "a_file":
        (tmp_path / "file").write_text("not a directory")
        return tmp_path / "file"
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    request.addfinalizer(lambda: locked.chmod(0o700))
    return locked


def test_a_working_directory_that_cannot_be_used_makes_the_probe_say_so(
    ocr_settings, unusable_temp_dir
):
    settings = limited(ocr_settings, ocr_temp_dir=str(unusable_temp_dir))

    with make_ocr_client(settings, FakeOcrEngine()) as client:
        probe = client.get("/api/v1/ocr/ready")

    assert (probe.status_code, probe.json()["reason"]) == (503, "temp_dir_unusable")
    assert "/" not in json.dumps(probe.json())  # the reason, never the path


def test_a_working_directory_that_cannot_be_used_is_a_503_with_a_reason_not_a_500(
    ocr_settings, unusable_temp_dir
):
    settings = limited(ocr_settings, ocr_temp_dir=str(unusable_temp_dir))

    with make_ocr_client(settings, FakeOcrEngine(), raise_server_exceptions=False) as client:
        response = post_document(client, FAKTUR, "faktur.png", "image/png")

    assert response.status_code == 503, response.text
    assert error_of(response)["code"] == "ocr_engine_unavailable"
    assert error_of(response)["details"] == {"reason": "temp_dir_unusable"}
    assert str(unusable_temp_dir) not in response.text


def test_a_usable_working_directory_is_left_as_it_was_by_the_probe(ocr_settings):
    from pathlib import Path

    with make_ocr_client(ocr_settings, FakeOcrEngine()) as client:
        assert client.get("/api/v1/ocr/ready").status_code == 200

    assert list(Path(ocr_settings.ocr_temp_dir).iterdir()) == []


def test_an_engine_that_cannot_turn_pages_is_ready_and_says_what_is_missing(ocr_settings):
    class NoOrientation(FakeOcrEngine):
        def readiness(self):
            from app.services.ocr.engine import EngineReadiness

            return EngineReadiness(True, None, ("eng", "ind"), degraded="orientation_data_missing")

    with make_ocr_client(ocr_settings, NoOrientation()) as client:
        probe = client.get("/api/v1/ocr/ready")

    assert probe.status_code == 200
    assert probe.json()["status"] == "ready"
    assert probe.json()["reason"] == "orientation_data_missing"


def test_a_departed_client_error_is_a_499_with_its_own_code():
    assert ClientDisconnectedError.status_code == 499


# -- what a killed process leaves behind -------------------------------------------------------


def test_working_directories_a_dead_process_left_behind_are_swept_at_boot(tmp_path):
    """`kill -9` and a crash run no `finally`. A directory old enough that no live request can own
    it is removed when the OCR runtime starts; a young one - another worker's - is not."""
    import time

    from app.services.ocr.service import sweep_stale_workdirs

    stale, young = tmp_path / "fsa-ocr-stalestale", tmp_path / "fsa-ocr-youngyoung"
    stale_page = tmp_path / "fsa-ocr-page-oldoldol"
    other, plain_file = tmp_path / "somebody-elses-dir", tmp_path / "fsa-ocr-afile"
    for directory in (stale, young, stale_page, other):
        directory.mkdir()
        (directory / "document").write_bytes(b"%PDF-1.4 something a person wrote")
    plain_file.write_text("not a directory")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("must survive")
    (tmp_path / "fsa-ocr-link").symlink_to(outside)  # a link named like ours must not be followed
    old = time.time() - 2 * 3600
    for directory in (stale, stale_page, other):
        os.utime(directory, (old, old))

    removed = sweep_stale_workdirs(str(tmp_path), older_than_seconds=3600)

    assert removed == 2
    assert not stale.exists() and not stale_page.exists()
    assert young.exists()  # may belong to a request in flight in another worker
    assert other.exists()  # not named like ours: not ours to remove
    assert plain_file.exists()  # only directories
    assert (outside / "keep.txt").read_text() == "must survive"  # the link was not followed


def test_sweeping_an_unreadable_or_missing_directory_does_nothing_and_does_not_fail(tmp_path):
    from app.services.ocr.service import sweep_stale_workdirs

    assert sweep_stale_workdirs(str(tmp_path / "does-not-exist"), older_than_seconds=1) == 0


# -- turning is checked by reading, not taken on trust -------------------------------------------


def orientation_reader(confident_when_marker_at: str):
    """Reads well only when the page's one black block sits where the page's top-left would be -
    the stand-in for text that is upright - and reads sorry nonsense otherwise."""

    def read(image):
        top_left = image[:8, :8].mean() < 128
        bottom_right = image[-8:, -8:].mean() < 128
        upright = top_left if confident_when_marker_at == "top_left" else bottom_right
        good = [
            RawWord("Nama", 0.95, 40, 40, 60, 20, (1, 1, 1)),
            RawWord("ANDI", 0.95, 110, 40, 60, 20, (1, 1, 1)),
        ]
        junk = [
            RawWord("INIVYDONYV", 0.45, 40, 40, 60, 20, (1, 1, 1)),
            RawWord("Idd", 0.40, 110, 40, 60, 20, (1, 1, 1)),
        ]
        return good if upright else junk

    return read


def page_with_block(corner: str) -> bytes:
    import numpy as np

    page = np.full((300, 400), 255, dtype=np.uint8)
    if corner == "top_left":
        page[:20, :20] = 0
    else:
        page[-20:, -20:] = 0

    return samples.png(page)


def test_a_turn_the_engine_suggests_for_a_page_that_was_already_upright_is_not_made(ocr_settings):
    # a sparse page: the orientation guess says 180 degrees, but turned, the text reads as nonsense
    engine = FakeOcrEngine(orientation_reader("top_left"), rotation=RotationEstimate(180, 3.0))

    with make_ocr_client(ocr_settings, engine) as client:
        (page,) = post_document(client, page_with_block("top_left")).json()["data"]

    assert page["rotation_applied"] == 0
    assert page["text"] == "Nama ANDI"  # the page as it was, read well
    assert len(engine.reads) == 2  # the turned page, found poor; then the page as it was


def test_a_page_that_really_is_upside_down_is_turned_and_read_once(ocr_settings):
    engine = FakeOcrEngine(orientation_reader("top_left"), rotation=RotationEstimate(180, 3.0))

    with make_ocr_client(ocr_settings, engine) as client:
        (page,) = post_document(client, page_with_block("bottom_right")).json()["data"]

    assert page["rotation_applied"] == 180 and page["text"] == "Nama ANDI"
    assert len(engine.reads) == 1  # turned, read well: nothing to check


def test_when_neither_orientation_reads_well_the_suggestion_stands(ocr_settings):
    engine = FakeOcrEngine(orientation_reader("nowhere"), rotation=RotationEstimate(90, 3.0))

    with make_ocr_client(ocr_settings, engine) as client:
        (page,) = post_document(client, page_with_block("top_left")).json()["data"]

    assert page["rotation_applied"] == 90  # no evidence against it, so the engine's guess is kept
    assert len(engine.reads) == 2
