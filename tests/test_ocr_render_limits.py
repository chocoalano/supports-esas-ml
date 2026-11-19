"""What a small server is spared: pages it would render too large, and pages it would read too many.

A page whose render would exceed the pixel limit is rendered at a lower resolution - down to a
floor, and the response says so - instead of being refused outright; below the floor it is
refused, because a page read too coarsely is read wrong, and a wrong critical value is worse than
no value. The number of pages of one request that need the OCR engine is bounded separately from
the number of pages: a text layer costs almost nothing, a picture costs seconds.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client, post_document
from tests.ocr_samples import PdfPage

PAGE = samples.render_text(["Faktur INV/2026/0417"], size=(600, 800))
SCANNED_3 = samples.scanned_pdf(PAGE, PAGE, PAGE)
DIGITAL_4 = samples.build_pdf(
    [PdfPage(text=[f"Halaman {n} berisi teks digital yang cukup panjang"]) for n in range(1, 5)]
)


def pixels_of(engine: FakeOcrEngine, index: int = 0) -> int:
    height, width = engine.images[index].shape

    return height * width


# --- a page too big at the configured DPI -----------------------------------------------------


def test_a_page_too_big_at_the_dpi_is_rendered_lower_and_the_response_says_so(ocr_settings):
    settings = ocr_settings.model_copy(
        update={
            "ocr_render_dpi": 200,
            "ocr_min_render_dpi": 100,
            "ocr_max_rendered_page_pixels": 2_000_000,  # a Letter page at 200 dpi is 3.7 million
        }
    )
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, SCANNED_3, mode="ocr", page_from="1", page_to="1")

    assert response.status_code == 200
    assert pixels_of(engine) <= 2_000_000  # under the limit it was given
    assert pixels_of(engine) > 1_500_000  # and not far under: the highest DPI that fits
    warnings = response.json()["data"][0]["warnings"]
    assert any("rendered at" in w and "dpi" in w for w in warnings)  # never silent


def test_a_page_that_fits_is_rendered_at_the_configured_dpi_without_a_warning(ocr_settings):
    settings = ocr_settings.model_copy(
        update={
            "ocr_render_dpi": 100,
            "ocr_min_render_dpi": 50,
            "ocr_max_rendered_page_pixels": 10**7,
        }
    )
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, SCANNED_3, mode="ocr", page_from="1", page_to="1")

    assert response.status_code == 200
    expected = round(612 * 100 / 72) * round(792 * 100 / 72)  # the test page is Letter
    assert abs(pixels_of(engine) - expected) < 0.02 * expected
    assert not response.json()["data"][0]["warnings"]


def test_below_the_minimum_dpi_the_page_is_refused_and_not_read_coarsely(ocr_settings):
    settings = ocr_settings.model_copy(
        update={
            "ocr_render_dpi": 200,
            "ocr_min_render_dpi": 150,
            "ocr_max_rendered_page_pixels": 2_000_000,  # needs about 140 dpi: under the floor
        }
    )
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, SCANNED_3, mode="ocr", page_from="1", page_to="1")

    assert response.status_code == 413
    assert response.json()["error"]["details"]["limit"] == "rendered_pixels"
    assert engine.images == []  # nothing was rendered or read


def test_by_default_there_is_no_reduction_a_big_page_is_refused_as_it_always_was(ocr_settings):
    settings = ocr_settings.model_copy(
        update={"ocr_render_dpi": 200, "ocr_max_rendered_page_pixels": 2_000_000}
    )
    client = make_ocr_client(settings, FakeOcrEngine())

    response = post_document(client, SCANNED_3, mode="ocr", page_from="1", page_to="1")

    assert settings.ocr_effective_min_render_dpi == 200 and response.status_code == 413


# --- pages that need the engine ---------------------------------------------------------------


def test_too_many_pages_for_the_engine_are_refused_before_any_is_read_in_ocr_mode(ocr_settings):
    settings = ocr_settings.model_copy(update={"ocr_max_ocr_pages": 2, "ocr_render_dpi": 50})
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, SCANNED_3, mode="ocr")

    assert response.status_code == 413
    assert response.json()["error"]["details"] == {"limit": "ocr_pages", "max": 2}
    assert engine.images == []  # it was known from the page count: no second was spent


def test_in_auto_mode_the_pages_that_need_the_engine_are_counted_as_they_are_found(ocr_settings):
    settings = ocr_settings.model_copy(update={"ocr_max_ocr_pages": 2, "ocr_render_dpi": 50})
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, SCANNED_3, mode="auto")

    assert response.status_code == 413
    assert response.json()["error"]["details"]["limit"] == "ocr_pages"
    assert len(engine.images) <= 2  # the third was never started


def test_pages_with_a_text_layer_do_not_count_against_the_engine_limit(ocr_settings):
    settings = ocr_settings.model_copy(update={"ocr_max_ocr_pages": 1})
    engine = FakeOcrEngine()
    client = make_ocr_client(settings, engine)

    response = post_document(client, DIGITAL_4, mode="auto")

    assert response.status_code == 200 and len(response.json()["data"]) == 4
    assert engine.images == []


def test_a_document_within_the_engine_limit_is_read_whole(ocr_settings):
    settings = ocr_settings.model_copy(update={"ocr_max_ocr_pages": 3, "ocr_render_dpi": 50})
    client = make_ocr_client(settings, FakeOcrEngine())

    response = post_document(client, SCANNED_3, mode="ocr")

    assert response.status_code == 200 and len(response.json()["data"]) == 3


# --- the second look is capped in DPI ---------------------------------------------------------


class Rereader:
    def __init__(self):
        self.scales = []

    def __call__(self, page, box, languages, scale):
        self.scales.append(scale)

        return "045/SK/111/2026"


def look_again(max_scale, languages=("ind", "eng")):
    from tests.ocr_layouts import form, page_of

    page = page_of(form(("Nomor Surat", "045/SK/111/2026")), confidence=0.97)
    page.lines[0].words[-1].confidence = 0.62  # doubtful and critical: it is read again
    spec = parse_schema(
        json.dumps({"nomor_surat": "string"}), Limits.from_settings(Settings(_env_file=None))
    )
    again = Rereader()
    engine = FieldEngine() if max_scale is None else FieldEngine(max_verify_scale=max_scale)
    engine.run(DocumentModel.from_pages([page]), spec, Options(), reread=again, languages=languages)

    return again.scales


def test_by_default_the_second_look_enlarges_as_it_always_did():
    assert max(look_again(None, languages=("eng",))) == 3.0


@pytest.mark.parametrize("languages", [("eng",), ("ind", "eng")])
def test_the_second_look_never_enlarges_past_what_the_dpi_allows(languages):
    scales = look_again(1.5, languages=languages)

    assert scales and max(scales) <= 1.5
