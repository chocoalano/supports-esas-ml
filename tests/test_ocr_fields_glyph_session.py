"""The look at a value's shapes, end to end: a real picture, the real session, the real engine.

A PNG is drawn with a zero in a code; the stand-in OCR engine "reads" it as a letter O, which is
the mistake a real engine makes. Nothing on the way is a stand-in except that reader: the session
crops the page, learns what this page's zeros and letters look like from its ordinary words, and
the field engine acts on what the shapes say.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from app.core.config import Settings
from app.services.ocr.types import RawWord
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client

URL = "/api/v1/ocr/extract-fields"
SIZE = 40
CODE_DRAWN = "RC-BSO0-109"  # a zero in the seventh place
CODE_READ = "RC-BSOO-109"  # what an engine reads there
#: What any real page has around a code: plain zeros and ones, letters O and I, an l.
EXAMPLES = [
    ["NOMOR", "INVOICE", "KOTA", "INFORMASI"],
    ["2026", "1050100", "20260417", "10102026"],
    ["tanggal", "mulai", "total", "alamat"],
]


def draw_page(code: str, examples=EXAMPLES):
    """The PNG, and every word on it with its pixel box: (text drawn, left, top, width, height)."""
    font = ImageFont.load_default(size=SIZE)
    rows = [["Kode", ":", code], *examples]
    image = Image.new("L", (1500, 110 * len(rows) + 80), 255)
    canvas = ImageDraw.Draw(image)
    placed = []
    for row_index, tokens in enumerate(rows):
        x, y = 60, 60 + row_index * 110
        for token in tokens:
            left, top, right, bottom = font.getbbox(token)
            canvas.text((x - left, y - top), token, fill=0, font=font)
            placed.append((row_index, token, x, y, right - left, bottom - top))
            x += right - left + 30

    return image, placed


def make_client(settings, code=CODE_DRAWN, *, read_as=CODE_READ, examples=EXAMPLES, **update):
    image, placed = draw_page(code, examples)
    height, width = image.height, image.width

    def reader(picture: np.ndarray):
        h, w = picture.shape
        words = []
        for row, token, x, y, bw, bh in placed:
            text = read_as if token == code and row == 0 else token
            words.append(
                RawWord(
                    text,
                    0.97,
                    round(x * w / width),
                    round(y * h / height),
                    round(bw * w / width),
                    round(bh * h / height),
                    (1, 1, row + 1),
                )
            )

        return words

    client = make_ocr_client(settings.model_copy(update=update), FakeOcrEngine(reader))

    return client, samples.png(np.asarray(image))


def post(client, png, schema=None):
    return client.post(
        URL,
        files={"file": ("doc", png, "application/octet-stream")},
        data={"schema": json.dumps(schema or {"kode": "string"})},
    )


def field(response):
    body = response.json()

    return body["data"]["kode"], body["meta"]["field_results"]["kode"]


def test_a_zero_the_engine_read_as_a_letter_is_corrected_from_the_picture(ocr_settings):
    client, png = make_client(ocr_settings, ocr_glyph_check="correct")
    value, detail = field(post(client, png))

    assert value == "RC-BSO0-109"
    assert detail["status"] == "extracted"
    assert detail["source_text"] == CODE_READ  # the page text as read is still shown
    assert "glyph_corrected:6:O>0" in detail["normalization"]


def test_a_reading_that_matches_the_picture_is_not_touched(ocr_settings):
    client, png = make_client(ocr_settings, read_as=CODE_DRAWN, ocr_glyph_check="correct")
    value, detail = field(post(client, png))

    assert value == "RC-BSO0-109" and detail["status"] == "extracted"
    assert not [s for s in detail["normalization"] if s.startswith("glyph")]


def test_with_the_check_off_the_engine_s_reading_stands(ocr_settings):
    client, png = make_client(ocr_settings, ocr_glyph_check="off")
    value, _ = field(post(client, png))

    assert value == CODE_READ


def test_in_suggest_mode_the_correction_is_offered_to_a_person(ocr_settings):
    client, png = make_client(ocr_settings, ocr_glyph_check="suggest")
    value, detail = field(post(client, png))

    assert value is None
    assert (detail["status"], detail["reason"]) == ("low_confidence", "glyph_disagrees")


def test_a_page_with_no_plain_examples_to_compare_with_decides_nothing(ocr_settings):
    client, png = make_client(
        ocr_settings, examples=[["tanggal", "mulai"]], ocr_glyph_check="correct"
    )
    value, detail = field(post(client, png))

    assert value == CODE_READ and detail["status"] == "extracted"  # as read, as before


@pytest.mark.parametrize("mode", ["off", "suggest", "correct"])
def test_the_setting_takes_one_of_three_words(mode):
    assert Settings(_env_file=None, ocr_glyph_check=mode).ocr_glyph_check == mode


def test_any_other_word_is_refused_at_start_up():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ocr_glyph_check="guess")


def test_the_default_is_to_suggest_and_not_to_rewrite_a_value_unasked():
    # a correction is rewriting what the engine read: held for a person, with the correction
    # offered, until the operator has seen it work on their own documents and says `correct`
    assert Settings(_env_file=None).ocr_glyph_check == "suggest"
