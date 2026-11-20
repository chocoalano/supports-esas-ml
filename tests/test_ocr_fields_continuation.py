"""A value runs on to the next line only if that line is a line of the same text.

`Perihal` and under it `Pemberitahuan Jadwal Libur Akhir Tahun`; two lines further down - after the
paragraph's own space - `Kepada Yth.`, which is not part of the subject. The next line counted as
a wrap if it was within one and eight tenths of the *median spacing of the page's rows*, and a page
with generous spacing between its blocks has a median that makes a paragraph break look like a wrap.
The measure of how close a wrapped line is, is the height of the line it wraps from.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
SCHEMA = {"perihal": "string", "nomor": "string"}


def read(rows, pitch):
    spec = parse_schema(json.dumps(SCHEMA), LIMITS)
    page = page_of(rows, pitch=pitch, confidence=0.97)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data
    )


ROWS = [
    [(0.08, "Nomor : 045/SK/2026")],
    [(0.08, "Perihal :"), (0.30, "Pemberitahuan Jadwal Libur")],
    [(0.30, "Akhir Tahun")],
    [(0.08, "Kepada Yth.")],
]


def test_the_wrapped_line_of_a_value_is_joined():
    assert read(ROWS, pitch=0.030)["perihal"] == "Pemberitahuan Jadwal Libur Akhir Tahun"


def test_a_line_a_paragraph_away_is_not():
    # the same words, set with the spacing of a letter: the line below is 2.8 lines of paper away
    rows = [ROWS[0], ROWS[1], [], ROWS[3]]

    assert read(rows, pitch=0.030)["perihal"] == "Pemberitahuan Jadwal Libur"


def test_a_generously_spaced_page_does_not_turn_a_following_block_into_a_wrap():
    rows = [ROWS[0], ROWS[1], [(0.30, "Kepada Yth. Seluruh Kepala Sekolah")]]

    assert read(rows, pitch=0.045)["perihal"] == "Pemberitahuan Jadwal Libur"
