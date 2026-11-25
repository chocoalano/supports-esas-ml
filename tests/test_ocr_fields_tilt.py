"""A page that went through the scanner crooked still has its rows.

Tesseract reports a table's cells as separate lines: one per column gap. On a crooked scan the
left end of a visual row sits lower than its right end, by more than half a line height across
a page, and the cells of one row no longer overlap enough to be grouped. The old estimate of the
tilt looked only at *lines* of three words across a quarter of the page - which this engine
almost never produces for a table - so a straight reading was assumed and every row came apart:
the description in one row, its numbers in the row above.

The tilt is found from where the cells stand: the slope under which the page falls into fewest
rows. A straight page, and a page whose cells prove nothing, are left exactly as they were.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from app.services.ocr.types import Box, Line, Page, Word
from tests.ocr_layouts import CHAR_W, ROW_H, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
BILL = {"pesanan": [{"menu": "string", "qty": "int", "harga": "decimal", "jumlah": "decimal"}]}
HEADER = [(0.06, "Menu"), (0.56, "Qty"), (0.70, "Harga"), (0.86, "Jumlah")]


def crooked(rows, *, tilt=0.0, pitch=0.032, top=0.06, per_cell_lines=True) -> Page:
    """Every cell its own engine line, as for a table, sitting `tilt` lower per unit of width."""
    lines: list[Line] = []
    for number, cells in enumerate(rows):
        y = top + number * pitch
        for x, text in cells:
            words, cursor = [], x
            for token in text.split():
                width = len(token) * CHAR_W
                lowered = y + tilt * (cursor + width / 2 - 0.5)
                words.append(
                    Word(
                        index=len(words),
                        text=token,
                        confidence=0.97,
                        box=Box.clamped(cursor, lowered, width, ROW_H),
                    )
                )
                cursor += width + CHAR_W * 0.8
            box = words[0].box
            for word in words[1:]:
                box = box.union(word.box)
            lines.append(
                Line(
                    index=len(lines),
                    text=" ".join(w.text for w in words),
                    confidence=0.97,
                    box=box,
                    words=words,
                )
            )

    return Page(
        page=1,
        method="ocr",
        status="completed",
        text="\n".join(line.text for line in lines),
        confidence=0.97,
        lines=lines,
    )


ORDER = [
    HEADER,
    [(0.06, "Nasi Goreng Spesial"), (0.58, "2"), (0.70, "28.000,00"), (0.86, "56.000,00")],
    [(0.06, "Ayam Bakar Madu"), (0.58, "1"), (0.70, "35.000,00"), (0.86, "35.000,00")],
    [(0.06, "Es Teh Manis"), (0.58, "3"), (0.72, "8.000,00"), (0.86, "24.000,00")],
    [(0.06, "Kerupuk Udang"), (0.58, "1"), (0.70, "12.000,00"), (0.86, "12.000,00")],
    [(0.06, "Paket Hemat Keluarga"), (0.58, "1"), (0.70, "95.000,00"), (0.86, "95.000,00")],
]


def read(page: Page):
    spec = parse_schema(json.dumps(BILL), LIMITS)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data["pesanan"]
    )


@pytest.mark.parametrize("tilt", [-0.03, -0.02, -0.012, 0.012, 0.02, 0.03])
def test_a_crooked_page_is_read_row_by_row(tilt):
    rows = read(crooked(ORDER, tilt=tilt))

    assert [r["menu"] for r in rows] == [
        "Nasi Goreng Spesial",
        "Ayam Bakar Madu",
        "Es Teh Manis",
        "Kerupuk Udang",
        "Paket Hemat Keluarga",
    ]
    assert [r["jumlah"] for r in rows] == [
        "56000.00",
        "35000.00",
        "24000.00",
        "12000.00",
        "95000.00",
    ]


def test_a_straight_page_has_no_slope_at_all():
    doc = DocumentModel.from_pages([crooked(ORDER, tilt=0.0)])

    assert doc.slope(1) == 0.0
    assert len(doc.rows(1)) == len(ORDER)


def test_a_page_that_proves_nothing_is_left_straight():
    # a handful of unrelated lines: nothing says which way, if any, the page leans
    page = page_of([[(0.1, "SURAT KETERANGAN")], [(0.1, "Nomor : 12")], [(0.1, "Perihal : X")]])

    assert DocumentModel.from_pages([page]).slope(1) == 0.0


def test_the_slope_found_is_the_one_the_page_was_written_with():
    doc = DocumentModel.from_pages([crooked(ORDER, tilt=-0.02)])

    assert doc.slope(1) == pytest.approx(-0.02, abs=0.004)
    assert len(doc.rows(1)) == len(ORDER)


def test_a_lean_too_small_to_matter_is_not_corrected():
    # 0.0015 across a page moves the ends of a row by a tenth of a line: what a font, a box and a
    # scanner's noise account for. A slope is believed only for what it saves, and this saves less
    doc = DocumentModel.from_pages([crooked(ORDER, tilt=0.0015)])

    assert doc.slope(1) == 0.0
    assert len(doc.rows(1)) == len(ORDER)
