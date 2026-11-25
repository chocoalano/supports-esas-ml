"""A dash where a value would be is not a value.

A form prints `-` in a cell that has nothing to say, and a person reads that as "none". Returned as
the text `-`, it is a value the document does not support - a fabricated one, as far as whoever
fills a form from it can tell - and in a numeric column it must not become a zero either: a dash
is not a zero, and a zero (`0,00`) is not a dash. Only a cell that is nothing *but* dashes is a
placeholder; a dash inside text (`Batam - Tanjung Pinang`) or in front of a number (`-5`) is the
value's own.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
HEADER = [
    (0.06, "Tanggal"),
    (0.18, "Keterangan"),
    (0.46, "Debit"),
    (0.60, "Kredit"),
    (0.76, "Saldo"),
]
STATEMENT = {
    "transaksi": [
        {
            "tanggal": "date",
            "keterangan": "string",
            "debit": "decimal",
            "kredit": "decimal",
            "saldo": "decimal",
        }
    ]
}


def run(schema, rows):
    spec = parse_schema(json.dumps(schema), LIMITS)

    return FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page_of(rows, confidence=0.97)]),
        spec,
        Options(),
        languages=("ind", "eng"),
    )


def record(date, text, debit="", credit="", balance=""):
    cells = [(0.06, date), (0.18, text)]
    for x, value in ((0.46, debit), (0.60, credit), (0.76, balance)):
        if value:
            cells.append((x, value))

    return cells


@pytest.mark.parametrize("dash", ["-", "--", "---", "–", "—"])
def test_a_dash_in_an_amount_cell_is_no_amount_and_not_a_zero(dash):
    out = run(
        STATEMENT,
        [
            HEADER,
            record("12/10/2026", "BIAYA ADMIN", dash, "5.000,00", "9.505.000,00"),
            record("13/10/2026", "BUNGA", "0,00", "7.000,00", "9.512.000,00"),
        ],
    )

    rows = out.data["transaksi"]
    assert rows[0]["debit"] is None and rows[0]["kredit"] == "5000.00"
    assert rows[1]["debit"] == "0.00"  # a real zero is a value
    assert out.results["transaksi[0].debit"].reason == "placeholder"


def test_a_dash_in_a_text_cell_is_no_text():
    schema = {"barang": [{"nama": "string", "catatan": "string", "qty": "int"}]}
    header = [(0.08, "Nama"), (0.40, "Catatan"), (0.70, "Qty")]
    rows = [
        header,
        [(0.08, "Kertas A4"), (0.40, "-"), (0.70, "10")],
        [(0.08, "Tinta"), (0.40, "Hitam"), (0.70, "2")],
    ]

    out = run(schema, rows)

    assert out.data["barang"] == [
        {"nama": "Kertas A4", "catatan": None, "qty": 10},
        {"nama": "Tinta", "catatan": "Hitam", "qty": 2},
    ]


def test_a_dash_after_a_label_is_no_value_and_says_why():
    out = run({"catatan": "string"}, [[(0.08, "Catatan"), (0.34, ": -")]])

    # `: -` is the mark and a dash after it: the value is empty, whichever way it is put
    assert out.data == {"catatan": None}
    assert out.results["catatan"].status == "not_found"


def test_a_dash_inline_after_the_mark_is_no_value_either():
    out = run({"catatan": "string"}, [[(0.08, "Catatan : -")]])

    assert out.data == {"catatan": None}


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        ("Batam - Tanjung Pinang", "string", "Batam - Tanjung Pinang"),
        ("-5", "int", -5),
        ("-5,00", "decimal", "-5.00"),
        ("A-12", "string", "A-12"),
    ],
)
def test_a_dash_that_is_part_of_the_value_is_kept(value, kind, expected):
    out = run({"nilai": kind}, [[(0.08, "Nilai"), (0.34, value)]])

    assert out.data == {"nilai": expected}
