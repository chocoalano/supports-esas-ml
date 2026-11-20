"""A column is its header *cell*, not the one word of it that happens to name the field.

`Nama Barang` titles the column of `nama`: the field is named by one of its words and the page
spells the rest. The engine used to take `Nama` for the title and `Barang` for a column of its
own that nothing asked about - so a description running under both words was cut in two, its
first word kept and the others thrown away: `Kertas HVS A4 80gr` read `Kertas`, `Laskar Pelangi`
read `Pelangi`. A header cell is what the layout says it is: the words between two column gaps.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
STOCK = {
    "barang": [
        {"kode": "string", "nama": "string", "satuan": "string", "fisik": "int"},
    ]
}


def read(header, *rows, schema=STOCK, name="barang"):
    spec = parse_schema(json.dumps(schema), LIMITS)
    page = page_of([header, *rows], confidence=0.97)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data[name]
    )


def test_a_description_under_a_two_word_title_keeps_every_word():
    rows = read(
        [(0.06, "Kode"), (0.18, "Nama Barang"), (0.52, "Sat"), (0.70, "Fisik")],
        [(0.06, "BRG-01"), (0.18, "Kertas HVS A4 80gr"), (0.52, "pcs"), (0.70, "184")],
        [(0.06, "BRG-02"), (0.18, "Map Plastik Biru"), (0.52, "kg"), (0.70, "97")],
    )

    assert [r["nama"] for r in rows] == ["Kertas HVS A4 80gr", "Map Plastik Biru"]
    assert [r["fisik"] for r in rows] == [184, 97]


def test_the_extra_word_may_come_first():
    schema = {"loans": [{"title": "string", "due": "date"}]}
    rows = read(
        [(0.06, "Book Title"), (0.60, "Due")],
        [(0.06, "Laskar Pelangi"), (0.60, "01/10/2026")],
        [(0.06, "The Pragmatic Programmer"), (0.60, "21/10/2026")],
        schema=schema,
        name="loans",
    )

    assert [r["title"] for r in rows] == ["Laskar Pelangi", "The Pragmatic Programmer"]


def test_a_title_across_a_column_gap_is_a_column_of_its_own():
    # `Catatan` is a gap away from `Nama`: a different column, which the schema did not ask for.
    # What stands under it is not the name's.
    rows = read(
        [(0.06, "Kode"), (0.18, "Nama"), (0.50, "Catatan"), (0.70, "Fisik")],
        [(0.06, "BRG-01"), (0.18, "Kertas"), (0.50, "stok lama"), (0.70, "184")],
    )

    assert rows[0]["nama"] == "Kertas"
    assert rows[0]["fisik"] == 184


def test_two_titles_in_one_cell_are_still_two_columns():
    schema = {"items": [{"qty": "int", "harga": "decimal"}]}
    rows = read(
        [(0.50, "Qty Harga")],
        [(0.50, "3"), (0.56, "8.000,00")],
        schema=schema,
        name="items",
    )

    assert rows[0]["qty"] == 3 and rows[0]["harga"] == "8000.00"


def test_words_on_both_sides_of_the_title_are_all_its_column():
    schema = {"items": [{"nama": "string", "fisik": "int"}]}
    rows = read(
        [(0.06, "Nama"), (0.30, "Stok Fisik Akhir")],
        [(0.06, "Kertas"), (0.30, "184")],
        schema=schema,
        name="items",
    )

    assert rows[0] == {"nama": "Kertas", "fisik": 184}


def test_a_word_between_two_titles_of_one_cell_is_given_to_neither():
    schema = {"items": [{"qty": "int", "harga": "decimal"}]}
    rows = read(
        [(0.50, "Qty Unit Harga")],
        [(0.50, "3"), (0.5418, "kg"), (0.5946, "8.000,00")],
        schema=schema,
        name="items",
    )

    assert rows[0] == {"qty": 3, "harga": "8000.00"}


def test_one_word_of_a_longer_field_name_is_not_a_misread_title():
    # `lahir_umur`: the page's `Tempat Lahir` has the word `Lahir` in it, exactly. That is part of
    # another column's title, not a title of `umur` that the engine misread by a letter
    schema = {
        "anggota": [{"nama": "string", "lahir": {"tanggal": "date", "umur": "int"}}],
    }
    rows = read(
        [(0.05, "Nama"), (0.34, "Tempat Lahir"), (0.52, "Tanggal Lahir")],
        [(0.05, "Dimas"), (0.34, "Pontianak"), (0.52, "1 Februari 1980")],
        schema=schema,
        name="anggota",
    )

    assert rows[0]["lahir"]["umur"] is None
    assert rows[0]["lahir"]["tanggal"] == "1980-02-01"
