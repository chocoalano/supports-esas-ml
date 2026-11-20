"""A column of numbers 1, 2, 3 ... says where each record starts.

A register lists its people under `No`: 1, 2, 3, and a company name too long for its cell wraps onto
a second line that has no number. Nothing asks for the `No` column, but it is the page's own
count of records - and a line without a number is *not* one. Without it the engine has only a
guess to go on (a line of text under a record is a wrapped cell, or a record that left everything
else blank), and in a table of nothing but text it did not guess: the wrapped half became a record
and every later row came one name late.

The counter is believed only where it counts: under a heading that is a count's (`No`, `Nomor`),
whole numbers, each larger than the one before, at least three of them. A column that merely holds
numbers (a quantity, a year) is not one. A number the engine failed to read leaves a gap in it and a
line without one: that line is a record all the same if it has what every numbered record has (a
name), and only a line without that is the end of the cell above.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
ROSTER = {"peserta": [{"nama": "string", "instansi": "string", "no_hp": "string"}]}
HEADER = [(0.06, "No"), (0.12, "Nama"), (0.40, "Instansi"), (0.70, "No. HP")]


def read(*rows, header=HEADER):
    spec = parse_schema(json.dumps(ROSTER), LIMITS)
    page = page_of([header, *rows], confidence=0.97)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data["peserta"]
    )


def person(number, name, company="", phone=""):
    cells = [(0.06, str(number)), (0.12, name)]
    if company:
        cells.append((0.40, company))
    if phone:
        cells.append((0.70, phone))

    return cells


def test_a_capitalised_second_line_without_a_number_is_the_end_of_the_cell_above():
    rows = read(
        person(1, "Novi Utomo", "Dinas Pendidikan Kota", "0848-6697-2413"),
        [(0.40, "Kediri")],
        person(2, "Rangga Wardhana", "PT Samudra Kencana", "0839-9832-9465"),
        person(3, "Eko Sihombing", "", "0844-5018-5253"),
    )

    assert [r["nama"] for r in rows] == ["Novi Utomo", "Rangga Wardhana", "Eko Sihombing"]
    assert rows[0]["instansi"] == "Dinas Pendidikan Kota Kediri"
    assert rows[2]["instansi"] is None  # blank stays blank, and is not filled from a neighbour


def test_a_numbered_line_is_a_record_however_little_it_says():
    rows = read(
        person(1, "Novi Utomo", "PT Samudra", "0848-6697-2413"),
        person(2, "Rangga Wardhana"),
        person(3, "Eko Sihombing", "CV Lentera", "0844-5018-5253"),
    )

    assert [r["nama"] for r in rows] == ["Novi Utomo", "Rangga Wardhana", "Eko Sihombing"]
    assert rows[1]["instansi"] is None and rows[1]["no_hp"] is None


def test_the_count_may_run_across_a_page_break():
    spec = parse_schema(json.dumps(ROSTER), LIMITS)
    first = page_of(
        [
            HEADER,
            person(1, "Novi Utomo", "PT Samudra Kencana", "0848-6697-2413"),
            person(2, "Rangga Wardhana", "Dinas Pendidikan", "0839-9832-9465"),
            [(0.40, "Kota Kediri")],
        ],
        number=1,
        confidence=0.97,
    )
    second = page_of(
        [
            HEADER,
            person(3, "Eko Sihombing", "CV Lentera Karya", "0844-5018-5253"),
        ],
        number=2,
        confidence=0.97,
    )

    rows = (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([first, second]), spec, Options(), languages=("ind", "eng"))
        .data["peserta"]
    )

    assert [r["nama"] for r in rows] == ["Novi Utomo", "Rangga Wardhana", "Eko Sihombing"]
    assert rows[1]["instansi"] == "Dinas Pendidikan Kota Kediri"


def test_a_number_the_engine_did_not_read_does_not_turn_its_record_into_a_wrapped_line():
    # 4 and 5 were not read: the lines are named, so they are records
    rows = read(
        person(1, "Novi Utomo", "PT Samudra Kencana", "0848-6697-2413"),
        person(2, "Rangga Wardhana", "PT Tunas Baja", "0839-9832-9465"),
        person(3, "Eko Sihombing", "CV Lentera", "0844-5018-5253"),
        [(0.12, "Dedi Ardiansyah"), (0.70, "0858-5412-0457")],
        [(0.12, "Dedi Sihombing"), (0.40, "PT Bumi Agro"), (0.70, "0830-1293-5439")],
        [(0.40, "Lestari")],
        person(6, "Yusuf Firmansyah", "CV Lentera Karya"),
    )

    assert [r["nama"] for r in rows] == [
        "Novi Utomo",
        "Rangga Wardhana",
        "Eko Sihombing",
        "Dedi Ardiansyah",
        "Dedi Sihombing",
        "Yusuf Firmansyah",
    ]
    assert rows[4]["instansi"] == "PT Bumi Agro Lestari"


def test_numbers_that_do_not_count_up_are_not_a_counter():
    # `No` here is a code, 5, 3, 9: a text-only table with no counter keeps its old reading,
    # where a capitalised second line is a record of its own
    rows = read(
        person(5, "Novi Utomo", "PT Samudra Kencana", "0848-6697-2413"),
        [(0.40, "Kediri")],
        person(3, "Rangga Wardhana", "PT Tunas", "0839-9832-9465"),
        person(9, "Eko Sihombing", "CV Lentera", "0844-5018-5253"),
    )

    assert len(rows) == 4


def test_a_line_with_nothing_but_the_key_is_the_end_of_the_cell_above_even_without_a_number():
    # a description wraps: `(merk bebas)` stands in the name's own column and says nothing else.
    # The counter says it is not a record; its being in the name column does not make it one.
    rows = read(
        person(1, "Kertas HVS A4", "Dinas", "0848-6697-2413"),
        [(0.12, "(merk bebas)")],
        person(2, "Toner printer", "Bagian Umum", "0839-9832-9465"),
        person(3, "Map folder biru", "Gudang", "0844-5018-5253"),
    )

    assert [r["nama"] for r in rows] == [
        "Kertas HVS A4 (merk bebas)",
        "Toner printer",
        "Map folder biru",
    ]


def test_a_column_of_numbers_under_another_heading_is_not_a_counter():
    # `Kode` holds 1, 2, 3 - a code that happens to count. Nothing in the table says it numbers the
    # records, so a capitalised line of text under a record is a record of its own, as ever
    schema = {"rows": [{"kode": "string", "nama": "string", "kota": "string"}]}
    spec = parse_schema(json.dumps(schema), LIMITS)
    page = page_of(
        [
            [(0.06, "Kode"), (0.20, "Nama"), (0.50, "Kota")],
            [(0.06, "1"), (0.20, "Novi Utomo"), (0.50, "Dinas Pendidikan")],
            [(0.50, "Kediri")],
            [(0.06, "2"), (0.20, "Rangga"), (0.50, "Bogor")],
            [(0.06, "3"), (0.20, "Eko"), (0.50, "Tegal")],
        ],
        confidence=0.97,
    )

    rows = (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data["rows"]
    )

    assert len(rows) == 4
