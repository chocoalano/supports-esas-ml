"""A cell that wraps onto a second line is still one cell of one row.

A bank statement prints `TRF MASUK PT CAKRAWALA` and, under it, `DIGITAL PRIMA INV-874`: one
description in a column too narrow for it. A reader that takes the second line for a new row
moves every later row down by one - and the dates, the amounts and the balances of the rest of
the table land on the wrong records. The old rule recognised a wrapped line only when it began
with a lowercase letter, which is a fact about prose and not about tables: statements are printed
in capitals, and names and sentences in English begin with one.

What identifies a continuation is structure: the line carries text in the description column and
nothing in the columns a record is made of, it stands under the text it continues, and it is as
close to it as a wrapped line is.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
STATEMENT = {
    "transaksi": [
        {
            "tanggal": {"type": "date", "format": "DD/MM/YYYY"},
            "keterangan": "string",
            "debit": "decimal",
            "kredit": "decimal",
            "saldo": "decimal",
        }
    ]
}
HEADER = [
    (0.06, "Tanggal"),
    (0.18, "Keterangan"),
    (0.46, "Debit"),
    (0.60, "Kredit"),
    (0.76, "Saldo"),
]


def record(date, text, debit="", credit="", balance=""):
    cells = [(0.06, date), (0.18, text)]
    for x, value in ((0.46, debit), (0.60, credit), (0.76, balance)):
        if value:
            cells.append((x, value))

    return cells


def more(text):
    """A continuation line: text in the description column and nothing else."""
    return [(0.18, text)]


def read(*rows, schema=STATEMENT):
    spec = parse_schema(json.dumps(schema), LIMITS)
    page = page_of([HEADER, *rows], confidence=0.97)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data["transaksi"]
    )


def test_a_description_in_capitals_that_wraps_stays_with_its_own_row():
    rows = read(
        record("12/10/2026", "TRF MASUK PT CAKRAWALA", "", "25.000.000,00", "25.000.000,00"),
        more("DIGITAL PRIMA INV-874"),
        record("14/10/2026", "TARIK TUNAI ATM", "500.000,00", "", "24.500.000,00"),
        record("15/10/2026", "SETORAN TUNAI", "", "1.000.000,00", "25.500.000,00"),
    )

    assert len(rows) == 3  # the wrapped line is not a row
    assert rows[0]["keterangan"] == "TRF MASUK PT CAKRAWALA DIGITAL PRIMA INV-874"
    assert rows[1] == {
        "tanggal": "2026-10-14",
        "keterangan": "TARIK TUNAI ATM",
        "debit": "500000.00",
        "kredit": None,
        "saldo": "24500000.00",
    }
    assert rows[2]["tanggal"] == "2026-10-15" and rows[2]["saldo"] == "25500000.00"


def test_a_description_in_english_that_wraps_with_a_capital_stays_with_its_own_row():
    rows = read(
        record("05/10/2026", "Transfer from Meridian", "", "9.000.000,00", "9.000.000,00"),
        more("Tech Services inv 3462"),
        record("06/10/2026", "ATM cash withdrawal", "300.000,00", "", "8.700.000,00"),
    )

    assert len(rows) == 2
    assert rows[0]["keterangan"] == "Transfer from Meridian Tech Services inv 3462"
    assert rows[1]["debit"] == "300000.00" and rows[1]["saldo"] == "8700000.00"


def test_a_description_that_wraps_twice_is_still_one_cell():
    rows = read(
        record("05/10/2026", "PEMBAYARAN TAGIHAN", "1.000.000,00", "", "9.000.000,00"),
        more("LISTRIK PASCABAYAR ID"),
        more("PELANGGAN 5201 8844"),
        record("06/10/2026", "SETORAN", "", "2.000.000,00", "11.000.000,00"),
    )

    assert len(rows) == 2
    assert rows[0]["keterangan"] == "PEMBAYARAN TAGIHAN LISTRIK PASCABAYAR ID PELANGGAN 5201 8844"
    assert rows[1]["saldo"] == "11000000.00"


def test_an_empty_amount_cell_is_null_and_does_not_pull_the_balance_over():
    rows = read(
        record("12/10/2026", "TARIK TUNAI", "500.000,00", "", "9.500.000,00"),
        record("13/10/2026", "SETORAN", "", "250.000,00", "9.750.000,00"),
    )

    assert [(r["debit"], r["kredit"], r["saldo"]) for r in rows] == [
        ("500000.00", None, "9500000.00"),
        (None, "250000.00", "9750000.00"),
    ]


def test_a_real_zero_is_not_an_empty_cell_and_a_dash_is_not_a_number():
    rows = read(
        record("12/10/2026", "BIAYA ADMIN", "0,00", "", "9.500.000,00"),
        record("13/10/2026", "BUNGA", "-", "5.000,00", "9.505.000,00"),
    )

    assert rows[0]["debit"] == "0.00"
    assert rows[1]["debit"] is None and rows[1]["kredit"] == "5000.00"


def test_a_record_whose_only_filled_cell_is_its_description_is_read_as_a_wrap():
    # KNOWN LIMIT, stated as a test so it cannot change unnoticed: `Overtime` with an empty
    # amount, directly under `Meal Allowance`, has exactly the geometry of `DIGITAL PRIMA
    # INV-874` under `TRF MASUK PT CAKRAWALA` - text in the description column, aligned, nothing
    # else. The page cannot tell them apart; wrapped descriptions are far the commoner, so it is
    # read as one.
    rows = read(
        record("01/10/2026", "Meal Allowance", "", "", "500.000,00"),
        more("Overtime"),
    )

    assert len(rows) == 1 and rows[0]["keterangan"] == "Meal Allowance Overtime"


def test_two_records_each_with_a_date_are_never_merged_however_short_their_descriptions():
    rows = read(
        record("12/10/2026", "TARIK TUNAI", "500.000,00", "", "9.500.000,00"),
        record("13/10/2026", "ATM", "100.000,00", "", "9.400.000,00"),
    )

    assert len(rows) == 2


def test_a_note_that_does_not_stand_under_the_description_is_not_taken_for_its_wrap():
    # indented to another place in the column: it continues nothing, and must not be glued to
    # the description above it
    rows = read(
        record("12/10/2026", "TARIK TUNAI", "500.000,00", "", "9.500.000,00"),
        [(0.30, "CATATAN")],
        record("13/10/2026", "SETORAN", "", "250.000,00", "9.750.000,00"),
    )

    assert rows[0]["keterangan"] == "TARIK TUNAI"
    assert [r["tanggal"] for r in rows if r["tanggal"]] == ["2026-10-12", "2026-10-13"]


# --- a unit in the title belongs to the title ------------------------------------------------

PAYSLIP = {"earnings": [{"description": "string", "amount": "decimal"}]}


def test_a_unit_in_brackets_after_a_title_is_part_of_the_title_not_a_column_of_its_own():
    # `Amount (IDR)`: a short number, right-aligned under it, covers `(IDR)` entirely and `Amount`
    # only in part. If `(IDR)` were a column of its own the number would be assigned to it, and
    # the amount of that row would be lost.
    header = [(0.08, "Description"), (0.70, "Amount (IDR)")]
    rows = [
        header,
        [(0.08, "Basic Salary"), (0.70, "12,500,000.00")],
        [(0.08, "Housing"), (0.72, "1,800,000.00")],
        [(0.08, "Meal"), (0.745, "500,000.00")],  # as wide as its right edge allows
    ]
    spec = parse_schema(json.dumps(PAYSLIP), LIMITS)

    out = (
        FieldEngine(glyph_mode="off")
        .run(
            DocumentModel.from_pages([page_of(rows, confidence=0.97)]),
            spec,
            Options(),
            languages=("ind", "eng"),
        )
        .data["earnings"]
    )

    assert [(r["description"], r["amount"]) for r in out] == [
        ("Basic Salary", "12500000.00"),
        ("Housing", "1800000.00"),
        ("Meal", "500000.00"),
    ]


def test_an_ordinary_word_after_a_title_is_still_a_column_of_its_own():
    # `Harga` is not asked for; the numbers under it must not be taken for the quantity's
    header = [(0.08, "Nama"), (0.50, "Qty Harga")]
    rows = [header, [(0.08, "Kertas"), (0.50, "10"), (0.60, "50.000,00")]]
    spec = parse_schema(json.dumps({"items": [{"nama": "string", "qty": "int"}]}), LIMITS)

    out = (
        FieldEngine(glyph_mode="off")
        .run(
            DocumentModel.from_pages([page_of(rows, confidence=0.97)]),
            spec,
            Options(),
            languages=("ind", "eng"),
        )
        .data["items"]
    )

    assert out == [{"nama": "Kertas", "qty": 10}]


# --- the date may be in an object inside the item ---------------------------------------------


def test_a_wrapped_name_is_still_a_wrap_when_the_dates_are_in_an_object_inside_each_item():
    # The record's own scalars are both text (`nama`, `pendidikan`); the date is nested in
    # `lahir`. The table still has a date in every record, and a line with only a name is the
    # wrapped end of one - if it were a record, every later row would move down by one.
    schema = {"anggota": [{"nama": "string", "lahir": {"tanggal": "date"}, "pendidikan": "string"}]}
    header = [(0.05, "Nama"), (0.40, "Tempat Lahir"), (0.58, "Tanggal Lahir"), (0.80, "Pendidikan")]
    rows = [
        header,
        [(0.05, "Dimas Handayani"), (0.40, "Pontianak"), (0.58, "1 Februari 1980"), (0.80, "S1")],
        [(0.05, "Wahyu Gilang"), (0.40, "Makassar"), (0.58, "9 Maret 2007"), (0.80, "SMP")],
        [(0.05, "Maharani")],
        [(0.05, "Mutiara Handayani"), (0.40, "Palembang"), (0.58, "15 April 2011"), (0.80, "SD")],
    ]
    spec = parse_schema(json.dumps(schema), LIMITS)

    out = (
        FieldEngine(glyph_mode="off")
        .run(
            DocumentModel.from_pages([page_of(rows, confidence=0.97)]),
            spec,
            Options(),
            languages=("ind", "eng"),
        )
        .data["anggota"]
    )

    assert [r["nama"] for r in out] == [
        "Dimas Handayani",
        "Wahyu Gilang Maharani",
        "Mutiara Handayani",
    ]
    assert [r["pendidikan"] for r in out] == ["S1", "SMP", "SD"]
