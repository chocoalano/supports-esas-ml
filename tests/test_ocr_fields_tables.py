"""Rows of a table, and repeated records, read into the array the caller asked for.

The tables here are laid out by hand so each test says where every cell is. What is checked is
what makes a table hard: a row's quantity staying with that row's product, a blank cell not
pulling the next column over, a repeated header not becoming an item, a number aligned to the
right edge of its column.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))

HEADER = [
    (0.08, "No"),
    (0.14, "Nama Barang"),
    (0.50, "Qty"),
    (0.60, "Harga Satuan"),
    (0.80, "Jumlah"),
]
INVOICE = {
    "items": [
        {
            "product_name": "string",
            "quantity": "int",
            "unit_price": "decimal",
            "subtotal": {"type": "decimal", "aliases": ["Jumlah"]},
        }
    ],
    "grand_total": "decimal",
}


def row(number, name, qty, price, total):
    cells = [(0.08, str(number)), (0.14, name)]
    for x, text in ((0.50, qty), (0.60, price), (0.80, total)):
        if text:
            cells.append((x, text))

    return cells


def read(schema, *pages, options=None, **engine):
    spec = parse_schema(json.dumps(schema), LIMITS)

    return FieldEngine(**engine).run(
        DocumentModel.from_pages(list(pages)), spec, options or Options()
    )


def invoice_page(*rows, footer=True, header=HEADER):
    body = [header, *rows]
    if footer:
        body.append([(0.60, "Grand Total :"), (0.80, "Rp 1.500.000,00")])

    return page_of(body)


THREE = (
    row(1, "Kertas A4", "10", "Rp 50.000,00", "Rp 500.000,00"),
    row(2, "Tinta Printer", "2", "Rp 250.000,00", "Rp 500.000,00"),
    row(3, "Map Folder", "100", "Rp 5.000,00", "Rp 500.000,00"),
)


def test_each_row_keeps_its_own_cells_together():
    outcome = read(INVOICE, invoice_page(*THREE))

    assert outcome.data["items"] == [
        {
            "product_name": "Kertas A4",
            "quantity": 10,
            "unit_price": "50000.00",
            "subtotal": "500000.00",
        },
        {
            "product_name": "Tinta Printer",
            "quantity": 2,
            "unit_price": "250000.00",
            "subtotal": "500000.00",
        },
        {
            "product_name": "Map Folder",
            "quantity": 100,
            "unit_price": "5000.00",
            "subtotal": "500000.00",
        },
    ]
    assert outcome.data["grand_total"] == "1500000.00"  # the totals row is not an item
    assert outcome.results["items"].status == "extracted"
    assert outcome.results["items[1].quantity"].source_text == "2"
    assert outcome.results["items[2].product_name"].page == 1


def test_a_column_the_schema_does_not_ask_for_is_ignored_not_shifted_into_a_field():
    outcome = read({"items": [{"quantity": "int"}]}, invoice_page(*THREE))

    assert outcome.data["items"] == [{"quantity": 10}, {"quantity": 2}, {"quantity": 100}]


def test_a_blank_cell_stays_blank_and_does_not_pull_the_next_column_over():
    rows = (
        row(1, "Kertas A4", "10", "Rp 50.000,00", "Rp 500.000,00"),
        row(2, "Jasa Pengiriman", "", "", "Rp 75.000,00"),
    )
    outcome = read(INVOICE, invoice_page(*rows))

    assert outcome.data["items"][1] == {
        "product_name": "Jasa Pengiriman",
        "quantity": None,
        "unit_price": None,
        "subtotal": "75000.00",
    }
    assert outcome.results["items[1].quantity"].reason == "empty_cell"
    assert outcome.results["items[1].subtotal"].status == "extracted"


def test_a_number_aligned_to_the_right_edge_of_its_column_belongs_to_that_column():
    # header "Harga Satuan" ends at 0.7298; this value ends there too but starts left of it
    # cells in reading order, as an engine reports them: left to right
    rows = (
        [
            (0.08, "1"),
            (0.14, "Kertas A4"),
            (0.50, "10"),
            (0.567, "Rp 1.250.000,00"),
            (0.80, "Rp 500.000,00"),
        ],
    )
    outcome = read({"items": [{"unit_price": "decimal", "quantity": "int"}]}, invoice_page(*rows))

    assert outcome.data["items"] == [{"unit_price": "1250000.00", "quantity": 10}]


def test_a_long_text_under_a_narrow_title_belongs_to_the_column_it_starts_in():
    # the title "Nama" is four letters wide; the text runs far past it, so its centre is nowhere
    # near the title - what ties it to the column is that it starts there
    header = [(0.08, "No"), (0.14, "Nama"), (0.62, "Qty")]
    long_name = "Kertas fotokopi warna A4 premium 80 gsm"
    rows = [[(0.08, "1"), (0.14, long_name), (0.62, "10")]]
    outcome = read(
        {"items": [{"nama": "string", "quantity": "int"}]},
        page_of([header, *rows]),
    )

    assert outcome.data["items"] == [{"nama": long_name, "quantity": 10}]


def test_a_wide_number_aligned_right_belongs_to_the_column_it_ends_in():
    # it starts far to the left of its title, and its centre is closer to the quantity column's
    # than to its own: only the right edge says which column it is in
    header = [(0.14, "Nama Barang"), (0.50, "Qty"), (0.60, "Harga Satuan")]
    wide = "Rp 1.234.567.890,00"
    # ends where the title "Harga Satuan" ends: 0.60 + 12 characters and a space of text
    right_edge = 0.7298
    words = len("Rp") * 0.011 + 0.0088 + len("1.234.567.890,00") * 0.011
    rows = [[(0.14, "Genset"), (right_edge - words, wide)]]
    outcome = read(
        {"items": [{"product_name": "string", "quantity": "int", "unit_price": "decimal"}]},
        page_of([header, *rows]),
    )

    assert outcome.data["items"] == [
        {"product_name": "Genset", "quantity": None, "unit_price": "1234567890.00"}
    ]


def test_a_number_that_covers_two_titles_equally_goes_to_the_one_its_edge_lines_up_with():
    # it spans both narrow titles; it ends exactly where "Qty" ends, far from where "Nama" begins
    header = [(0.14, "Nama"), (0.30, "Qty")]
    number = "1.000.000.000.000.000"
    qty_right_edge = 0.30 + 3 * 0.011
    start = qty_right_edge - len(number) * 0.011  # the width the layout helper really gives it
    outcome = read(
        {"items": [{"nama": "string", "quantity": "int"}]},
        page_of([header, [(start, number)]]),
    )

    assert outcome.data["items"] == [{"nama": None, "quantity": 1000000000000000}]


def test_a_cell_that_has_drifted_a_little_from_its_title_is_still_in_its_column():
    header = [(0.14, "Nama Barang"), (0.50, "Qty")]
    rows = [[(0.14, "Genset"), (0.56, "10")]]  # 0.56 is clear of "Qty", which ends at 0.533
    outcome = read(
        {"items": [{"product_name": "string", "quantity": "int"}]}, page_of([header, *rows])
    )

    assert outcome.data["items"] == [{"product_name": "Genset", "quantity": 10}]


def test_the_same_row_twice_is_two_items_nothing_is_merged_or_invented():
    rows = (THREE[0], THREE[0])
    outcome = read({"items": [{"product_name": "string"}]}, invoice_page(*rows))

    assert outcome.data["items"] == [{"product_name": "Kertas A4"}, {"product_name": "Kertas A4"}]


def test_a_missing_subtotal_is_derived_when_the_schema_allows_it_and_says_so():
    schema = {
        "items": [
            {
                "quantity": "int",
                "unit_price": "decimal",
                "subtotal": {
                    "type": "decimal",
                    "aliases": ["Jumlah"],
                    "derive": {"operation": "product", "operands": ["quantity", "unit_price"]},
                },
            }
        ]
    }
    rows = (
        row(1, "Kertas A4", "10", "Rp 50.000,00", ""),
        row(2, "Tinta", "2", "Rp 250.000,00", "Rp 400.000,00"),
    )
    outcome = read(schema, invoice_page(*rows, footer=False))

    assert [i["subtotal"] for i in outcome.data["items"]] == ["500000.00", None]
    assert outcome.results["items[0].subtotal"].status == "derived"
    assert outcome.results["items[0].subtotal"].source_fields == (
        "items[0].quantity",
        "items[0].unit_price",
    )
    # the document says 400.000,00, the arithmetic says 500.000,00: not overwritten, flagged
    assert outcome.results["items[1].subtotal"].status == "conflict"


# --- pages ------------------------------------------------------------------------------------


def test_a_header_repeated_on_the_next_page_is_not_an_item_and_the_rows_continue():
    first = invoice_page(THREE[0], THREE[1], footer=False)
    second = page_of(
        [HEADER, THREE[2], [(0.60, "Grand Total :"), (0.80, "Rp 1.500.000,00")]], number=2
    )
    outcome = read(INVOICE, first, second)

    assert [i["product_name"] for i in outcome.data["items"]] == [
        "Kertas A4",
        "Tinta Printer",
        "Map Folder",
    ]
    assert outcome.results["items[2].product_name"].page == 2


def test_rows_that_carry_on_without_a_header_are_followed_when_the_columns_line_up():
    first = invoice_page(THREE[0], THREE[1], footer=False)
    second = page_of([THREE[2], [(0.60, "Grand Total :"), (0.80, "Rp 1.500.000,00")]], number=2)
    outcome = read(INVOICE, first, second)

    assert [i["product_name"] for i in outcome.data["items"]] == [
        "Kertas A4",
        "Tinta Printer",
        "Map Folder",
    ]


def test_a_line_that_only_continues_the_name_above_it_is_part_of_that_row():
    rows = (
        row(1, "Kertas A4", "10", "Rp 50.000,00", "Rp 500.000,00"),
        [(0.14, "putih 80 gsm")],
        row(2, "Tinta Printer", "2", "Rp 250.000,00", "Rp 500.000,00"),
    )
    outcome = read(INVOICE, invoice_page(*rows))

    assert [i["product_name"] for i in outcome.data["items"]] == [
        "Kertas A4 putih 80 gsm",
        "Tinta Printer",
    ]


# --- not there, empty, too many ---------------------------------------------------------------


def test_no_table_is_not_an_empty_table():
    outcome = read(INVOICE, page_of(form(("Grand Total", "Rp 1.500.000,00"))))
    result = outcome.results["items"]

    assert outcome.data["items"] is None
    assert (result.status, result.reason) == ("not_found", "no_table_found")


def test_a_table_with_a_header_and_no_rows_is_known_to_be_empty():
    outcome = read(INVOICE, invoice_page(footer=True))
    result = outcome.results["items"]

    assert outcome.data["items"] == []
    assert (result.status, result.reason) == ("extracted", "no_rows")


def test_more_rows_than_the_limit_is_a_refusal_not_a_silent_cut():
    outcome = read(INVOICE, invoice_page(*THREE), max_array_items=2)
    result = outcome.results["items"]

    assert outcome.data["items"] is None
    assert (result.status, result.reason) == ("invalid", "too_many_rows")


# --- records without a table ------------------------------------------------------------------


def test_repeated_records_are_split_where_a_field_comes_round_again():
    rows = [
        [(0.08, "Riwayat Pendidikan")],
        *form(
            ("Institusi", "ITB"),
            ("Tahun Lulus", "2010"),
            ("Institusi", "UI"),
            ("Tahun Lulus", "2015"),
        ),
        *form(("Nama", "ANDI")),
    ]
    schema = {"education": [{"institusi": "string", "tahun_lulus": "int"}], "name": "string"}
    outcome = read(schema, page_of(rows))

    assert outcome.data["education"] == [
        {"institusi": "ITB", "tahun_lulus": 2010},
        {"institusi": "UI", "tahun_lulus": 2015},
    ]
    assert outcome.data["name"] == "ANDI"  # the records stop where another field starts


def test_records_need_their_heading_so_a_stray_label_is_not_taken_for_a_record():
    rows = form(("Institusi", "ITB"), ("Tahun Lulus", "2010"))
    outcome = read({"education": [{"institusi": "string", "tahun_lulus": "int"}]}, page_of(rows))

    assert outcome.data["education"] is None


# --- lists of plain values --------------------------------------------------------------------


def test_a_list_of_plain_values_is_split_at_commas_and_semicolons():
    outcome = read({"keahlian": ["string"]}, page_of(form(("Keahlian", "Python, SQL; Docker"))))

    assert outcome.data["keahlian"] == ["Python", "SQL", "Docker"]
    assert outcome.results["keahlian"].status == "extracted"


def test_a_list_written_as_bullets_under_its_label_is_read_line_by_line():
    rows = [[(0.08, "Keahlian")], [(0.10, "- Python")], [(0.10, "- SQL")], [(0.10, "- Docker")]]
    outcome = read({"keahlian": ["string"]}, page_of(rows))

    assert outcome.data["keahlian"] == ["Python", "SQL", "Docker"]


def test_a_list_nobody_wrote_is_null_not_an_empty_list():
    outcome = read({"keahlian": ["string"]}, page_of(form(("Nama", "ANDI"))))

    assert outcome.data["keahlian"] is None
    assert outcome.results["keahlian"].status == "not_found"


@pytest.mark.parametrize("bad", ["abc", "1,2,x"])
def test_one_value_of_the_wrong_type_in_a_list_holds_the_whole_list_back(bad):
    outcome = read({"angka": ["int"]}, page_of(form(("Angka", bad))))

    assert outcome.data["angka"] is None
    assert outcome.results["angka"].status == "invalid"


# --- what a real engine does to a table (seen on real OCR output of the dev corpus) ---------------


def test_two_titles_set_close_together_are_two_columns_not_one():
    # "Item" and "Description" sit a space apart, so they are read as one title - but only
    # "Description" names the field, and the number under "Item" is not part of it
    header = [(0.08, "Item"), (0.13, "Description"), (0.55, "Qty")]
    rows = [[(0.08, "1"), (0.13, "Stapler Besar"), (0.55, "16")]]
    outcome = read(
        {"lines": [{"description": "string", "quantity": "int"}]}, page_of([header, *rows])
    )

    assert outcome.data["lines"] == [{"description": "Stapler Besar", "quantity": 16}]


def test_a_title_misread_by_one_letter_still_finds_its_column_inside_a_header_row():
    header = [(0.08, "No"), (0.14, "Nama Barang"), (0.50, "Oty"), (0.60, "Harga Satuan")]
    rows = [[(0.08, "1"), (0.14, "Kertas A4"), (0.50, "10"), (0.60, "Rp 50.000,00")]]
    outcome = read(
        {"items": [{"product_name": "string", "quantity": "int", "unit_price": "decimal"}]},
        page_of([header, *rows]),
    )

    assert outcome.data["items"] == [
        {"product_name": "Kertas A4", "quantity": 10, "unit_price": "50000.00"}
    ]


def test_a_misread_title_is_not_matched_outside_a_header_row_or_to_an_unrelated_word():
    # one matching title is not a header, and "Oty" must not be forced onto a field it is not
    # near: the table is simply not found
    header = [(0.14, "Nama Barang"), (0.50, "Oty")]
    rows = [[(0.14, "Kertas A4"), (0.50, "10")]]
    outcome = read({"items": [{"quantity": "int", "berat": "decimal"}]}, page_of([header, *rows]))

    assert outcome.data["items"] is None


def test_two_amounts_that_ran_together_in_one_segment_are_split_between_their_columns():
    # right-aligned columns that touch: the engine reports one segment across both titles
    header = [(0.14, "Nama Barang"), (0.50, "Harga"), (0.72, "Jumlah")]
    price_x, total_x = 0.50, 0.72
    run = "Rp 336.000,00 Rp 4.704.000,00"  # one segment, as the gap between them is a space
    rows = [[(0.14, "Kabel LAN"), (price_x, run)]]
    outcome = read(
        {"items": [{"product_name": "string", "harga": "decimal", "jumlah": "decimal"}]},
        page_of([header, *rows]),
    )

    assert total_x > price_x
    assert outcome.data["items"] == [
        {"product_name": "Kabel LAN", "harga": "336000.00", "jumlah": "4704000.00"}
    ]


@pytest.mark.parametrize(
    ("a", "b", "close"),
    [
        ("qty", "oty", True),  # one letter changed
        ("qty", "qtyy", True),  # one letter inserted
        ("quantity", "quantty", True),  # one letter dropped
        ("qty", "qty", True),
        ("qty", "abc", False),
        ("qty", "otyy", False),  # two edits
        ("harga", "hargas", True),
        ("harga", "ha", False),
    ],
)
def test_within_one_letter_means_exactly_that(a, b, close):
    from app.services.ocr.fields.tables import _within_one

    assert _within_one(a, b) is close
    assert _within_one(b, a) is close


# --- two fields that want the same title (a swap here makes every row wrong) -------------------


def test_a_title_that_is_exactly_an_alias_belongs_to_that_field_not_to_a_synonym_of_another():
    # "Jumlah" is the written alias of subtotal and, by the dictionary, a word for quantity;
    # "Oty" is then quantity's own misread title - not subtotal's, and not left over
    header = [(0.14, "Nama Barang"), (0.50, "Oty"), (0.60, "Harga Satuan"), (0.80, "Jumlah")]
    rows = [[(0.14, "Kabel LAN"), (0.50, "14"), (0.60, "Rp 336.000,00"), (0.80, "Rp 4.704.000,00")]]
    schema = {
        "items": [
            {
                "product_name": "string",
                "quantity": "int",
                "unit_price": "decimal",
                "subtotal": {"type": "decimal", "aliases": ["Jumlah"]},
            }
        ]
    }
    outcome = read(schema, page_of([header, *rows]))

    assert outcome.data["items"] == [
        {
            "product_name": "Kabel LAN",
            "quantity": 14,
            "unit_price": "336000.00",
            "subtotal": "4704000.00",
        }
    ]


def test_a_title_two_fields_want_equally_is_given_to_neither():
    # both quantity and total are "Jumlah" in the dictionary; nothing says which this column is
    header = [(0.14, "Nama Barang"), (0.50, "Jumlah"), (0.70, "Harga")]
    rows = [[(0.14, "Kabel LAN"), (0.50, "14"), (0.70, "Rp 336.000,00")]]
    schema = {
        "items": [{"product_name": "string", "quantity": "int", "total": "int", "harga": "decimal"}]
    }
    outcome = read(schema, page_of([header, *rows]))

    assert outcome.data["items"] == [
        {"product_name": "Kabel LAN", "quantity": None, "total": None, "harga": "336000.00"}
    ]
    assert outcome.results["items[0].quantity"].reason == "column_not_found"


def test_a_misread_title_is_matched_by_the_fields_own_name_not_by_a_synonym_of_its_alias():
    # subtotal answers to "Jumlah", and "jumlah" is a synonym group that includes "qty": the
    # group must not let "Oty" be taken for subtotal's title
    header = [(0.14, "Nama Barang"), (0.50, "Oty"), (0.60, "Harga Satuan")]
    rows = [[(0.14, "Kabel LAN"), (0.50, "14"), (0.60, "Rp 336.000,00")]]
    schema = {
        "items": [
            {
                "product_name": "string",
                "unit_price": "decimal",
                "subtotal": {"type": "decimal", "aliases": ["Jumlah"]},
            }
        ]
    }
    outcome = read(schema, page_of([header, *rows]))

    assert outcome.data["items"] == [
        {"product_name": "Kabel LAN", "unit_price": "336000.00", "subtotal": None}
    ]


# --- found on the held-out split (the first run of it, which stays the official result) -----------


def test_a_table_that_carries_on_after_a_title_on_the_next_page_is_followed():
    # page two does not start with the header: a title comes first, as on a real continuation
    first = invoice_page(THREE[0], THREE[1], footer=False)
    second = page_of(
        [
            [(0.35, "FAKTUR PENJUALAN (lanjutan)")],
            [(0.08, "Halaman 2")],
            HEADER,
            THREE[2],
            [(0.60, "Grand Total :"), (0.80, "Rp 1.500.000,00")],
        ],
        number=2,
    )
    outcome = read(INVOICE, first, second)

    assert [i["product_name"] for i in outcome.data["items"]] == [
        "Kertas A4",
        "Tinta Printer",
        "Map Folder",
    ]
    assert outcome.results["items[2].product_name"].page == 2


def test_a_following_page_with_nothing_like_the_table_ends_it():
    first = invoice_page(THREE[0], footer=False)
    second = page_of([[(0.08, "Lampiran")], [(0.08, "Catatan tambahan tanpa tabel")]], number=2)
    outcome = read(INVOICE, first, second)

    assert [i["product_name"] for i in outcome.data["items"]] == ["Kertas A4"]


def test_a_header_that_lost_a_title_on_one_page_is_still_the_same_table_as_the_full_one():
    # page one's header lost "Jumlah" to the engine; page two's has all four. Same columns in the
    # same places: one table, read with the fullest header's columns from the first page on
    short = [h for h in HEADER if h[1] != "Jumlah"]
    first = invoice_page(THREE[0], THREE[1], footer=False, header=short)
    second = page_of(
        [
            [(0.35, "FAKTUR PENJUALAN (lanjutan)")],
            HEADER,
            THREE[2],
            [(0.60, "Grand Total :"), (0.80, "Rp 1.500.000,00")],
        ],
        number=2,
    )
    outcome = read(INVOICE, first, second)

    assert outcome.results["items"].status == "extracted"
    assert [i["product_name"] for i in outcome.data["items"]] == [
        "Kertas A4",
        "Tinta Printer",
        "Map Folder",
    ]
    assert [i["subtotal"] for i in outcome.data["items"]] == ["500000.00"] * 3


def test_two_headers_that_put_the_same_field_in_different_columns_are_two_tables():
    # a second table on the page with the same words but another layout is not this one
    other = [(0.08, "No"), (0.14, "Jumlah"), (0.30, "Nama Barang"), (0.60, "Harga Satuan")]
    first = invoice_page(THREE[0], footer=False)
    second = page_of([other, [(0.14, "5"), (0.30, "Lain"), (0.60, "Rp 1,00")]], number=2)
    outcome = read(INVOICE, first, second)

    assert outcome.results["items"].status == "ambiguous"
    assert outcome.results["items"].reason == "several_tables"
