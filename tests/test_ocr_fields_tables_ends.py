"""Where a table ends: at its total, and at a page that is not its own.

`Total  17.500.000,00` under a payment schedule is not a payment. When the schema has a field called
`total` the table already stopped there; when it does not - the caller wanted the schedule - the
sum became a seventh instalment. And the next page may open with the header of a *different*
table whose columns happen to fall where this one's do: that is not the first table going on.
What continues a table is rows that read as its columns do.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
SCHEDULE = {"schedule": [{"due": "date", "amount": "decimal", "status": "string"}]}
HEADER = [(0.06, "Due Date"), (0.50, "Amount"), (0.76, "Status")]


def read(pages, schema=SCHEDULE, name="schedule"):
    spec = parse_schema(json.dumps(schema), LIMITS)
    built = [page_of(rows, number=i + 1, confidence=0.97) for i, rows in enumerate(pages)]

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages(built), spec, Options(), languages=("ind", "eng"))
        .data[name]
    )


def instalment(date, amount, status="Paid"):
    return [(0.06, date), (0.50, amount), (0.76, status)]


def test_a_total_row_is_the_end_of_the_table_and_not_a_row_of_it():
    rows = read(
        [
            [
                HEADER,
                instalment("24-12-2026", "3.500.000,00"),
                instalment("24-01-2027", "3.500.000,00"),
                [(0.30, "Total"), (0.50, "7.000.000,00")],
            ]
        ]
    )

    assert [r["amount"] for r in rows] == ["3500000.00", "3500000.00"]


def test_the_usual_ways_of_writing_a_total_are_totals():
    for label in ("Subtotal", "Sub Total", "Grand Total", "Jumlah", "TOTAL BAYAR", "Total Tagihan"):
        rows = read(
            [
                [
                    HEADER,
                    instalment("24-12-2026", "3.500.000,00"),
                    [(0.20, label), (0.50, "3.500.000,00")],
                ]
            ]
        )

        assert len(rows) == 1, label


def test_a_description_that_merely_begins_with_total_is_a_row():
    schema = {"jobs": [{"uraian": "string", "biaya": "decimal"}]}
    rows = read(
        [
            [
                [(0.06, "Uraian"), (0.60, "Biaya")],
                [(0.06, "Total Station Survey"), (0.60, "1.500.000,00")],
                [(0.06, "Pemetaan lahan"), (0.60, "2.000.000,00")],
            ]
        ],
        schema=schema,
        name="jobs",
    )

    assert [r["uraian"] for r in rows] == ["Total Station Survey", "Pemetaan lahan"]


def test_the_header_of_another_table_on_the_next_page_does_not_continue_this_one():
    rows = read(
        [
            [
                HEADER,
                instalment("24-12-2026", "3.500.000,00"),
                instalment("24-01-2027", "3.500.000,00"),
            ],
            [
                [(0.06, "Kode"), (0.30, "Keterangan"), (0.50, "Nilai Perolehan"), (0.76, "Tahun")],
                [(0.06, "010"), (0.30, "Tanah dan bangunan"), (0.50, "850.000.000,00")],
            ],
        ]
    )

    assert [r["amount"] for r in rows] == ["3500000.00", "3500000.00"]


def test_rows_that_read_as_its_columns_do_continue_the_table_without_a_header():
    rows = read(
        [
            [
                HEADER,
                instalment("24-12-2026", "3.500.000,00"),
            ],
            [
                instalment("24-01-2027", "3.500.000,00"),
                instalment("24-02-2027", "3.500.000,00", "-"),
            ],
        ]
    )

    assert [r["due"] for r in rows] == ["2026-12-24", "2027-01-24", "2027-02-24"]


def test_numbers_that_stand_where_the_tables_numbers_never_stood_do_not_continue_it():
    # the next page has rows that read as this table's (a date, an amount, a word) - but the
    # amounts are set 0.08 further right than any amount of the table so far was
    rows = read(
        [
            [
                HEADER,
                instalment("24-12-2026", "3.500.000,00"),
                instalment("24-01-2027", "3.500.000,00"),
            ],
            [
                [(0.06, "24-02-2027"), (0.58, "3.500.000,00"), (0.76, "Paid")],
                [(0.06, "24-03-2027"), (0.58, "3.500.000,00"), (0.76, "Paid")],
            ],
        ]
    )

    assert [r["due"] for r in rows] == ["2026-12-24", "2027-01-24"]
