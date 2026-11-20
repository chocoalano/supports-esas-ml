"""A line of prose under or inside a table is not a row of it.

`Fines are charged per day after the due date.` runs across the whole width of a loan table, and
`bersambung ke halaman berikutnya` closes a page of an invoice. Neither is a record: each used to
become one - the sentence cut at the column titles it happened to pass under, its words handed
out as a book title, a due date and a fine. A row is cells in columns. A line that is one run of
words wider than a cell, with no number in it and nothing else on its row, is a note.

What is not touched: a line with a figure in it. Whether a sentence with a number in it is a note
is not something the layout can say, and it is left as it always was.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
LOANS = {"loans": [{"title": "string", "due": "date", "fine": "decimal"}]}
HEADER = [(0.06, "Book Title"), (0.40, "Due"), (0.70, "Fine")]


def read(*pages_rows, schema=LOANS, name="loans"):
    spec = parse_schema(json.dumps(schema), LIMITS)
    pages = [page_of(rows, number=i + 1, confidence=0.97) for i, rows in enumerate(pages_rows)]

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages(pages), spec, Options(), languages=("ind", "eng"))
        .data[name]
    )


def test_a_sentence_across_the_columns_under_the_table_is_not_a_row():
    rows = read(
        [
            HEADER,
            [(0.06, "Clean Code"), (0.40, "03/10/2026"), (0.70, "0,00")],
            [(0.06, "Bumi Manusia"), (0.40, "12/10/2026"), (0.70, "5.000,00")],
            [(0.06, "Fines are charged per day after the due date")],
        ]
    )

    assert [r["title"] for r in rows] == ["Clean Code", "Bumi Manusia"]


def test_a_note_between_two_rows_is_skipped_and_the_table_goes_on():
    rows = read(
        [
            HEADER,
            [(0.06, "Clean Code"), (0.40, "03/10/2026"), (0.70, "0,00")],
            [(0.06, "bersambung ke halaman berikutnya terima kasih")],
            [(0.06, "Bumi Manusia"), (0.40, "12/10/2026"), (0.70, "5.000,00")],
        ]
    )

    assert [r["title"] for r in rows] == ["Clean Code", "Bumi Manusia"]


def test_a_note_at_the_foot_of_a_page_does_not_end_the_table_on_the_next():
    rows = read(
        [
            HEADER,
            [(0.06, "Clean Code"), (0.40, "03/10/2026"), (0.70, "0,00")],
            [(0.06, "bersambung ke halaman berikutnya terima kasih")],
        ],
        [
            HEADER,
            [(0.06, "Bumi Manusia"), (0.40, "12/10/2026"), (0.70, "5.000,00")],
        ],
    )

    assert [r["title"] for r in rows] == ["Clean Code", "Bumi Manusia"]
