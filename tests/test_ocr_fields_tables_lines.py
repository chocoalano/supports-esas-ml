"""Which lines of a table are records, which are the end of the line above, which are still header.

Learned from a corpus written by someone else, whose tables wrap tighter than they separate rows:

* a line that carries three or more cells is a record. A wrapped line is the end of *a* cell - the
  description, the name - and does not bring a code, a unit and a bin with it;
* the table shows how its own wrapped lines are spaced. Where some lines stand visibly closer to the
  line above than records do, closeness is evidence: a line at the distance of a record is a record,
  however little it says, and one at the closer distance is the end of the cell above. Where no line
  does, spacing says nothing, and the old rule stands;
* a header can be two lines (`Old Price` over `(IDR)`, `Gol.` over `Darah`): a line directly under
  the header, as close as a wrap is, with nothing in it but words, is still header.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from app.services.ocr.types import Box, Line, Page, Word
from tests.ocr_layouts import CHAR_W, ROW_H, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def page_at(rows: list[tuple[float, list[tuple[float, str]]]]) -> Page:
    """Rows at the heights the test gives them: `[(y, [(x, text), ...]), ...]`."""
    lines: list[Line] = []
    for y, cells in rows:
        words: list[Word] = []
        for x, text in cells:
            cursor = x
            for token in text.split():
                width = len(token) * CHAR_W
                words.append(Word(len(words), token, 0.97, Box.clamped(cursor, y, width, ROW_H)))
                cursor += width + CHAR_W * 0.8
        box = words[0].box
        for word in words[1:]:
            box = box.union(word.box)
        lines.append(Line(len(lines), " ".join(w.text for w in words), 0.97, box, words))

    return Page(1, "ocr", "completed", "\n".join(line.text for line in lines), 0.97, lines)


def run(page, schema, name):
    spec = parse_schema(json.dumps(schema), LIMITS)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data[name]
    )


PICK = {
    "items": [{"code": "string", "desc": "string", "qty": "int", "uom": "string", "bin": "string"}]
}
PICK_HEADER = [(0.06, "Code"), (0.20, "Desc"), (0.60, "Qty"), (0.70, "UoM"), (0.80, "Bin")]


def test_a_line_with_three_cells_is_a_record_and_not_the_end_of_the_line_above():
    rows = run(
        page_of(
            [
                PICK_HEADER,
                [
                    (0.06, "SKU-1"),
                    (0.20, "HEAVY BRACKET"),
                    (0.60, "24"),
                    (0.70, "PCS"),
                    (0.80, "B-12"),
                ],
                [(0.20, "GALVANISED STEEL")],
                [(0.06, "SKU-2"), (0.20, "stainless bolt"), (0.70, "BOX"), (0.80, "B-14")],
                [(0.06, "SKU-3"), (0.20, "gloves"), (0.60, "10"), (0.70, "PK"), (0.80, "C-02")],
            ],
            confidence=0.97,
        ),
        PICK,
        "items",
    )

    assert [r["code"] for r in rows] == ["SKU-1", "SKU-2", "SKU-3"]
    assert rows[0]["desc"] == "HEAVY BRACKET GALVANISED STEEL"
    assert rows[1]["qty"] is None


TIGHT_PAGE = [
    (0.10, PICK_HEADER),
    (
        0.140,
        [(0.06, "SKU-1"), (0.20, "HEAVY BRACKET"), (0.60, "24"), (0.70, "PCS"), (0.80, "B-12")],
    ),
    (0.165, [(0.20, "galvanised steel")]),
    (0.205, [(0.06, "SKU-2"), (0.20, "Glove"), (0.60, "10"), (0.70, "PK"), (0.80, "C-02")]),
    (0.245, [(0.06, "SKU-3"), (0.20, "Hex bolt"), (0.60, "5"), (0.70, "BOX"), (0.80, "B-14")]),
]


def test_where_the_table_wraps_tight_a_line_at_the_distance_of_a_record_is_a_record():
    # `Denda` has two cells and stands as far under the line above as every record does, in a table
    # whose wrapped lines stand visibly closer: it is a record, and its numbers are empty
    page = page_at([*TIGHT_PAGE, (0.285, [(0.20, "Denda hilang"), (0.70, "PCS")])])

    rows = run(page, PICK, "items")

    assert [r["desc"] for r in rows] == [
        "HEAVY BRACKET galvanised steel",
        "Glove",
        "Hex bolt",
        "Denda hilang",
    ]
    assert rows[3]["qty"] is None


def test_where_the_table_wraps_tight_a_line_at_the_tight_distance_is_the_end_of_the_cell_above():
    page = page_at([*TIGHT_PAGE, (0.267, [(0.20, "Denda hilang"), (0.70, "PCS")])])

    rows = run(page, PICK, "items")

    assert len(rows) == 3
    assert rows[2]["desc"] == "Hex bolt Denda hilang"


def test_where_no_line_stands_closer_than_a_record_spacing_says_nothing():
    page = page_of(
        [
            PICK_HEADER,
            [(0.06, "SKU-1"), (0.20, "HEAVY BRACKET"), (0.60, "24"), (0.70, "PCS"), (0.80, "B-12")],
            [(0.20, "GALVANISED STEEL"), (0.70, "PCS")],
            [(0.06, "SKU-2"), (0.20, "Glove"), (0.60, "10"), (0.70, "PK"), (0.80, "C-02")],
        ],
        confidence=0.97,
    )

    rows = run(page, PICK, "items")

    assert len(rows) == 2  # as it always was: a line of text under a record, in a typed table


PRICES = {"items": [{"item_no": "string", "product": "string", "old_price": "decimal"}]}


def test_the_second_line_of_a_header_is_not_a_record():
    page = page_at(
        [
            (0.100, [(0.06, "Item"), (0.30, "Product"), (0.70, "Old Price")]),
            (0.121, [(0.06, "No"), (0.72, "(IDR)")]),
            (0.160, [(0.06, "SP-1204"), (0.30, "Premium Rice"), (0.70, "70,000.00")]),
            (0.200, [(0.06, "SP-1311"), (0.30, "Sunflower Oil"), (0.70, "124,000.00")]),
            (0.221, [(0.30, "jerrycan")]),
            (0.260, [(0.06, "SP-1420"), (0.30, "Noodles"), (0.70, "52,000.00")]),
        ]
    )

    rows = run(page, PRICES, "items")

    assert [r["item_no"] for r in rows] == ["SP-1204", "SP-1311", "SP-1420"]
    assert rows[1]["product"] == "Sunflower Oil jerrycan"


WORDS = {"rows": [{"kode": "string", "nama": "string", "unit": "string"}]}


def test_a_first_record_of_words_at_the_distance_of_a_record_is_not_header():
    # nothing in it is a number, and nothing about it is close: it is the first row
    page = page_at(
        [
            (0.100, [(0.06, "Kode"), (0.30, "Nama"), (0.70, "Unit")]),
            (0.140, [(0.06, "Alpha"), (0.30, "Baut"), (0.70, "Box")]),
            (0.180, [(0.06, "Beta"), (0.30, "Mur"), (0.70, "Pack")]),
            (0.220, [(0.06, "Gamma"), (0.30, "Kunci"), (0.70, "Set")]),
        ]
    )

    rows = run(page, WORDS, "rows")

    assert [r["kode"] for r in rows] == ["Alpha", "Beta", "Gamma"]
