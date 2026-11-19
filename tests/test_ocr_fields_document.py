"""The intermediate representation: segments, visual rows, labels and where their values are."""

from __future__ import annotations

from app.services.ocr.fields.document import DocumentModel, Ref
from tests.ocr_layouts import form, page_of


def model(*pages) -> DocumentModel:
    return DocumentModel.from_pages(list(pages))


def test_a_line_is_cut_into_segments_at_a_column_gap_but_not_at_a_space():
    doc = model(page_of([[(0.08, "Nama Lengkap :"), (0.40, "ANDI PRATAMA")]]))
    (line,) = doc.lines

    assert [s.text for s in line.segments] == ["Nama Lengkap :", "ANDI PRATAMA"]


def test_words_with_ordinary_spacing_stay_one_segment():
    doc = model(page_of([[(0.08, "Jl. Merdeka No. 12 Bandung")]]))

    assert len(doc.lines[0].segments) == 1


def test_a_label_and_value_the_engine_reported_as_separate_lines_share_a_visual_row():
    doc = model(page_of([[(0.08, "Nama :")], [(0.40, "ANDI")]], pitch=0.0))
    # pitch 0: both engine lines sit at the same height - one row on the page
    (row,) = doc.rows(1)

    assert [s.text for s in row.segments] == ["Nama :", "ANDI"]


def test_rows_follow_the_page_top_to_bottom_and_cells_left_to_right():
    doc = model(page_of(form(("Nama", "ANDI"), ("Alamat", "Jl. Mawar"))))
    rows = doc.rows(1)

    assert [[s.text for s in r.segments] for r in rows] == [
        ["Nama :", "ANDI"],
        ["Alamat :", "Jl. Mawar"],
    ]


def test_evidence_is_a_span_of_a_lines_text_and_it_can_be_read_back():
    doc = model(page_of([[(0.08, "Tanggal Lahir : 14 Mei 1990")]]))
    line = doc.lines[0]
    start = line.text.index("14 Mei")
    ref = Ref(page=1, line=line.index, start=start, end=len(line.text))

    assert doc.text_of(ref) == "14 Mei 1990"
    assert doc.box_of(ref) is not None
    assert doc.text_of(Ref(page=1, line=99, start=0, end=3)) is None  # no such line
    assert doc.text_of(Ref(page=1, line=0, start=5, end=9999)) is None  # runs off the line
    assert doc.text_of(Ref(page=7, line=0, start=0, end=3)) is None  # no such page


def test_the_box_of_a_span_covers_exactly_the_words_it_touches():
    doc = model(page_of([[(0.10, "alpha beta gamma")]]))
    line = doc.lines[0]
    ref = Ref(page=1, line=0, start=line.text.index("beta"), end=len(line.text))
    box = doc.box_of(ref)

    alpha, beta, gamma = line.words
    assert box.x == beta.box.x
    assert abs((box.x + box.width) - (gamma.box.x + gamma.box.width)) < 1e-5
    assert box.x > alpha.box.x


# --- labels and their values -----------------------------------------------------------------


def labels(doc: DocumentModel, *, bare: bool = False):
    return {label.text: label for label in doc.labels(include_bare=bare)}


def test_a_label_with_a_colon_carries_the_value_after_it():
    doc = model(page_of([[(0.08, "Tempat Lahir: Bandung")]]))
    label = labels(doc)["Tempat Lahir"]

    assert doc.text_of(label.inline) == "Bandung"


def test_a_label_in_its_own_column_finds_its_value_to_the_right():
    doc = model(page_of(form(("Nama", "ANDI PRATAMA"))))
    label = labels(doc)["Nama"]

    assert label.inline is None
    assert [doc.text_of(v) for v in doc.values_right(label)] == ["ANDI PRATAMA"]


def test_a_stray_colon_of_its_own_between_label_and_value_is_skipped():
    doc = model(page_of([[(0.08, "Nama"), (0.30, ":"), (0.34, "ANDI")]]))
    label = labels(doc, bare=True)["Nama"]

    assert [doc.text_of(v) for v in doc.values_right(label)] == ["ANDI"]


def test_a_value_below_its_label_is_found_when_nothing_is_to_the_right():
    doc = model(page_of([[(0.08, "Alamat")], [(0.08, "Jl. Mawar No. 3")]]))
    label = labels(doc, bare=True)["Alamat"]

    assert doc.values_right(label) == []
    assert [doc.text_of(v) for v in doc.values_below(label)] == ["Jl. Mawar No. 3"]


def test_a_value_below_must_sit_under_the_label_not_somewhere_else_on_the_page():
    doc = model(page_of([[(0.08, "Alamat")], [(0.70, "stray text far right")]]))
    label = labels(doc, bare=True)["Alamat"]

    assert doc.values_below(label) == []


def test_times_and_ratios_are_not_taken_for_a_label_and_value():
    doc = model(page_of([[(0.08, "Pukul 09:30 WIB")]]))

    assert "Pukul 09" not in labels(doc)


def test_a_sentence_is_not_a_label():
    doc = model(
        page_of([[(0.08, "Dengan ini menyatakan dengan sebenarnya bahwa saya: setuju penuh")]])
    )

    assert labels(doc) == {}


def test_pages_are_kept_apart_and_numbered():
    doc = model(
        page_of(form(("Nama", "ANDI")), number=1), page_of(form(("Nama", "BUDI")), number=2)
    )

    assert [line.page for line in doc.lines] == [1, 2]
    assert len(doc.rows(1)) == 1 and len(doc.rows(2)) == 1
    assert doc.character_count() == len("Nama : ANDI") + len("Nama : BUDI")


# --- a page that was scanned crooked -----------------------------------------------------------


def test_cells_of_one_text_row_stay_one_row_on_a_tilted_page():
    # a label at the left edge and an amount at the right, with nothing between them to bridge
    # the gap: the amount sits 0.012 lower, three quarters of a text height, though the row is
    # one row. (This is what a scan 1.2 degrees off true does to a table.)
    rows = [
        [(0.08, "Kertas A4"), (0.80, "Rp 50.000,00")],
        [(0.08, "Tinta"), (0.80, "Rp 250.000,00")],
    ]
    doc = model(page_of(rows, tilt=0.02))

    assert [[s.text for s in row.segments] for row in doc.rows(1)] == [
        ["Kertas A4", "Rp 50.000,00"],
        ["Tinta", "Rp 250.000,00"],
    ]


def test_a_straight_page_is_left_exactly_as_it_is():
    straight = model(page_of(form(("Nama", "ANDI"), ("Alamat", "Jl. Mawar"))))
    rows = straight.rows(1)

    assert [round(r.center, 6) for r in rows] == [round(0.06 + 0.008, 6), round(0.092 + 0.008, 6)]


def test_the_tilt_is_judged_from_the_lines_of_the_whole_page_not_from_one_odd_line():
    rows = [[(0.08, "satu dua tiga empat lima enam")]] + [
        [(0.08, "Kertas"), (0.80, "Rp 50.000,00")] for _ in range(4)
    ]
    page = page_of(rows, tilt=0.02)
    # one line that has gone the other way (a stamp, a skewed insert) does not decide the page
    for position, word in enumerate(page.lines[0].words):  # this line falls steeply the other way
        word.box = type(word.box)(
            word.box.x, word.box.y - 0.02 * position, word.box.width, word.box.height
        )
    doc = model(page)

    assert all(len(row.segments) == 2 for row in doc.rows(1)[1:])
