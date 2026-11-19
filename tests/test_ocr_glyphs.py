"""What the picture of a character says about which character it is.

The tests draw words with Pillow's bundled font (the same on every platform). What matters is the
contract: a character is named only when the page's own examples show its shape to be one kind and
not the other, and everything else is reported as not decided.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.services.ocr import glyphs

SIZE = 48
#: What any real page has: plain zeros and ones in numbers, letters O and I in capitals, an l.
PLAIN_WORDS = (
    "2026",
    "1050100",
    "20260417",
    "10102026",
    "NOMOR",
    "INVOICE",
    "KOTA",
    "INFORMASI",
    "tanggal",
    "mulai",
    "total",
    "alamat",
)


def draw(text: str, size: int = SIZE) -> np.ndarray:
    font = ImageFont.load_default(size=size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left + 60, bottom - top + 60), 255)
    ImageDraw.Draw(image).text((30 - left, 30 - top), text, fill=0, font=font)

    return np.asarray(image)


def shear(picture: np.ndarray, factor: float = 0.2) -> np.ndarray:
    """The picture slanted like an italic cut: each row shifted in proportion to its height."""
    height, width = picture.shape
    out = np.full((height, width + int(height * factor) + 2), 255, dtype=np.uint8)
    for row in range(height):
        shift = int((height - row) * factor)
        out[row, shift : shift + width] = picture[row]

    return out


def page(size: int = SIZE) -> glyphs.Calibration:
    calibration = glyphs.Calibration()
    for word in PLAIN_WORDS:
        calibration.add(draw(word, size), word)

    return calibration


def evidence_at(found, index: int):
    return next(item for item in found if item.index == index)


def allows(text: str, index: int, *, size: int = SIZE, calibration="page"):
    if calibration == "page":
        calibration = page(size)
    found = glyphs.inspect(draw(text, size), text, calibration=calibration)
    assert found is not None, f"{text!r} could not be told apart mark by mark"

    return evidence_at(found, index).allows


def mark_spans(picture: np.ndarray) -> list[tuple[int, int]]:
    """Left and right column of each mark that stands apart from its neighbours."""
    columns = np.where((picture < 128).any(axis=0))[0]
    spans, start = [], columns[0]
    for a, b in zip(columns, columns[1:], strict=False):
        if b - a > 1:
            spans.append((start, a))
            start = b
    spans.append((start, columns[-1]))

    return spans


# --- zero and the letter O: told by the page's own zeros and Os --------------------------------


def test_a_zero_between_digits_is_a_zero_and_not_the_letter():
    assert allows("4205839", 2) == {"0"}


def test_the_letter_o_between_digits_is_the_letter_and_not_a_zero():
    assert allows("42O5839", 2) == {"O"}


def test_the_same_shapes_are_told_apart_inside_a_code_of_letters_and_digits():
    text = "RC-BSO0-2958"

    assert allows(text, 5) == {"O"}
    assert allows(text, 6) == {"0"}


def test_a_look_alike_with_no_digit_beside_it_is_still_told_apart():
    assert allows("BOOK", 1) == {"O"}


@pytest.mark.parametrize("size", [30, 48, 96])
def test_the_page_is_the_yardstick_so_size_does_not_matter(size):
    assert allows("4205839", 2, size=size) == {"0"}
    assert allows("42O5839", 2, size=size) == {"O"}


def test_without_a_page_to_compare_with_a_round_mark_is_not_decided():
    assert allows("4205839", 2, calibration=None) is None
    assert allows("42O5839", 2, calibration=None) is None


def test_examples_printed_at_another_size_are_not_compared_with():
    assert allows("4205839", 2, calibration=page(size=96)) is None  # a heading is not the body


def test_a_kind_with_too_few_examples_on_the_page_decides_nothing():
    thin = glyphs.Calibration()
    thin.add(draw("2026"), "2026")  # two zeros, and no letter O at all

    assert allows("4205839", 2, calibration=thin) is None


def test_where_the_pages_zeros_and_letters_are_drawn_alike_nothing_is_shown():
    calibration = glyphs.Calibration()
    for word in ("OOOO", "OOOOO", "OOOOOO"):
        calibration.add(draw(word), "0" * len(word))  # zeros that look exactly like the letter O
        calibration.add(draw(word), word)

    assert allows("4205839", 2, calibration=calibration) is None
    assert allows("42O5839", 2, calibration=calibration) is None


def test_the_pages_examples_are_not_all_taken_on_trust():
    calibration = glyphs.Calibration()

    assert calibration.add(draw("RC-BSO0-109"), "RC-BSO0-109") == 0  # a mixed code is where the
    assert calibration.add(draw("NO"), "NO") == 0  # mistakes are; too short to vouch for itself
    assert calibration.add(draw("2026"), "2026") == 1  # its one zero
    assert calibration.add(draw("1050100"), "1050100") == 6  # four zeros and two ones


def test_a_number_with_separators_teaches_its_zeros_and_ones():
    calibration = glyphs.Calibration()

    assert calibration.add(draw("12/10/2026"), "12/10/2026") == 4  # two ones, two zeros
    assert calibration.add(draw("1.250.000"), "1.250.000") == 5  # one, four zeros


def test_an_ordinary_word_in_any_case_teaches_its_capital_o_and_i_and_its_l():
    calibration = glyphs.Calibration()

    assert calibration.add(draw("Olahan"), "Olahan") == 2  # the O and the l
    assert calibration.add(draw("Alamat"), "Alamat") == 1  # the l


def test_a_word_with_a_digit_among_its_letters_teaches_nothing():
    calibration = glyphs.Calibration()

    assert calibration.add(draw("Rp1250"), "Rp1250") == 0
    assert calibration.add(draw("10AB02"), "10AB02") == 0  # digits at both ends, letters between


def test_a_slash_or_a_dot_inside_a_zero_is_a_zero_in_any_font_and_needs_no_page():
    picture = draw("4205839").copy()
    left, right = mark_spans(picture)[2]
    rows = np.where((picture[:, left : right + 1] < 128).any(axis=1))[0]
    y, x = (rows.min() + rows.max()) // 2, (left + right) // 2
    half = max(3, (rows.max() - rows.min()) // 6)
    picture[y - half : y + half, x - half : x + half] = 0  # a dot of real size

    found = glyphs.inspect(picture, "4205839", calibration=None)

    assert found is not None and evidence_at(found, 2).allows == {"0"}


def test_a_speck_inside_a_letter_o_does_not_make_it_a_zero():
    picture = draw("42O5839").copy()
    left, right = mark_spans(picture)[2]
    rows = np.where((picture[:, left : right + 1] < 128).any(axis=1))[0]
    y, x = (rows.min() + rows.max()) // 2, (left + right) // 2
    picture[y - 1 : y + 2, x - 1 : x + 2] = 0  # 3x3 of dust: a mark, but nowhere near a dot's size

    found = glyphs.inspect(picture, "42O5839", calibration=page())

    assert found is not None and evidence_at(found, 2).allows == {"O"}


def test_a_grain_of_dust_between_characters_is_not_a_character():
    picture = draw("4205839").copy()
    spans = mark_spans(picture)
    gap = (spans[2][1] + spans[3][0]) // 2
    top = np.where((picture < 128).any(axis=1))[0].min()
    picture[top + 3 : top + 5, gap : gap + 2] = 0  # 2x2

    found = glyphs.inspect(picture, "4205839", calibration=page())

    assert found is not None and evidence_at(found, 2).allows == {"0"}


# --- one and the capital I: a one is not a letter's stroke -------------------------------------


def test_a_one_is_told_from_a_capital_i():
    assert allows("A1B2C3", 1) == {"1"}


def test_a_capital_i_is_a_letters_stroke_and_not_a_one_but_not_told_from_a_small_l():
    assert allows("AIB2C3", 1) == {"I", "l"}


def test_a_small_l_is_the_same_stroke_as_a_capital_i():
    assert allows("AlB2C3", 1) == {"I", "l"}


def test_without_a_page_a_stroke_decides_nothing_not_even_a_flag():
    # a flag is not used on its own: a slanted capital I in an italic font has one too
    assert allows("A1B2C3", 1, calibration=None) is None
    assert allows("AIB2C3", 1, calibration=None) is None


def test_a_slanted_capital_i_is_never_taken_for_a_one_by_the_pages_own_slanted_examples():
    italic = glyphs.Calibration()
    for word in PLAIN_WORDS:
        italic.add(shear(draw(word)), word)

    found = glyphs.inspect(shear(draw("AIB2C3")), "AIB2C3", calibration=italic)

    assert found is not None
    assert evidence_at(found, 1).allows in ({"I", "l"}, None)  # a letter's stroke, or not decided


# --- when the shape is not enough --------------------------------------------------------------


def test_a_page_that_shows_only_small_ls_cannot_vouch_for_what_a_capital_i_looks_like():
    only_l = glyphs.Calibration()
    for word in ("2026", "1050100", "20260417", "10102026", "total", "alamat", "tanggal", "kapal"):
        only_l.add(draw(word), word)

    # the page has ones and small ls, but no capital I at all: a capital I might be drawn like
    # either, so the stroke is not decided in either direction
    assert allows("A1B2C3", 1, calibration=only_l) is None
    assert allows("AIB2C3", 1, calibration=only_l) is None


def test_a_page_that_shows_only_capital_is_cannot_vouch_for_what_a_small_l_looks_like():
    only_i = glyphs.Calibration()
    for word in ("2026", "1050100", "20260417", "10102026", "INVOICE", "INFORMASI", "ISTIRAHAT"):
        only_i.add(draw(word), word)

    assert allows("A1B2C3", 1, calibration=only_i) is None
    assert allows("AlB2C3", 1, calibration=only_i) is None


def test_a_text_with_no_look_alike_has_nothing_to_ask():
    assert glyphs.inspect(draw("ABC-249"), "ABC-249", calibration=page()) is None


def test_marks_that_do_not_match_the_characters_are_no_evidence_at_all():
    # two characters read where the picture holds three marks: the alignment is unknown
    assert glyphs.inspect(draw("4205839"), "42058", calibration=page()) is None


def test_two_pieces_where_one_character_should_be_make_the_alignment_untrustworthy():
    picture = draw("4205839").copy()
    left, right = mark_spans(picture)[3]  # the 5 is reduced to a speck of a fragment
    rows = np.where((picture[:, left : right + 1] < 128).any(axis=1))[0]
    picture[:, left : right + 1] = 255
    picture[rows.min() : rows.min() + 6, left : left + 6] = 0

    assert glyphs.inspect(picture, "4205839", calibration=page()) is None


def test_a_character_that_is_drawn_in_two_pieces_is_not_attempted():
    assert glyphs.inspect(draw("4i05839"), "4i05839", calibration=page()) is None


def test_a_blank_picture_is_no_evidence():
    blank = np.full((80, 400), 255, dtype=np.uint8)

    assert glyphs.inspect(blank, "4205839", calibration=page()) is None


def test_light_text_on_a_dark_ground_is_read_the_same():
    found = glyphs.inspect(255 - draw("4205839"), "4205839", calibration=page())

    assert found is not None and evidence_at(found, 2).allows == {"0"}


# --- what to do with the answer ----------------------------------------------------------------


def test_a_zero_read_where_the_picture_says_letter_is_corrected_and_said_so():
    found = glyphs.inspect(draw("42O5839"), "4205839", calibration=page())  # read as zero; it is O
    result = glyphs.resolve("4205839", found)

    assert result.text == "42O5839"
    assert result.replaced == ((2, "0", "O"),)
    assert not result.doubts


def test_a_reading_the_picture_agrees_with_is_left_alone():
    found = glyphs.inspect(draw("4205839"), "4205839", calibration=page())
    result = glyphs.resolve("4205839", found)

    assert result.text == "4205839" and not result.replaced and not result.doubts


def test_a_one_read_where_the_picture_is_a_letters_stroke_is_a_doubt_not_a_guess():
    found = glyphs.inspect(draw("AIB2C3"), "A1B2C3", calibration=page())  # the I read as a one
    result = glyphs.resolve("A1B2C3", found)

    assert result.text == "A1B2C3"  # not replaced: I or l, the picture cannot say
    assert [d.index for d in result.doubts] == [1]
    assert set(result.doubts[0].allows) == {"I", "l"}


def test_a_capital_i_read_where_the_picture_is_a_one_is_corrected():
    found = glyphs.inspect(draw("A1B2C3"), "AIB2C3", calibration=page())
    result = glyphs.resolve("AIB2C3", found)

    assert result.text == "A1B2C3" and result.replaced == ((1, "I", "1"),)


def test_without_evidence_nothing_is_changed_or_doubted():
    result = glyphs.resolve("BOOK", None)

    assert result.text == "BOOK" and not result.replaced and not result.doubts


@pytest.mark.parametrize(
    "text", ["4205839", "42O5839", "A1B2C3", "AIB2C3", "AlB2C3", "RC-BSO0-2958"]
)
def test_resolving_a_correct_reading_never_changes_it(text):
    result = glyphs.resolve(text, glyphs.inspect(draw(text), text, calibration=page()))

    assert result.text == text and not result.replaced
