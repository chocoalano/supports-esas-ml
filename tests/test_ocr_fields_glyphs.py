"""What the shapes of a value's characters add to what the engine read.

The engine reads `RC-BSOO-109` for `RC-BSO0-109` and says so with a straight face. The place on the
page is looked at again, character by character, against the zeros and letters O that the same page
prints plainly (`app/services/ocr/glyphs.py`). The tests give the engine a stand-in for that look -
what it returns is what a measurement would - and check what the engine does with the answer:
corrects only what the picture contradicts, asks a person where the picture cannot choose, and lets
go of a hold that the picture has settled.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr import glyphs
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
LANGS = ("ind", "eng")


class Look:
    """Answers `look(page, box, text)` with prepared evidence and records what was asked."""

    def __init__(self, *evidence):
        self.evidence = list(evidence)
        self.calls = []

    def __call__(self, page, box, text):
        self.calls.append((page, text))

        return self.evidence


def says(index, char, *allows):
    return glyphs.Evidence(index, char, frozenset(allows), "test")


def read(schema, page, look=None, mode="correct", **engine):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page])

    return FieldEngine(glyph_mode=mode, **engine).run(
        doc, spec, Options(), languages=LANGS, glyphs=look
    )


def page_with(value, label="Kode", **kwargs):
    kwargs.setdefault("confidence", 0.97)

    return page_of(form((label, value)), **kwargs)


# --- what the picture contradicts is corrected -------------------------------------------------


def test_a_character_the_picture_contradicts_is_corrected_and_the_page_text_is_kept():
    look = Look(says(5, "O", "O"), says(6, "O", "0"))  # the second O is drawn like a zero
    outcome = read({"kode": "string"}, page_with("RC-BSOO-109"), look)
    result = outcome.results["kode"]

    assert (result.status, outcome.data) == ("extracted", {"kode": "RC-BSO0-109"})
    assert result.source_text == "RC-BSOO-109"  # what the engine read is not rewritten
    assert "glyph_corrected:6:O>0" in result.steps


def test_in_suggest_mode_the_correction_is_offered_and_not_applied():
    look = Look(says(5, "O", "O"), says(6, "O", "0"))
    outcome = read({"kode": "string"}, page_with("RC-BSOO-109"), look, mode="suggest")
    result = outcome.results["kode"]

    assert outcome.data == {"kode": None}
    assert (result.status, result.reason) == ("low_confidence", "glyph_disagrees")
    assert {c.value for c in result.candidates} >= {"RC-BSO0-109"}


def test_with_the_check_off_the_picture_is_not_looked_at():
    look = Look(says(6, "O", "0"))
    outcome = read({"kode": "string"}, page_with("RC-BSOO-109"), look, mode="off")

    assert outcome.data == {"kode": "RC-BSOO-109"} and look.calls == []


def test_without_a_way_to_look_the_first_reading_decides_as_it_always_did():
    outcome = read({"kode": "string"}, page_with("RC-BSOO-109"), None)

    assert outcome.data == {"kode": "RC-BSOO-109"}


def test_a_correction_that_breaks_the_callers_pattern_is_not_applied():
    schema = {"kode": {"type": "string", "pattern": "^RC-[A-Z]{4}-[0-9]{3}$"}}
    look = Look(says(5, "O", "O"), says(6, "O", "0"))  # picture: zero; caller's pattern: letter
    outcome = read(schema, page_with("RC-BSOO-109"), look)
    result = outcome.results["kode"]

    assert outcome.data == {"kode": None}
    assert (result.status, result.reason) == ("low_confidence", "glyph_disagrees")


def test_a_reading_the_picture_agrees_with_is_left_exactly_as_read():
    look = Look(says(6, "0", "0"), says(5, "O", "O"))
    outcome = read({"kode": "string"}, page_with("RC-BSO0-109"), look)
    result = outcome.results["kode"]

    assert (result.status, outcome.data) == ("extracted", {"kode": "RC-BSO0-109"})
    assert not [s for s in result.steps if s.startswith("glyph")]


# --- what the picture cannot choose is asked of a person ---------------------------------------


def test_a_one_where_the_picture_is_a_letters_stroke_is_held_with_both_letters_offered():
    look = Look(says(3, "1", "I", "l"))
    outcome = read({"kode": "string"}, page_with("KTR1-2026"), look)
    result = outcome.results["kode"]

    assert outcome.data == {"kode": None}
    assert (result.status, result.reason) == ("low_confidence", "ambiguous_characters")
    assert {c.value for c in result.candidates} >= {"KTRI-2026", "KTRl-2026"}


# --- a hold the picture settles is let go ------------------------------------------------------


def test_a_roman_month_beside_a_one_is_held_unless_the_picture_shows_which_it_is():
    held = read({"nomor": "string"}, page_with("KTR/211/X1/2026", label="Nomor"), Look())
    assert held.results["nomor"].reason == "ambiguous_characters"  # nothing known: held, as before

    settled = read(
        {"nomor": "string"}, page_with("KTR/211/X1/2026", label="Nomor"), Look(says(9, "1", "1"))
    )
    assert settled.data == {"nomor": "KTR/211/X1/2026"}  # the picture shows a one, with a flag


def test_a_roman_numeral_is_released_when_the_picture_shows_a_letter():
    look = Look(says(9, "I", "I", "l"))
    outcome = read({"nomor": "string"}, page_with("KTR/211/XI/2026", label="Nomor"), look)

    assert outcome.data == {"nomor": "KTR/211/XI/2026"}


def test_a_shape_that_could_be_a_one_or_a_letter_settles_nothing():
    look = Look(says(9, "1", "1", "l"))  # a flag: a one, or an l with a serif
    outcome = read({"nomor": "string"}, page_with("KTR/211/X1/2026", label="Nomor"), look)

    assert outcome.results["nomor"].reason == "ambiguous_characters"


def test_a_correction_that_puts_two_look_alikes_side_by_side_is_held_until_both_are_settled():
    look = Look(says(6, "O", "0"))  # the picture settles only the second O; the first is unseen
    outcome = read({"kode": "string"}, page_with("RC-BSOO-109"), look)
    result = outcome.results["kode"]

    assert outcome.data == {"kode": None}
    assert (result.status, result.reason) == ("low_confidence", "ambiguous_characters")


def test_a_hold_for_a_pair_the_picture_says_nothing_about_stays():
    look = Look(says(0, "K", "K"))  # evidence about another character; the pair is not covered
    outcome = read({"nomor": "string"}, page_with("KTR/211/X1/2026", label="Nomor"), look)

    assert outcome.results["nomor"].reason == "ambiguous_characters"


# --- when the picture is not asked ---------------------------------------------------------------


def test_a_text_layer_has_no_shapes_to_look_at_and_is_never_asked():
    look = Look(says(6, "O", "0"))
    page = page_with("RC-BSOO-109", method="native", confidence=None)
    outcome = read({"kode": "string"}, page, look)

    assert outcome.data == {"kode": "RC-BSOO-109"} and look.calls == []


def test_a_name_has_nothing_critical_in_it_and_is_not_asked():
    look = Look()
    read({"nama": "string"}, page_with("Ilham", label="Nama"), look)

    assert look.calls == []


def test_a_value_made_of_several_words_cannot_be_matched_to_marks_and_is_not_asked():
    look = Look(says(6, "O", "0"))
    schema = {"kode": {"type": "string", "pattern": r"^[A-Z0-9 \-]+$"}}
    outcome = read(schema, page_with("RC-BSOO 109"), look)

    assert outcome.data == {"kode": "RC-BSOO 109"} and look.calls == []


def test_a_date_or_a_number_is_not_a_code_and_is_not_asked():
    look = Look()
    read({"total": "decimal"}, page_with("1.250.000,00", label="Total"), look)

    assert look.calls == []


# --- beside the second reading -----------------------------------------------------------------


def test_the_second_reading_checks_what_was_read_and_the_correction_comes_after():
    # the value is read again because it was read with less than high confidence; both readings
    # say BSOO, so the reading is verified - and then the shapes correct it
    page = page_with("RC-BSOO-109")
    page.lines[0].words[-1].confidence = 0.70
    look = Look(says(5, "O", "O"), says(6, "O", "0"))
    calls = []

    def again(page_number, box, languages, scale):
        calls.append(languages)

        return "RC-BSOO-109"

    spec = parse_schema(json.dumps({"kode": "string"}), LIMITS)
    outcome = FieldEngine().run(
        DocumentModel.from_pages([page]),
        spec,
        Options(),
        reread=again,
        languages=LANGS,
        glyphs=look,
    )
    result = outcome.results["kode"]

    assert calls and (result.status, outcome.data) == ("extracted", {"kode": "RC-BSO0-109"})
    assert "verified_by_reread" in result.steps and "glyph_corrected:6:O>0" in result.steps
