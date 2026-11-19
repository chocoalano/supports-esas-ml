"""Reading a critical value again, from the page, before it is trusted.

OCR is wrong most often where a character has a look-alike - `III` and `111`, `SQL` and `SOL`,
`1` and `l` - and it is wrong with a straight face: the figure it reports can still be 0.6 or
0.9. What does not change with the engine's mood is whether *independent* readings of the same
place agree. A critical value read with less than high confidence is read again, once per
language model (or at two scales), and is accepted only if every reading that can be read
gives the same value. The characters are never replaced by a guess: a value the readings
disagree on is `low_confidence` and says what each reading saw.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
LANGS = ("ind", "eng")


class Rereader:
    """Answers each re-read from a table: (languages, scale) -> text. Records every question."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, page, box, languages, scale):
        self.calls.append((page, languages, scale))
        answer = self.answers
        if callable(answer):
            return answer(languages, scale)

        return answer.get(languages)


def read(schema, page, reread=None, **engine):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page])

    return FieldEngine(**engine).run(doc, spec, Options(), reread=reread, languages=LANGS)


def letter(confidence, value="045/SK/111/2026"):
    page = page_of(form(("Nomor Surat", value)), confidence=0.97)
    page.lines[0].words[-1].confidence = confidence  # the value's own word

    return page


def test_a_value_every_reading_agrees_on_is_accepted_and_says_it_was_checked():
    again = Rereader({("ind",): "045/SK/111/2026", ("eng",): "045/SK/111/2026"})
    outcome = read({"nomor_surat": "string"}, letter(0.80), again)
    result = outcome.results["nomor_surat"]

    assert (result.status, outcome.data) == ("extracted", {"nomor_surat": "045/SK/111/2026"})
    assert "verified_by_reread" in result.steps
    assert [c[1] for c in again.calls] == [("ind",), ("eng",)]


def test_readings_that_disagree_hold_the_value_back_and_show_what_each_saw():
    # the Indonesian model reads 111, the English model reads III: nobody can say which
    again = Rereader({("ind",): "045/SK/111/2026", ("eng",): "045/SK/III/2026"})
    outcome = read({"nomor_surat": "string"}, letter(0.62), again)
    result = outcome.results["nomor_surat"]

    assert outcome.data == {"nomor_surat": None}
    assert (result.status, result.reason) == ("low_confidence", "readings_disagree")
    seen = sorted(c.value for c in result.candidates if c.reason == "reread")
    assert seen == ["045/SK/111/2026", "045/SK/III/2026"]  # sorted: "1" comes before "I"


def test_a_value_the_engine_was_unsure_of_is_rescued_when_the_readings_agree():
    again = Rereader({("ind",): "1.250.000,00", ("eng",): "1.250.000,00"})
    page = page_of(form(("Total", "Rp 1.250.000,00")), confidence=0.97)
    page.lines[0].words[-1].confidence = 0.40  # below the floor for a critical value
    outcome = read({"total": "decimal"}, page, again)

    assert outcome.data == {"total": "1250000.00"}
    assert "verified_by_reread" in outcome.results["total"].steps


def test_a_confidently_read_critical_value_is_not_read_again():
    again = Rereader({})
    outcome = read({"nomor_surat": "string"}, letter(0.96), again)

    assert outcome.data == {"nomor_surat": "045/SK/111/2026"}
    assert again.calls == []


def test_a_value_nobody_could_re_read_keeps_what_the_first_reading_earned():
    nothing = Rereader({})  # every re-read comes back empty
    middling = read({"nomor_surat": "string"}, letter(0.70), nothing)
    poor = read({"nomor_surat": "string"}, letter(0.40), nothing)

    assert middling.data == {"nomor_surat": "045/SK/111/2026"}
    assert "reread_inconclusive" in middling.results["nomor_surat"].steps
    assert poor.data == {"nomor_surat": None}
    assert poor.results["nomor_surat"].reason == "hard_to_read"


def test_a_text_layer_is_never_read_again():
    again = Rereader({})
    page = page_of(form(("Nomor Surat", "045/SK/111/2026")), method="native", confidence=None)
    outcome = read({"nomor_surat": "string"}, page, again)

    assert outcome.data == {"nomor_surat": "045/SK/111/2026"}
    assert again.calls == []


def test_no_re_reader_means_the_first_reading_decides_as_before():
    # 0.72: not hard to read (the mean is over 0.70, the weakest word over 0.55), so it is
    # accepted - and with nobody to read it again, that is all that happens
    outcome = read({"nomor_surat": "string"}, letter(0.72), None)

    assert outcome.data == {"nomor_surat": "045/SK/111/2026"}


def test_the_number_of_re_reads_a_request_may_cause_is_bounded():
    page = page_of(
        form(("Total", "Rp 1.000,00"), ("Pajak", "Rp 110,00"), ("Biaya", "Rp 5,00")),
        confidence=0.97,
    )
    for line in page.lines:
        line.words[-1].confidence = 0.40
    again = Rereader(lambda languages, scale: "1.000,00")
    outcome = read(
        {"total": "decimal", "pajak": "decimal", "biaya": "decimal"},
        page,
        again,
        max_rereads=2,
    )

    assert len(again.calls) == 2  # two re-reads, not six
    statuses = [outcome.results[k].status for k in ("total", "pajak", "biaya")]
    assert statuses.count("low_confidence") >= 2  # the ones that were not checked stay held back
    assert outcome.verification["rereads"] == 2


def test_one_language_means_two_scales_not_two_identical_readings():
    again = Rereader(lambda languages, scale: "1.250.000,00")
    page = page_of(form(("Total", "Rp 1.250.000,00")), confidence=0.97)
    page.lines[0].words[-1].confidence = 0.40
    spec = parse_schema(json.dumps({"total": "decimal"}), LIMITS)
    FieldEngine().run(
        DocumentModel.from_pages([page]), spec, Options(), reread=again, languages=("eng",)
    )

    assert sorted({c[2] for c in again.calls}) == [2.0, 3.0]
    assert {c[1] for c in again.calls} == {("eng",)}


def test_in_the_high_assurance_scope_every_value_read_from_a_picture_is_read_again():
    page = page_of(form(("Nama", "ANDI PRATAMA")), confidence=0.97)  # confident, not critical
    again = Rereader({("ind",): "ANDI PRATAMA", ("eng",): "ANDI PRATAMA"})
    spec = parse_schema(json.dumps({"name": "string"}), LIMITS)
    doc = DocumentModel.from_pages([page])
    base = FieldEngine().run(doc, spec, Options(), reread=again, languages=LANGS)
    wide = FieldEngine(verify_scope="all").run(doc, spec, Options(), reread=again, languages=LANGS)

    assert base.verification == {}  # confident and not critical: left alone
    assert wide.verification["rereads"] == 2 and wide.verification["verified"] == 1


def test_in_the_high_assurance_scope_a_disagreement_on_plain_text_holds_it_back():
    page = page_of(form(("Nama", "ANDI PRATAMA")), confidence=0.97)
    again = Rereader({("ind",): "ANDI PRATAMA", ("eng",): "ANDI PRATAMR"})
    spec = parse_schema(json.dumps({"name": "string"}), LIMITS)
    outcome = FieldEngine(verify_scope="all").run(
        DocumentModel.from_pages([page]), spec, Options(), reread=again, languages=LANGS
    )

    assert outcome.data == {"name": None}
    assert outcome.results["name"].reason == "readings_disagree"
