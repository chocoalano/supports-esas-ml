"""How a requested field name is compared with a label written in the document.

Every expected figure is a weighted Dice score worked out by hand from the token sets: twice
the weight the two sides share, over the weight of both. `lengkap`/`full` weigh 0.3 because
"Nama Lengkap" and "Nama" name the same thing.
"""

from __future__ import annotations

import pytest

from app.services.ocr.fields.lexicon import coverage, phrase_tokens, similarity


@pytest.mark.parametrize(
    ("field", "label", "expected"),
    [
        ("tempat_lahir", "Tempat Lahir", 1.0),
        ("tempat_lahir", "Place of Birth", 1.0),
        ("tempat_lahir", "Tempat Kelahiran", 1.0),
        ("tempat_lahir", "Tempat/Tgl Lahir", 0.8),
        ("tanggal_lahir", "Tempat/Tgl Lahir", 0.8),
        ("tanggal_lahir", "TTL", 0.8),
        ("tanggal_lahir", "Date of Birth", 1.0),
        ("tanggal_lahir", "DOB", 1.0),
        ("tanggal_lahir", "Birth Date", 1.0),
        ("tanggal_lahir", "Tanggal Faktur", 0.5),
        ("tanggal_lahir", "Nama", 0.0),
        ("umur", "Usia", 1.0),
        ("umur", "Age", 1.0),
        ("name", "Nama", 1.0),
        ("name", "Full Name", 2 / 2.3),
        ("name", "Nama Lengkap", 2 / 2.3),
        ("name", "Nama Perusahaan", 2 / 3),
        ("grand_total", "Grand Total", 1.0),
        ("grand_total", "Total", 2 / 3),
        ("grand_total", "Subtotal", 0.0),
        ("dateOfBirth", "Tanggal Lahir", 1.0),
        ("alamat", "Address", 1.0),
        ("nomor_telepon", "No. HP", 1.0),
        ("nomor_telepon", "Phone Number", 1.0),
    ],
)
def test_similarity_follows_the_words_that_both_sides_share(field, label, expected):
    assert similarity(field, label) == pytest.approx(expected, abs=1e-6)


def test_a_misread_letter_does_not_hide_a_label():
    assert similarity("tempat_lahir", "Tempat Lahlr") == 1.0
    assert similarity("tanggal", "Tangga1") == 1.0


def test_short_words_are_never_fuzzy_matched():
    assert similarity("nama", "jama") == 0.0
    assert similarity("no", "na") == 0.0


def test_unrelated_labels_score_nothing():
    assert similarity("grand_total", "Alamat Pengiriman") == 0.0
    assert similarity("umur", "") == 0.0
    assert similarity("", "Nama") == 0.0


def test_phrase_tokens_drop_filler_and_split_the_way_a_schema_names_things():
    assert [t.concepts[0] for t in phrase_tokens("Date of Birth")] == ["tanggal", "lahir"]
    assert [t.concepts[0] for t in phrase_tokens("tempat_lahir")] == ["tempat", "lahir"]
    assert [t.concepts[0] for t in phrase_tokens("dateOfBirth")] == ["tanggal", "lahir"]
    assert [t.concepts[0] for t in phrase_tokens("TTL")] == ["tempat", "tanggal", "lahir"]


def test_coverage_is_the_share_of_the_fields_words_found_in_a_text():
    assert coverage("tanggal_lahir", "lahir di Bandung pada tanggal") == 1.0
    assert coverage("tanggal_lahir", "lahir di Bandung") == 0.5
    assert coverage("tanggal_lahir", "tidak ada hubungannya") == 0.0


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("service", "Service 5%"),
        ("tax", "Tax (11%)"),
        ("pb1", "PB1 10 %"),
        ("ppn", "PPN 11,5%"),
    ],
)
def test_a_rate_written_in_a_label_is_not_part_of_what_it_names(field, label):
    assert similarity(field, label) == 1.0


def test_a_number_that_is_not_a_rate_stays_in_the_label():
    assert similarity("alamat", "Alamat 2") < 1.0


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("company", "Company / Instansi"),
        ("ticket_number", "Ticket No. / No. Tiket"),
        ("attendee", "Attendee / Peserta"),
    ],
)
def test_either_half_of_a_label_in_two_languages_names_the_field(field, label):
    assert similarity(field, label) == 1.0


def test_a_slash_between_words_is_a_combined_label_and_is_not_cut():
    from app.services.ocr.fields.lexicon import alternatives

    assert alternatives("Tempat/Tgl Lahir") == ["Tempat/Tgl Lahir"]
    assert alternatives("Company / Instansi") == ["Company / Instansi", "Company", "Instansi"]


def test_what_the_label_leaves_unsaid_is_what_the_heading_has_to_say():
    from app.services.ocr.fields.lexicon import remainder

    assert remainder("sender name", "Name") == "sender"
    assert remainder("receiver phone", "Phone") == "receiver"
    assert remainder("name", "Name") == ""
