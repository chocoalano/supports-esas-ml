"""An enum value found inside a longer phrase is not returned when the phrase denies it.

`Tidak Aktif` contains `Aktif`. A search for the listed values as whole words found it and
returned it - the opposite of what the page says, and re-deriving it from the cited text gave the
same wrong answer again.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.normalize import Context, ValueRejected, normalize
from app.services.ocr.fields.schema import FieldSpec, Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def value_of(text: str, *values: str) -> str:
    return normalize(FieldSpec(name="f", path="f", type="enum", enum=values), text, Context()).value


def rejected(text: str, *values: str) -> str:
    with pytest.raises(ValueRejected) as caught:
        normalize(FieldSpec(name="f", path="f", type="enum", enum=values), text, Context())

    return caught.value.reason


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("Tidak Aktif", ("Aktif", "Nonaktif")),
        ("tdk aktif", ("Aktif", "Nonaktif")),
        ("BELUM KAWIN", ("Kawin", "Cerai Hidup", "Cerai Mati")),
        ("Belum Lunas", ("Lunas",)),
        ("bukan WNI", ("WNI", "WNA")),
        ("Non-Aktif", ("Aktif", "Pasif")),
        ("non aktif", ("Aktif", "Pasif")),
        ("tak hadir", ("Hadir", "Izin")),
        ("tanpa agunan", ("Agunan",)),
        ("Not Paid", ("Paid", "Pending")),
        ("not yet paid", ("Paid", "Pending")),
        ("No Smoking", ("Smoking",)),
        ("un-paid", ("Paid", "Pending")),
        ("Status: belum menikah", ("Menikah", "Cerai")),
    ],
)
def test_a_value_the_phrase_denies_is_not_that_value(text, values):
    assert rejected(text, *values) == "not_in_enum"


def test_the_whole_phrase_still_wins_when_it_is_itself_a_value():
    marital = ("Kawin", "Belum Kawin", "Cerai Hidup")

    assert value_of("BELUM KAWIN", *marital) == "Belum Kawin"
    assert value_of("Status: Belum Kawin sejak 2020", *marital) == "Belum Kawin"
    assert value_of("Kawin", *marital) == "Kawin"
    assert value_of("Tidak Aktif", "Aktif", "Tidak Aktif") == "Tidak Aktif"
    assert value_of("NON AKTIF", "Aktif", "Non Aktif") == "Non Aktif"


def test_a_value_that_is_only_near_a_denying_word_is_still_read():
    values = ("Aktif", "Pasif")

    assert value_of("Status Aktif", *values) == "Aktif"
    assert value_of("Aktif (tidak ada catatan)", *values) == "Aktif"
    assert value_of("No. A", "A", "B") == "A"  # `No.` is "number", not "no"
    assert value_of("Jenis kelamin Perempuan", "LAKI-LAKI", "PEREMPUAN") == "PEREMPUAN"
    # one value denied and another stated: the stated one
    assert value_of("bukan Pasif, Aktif", *values) == "Aktif"


def test_through_the_engine_a_denied_value_is_null_with_a_reason():
    schema = {
        "status": {"type": "enum", "enum": ["Aktif", "Nonaktif"]},
        "status_perkawinan": {"type": "enum", "enum": ["Kawin", "Cerai Hidup", "Cerai Mati"]},
        "jenis_kelamin": {"type": "enum", "enum": ["Laki-laki", "Perempuan"]},
    }
    page = page_of(
        form(
            ("Status", "Tidak Aktif"),
            ("Status Perkawinan", "BELUM KAWIN"),
            ("Jenis Kelamin", "PEREMPUAN"),
        )
    )
    spec = parse_schema(json.dumps(schema), LIMITS)
    outcome = FieldEngine().run(DocumentModel.from_pages([page]), spec, Options())

    assert outcome.data == {
        "status": None,
        "status_perkawinan": None,
        "jenis_kelamin": "Perempuan",
    }
    for path in ("status", "status_perkawinan"):
        assert (outcome.results[path].status, outcome.results[path].reason) == (
            "invalid",
            "not_in_enum",
        )
