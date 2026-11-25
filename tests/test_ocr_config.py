"""OCR settings: the documented defaults, validated where OCR is served and nowhere else.

The same rule the Speech settings keep: an OCR runtime refuses to boot on an OCR setting it
cannot serve, naming the variable; any other runtime does not read the value, so a typo in it
can never be what stops attendance, or speech, from starting.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import OcrConfigError, Settings

EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def settings_from(tmp_path: Path, *lines: str) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(lines) + "\n")

    return Settings(_env_file=str(env_file))


@pytest.fixture(autouse=True)
def _no_role_from_the_environment(monkeypatch):
    monkeypatch.delenv("FSA_RUNTIME_ROLE", raising=False)


def test_the_defaults_are_the_documented_starting_points():
    s = Settings(_env_file=None)

    assert s.ocr_enabled is False  # an upgrade must not start a workload
    assert s.ocr_engine == "tesseract"
    assert s.ocr_default_languages == ["ind", "eng"]
    assert s.ocr_allowed_languages == ["ind", "eng"]
    assert s.ocr_max_upload_bytes == 20 * 1024 * 1024
    assert s.ocr_max_pdf_pages == 30
    assert s.ocr_max_image_pixels == 40_000_000
    assert s.ocr_max_rendered_page_pixels == 20_000_000
    assert s.ocr_max_cumulative_rendered_pixels == 200_000_000
    assert s.ocr_render_dpi == 300
    assert (s.ocr_max_concurrent, s.ocr_max_queued) == (2, 4)
    assert s.ocr_queue_timeout_seconds == 15 and s.ocr_processing_deadline_seconds == 90
    assert s.ocr_engine_threads == 1


@pytest.mark.parametrize("role", ["face", "speech", "ocr", "all"])
def test_the_shipped_example_loads_under_every_role(monkeypatch, role):
    monkeypatch.setenv("FSA_RUNTIME_ROLE", role)

    loaded = Settings(_env_file=str(EXAMPLE))

    assert loaded.runtime_role.value == role
    assert loaded.ocr_enabled is False
    assert loaded.ocr_default_languages == ["ind", "eng"]


def test_the_example_leaves_ocr_off_and_the_default_role_alone():
    loaded = Settings(_env_file=str(EXAMPLE))

    assert loaded.runtime_role.value == "face" and loaded.serves_ocr is False


@pytest.mark.parametrize(
    ("role", "serves"), [("face", False), ("speech", False), ("ocr", True), ("all", True)]
)
def test_which_roles_serve_ocr(tmp_path, role, serves):
    assert settings_from(tmp_path, f"FSA_RUNTIME_ROLE={role}").serves_ocr is serves


def test_language_lists_read_comma_separated_and_json(tmp_path):
    csv = settings_from(
        tmp_path, "FSA_OCR_DEFAULT_LANGUAGES=eng", "FSA_OCR_ALLOWED_LANGUAGES=ind,eng,deu"
    )
    json = settings_from(tmp_path, 'FSA_OCR_ALLOWED_LANGUAGES=["ind", "eng"]')

    assert csv.ocr_default_languages == ["eng"] and csv.ocr_allowed_languages == [
        "ind",
        "eng",
        "deu",
    ]
    assert json.ocr_allowed_languages == ["ind", "eng"]


# -- an OCR runtime refuses what it cannot serve -------------------------------------------------


@pytest.mark.parametrize(
    "setting",
    [
        "FSA_OCR_MAX_UPLOAD_BYTES",
        "FSA_OCR_MAX_PDF_PAGES",
        "FSA_OCR_MAX_IMAGE_PIXELS",
        "FSA_OCR_MAX_RENDERED_PAGE_PIXELS",
        "FSA_OCR_MAX_CUMULATIVE_RENDERED_PIXELS",
        "FSA_OCR_RENDER_DPI",
        "FSA_OCR_MAX_RESPONSE_BYTES",
        "FSA_OCR_MAX_CONCURRENT",
        "FSA_OCR_MAX_QUEUED",
        "FSA_OCR_QUEUE_TIMEOUT_SECONDS",
        "FSA_OCR_PROCESSING_DEADLINE_SECONDS",
        "FSA_OCR_ENGINE_THREADS",
    ],
)
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_every_bound_must_be_a_finite_number_above_zero_there_is_no_unlimited(
    tmp_path, setting, value
):
    """Each of these is a bound on work done for a document from outside: no off switch.

    An integer setting given `nan` is refused by the type itself, before OCR's own check is
    asked; either way the boot is refused and the variable is named.
    """
    with pytest.raises((OcrConfigError, ValidationError)) as refusal:
        settings_from(tmp_path, "FSA_RUNTIME_ROLE=ocr", f"{setting}={value}")

    message = str(refusal.value).lower()
    assert setting.lower() in message or setting.lower().removeprefix("fsa_") in message


@pytest.mark.parametrize(
    ("lines", "named"),
    [
        (["FSA_OCR_DEFAULT_LANGUAGES=ind,deu"], "FSA_OCR_DEFAULT_LANGUAGES is not in"),
        (["FSA_OCR_ALLOWED_LANGUAGES=Indonesian"], "not a Tesseract language code"),
        (["FSA_OCR_ALLOWED_LANGUAGES=ind;eng"], "FSA_OCR_ALLOWED_LANGUAGES"),
        (["FSA_OCR_TESSERACT_BINARY= "], "FSA_OCR_TESSERACT_BINARY"),
        (["FSA_OCR_NATIVE_MIN_CHARS=-3"], "FSA_OCR_NATIVE_MIN_CHARS"),
    ],
)
def test_an_ocr_runtime_refuses_a_setting_it_cannot_serve_and_names_it(tmp_path, lines, named):
    with pytest.raises(OcrConfigError, match=named):
        settings_from(tmp_path, "FSA_RUNTIME_ROLE=ocr", *lines)


def test_every_problem_is_reported_at_once(tmp_path):
    with pytest.raises(OcrConfigError) as refusal:
        settings_from(
            tmp_path, "FSA_RUNTIME_ROLE=ocr", "FSA_OCR_RENDER_DPI=0", "FSA_OCR_MAX_QUEUED=-1"
        )

    assert "FSA_OCR_RENDER_DPI" in str(refusal.value) and "FSA_OCR_MAX_QUEUED" in str(refusal.value)


def test_the_boot_error_never_carries_a_secret(tmp_path):
    with pytest.raises(OcrConfigError) as refusal:
        settings_from(
            tmp_path,
            "FSA_API_KEYS=laravel:the-real-api-key-value",
            "FSA_CHALLENGE_SECRET=the-real-challenge-secret",
            "FSA_RUNTIME_ROLE=ocr",
            "FSA_OCR_RENDER_DPI=0",
        )

    assert "the-real-api-key-value" not in str(refusal.value)
    assert "the-real-challenge-secret" not in str(refusal.value)


@pytest.mark.parametrize(
    "line",
    [
        "FSA_OCR_MAX_PDF_PAGES=abc",
        "FSA_OCR_ENABLED=maybe",
        "FSA_OCR_ENGINE=paddle",
        "FSA_OCR_RENDER_DPI=0",
    ],
)
def test_the_all_role_serves_ocr_and_so_refuses_it_too(tmp_path, line):
    with pytest.raises((OcrConfigError, ValidationError)):
        settings_from(tmp_path, "FSA_RUNTIME_ROLE=all", line)


# -- and any other runtime does not read it ------------------------------------------------------


@pytest.mark.parametrize("role", ["face", "speech"])
@pytest.mark.parametrize(
    ("line", "field", "default"),
    [
        ("FSA_OCR_MAX_PDF_PAGES=a lot", "ocr_max_pdf_pages", 30),
        ("FSA_OCR_ENABLED=maybe", "ocr_enabled", False),
        ("FSA_OCR_ENGINE=paddle", "ocr_engine", "tesseract"),
        ("FSA_OCR_QUEUE_TIMEOUT_SECONDS=soon", "ocr_queue_timeout_seconds", 15.0),
        ("FSA_OCR_DEFAULT_LANGUAGES=[not json", "ocr_default_languages", ["ind", "eng"]),
        ("FSA_OCR_RENDER_DPI=0", "ocr_render_dpi", 0),  # parses: only an OCR runtime judges it
    ],
)
def test_a_runtime_that_does_not_serve_ocr_boots_whatever_its_ocr_values_say(
    tmp_path, role, line, field, default
):
    loaded = settings_from(tmp_path, f"FSA_RUNTIME_ROLE={role}", line)

    assert loaded.runtime_role.value == role
    assert getattr(loaded, field) == default


def test_ocr_values_are_judged_by_ocr_and_speech_values_by_speech(tmp_path):
    """Each prefix is tied to the roles that serve it: a typo in one workload's value is
    ignored by every runtime that does not serve that workload, and only by those."""
    ocr_with_speech_typo = settings_from(tmp_path, "FSA_RUNTIME_ROLE=ocr", "FSA_STT_BEAM_SIZE=lots")
    face_with_both = settings_from(
        tmp_path, "FSA_RUNTIME_ROLE=face", "FSA_STT_BEAM_SIZE=lots", "FSA_OCR_MAX_PDF_PAGES=lots"
    )
    with pytest.raises(ValidationError):
        settings_from(tmp_path, "FSA_RUNTIME_ROLE=speech", "FSA_STT_BEAM_SIZE=lots")

    assert ocr_with_speech_typo.stt_beam_size == 1 and face_with_both.ocr_max_pdf_pages == 30
