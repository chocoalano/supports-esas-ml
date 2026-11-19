"""The low resource profile: a server of one vCPU and 1 GB, written down as settings.

`FSA_OCR_PROFILE=low_resource` fills in defaults - and only defaults: anything the operator set
explicitly wins - so that "this is a small server" is one line in an env file instead of thirty.
The numbers are the starting limits of the engineering brief, and the tests state them so that
nobody moves one by accident; moving one on purpose is a change to this file and to the README.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import OcrConfigError, Settings, get_settings, ocr_profile_overrides

MIB = 1024 * 1024
EXAMPLE = Path(__file__).resolve().parent.parent / "deploy" / "env" / "ocr-low-resource.env.example"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("FSA_RUNTIME_ROLE", "WEB_CONCURRENCY", "FSA_OCR_PROFILE"):
        monkeypatch.delenv(name, raising=False)


def low(**explicit) -> Settings:
    return Settings(_env_file=None, runtime_role="ocr", ocr_profile="low_resource", **explicit)


def test_the_default_profile_is_the_one_every_existing_deployment_has():
    s = Settings(_env_file=None)

    assert s.ocr_profile == "default"
    assert (s.ocr_max_concurrent, s.ocr_max_queued) == (2, 4)  # nothing moved for them
    assert s.ocr_render_dpi == 300 and s.ocr_max_upload_bytes == 20 * MIB


def test_low_resource_admits_one_document_and_queues_two():
    s = low()

    assert (s.ocr_max_concurrent, s.ocr_max_queued) == (1, 2)
    assert (s.ocr_extract_max_concurrent, s.ocr_extract_max_queued) == (1, 2)
    assert s.ocr_single_slot is True  # raw OCR and field extraction share that one slot
    assert s.ocr_queue_timeout_seconds == 15
    assert s.ocr_processing_deadline_seconds == 120
    assert s.ocr_engine_threads == 1


def test_low_resource_document_limits():
    s = low()

    assert s.ocr_max_upload_bytes == 8 * MIB
    assert s.ocr_max_pdf_pages == 20
    assert s.ocr_max_ocr_pages == 5
    assert s.ocr_max_image_pixels == 12_000_000
    assert s.ocr_max_rendered_page_pixels == 9_000_000
    assert s.ocr_max_cumulative_rendered_pixels == 30_000_000
    assert s.ocr_max_response_bytes == 2 * MIB


def test_low_resource_renders_at_200_dpi_may_fall_to_150_and_verifies_to_300_at_most():
    s = low()

    assert s.ocr_render_dpi == 200
    assert s.ocr_min_render_dpi == 150 and s.ocr_effective_min_render_dpi == 150
    assert s.ocr_render_dpi * s.ocr_verify_max_scale == 300  # selective verification: 300 DPI


def test_low_resource_schema_limits():
    s = low()

    assert s.ocr_schema_max_fields == 100
    assert s.ocr_schema_max_depth == 5
    assert s.ocr_schema_max_bytes == 64 * 1024
    assert s.ocr_schema_max_array_items == 100


def test_low_resource_loads_no_model_and_only_suggests_glyph_corrections():
    s = low()

    assert s.ocr_semantic_enabled is False
    assert s.ocr_glyph_check == "suggest"


def test_what_the_operator_set_explicitly_wins_over_the_profile():
    s = low(ocr_max_upload_bytes=2 * MIB, ocr_glyph_check="off", ocr_max_queued=1)

    assert s.ocr_max_upload_bytes == 2 * MIB
    assert s.ocr_glyph_check == "off"
    assert s.ocr_max_queued == 1
    assert s.ocr_max_pdf_pages == 20  # the rest of the profile still applies


def test_an_env_file_can_ask_for_the_profile_and_override_one_value(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "FSA_RUNTIME_ROLE=ocr\nFSA_OCR_PROFILE=low_resource\nFSA_OCR_MAX_UPLOAD_BYTES=4194304\n"
    )

    s = Settings(_env_file=str(env))

    assert s.ocr_max_upload_bytes == 4 * MIB and s.ocr_max_pdf_pages == 20


def test_an_unknown_profile_is_refused():
    with pytest.raises(Exception, match="ocr_profile"):
        Settings(_env_file=None, runtime_role="ocr", ocr_profile="tiny")


def test_the_all_role_is_not_for_a_server_this_small():
    with pytest.raises(OcrConfigError, match="FSA_RUNTIME_ROLE"):
        Settings(_env_file=None, runtime_role="all", ocr_profile="low_resource")


def test_more_than_one_uvicorn_worker_is_refused_at_boot(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    with pytest.raises(OcrConfigError, match="WEB_CONCURRENCY"):
        low()


def test_one_worker_or_none_set_boots(monkeypatch):
    low()
    monkeypatch.setenv("WEB_CONCURRENCY", "1")

    assert low().ocr_max_concurrent == 1


def test_the_default_profile_does_not_judge_the_worker_count(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "4")

    assert Settings(_env_file=None, runtime_role="ocr").ocr_profile == "default"


def test_a_face_or_speech_runtime_is_not_changed_by_a_profile_it_does_not_read():
    face = Settings(_env_file=None, runtime_role="face", ocr_profile="low_resource")

    assert face.runtime_role.value == "face"  # and it booted: nothing of OCR is validated there


@pytest.mark.parametrize(
    "setting",
    ["ocr_max_ocr_pages", "ocr_min_render_dpi", "ocr_verify_max_scale"],
)
@pytest.mark.parametrize("value", [0, -1])
def test_the_new_bounds_have_no_off_switch_either(setting, value):
    with pytest.raises((OcrConfigError, Exception), match=setting.upper()):
        Settings(_env_file=None, runtime_role="ocr", **{setting: value})


def test_the_minimum_dpi_cannot_exceed_the_dpi_it_is_a_minimum_of():
    with pytest.raises(OcrConfigError, match="FSA_OCR_MIN_RENDER_DPI"):
        Settings(_env_file=None, runtime_role="ocr", ocr_render_dpi=200, ocr_min_render_dpi=250)


def test_the_shipped_low_resource_example_boots_and_says_what_it_is():
    assert EXAMPLE.exists()
    s = Settings(_env_file=str(EXAMPLE))

    assert s.ocr_profile == "low_resource" and s.runtime_role.value == "ocr"
    assert s.ocr_semantic_enabled is False and s.ocr_enabled is True


# --- an existing deployment that lowers the render dpi must still boot -----------------------


def test_lowering_the_render_dpi_alone_still_boots_and_means_no_reduction():
    s = Settings(_env_file=None, runtime_role="ocr", ocr_render_dpi=150)

    assert s.ocr_min_render_dpi is None  # not set: nothing to compare
    assert s.ocr_effective_min_render_dpi == 150  # a page is rendered at 150 or refused


def test_the_default_minimum_is_the_render_dpi_whatever_that_is():
    assert Settings(_env_file=None).ocr_effective_min_render_dpi == 300
    assert Settings(_env_file=None, ocr_render_dpi=72).ocr_effective_min_render_dpi == 72


def test_an_explicit_minimum_is_used_as_given():
    s = Settings(_env_file=None, runtime_role="ocr", ocr_render_dpi=200, ocr_min_render_dpi=120)

    assert s.ocr_effective_min_render_dpi == 120


# --- an explicit value beats the profile, and the boot log says so ----------------------------


def test_what_the_operator_set_that_differs_from_the_profile_is_listed():
    s = low(ocr_max_concurrent=2, ocr_max_upload_bytes=20 * MIB)

    assert ocr_profile_overrides(s) == {
        "ocr_max_concurrent": (2, 1),
        "ocr_max_upload_bytes": (20 * MIB, 8 * MIB),
    }


def test_a_value_equal_to_the_profile_s_is_not_an_override():
    assert ocr_profile_overrides(low(ocr_max_concurrent=1)) == {}


def test_nothing_is_listed_when_the_profile_stands_or_is_not_asked_for():
    assert ocr_profile_overrides(low()) == {}
    assert ocr_profile_overrides(Settings(_env_file=None, runtime_role="ocr")) == {}


def test_the_boot_log_names_the_settings_that_beat_the_profile(monkeypatch, caplog):
    # a .env copied from .env.example lists FSA_OCR_MAX_CONCURRENT=2 and the rest: all explicit,
    # all beating the profile, and nothing else would say that the server is not sized as asked
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("FSA_RUNTIME_ROLE", "ocr")
    monkeypatch.setenv("FSA_OCR_ENABLED", "true")
    monkeypatch.setenv("FSA_OCR_PROFILE", "low_resource")
    monkeypatch.setenv("FSA_OCR_MAX_CONCURRENT", "2")
    get_settings.cache_clear()
    try:
        with caplog.at_level("WARNING", logger="app.main"), TestClient(create_app()):
            pass
    finally:
        get_settings.cache_clear()

    said = " ".join(r.getMessage() for r in caplog.records)
    assert "low_resource" in said and "ocr_max_concurrent" in said and "ocr-low-resource" in said


def test_a_profile_that_stands_is_not_warned_about(monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("FSA_RUNTIME_ROLE", "ocr")
    monkeypatch.setenv("FSA_OCR_ENABLED", "true")
    monkeypatch.setenv("FSA_OCR_PROFILE", "low_resource")
    for name in ("FSA_OCR_MAX_CONCURRENT", "FSA_OCR_MAX_QUEUED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir("/")  # no .env of this repository to override the profile
    get_settings.cache_clear()
    try:
        with caplog.at_level("WARNING", logger="app.main"), TestClient(create_app()):
            pass
    finally:
        get_settings.cache_clear()

    assert not [r for r in caplog.records if "low_resource" in r.getMessage()]
