"""`scripts/smoke_speech.py` runs against whatever a deployment configured - not against
the defaults of the repository it was written in.

It used to ask for a voice called `default` and take "the first voice that is not
`default`" as the second, and to read the API key by splitting FSA_API_KEYS on commas and
colons. A deployment whose default voice is `narrator`, or that has one voice, or that
wrote its keys as the JSON list the settings also accept, failed the smoke check for
reasons that had nothing to do with whether Speech works.

Only the two decisions are tested here: the script itself needs a model and a provider.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.core.config import get_settings

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("smoke_speech", None)
    import smoke_speech

    yield smoke_speech
    sys.modules.pop("smoke_speech", None)


def catalogue(default: str, *ids: str) -> dict:
    return {"default_voice": default, "voices": [{"id": voice} for voice in ids]}


def test_the_voices_tried_are_the_configured_default_and_one_other(smoke):
    assert smoke.voices_to_try(catalogue("narrator", "id_female", "narrator")) == [
        "narrator",
        "id_female",
    ]
    assert smoke.voices_to_try(catalogue("default", "default", "id_male", "id_female")) == [
        "default",
        "id_male",
    ]


def test_a_deployment_with_one_voice_is_checked_with_that_one(smoke):
    assert smoke.voices_to_try(catalogue("narrator", "narrator")) == ["narrator"]


@pytest.mark.parametrize(
    "configured",
    [
        "smoke:the-key",
        "the-key",
        "smoke:the-key,other:another-key",
        '["smoke:the-key", "other:another-key"]',
    ],
)
def test_the_key_is_read_the_way_the_service_reads_it(smoke, monkeypatch, configured):
    monkeypatch.setenv("FSA_API_KEYS", configured)
    get_settings.cache_clear()

    assert smoke.api_key() == "the-key"


def test_no_key_configured_is_said_plainly(smoke, monkeypatch):
    monkeypatch.setenv("FSA_API_KEYS", "")
    get_settings.cache_clear()

    with pytest.raises(SystemExit, match="FSA_API_KEYS"):
        smoke.api_key()
