"""Audio with nothing said in it does not get a language.

Measured on the real model (faster-whisper `small`): digital silence, broadband noise and
speech at -70 dBFS all come back with an empty transcript and `language: en` at a
probability of 0.39 - the same figure every time, because it is not a detection: with
nothing to listen to, the model reports its default. Reported as a finding it was
harmless; checked against `FSA_STT_ALLOWED_LANGUAGES=id` it became a refusal -
`422 language_not_supported: Language 'en' is not supported` - of a recording that
contains no language at all.

These tests use a fake engine to pin the service's rule. What the real model does is
measured separately, on real audio, and is not claimed here.
"""

from __future__ import annotations

import pytest

from app.services.speech.stt import Transcript, TranscriptSegment
from tests import audio_samples
from tests.conftest import FakeSttEngine, make_speech_client

TRANSCRIBE = "/api/v1/speech/transcribe"


def post(client, **form):
    return client.post(
        TRANSCRIBE,
        files={"audio": ("clip.wav", audio_samples.wav(), "audio/wav")},
        data=form,
    )


def nothing_heard(language: str = "en") -> FakeSttEngine:
    """What the real model returned for silence: no text, no segments, a language anyway."""
    return FakeSttEngine(Transcript(text="", language=language, language_probability=0.39))


def spoken(language: str = "id") -> FakeSttEngine:
    return FakeSttEngine(
        Transcript(
            text="halo dunia",
            language=language,
            language_probability=0.95,
            segments=(TranscriptSegment(start=0.0, end=1.0, text="halo dunia"),),
        )
    )


def client_for(speech_settings, stt, tts, **limits):
    return make_speech_client(speech_settings.model_copy(update=limits), stt, tts)


def test_audio_with_nothing_in_it_claims_no_language(speech_settings, tts_engine):
    with client_for(speech_settings, nothing_heard(), tts_engine) as client:
        response = post(client)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == ""
    assert body["language"] is None
    assert body["language_probability"] is None


def test_whitespace_alone_is_nothing_too(speech_settings, tts_engine):
    engine = FakeSttEngine(Transcript(text="  ", language="en", language_probability=0.39))

    with client_for(speech_settings, engine, tts_engine) as client:
        body = post(client).json()

    assert body["language"] is None and body["language_probability"] is None


def test_silence_is_not_refused_for_a_language_it_does_not_have(speech_settings, tts_engine):
    """The allow-list is about what was said. Nothing was."""
    with client_for(
        speech_settings, nothing_heard("en"), tts_engine, stt_allowed_languages=["id"]
    ) as client:
        response = post(client)

    assert response.status_code == 200, response.text
    assert response.json()["language"] is None


def test_speech_in_a_language_outside_the_allow_list_is_still_refused(speech_settings, tts_engine):
    """The other half: relaxing the rule for silence must not relax it for speech."""
    with client_for(
        speech_settings, spoken("en"), tts_engine, stt_allowed_languages=["id"]
    ) as client:
        response = post(client)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "language_not_supported"


def test_detected_speech_keeps_its_language_and_confidence(speech_settings, tts_engine):
    with client_for(speech_settings, spoken("id"), tts_engine) as client:
        body = post(client).json()

    assert body["text"] == "halo dunia"
    assert body["language"] == "id"
    assert body["language_probability"] == pytest.approx(0.95)


def test_a_language_the_caller_asked_for_is_not_taken_away(speech_settings, tts_engine):
    """Nothing was detected here - the caller chose it - so there is no detection to retract."""
    engine = FakeSttEngine(Transcript(text="", language="id", language_probability=None))

    with client_for(speech_settings, engine, tts_engine) as client:
        body = post(client, language="id").json()

    assert body["language"] == "id"
