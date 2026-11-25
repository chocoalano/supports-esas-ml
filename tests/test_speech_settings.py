"""Speech settings: parsed like the rest, validated only where they are used.

A Speech runtime refuses to boot on Speech settings it cannot serve. A Face
runtime does not look at them at all - a typo in a Speech value must never be
what stops attendance from starting.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import NoDecode

from app.core.config import Settings, SpeechConfigError, parse_prosody_percent

EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def settings_from(tmp_path: Path, *lines: str) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(lines) + "\n")
    return Settings(_env_file=str(env_file))


@pytest.fixture(autouse=True)
def _no_role_from_the_environment(monkeypatch):
    """These tests say their role in the file they load."""
    monkeypatch.delenv("FSA_RUNTIME_ROLE", raising=False)


# -- parsing -----------------------------------------------------------------------------


def test_every_no_decode_list_reads_comma_separated_values(tmp_path):
    """The trap `tests/test_settings.py` describes, closed for every field at once.

    A list field marked `NoDecode` but missing from `_split_csv` - or the other
    way round - refuses to boot from its own documented syntax. Rather than a
    list someone has to remember to extend, every such field is found here.
    """
    fields = [name for name, field in Settings.model_fields.items() if NoDecode in field.metadata]
    assert {"stt_allowed_languages", "stt_allowed_audio_types"} <= set(fields)

    # Marked NoDecode for the other reason - a typo must reach a validator, not
    # blow up inside the source - and JSON-only: an entry has five fields, one of
    # them free text, so there is no CSV form. `test_voice_aliases_read_as_json`.
    json_only = {"tts_voice_aliases"}
    assert json_only <= set(fields)

    for name in set(fields) - json_only:
        loaded = settings_from(tmp_path, f"FSA_{name.upper()}=aa,bb")
        assert getattr(loaded, name) == ["aa", "bb"], name


def test_voice_aliases_read_as_json(tmp_path):
    loaded = settings_from(
        tmp_path,
        "FSA_RUNTIME_ROLE=speech",
        "FSA_TTS_DEFAULT_VOICE=narrator",
        'FSA_TTS_VOICE_ALIASES=[{"id":"narrator","provider_voice":"id-ID-ArdiNeural",'
        '"label":"Narator, pelan","language":"id-ID","gender":"neutral"}]',
    )

    (alias,) = loaded.tts_voice_aliases
    assert alias.id == "narrator"
    assert alias.provider_voice == "id-ID-ArdiNeural"
    assert alias.label == "Narator, pelan"


def test_a_misspelt_voice_alias_field_is_refused(tmp_path):
    """Where Speech is served. A Face runtime never looks at this value at all."""
    with pytest.raises(ValidationError, match="extra"):
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            'FSA_TTS_VOICE_ALIASES=[{"id":"a","provider_voice":"x","label":"A",'
            '"language":"id-ID","gender":"male","lable":"typo"}]',
        )


def test_a_blank_default_language_means_unset(tmp_path):
    loaded = settings_from(tmp_path, "FSA_RUNTIME_ROLE=speech", "FSA_STT_DEFAULT_LANGUAGE=")

    assert loaded.stt_default_language is None


@pytest.mark.parametrize("role", ["face", "speech", "all"])
def test_the_shipped_example_loads_under_every_role(monkeypatch, role):
    monkeypatch.setenv("FSA_RUNTIME_ROLE", role)

    loaded = Settings(_env_file=str(EXAMPLE))

    assert loaded.runtime_role.value == role
    assert loaded.stt_enabled is False
    assert loaded.tts_enabled is False
    assert [alias.id for alias in loaded.tts_voice_aliases] == ["default", "id_male", "id_female"]


def test_the_shipped_example_says_face(tmp_path):
    """Copying `.env.example` must never turn a Face deployment into anything else."""
    assert Settings(_env_file=str(EXAMPLE)).runtime_role.value == "face"


# -- validation, where Speech is served ----------------------------------------------


@pytest.mark.parametrize(
    ("line", "named"),
    [
        ("FSA_TTS_DEFAULT_VOICE=nobody", "FSA_TTS_DEFAULT_VOICE"),
        ("FSA_TTS_DEFAULT_RATE=+150%", "FSA_TTS_DEFAULT_RATE"),
        ("FSA_TTS_DEFAULT_VOLUME=loud", "FSA_TTS_DEFAULT_VOLUME"),
        ("FSA_STT_MAX_AUDIO_SECONDS=0", "FSA_STT_MAX_AUDIO_SECONDS"),
        ("FSA_TTS_TIMEOUT_SECONDS=-1", "FSA_TTS_TIMEOUT_SECONDS"),
        # Not "greater than 0" in the way that matters: every comparison against
        # NaN is False, so the audio length cap never trips, and an infinite
        # timeout never expires. Each of these used to boot.
        ("FSA_STT_MAX_AUDIO_SECONDS=nan", "FSA_STT_MAX_AUDIO_SECONDS"),
        ("FSA_STT_MAX_AUDIO_SECONDS=inf", "FSA_STT_MAX_AUDIO_SECONDS"),
        ("FSA_TTS_TIMEOUT_SECONDS=nan", "FSA_TTS_TIMEOUT_SECONDS"),
        ("FSA_TTS_TIMEOUT_SECONDS=inf", "FSA_TTS_TIMEOUT_SECONDS"),
        # 0 is allowed - it turns the bound off - but negative, NaN and infinity are not
        # a number of seconds anybody can wait.
        ("FSA_STT_QUEUE_TIMEOUT_SECONDS=-1", "FSA_STT_QUEUE_TIMEOUT_SECONDS"),
        ("FSA_STT_QUEUE_TIMEOUT_SECONDS=nan", "FSA_STT_QUEUE_TIMEOUT_SECONDS"),
        ("FSA_TTS_QUEUE_TIMEOUT_SECONDS=inf", "FSA_TTS_QUEUE_TIMEOUT_SECONDS"),
        ("FSA_STT_LOAD_RETRY_SECONDS=-1", "FSA_STT_LOAD_RETRY_SECONDS"),
        ("FSA_STT_LOAD_RETRY_SECONDS=nan", "FSA_STT_LOAD_RETRY_SECONDS"),
        ("FSA_STT_DEVICE=tpu", "FSA_STT_DEVICE"),
        ("FSA_STT_ALLOWED_LANGUAGES=id,English", "FSA_STT_ALLOWED_LANGUAGES"),
        ("FSA_STT_DEFAULT_LANGUAGE=Indonesian", "FSA_STT_DEFAULT_LANGUAGE"),
        ("FSA_TTS_VOICE_ALIASES=[]", "FSA_TTS_VOICE_ALIASES"),
        # Each of these booted, and then failed - or quietly meant something else - one
        # request at a time. No slots is not a capacity: it was silently read as one.
        ("FSA_STT_MAX_CONCURRENT=0", "FSA_STT_MAX_CONCURRENT"),
        ("FSA_STT_MAX_CONCURRENT=-5", "FSA_STT_MAX_CONCURRENT"),
        ("FSA_TTS_MAX_CONCURRENT=0", "FSA_TTS_MAX_CONCURRENT"),
        ("FSA_TTS_MAX_CONCURRENT=-1", "FSA_TTS_MAX_CONCURRENT"),
        # 0 is the library's own default and stays legal; a negative count went to the
        # model as it was, to fail every load.
        ("FSA_STT_CPU_THREADS=-4", "FSA_STT_CPU_THREADS"),
        # Every upload that declares a type - which is every upload a client library
        # sends - was a 415: the caller blamed for a list the operator emptied.
        ("FSA_STT_ALLOWED_AUDIO_TYPES=", "FSA_STT_ALLOWED_AUDIO_TYPES"),
        ("FSA_STT_MODEL=", "FSA_STT_MODEL"),
        ("FSA_STT_COMPUTE_TYPE=banana", "FSA_STT_COMPUTE_TYPE"),
        # Shaped like a language code, and no language the engine knows: every request
        # that named no language was answered 422 `language_not_supported`.
        ("FSA_STT_DEFAULT_LANGUAGE=zz", "FSA_STT_DEFAULT_LANGUAGE"),
        ("FSA_STT_ALLOWED_LANGUAGES=id,zz", "FSA_STT_ALLOWED_LANGUAGES"),
    ],
)
@pytest.mark.parametrize("role", ["speech", "all"])
def test_a_speech_runtime_refuses_to_boot_on_bad_speech_settings(tmp_path, role, line, named):
    with pytest.raises(SpeechConfigError, match=named):
        settings_from(tmp_path, f"FSA_RUNTIME_ROLE={role}", line)


@pytest.mark.parametrize(
    "lines",
    [
        # What the validator must keep accepting: the documented meanings of 0 and `*`,
        # every compute type the library names, and a language only some models know.
        ("FSA_STT_CPU_THREADS=0",),
        ("FSA_STT_ALLOWED_AUDIO_TYPES=*",),
        ("FSA_STT_COMPUTE_TYPE=default",),
        ("FSA_STT_COMPUTE_TYPE=int8_float16", "FSA_STT_DEVICE=cuda"),
        ("FSA_STT_MAX_CONCURRENT=4", "FSA_TTS_MAX_CONCURRENT=16"),
        ("FSA_STT_DEFAULT_LANGUAGE=id", "FSA_STT_ALLOWED_LANGUAGES=id,en,yue"),
        ("FSA_STT_MODEL=/opt/face-api/models/stt/whisper-small-int8",),
        ("FSA_STT_MODEL=small.en", "FSA_STT_DEFAULT_LANGUAGE=en"),
    ],
)
def test_legitimate_speech_settings_still_boot(tmp_path, lines):
    assert settings_from(tmp_path, "FSA_RUNTIME_ROLE=speech", *lines).serves_speech


def test_an_english_only_model_with_another_default_language_is_refused(tmp_path):
    """`small.en` knows one language. With `id` as the default every request that named
    none was a 422 - the operator's contradiction, charged to each caller in turn."""
    with pytest.raises(SpeechConfigError, match="English-only"):
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            "FSA_STT_MODEL=small.en",
            "FSA_STT_DEFAULT_LANGUAGE=id",
        )


def test_a_default_language_outside_the_allow_list_is_refused(tmp_path):
    with pytest.raises(SpeechConfigError, match="not in FSA_STT_ALLOWED_LANGUAGES"):
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            "FSA_STT_DEFAULT_LANGUAGE=fr",
            "FSA_STT_ALLOWED_LANGUAGES=id,en",
        )


@pytest.mark.parametrize(
    ("alias", "complaint"),
    [
        ('{"id":"Default","provider_voice":"x","label":"A","language":"id","gender":"male"}',
         "lowercase"),
        # `$` matches before a trailing newline; this id would end up in a header.
        ('{"id":"a\\n","provider_voice":"x","label":"A","language":"id","gender":"male"}',
         "lowercase"),
        ('{"id":"a","provider_voice":" ","label":"A","language":"id","gender":"male"}',
         "no provider_voice"),
        ('{"id":"a","provider_voice":"x","label":"A","language":"id","gender":"robot"}',
         "gender"),
        # The provider's library splices the voice into the markup it sends, unescaped.
        # It comes from configuration and nowhere else - which is where it is checked.
        ('{"id":"a","provider_voice":"id-ID-ArdiNeural\'><break/>","label":"A",'
         '"language":"id","gender":"male"}',
         "not part of a voice name"),
        ('{"id":"a","provider_voice":"Microsoft Server Speech Text to Speech Voice '
         "(id-ID, Ardi'/><x y='Neural)\",\"label\":\"A\","
         '"language":"id","gender":"male"}',
         "not part of a voice name"),
        ('{"id":"a","provider_voice":"id-ID-ArdiNeural\\n","label":"A",'
         '"language":"id","gender":"male"}',
         "not part of a voice name"),
        # Not markup, and still not a voice this provider has: it was a 502 "the provider
        # failed" on every request, for a name the provider was never asked about.
        ('{"id":"a","provider_voice":"ardi","label":"A","language":"id","gender":"male"}',
         "not a voice name the edge provider accepts"),
    ],
)
def test_a_bad_voice_alias_is_refused(tmp_path, alias, complaint):
    with pytest.raises(SpeechConfigError, match=complaint):
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            "FSA_TTS_DEFAULT_VOICE=a",
            f"FSA_TTS_VOICE_ALIASES=[{alias}]",
        )


@pytest.mark.parametrize(
    "voice",
    [
        "id-ID-GadisNeural",
        "en-US-AvaMultilingualNeural",
        "zh-CN-liaoning-XiaobeiNeural",
        "fil-PH-AngeloNeural",
        "Microsoft Server Speech Text to Speech Voice (id-ID, ArdiNeural)",
    ],
)
def test_the_provider_voice_forms_edge_takes_are_accepted(tmp_path, voice):
    loaded = settings_from(
        tmp_path,
        "FSA_RUNTIME_ROLE=speech",
        "FSA_TTS_DEFAULT_VOICE=a",
        f'FSA_TTS_VOICE_ALIASES=[{{"id":"a","provider_voice":"{voice}","label":"A",'
        '"language":"id-ID","gender":"male"}]',
    )

    assert loaded.tts_voice_aliases[0].provider_voice == voice


def test_an_alias_defined_twice_is_refused(tmp_path):
    entry = '{"id":"a","provider_voice":"x","label":"A","language":"id","gender":"male"}'

    with pytest.raises(SpeechConfigError, match="defined twice"):
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            "FSA_TTS_DEFAULT_VOICE=a",
            f"FSA_TTS_VOICE_ALIASES=[{entry},{entry}]",
        )


def test_every_problem_is_reported_at_once(tmp_path):
    """One boot, one list - not one fix-and-restart per mistake."""
    with pytest.raises(SpeechConfigError) as refusal:
        settings_from(
            tmp_path,
            "FSA_RUNTIME_ROLE=speech",
            "FSA_TTS_DEFAULT_VOICE=nobody",
            "FSA_STT_DEVICE=tpu",
        )

    assert "FSA_TTS_DEFAULT_VOICE" in str(refusal.value)
    assert "FSA_STT_DEVICE" in str(refusal.value)


def test_the_boot_error_never_carries_a_secret(tmp_path):
    """pydantic's own error would repeat the settings input, keys included."""
    with pytest.raises(SpeechConfigError) as refusal:
        settings_from(
            tmp_path,
            "FSA_API_KEYS=laravel:the-real-api-key-value",
            "FSA_CHALLENGE_SECRET=the-real-challenge-secret",
            "FSA_RUNTIME_ROLE=all",
            "FSA_TTS_DEFAULT_VOICE=nobody",
        )

    assert "the-real-api-key-value" not in str(refusal.value)
    assert "the-real-challenge-secret" not in str(refusal.value)
    assert "api_keys" not in str(refusal.value)


# -- ...and only there -----------------------------------------------------------------


def test_a_face_runtime_ignores_speech_settings_it_never_uses(tmp_path):
    loaded = settings_from(
        tmp_path,
        "FSA_RUNTIME_ROLE=face",
        "FSA_TTS_DEFAULT_VOICE=nobody",
        "FSA_TTS_DEFAULT_RATE=+150%",
        "FSA_STT_DEVICE=tpu",
    )

    assert loaded.runtime_role.value == "face"


#: Speech values that do not even parse - as opposed to parsing and then failing
#: the checks above. Each of these used to be a boot failure in *every* role.
UNPARSEABLE_SPEECH_SCALARS = [
    ("FSA_STT_PROVIDER=whisper", "stt_provider", "faster_whisper"),
    ("FSA_TTS_PROVIDER=polly", "tts_provider", "edge"),
    ("FSA_STT_MAX_AUDIO_SECONDS=abc", "stt_max_audio_seconds", 300.0),
    ("FSA_STT_MAX_CONCURRENT=many", "stt_max_concurrent", 1),
    ("FSA_STT_ENABLED=maybe", "stt_enabled", False),
]
UNPARSEABLE_SPEECH_LISTS = [
    "FSA_TTS_VOICE_ALIASES=notjson",
    'FSA_TTS_VOICE_ALIASES=[{"id":"a"}]',
    "FSA_STT_ALLOWED_AUDIO_TYPES=[bad",
]


@pytest.mark.parametrize(
    ("line", "field", "default"),
    UNPARSEABLE_SPEECH_SCALARS,
    ids=[line for line, _, _ in UNPARSEABLE_SPEECH_SCALARS],
)
def test_a_face_runtime_boots_when_a_speech_value_does_not_parse(tmp_path, line, field, default):
    """A typo in a Speech variable must not be what stops attendance from starting.

    Not only the semantic checks are skipped for a Face runtime: the value is not
    read, so what it holds is the default - which is what a Face runtime would
    have used had the line not been there.
    """
    loaded = settings_from(tmp_path, "FSA_RUNTIME_ROLE=face", line)

    assert loaded.runtime_role.value == "face"
    assert getattr(loaded, field) == default


@pytest.mark.parametrize("line", UNPARSEABLE_SPEECH_LISTS)
def test_a_face_runtime_boots_when_a_speech_list_does_not_parse(tmp_path, line):
    loaded = settings_from(tmp_path, "FSA_RUNTIME_ROLE=face", line)

    assert loaded.runtime_role.value == "face"
    assert [alias.id for alias in loaded.tts_voice_aliases] == ["default", "id_male", "id_female"]
    assert "audio/wav" in loaded.stt_allowed_audio_types


@pytest.mark.parametrize(
    "line",
    [line for line, _, _ in UNPARSEABLE_SPEECH_SCALARS] + UNPARSEABLE_SPEECH_LISTS,
)
@pytest.mark.parametrize("role", ["speech", "all"])
def test_a_speech_runtime_still_refuses_a_value_that_does_not_parse(tmp_path, role, line):
    """The other half: leniency is for the runtime that never reads the value."""
    with pytest.raises((ValidationError, SpeechConfigError)):
        settings_from(tmp_path, f"FSA_RUNTIME_ROLE={role}", line)


# -- the prosody contract ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("+0%", 0), ("-100%", -100), ("+100%", 100), ("+7%", 7)],
)
def test_prosody_inside_the_contract_parses(value, expected):
    assert parse_prosody_percent(value) == expected


@pytest.mark.parametrize("value", ["+101%", "-101%", "+999%", "0%", "+10", "10%", "", "+0%\n"])
def test_prosody_outside_the_contract_does_not(value):
    assert parse_prosody_percent(value) is None
