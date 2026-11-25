"""`FSA_API_KEYS` that cannot mean what was written does not boot - and does not print a key.

Two things went wrong quietly. Two keys under one label kept only the second: an operator
rotating a key as `laravel:old,laravel:new` turned every caller still on the old one into a
401 nobody could explain, with nothing in the boot log. And a list written in JSON that was
not valid JSON was reported by pydantic with the offending input - the keys - in the message,
which goes to the boot log.
"""

from __future__ import annotations

import pytest

from app.core.config import AccessConfigError, Settings

SECRET = "S3CR3T-key-value"
OTHER = "0TH3R-key-value"


def boot(monkeypatch: pytest.MonkeyPatch, api_keys: str) -> Settings:
    """Settings as a process builds them: the value arrives as an environment string."""
    monkeypatch.setenv("FSA_API_KEYS", api_keys)

    return Settings(_env_file=None)


def refusal(monkeypatch: pytest.MonkeyPatch, api_keys: str) -> str:
    with pytest.raises(AccessConfigError) as raised:
        boot(monkeypatch, api_keys)

    return str(raised.value)


# -- one label, two keys --------------------------------------------------------------------


def test_two_keys_under_one_label_do_not_boot(monkeypatch):
    message = refusal(monkeypatch, f"laravel:{SECRET},laravel:{OTHER}")

    assert "FSA_API_KEYS" in message
    assert "'laravel'" in message


def test_the_refusal_names_the_label_and_never_a_key(monkeypatch):
    message = refusal(monkeypatch, f"laravel:{SECRET},mobile:x,laravel:{OTHER}")

    assert SECRET not in message
    assert OTHER not in message
    assert "'mobile'" not in message  # only the label that is in trouble


@pytest.mark.parametrize(
    "api_keys",
    [
        pytest.param(f"{SECRET},default:{OTHER}", id="a-bare-key-is-labelled-default"),
        pytest.param(f"a:1,{SECRET},default-1:{OTHER}", id="a-later-bare-key-is-default-n"),
        pytest.param(f"laravel:{SECRET},laravel:", id="an-empty-second-entry-erased-the-first"),
        pytest.param(f"laravel : {SECRET}, laravel:{OTHER}", id="labels-are-compared-trimmed"),
    ],
)
def test_a_label_repeated_in_any_way_does_not_boot(monkeypatch, api_keys):
    message = refusal(monkeypatch, api_keys)

    assert SECRET not in message and OTHER not in message


def test_a_set_passed_directly_is_held_to_the_same_rule():
    with pytest.raises(AccessConfigError):
        Settings(_env_file=None, api_keys=[f"laravel:{SECRET}", f"laravel:{OTHER}"])


def test_distinct_labels_boot_and_every_key_is_usable(monkeypatch):
    settings = boot(monkeypatch, f"laravel:{SECRET},mobile:{OTHER},bare-key")

    assert settings.api_key_map == {"laravel": SECRET, "mobile": OTHER, "default-2": "bare-key"}


def test_the_same_key_under_two_labels_is_allowed(monkeypatch):
    """Odd, but nothing is lost by it: both labels admit the caller."""
    assert len(boot(monkeypatch, f"old:{SECRET},new:{SECRET}").api_key_map) == 2
