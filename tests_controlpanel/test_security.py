from __future__ import annotations

import os
import stat
import sys

import pytest

from controlpanel import config, launch, secrets_store
from controlpanel.sanitize import MASK, Sanitizer


def test_sanitizer_masks_headers_urls_and_known_values():
    san = Sanitizer(["supersecretvalue"])
    for raw in (
        "X-API-Key: abc123456789", "FSA_API_KEYS=lbl:abc123456789", "Authorization: Bearer abcdefgh12345",
        "GET /x?api_key=abc123456789 HTTP/1.1", "password=hunter22222", "leaked supersecretvalue here",
    ):  # fmt: skip
        out = san.clean(raw)
        assert MASK in out and "abc123456789" not in out and "hunter22222" not in out
        assert "supersecretvalue" not in out


def test_keys_are_generated_stored_restricted_and_never_in_services_json():
    key = secrets_store.add_api_key("face", "laravel")
    assert len(key) >= 40 and secrets_store.api_key_labels("face") == ["laravel"]
    assert key not in config.config_path().read_text() if config.config_path().exists() else True
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(secrets_store.secrets_file("face")).st_mode) == 0o600
    with pytest.raises(ValueError):
        secrets_store.add_api_key("face", "laravel")
    assert key in secrets_store.secret_values("face")
    assert (
        secrets_store.remove_api_key("face", "laravel")
        and secrets_store.api_key_labels("face") == []
    )
    with pytest.raises(ValueError):
        secrets_store.add_api_key("face", "bad label!")


def test_environment_is_allow_listed_and_never_enables_debug(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak-me")
    monkeypatch.setenv("FSA_DEBUG", "true")
    key = secrets_store.add_api_key("face", "x")
    env = launch.build_env(config.ServiceSpec(name="face", role="face", port=18001))
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["FSA_DEBUG"] == "false" and env["HF_HUB_OFFLINE"] == "1"
    assert env["FSA_API_KEYS"].endswith(key)  # credentials come from the restricted file only


def test_command_is_an_argument_list_never_a_shell_string():
    spec = config.ServiceSpec(name="face", role="face", port=18001)
    argv = launch.command_for(spec)
    assert isinstance(argv, list) and argv[-3:] == ["run", "--service", "face"]
