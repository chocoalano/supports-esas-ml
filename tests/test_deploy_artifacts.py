"""The deployment templates say what they do: units, nginx and env examples, read as text.

None of this can be started here - there is no systemd and no nginx on a development machine,
and the Linux validation has not been run - so what *can* be checked without them is checked:
the files are parsed, and the numbers and names in them are compared with the application's
own settings. Each test is an invariant a review found broken once.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from app.core.config import Settings

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"
UNITS = {
    "face": DEPLOY / "systemd/fsa-face.service",
    "speech": DEPLOY / "systemd/fsa-speech.service",
    "ocr": DEPLOY / "systemd/fsa-ocr.service",
}
ENV_EXAMPLES = {
    "face": ROOT / ".env.example",
    "speech": DEPLOY / "env/speech.env.example",
    "ocr": DEPLOY / "env/ocr.env.example",
}
LOW_RESOURCE_ENV = DEPLOY / "env/ocr-low-resource.env.example"
LOW_RESOURCE_DROP_IN = DEPLOY / "systemd/fsa-ocr.service.d/low-resource.conf.example"


def unit_settings(path: Path) -> list[tuple[str, str]]:
    """`Key=Value` lines of a unit or drop-in, continuation lines joined, comments dropped."""
    settings: list[tuple[str, str]] = []
    pending = ""
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith(("#", ";", "["))):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        key, _, value = (pending + line).partition("=")
        settings.append((key.strip(), value.strip()))
        pending = ""

    return settings


def values(path: Path, key: str) -> list[str]:
    return [value for name, value in unit_settings(path) if name == key]


def exec_start(path: Path) -> list[str]:
    """The command a unit runs: the last non-empty `ExecStart=` (an empty one resets the list)."""
    commands = [value for value in values(path, "ExecStart") if value]
    assert commands, f"{path.name} has no ExecStart"

    return shlex.split(commands[-1])


def exec_environment(path: Path) -> dict[str, str]:
    """What `/usr/bin/env NAME=value ... program` puts in the environment of the program."""
    command = exec_start(path)
    assert command[0] == "/usr/bin/env", f"{path.name} does not start through /usr/bin/env"
    pinned: dict[str, str] = {}
    for word in command[1:]:
        name, separator, value = word.partition("=")
        if not separator or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
            break
        pinned[name] = value

    return pinned


def unit_environment(path: Path) -> dict[str, str]:
    """`Environment=` lines: defaults, which a line of the same name in the env file replaces."""
    found: dict[str, str] = {}
    for value in values(path, "Environment"):
        for word in shlex.split(value):
            name, _, text = word.partition("=")
            found[name] = text

    return found


def env_file(path: Path) -> dict[str, str]:
    """An env file as systemd reads it: whole-line comments, no expansion, quotes stripped."""
    found: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", raw)
        if match:
            value = match.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            found[match.group(1)] = value

    return found


def effective_environment(unit: Path, *files: Path, **extra: str) -> dict[str, str]:
    """What the service process sees, in systemd's order of precedence.

    `Environment=` is the weakest: `EnvironmentFile=` replaces it ("Settings from these files
    override settings made with Environment=", systemd.exec(5)), whatever the order of the two
    lines in the unit. What `env` sets on the command line is applied last, inside the process
    that becomes the service, so nothing in a file can change it.
    """
    environment = unit_environment(unit)
    for path in files:
        environment.update(env_file(path))
    environment.update(extra)
    environment.update(exec_environment(unit))

    return environment


def setting_name(variable: str) -> str:
    """`FSA_RUNTIME_ROLE` -> `runtime_role`, the field of `Settings` it fills."""
    return variable.removeprefix("FSA_").lower()


def settings_from(environment: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    import os

    for name in list(os.environ):
        if name.startswith("FSA_") or name == "WEB_CONCURRENCY":
            monkeypatch.delenv(name)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    return Settings(_env_file=None)


# --- what a unit is cannot be changed by its env file ------------------------------------------


@pytest.mark.parametrize("role", sorted(UNITS))
def test_the_role_of_a_unit_is_set_where_an_env_file_cannot_reach_it(role):
    unit = UNITS[role]

    assert exec_environment(unit).get("FSA_RUNTIME_ROLE") == role
    # An `Environment=` line of the same name would read as a pin and is not one.
    assert "FSA_RUNTIME_ROLE" not in unit_environment(unit)


def test_the_speech_unit_cannot_be_told_to_download_by_its_env_file():
    assert exec_environment(UNITS["speech"]).get("HF_HUB_OFFLINE") == "1"
    assert "HF_HUB_OFFLINE" not in unit_environment(UNITS["speech"])


@pytest.mark.parametrize("role", sorted(UNITS))
def test_a_unit_keeps_its_role_when_its_env_file_names_another(role, monkeypatch):
    """The mistake the pin exists for: `.env.example` (role `face`, every feature off) copied
    to `speech.env` or `ocr.env`. Before, the file won and the OCR unit booted as a Face runtime
    on the OCR port."""
    other = "ocr" if role == "face" else "face"
    environment = effective_environment(
        UNITS[role], ENV_EXAMPLES[role], FSA_RUNTIME_ROLE=other, FSA_API_KEYS="label:key"
    )

    assert settings_from(environment, monkeypatch).runtime_role.value == role


@pytest.mark.parametrize("role", sorted(UNITS))
def test_every_setting_a_unit_names_is_one_the_application_reads(role):
    unit = UNITS[role]
    named = {*exec_environment(unit), *unit_environment(unit)}
    unknown = {
        name
        for name in named
        if name.startswith("FSA_") and setting_name(name) not in Settings.model_fields
    }

    assert unknown == set()


@pytest.mark.parametrize("role", sorted(UNITS))
def test_a_unit_with_its_env_example_boots_as_the_runtime_it_names(role, monkeypatch):
    environment = effective_environment(UNITS[role], ENV_EXAMPLES[role])
    settings = settings_from(environment, monkeypatch)

    assert settings.runtime_role.value == role
    assert settings.serves_speech is (role == "speech")
    assert settings.serves_ocr is (role == "ocr")
    if role == "speech":
        assert settings.stt_enabled and settings.tts_enabled
    if role == "ocr":
        assert settings.ocr_enabled


def test_a_feature_switch_is_a_default_the_env_file_may_turn_off(monkeypatch):
    """Not pinned, on purpose: an operator who must not send text to an online voice provider
    turns TTS off in `speech.env`, the file the README tells them to edit, and that has to hold."""
    environment = effective_environment(
        UNITS["speech"], ENV_EXAMPLES["speech"], FSA_TTS_ENABLED="false"
    )
    settings = settings_from(environment, monkeypatch)

    assert settings.tts_enabled is False
    assert settings.stt_enabled is True
