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


# --- nobody in front of the application gives up before it does --------------------------------

NGINX = DEPLOY / "nginx/fsa.conf"
NGINX_ZONES = DEPLOY / "nginx/fsa-zones.conf"
NGINX_LOW_RESOURCE = DEPLOY / "nginx/fsa-ocr-low-resource.conf.example"


def nginx_text(path: Path) -> str:
    """The file without its comments."""
    return "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())


def nginx_locations(path: Path) -> dict[str, dict[str, list[str]]]:
    """`location` blocks by their match (`= /api/v1/health`, `/api/v1/ocr/`), each a map of
    directive -> the arguments of every occurrence. Locations here hold no nested blocks."""
    found: dict[str, dict[str, list[str]]] = {}
    for match in re.finditer(r"location\s+([^{]+?)\s*\{([^{}]*)\}", nginx_text(path)):
        directives: dict[str, list[str]] = {}
        for statement in match.group(2).split(";"):
            words = statement.split()
            if words:
                directives.setdefault(words[0], []).append(" ".join(words[1:]))
        found[match.group(1)] = directives

    return found


def seconds(text: str) -> float:
    match = re.fullmatch(r"(\d+)(s|m|min)?", text.strip())
    assert match, text

    return float(match.group(1)) * (60 if match.group(2) in ("m", "min") else 1)


def longest_ocr_request(settings: Settings) -> float:
    """The longest the application may itself take to answer one OCR request, in seconds.

    `/ocr/extract-fields` is the long one: it waits for a slot, reads the document under the
    processing deadline, then (unless one slot covers the whole request) waits for the matching
    slot and matches under a deadline of its own. A value being read again when that deadline
    passes is finished first, under `REREAD_SECONDS`. Each term is a setting; none is assumed.
    """
    from app.services.ocr.service import REREAD_SECONDS

    second_wait = 0.0 if settings.ocr_single_slot else settings.ocr_queue_timeout_seconds

    return (
        settings.ocr_queue_timeout_seconds
        + settings.ocr_processing_deadline_seconds
        + second_wait
        + settings.ocr_extract_deadline_seconds
        + REREAD_SECONDS
    )


def default_ocr_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    return settings_from(effective_environment(UNITS["ocr"], ENV_EXAMPLES["ocr"]), monkeypatch)


def low_resource_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    environment = effective_environment(UNITS["ocr"], LOW_RESOURCE_ENV)
    environment.update(unit_environment(LOW_RESOURCE_DROP_IN))

    return settings_from(environment, monkeypatch)


def test_the_low_resource_example_boots_as_the_profile_it_names(monkeypatch):
    from app.core.config import ocr_profile_overrides

    settings = low_resource_settings(monkeypatch)

    assert settings.ocr_profile == "low_resource"
    assert settings.ocr_single_slot is True
    assert ocr_profile_overrides(settings) == {}


def test_nginx_waits_longer_than_the_longest_ocr_request(monkeypatch):
    """A deadline is the application's JSON 504, never nginx's HTML one. The comment in the file
    promised that and counted only `/ocr/extract`; field extraction adds a second wait and a
    second deadline, and outlasted the proxy by half a minute."""
    worst = longest_ocr_request(default_ocr_settings(monkeypatch))
    location = nginx_locations(NGINX)["/api/v1/ocr/"]

    assert seconds(location["proxy_read_timeout"][0]) > worst


def test_the_low_resource_nginx_block_waits_longer_than_its_longest_request(monkeypatch):
    worst = longest_ocr_request(low_resource_settings(monkeypatch))
    location = nginx_locations(NGINX_LOW_RESOURCE)["/api/v1/ocr/"]

    assert seconds(location["proxy_read_timeout"][0]) > worst


def test_a_stop_gives_a_document_in_hand_the_time_it_is_entitled_to(monkeypatch):
    """uvicorn drains the requests it holds before it stops; systemd kills what is left at
    TimeoutStopSec. Shorter than the longest request, a restart cuts a document mid-read."""
    worst = longest_ocr_request(default_ocr_settings(monkeypatch))

    assert seconds(values(UNITS["ocr"], "TimeoutStopSec")[0]) > worst


def test_the_low_resource_drop_in_raises_the_stop_timeout_with_its_longer_deadlines(monkeypatch):
    worst = longest_ocr_request(low_resource_settings(monkeypatch))

    assert seconds(values(LOW_RESOURCE_DROP_IN, "TimeoutStopSec")[0]) > worst


def test_the_ocr_client_examples_give_up_after_nginx_does():
    """The caller gives up last: its timeout is above the proxy's, or a long answer that was on
    its way is hung up on and retried - twice the work, for a result nobody waited for."""
    proxy = seconds(nginx_locations(NGINX)["/api/v1/ocr/"]["proxy_read_timeout"][0])
    readme = (ROOT / "README.md").read_text()
    start = readme.index("## Modul OCR")
    end = readme.index("## Perfil `low_resource`")
    examples = [
        float(number) for number in re.findall(r"timeout[=(]\s*(\d+)\)?", readme[start:end])
    ]

    assert examples, "the OCR sections of the README show no client timeout"
    assert [number for number in examples if number <= proxy] == []


# --- a sender with no key is bounded too -------------------------------------------------------


def nginx_blocks(path: Path, keyword: str) -> dict[str, str]:
    """`map $a $b { ... }` / `geo $a { ... }` blocks: their arguments -> their body."""
    pattern = rf"^\s*{keyword}\s+([^{{;]+?)\s*\{{([^{{}}]*)\}}"

    return {m.group(1): m.group(2) for m in re.finditer(pattern, nginx_text(path), re.MULTILINE)}


def nginx_variable_sources(path: Path) -> dict[str, set[str]]:
    """Variable defined in the file -> the variables its value is computed from."""
    sources: dict[str, set[str]] = {}
    for arguments, body in nginx_blocks(path, "map").items():
        source, target = arguments.split()
        sources[target] = {source, *re.findall(r"\$\w+", body)}
    for arguments in nginx_blocks(path, "geo"):
        # `geo $variable { ... }` looks at the client address; `geo $source $variable` at $source.
        names = arguments.split()
        sources[names[-1]] = {names[0]} if len(names) == 2 else {"$remote_addr"}

    return sources


def depends_on(variable: str, sources: dict[str, set[str]]) -> set[str]:
    """Every built-in variable `variable` is ultimately computed from."""
    if variable not in sources:
        return {variable}
    found: set[str] = set()
    for source in sources[variable]:
        found |= depends_on(source, sources)

    return found


def zones(path: Path, directive: str) -> dict[str, set[str]]:
    """`limit_req_zone` / `limit_conn_zone`: zone name -> the built-ins its key is made of."""
    sources = nginx_variable_sources(path)
    found: dict[str, set[str]] = {}
    for match in re.finditer(rf"^\s*{directive}\s+(\S+)\s+zone=(\w+):", nginx_text(path), re.M):
        key = set()
        for variable in re.findall(r"\$\w+", match.group(1)):
            key |= depends_on(variable, sources)
        found[match.group(2)] = key

    return found


def keyed_on_the_sender(key: set[str]) -> bool:
    """The address of the connection and nothing the request says about itself."""
    return bool(key & {"$binary_remote_addr", "$remote_addr"}) and not any(
        variable.startswith("$http_") for variable in key
    )


def server_level(path: Path) -> dict[str, list[str]]:
    """Directives of the `server` block itself, outside every `location`."""
    text = re.sub(r"location\s+[^{]+\{[^{}]*\}", "", nginx_text(path))
    body = text[text.index("{") + 1 : text.rindex("}")]
    directives: dict[str, list[str]] = {}
    for statement in body.split(";"):
        words = statement.split()
        if words:
            directives.setdefault(words[0], []).append(" ".join(words[1:]))

    return directives


def zone_names(arguments: list[str]) -> set[str]:
    return {m.group(1) for text in arguments for m in [re.search(r"zone=(\w+)", text)] if m}


def test_every_request_is_counted_against_its_sender_whatever_key_it_claims():
    """The per-workspace zones are keyed on `X-API-Key` and `X-Tenant` - what the request says
    it is. No key was not counted at all and an invented one got a bucket of its own, so the
    limit never applied to the one sender it was said to stop: somebody with no key, uploading
    128 MB bodies that nginx buffers and the application parses before it answers 401."""
    by_sender = {name for name, key in zones(NGINX_ZONES, "limit_req_zone").items()
                 if keyed_on_the_sender(key)}  # fmt: skip
    assert by_sender, "no limit_req zone is keyed on the client address alone"

    server = zone_names(server_level(NGINX).get("limit_req", []))
    assert server & by_sender, "the server block applies no per-address limit"

    # nginx inherits `limit_req` only into a location that has none of its own: a location
    # with a per-workspace limit has to name the per-address one again.
    for match, directives in nginx_locations(NGINX).items():
        own = zone_names(directives.get("limit_req", []))
        assert not own or own & by_sender, f"location {match} drops the per-address limit"


def test_the_per_workspace_zones_are_still_there():
    by_claim = {name for name, key in zones(NGINX_ZONES, "limit_req_zone").items()
                if any(variable.startswith("$http_x_api_key") for variable in key)}  # fmt: skip

    assert {"faceapi", "speech", "ocr"} <= by_claim
    locations = nginx_locations(NGINX)
    for match, zone in (
        ("/api/v1/face/", "faceapi"),
        ("/api/v1/liveness/", "faceapi"),
        ("/api/v1/speech/", "speech"),
        ("/api/v1/ocr/", "ocr"),
    ):
        assert zone in zone_names(locations[match]["limit_req"])


def test_simultaneous_uploads_from_one_sender_are_bounded():
    by_sender = {name for name, key in zones(NGINX_ZONES, "limit_conn_zone").items()
                 if keyed_on_the_sender(key)}  # fmt: skip
    assert by_sender, "no limit_conn zone is keyed on the client address alone"

    applied = {text.split()[0] for text in server_level(NGINX).get("limit_conn", [])}
    assert applied & by_sender
    # Inherited by a location only when it has none of its own.
    for match, directives in nginx_locations(NGINX).items():
        assert "limit_conn" not in directives, f"location {match} replaces the server's limit"


def test_a_refusal_by_nginx_is_a_429_the_caller_already_handles():
    server = server_level(NGINX)

    assert server.get("limit_req_status") == ["429"]
    assert server.get("limit_conn_status") == ["429"]


def test_the_low_resource_block_keeps_the_per_address_limit():
    by_sender = {name for name, key in zones(NGINX_ZONES, "limit_req_zone").items()
                 if keyed_on_the_sender(key)}  # fmt: skip
    location = nginx_locations(NGINX_LOW_RESOURCE)["/api/v1/ocr/"]

    assert zone_names(location["limit_req"]) & by_sender
    assert "ocr" in zone_names(location["limit_req"])


def test_every_api_path_goes_to_the_runtime_that_serves_it_and_nothing_else_is_served():
    locations = nginx_locations(NGINX)
    upstream = {
        match: directives.get("proxy_pass", [None])[0] for match, directives in locations.items()
    }

    assert upstream == {
        "= /api/v1/health": "http://fsa_face",
        "/api/v1/face/": "http://fsa_face",
        "/api/v1/liveness/": "http://fsa_face",
        "/api/v1/speech/": "http://fsa_speech",
        "= /api/v1/ocr/ready": "http://fsa_ocr",
        "/api/v1/ocr/": "http://fsa_ocr",
        "/": None,
    }
    # /, /demo, /docs, /redoc, /openapi.json: the application answers them without a key.
    assert locations["/"]["return"] == ["404"]


# --- a unit can start on a host that followed the documented steps ------------------------------

LIMITS_DROP_IN = DEPLOY / "systemd/fsa-ocr.service.d/limits.conf.example"
#: Where systemd creates each kind of directory a unit asks for.
MANAGED = {"RuntimeDirectory": "/run", "StateDirectory": "/var/lib", "CacheDirectory": "/var/cache"}


def managed_directories(unit: Path) -> set[str]:
    """Absolute paths systemd creates, owned by the unit's user, before the process starts."""
    return {
        f"{base}/{name}"
        for directive, base in MANAGED.items()
        for value in values(unit, directive)
        for name in value.split()
    }


def writable_paths(unit: Path) -> set[str]:
    """What the process may write under `ProtectSystem=strict`, its private /tmp aside."""
    explicit = {
        word.lstrip("-") for value in values(unit, "ReadWritePaths") for word in value.split()
    }

    return explicit | managed_directories(unit)


def suggested(path: Path, variable: str) -> list[str]:
    """Values a file gives for `variable`, in force or as a commented-out suggestion."""
    return re.findall(rf"^#?\s*{variable}=(\S+)\s*$", path.read_text(), re.MULTILINE)


@pytest.mark.parametrize("role", ["speech", "ocr"])
def test_the_working_directory_of_a_unit_is_one_systemd_creates(role):
    """Speech and OCR start in a directory of their own so that the Face runtime's `.env` is
    not read from the working directory. Nothing created it: no step of the README, and not
    the unit - which then failed at CHDIR on a host that had followed every step."""
    unit = UNITS[role]
    (working,) = values(unit, "WorkingDirectory")

    assert working in managed_directories(unit)
    # Created empty at every start, so no `.env` can be waiting in it.
    assert working.startswith("/run/")


def test_the_face_unit_starts_in_the_checkout_it_runs():
    (working,) = values(UNITS["face"], "WorkingDirectory")
    (env,) = values(UNITS["face"], "EnvironmentFile")

    assert working == "/opt/face-api/app"
    assert env == f"{working}/.env"


def test_a_path_a_unit_may_write_does_not_stop_it_from_starting_when_it_is_missing():
    """`ReadWritePaths=` of a directory that does not exist fails the unit before the process
    runs (226/NAMESPACE). The default Face engine writes nothing there; only the legacy
    provider downloads into it."""
    for unit in UNITS.values():
        for value in values(unit, "ReadWritePaths"):
            assert all(word.startswith("-") for word in value.split()), unit.name


def test_the_suggested_ocr_temp_dir_is_one_path_and_the_unit_can_write_it():
    """Three files suggested three paths, and the unit could write none of them: under
    `ProtectSystem=strict` an FSA_OCR_TEMP_DIR outside a writable path fails every request."""
    files = [ENV_EXAMPLES["face"], ENV_EXAMPLES["ocr"], LOW_RESOURCE_ENV]
    suggestions = {path.name: suggested(path, "FSA_OCR_TEMP_DIR") for path in files}

    assert all(suggestions.values()), suggestions
    paths = {value for found in suggestions.values() for value in found}
    assert len(paths) == 1, suggestions
    assert paths <= writable_paths(UNITS["ocr"])
    # No drop-in asks for a different one.
    for drop_in in (LIMITS_DROP_IN, LOW_RESOURCE_DROP_IN):
        assert suggested(drop_in, "ReadWritePaths") in ([], sorted(paths))


def test_the_readme_provisions_ocr_languages_after_the_env_file_exists():
    readme = (ROOT / "README.md").read_text()
    section = readme[readme.index("### Server Linux: pemasangan manual") :]
    section = section[: section.index("\n## ")]

    env_written = section.index("ocr-low-resource.env.example")
    provisioned = section.index("provision_ocr_languages.py")

    assert env_written < provisioned
    assert "useradd" in section and "git clone" in section


# --- .env.example is the whole list of settings, at the values the code has ---------------------


def example_lines(path: Path) -> tuple[dict[str, str], set[str]]:
    """(settings the file sets, settings it only shows commented out)."""
    commented = set(re.findall(r"^#\s*(FSA_[A-Z0-9_]+)=", path.read_text(), re.MULTILINE))

    return env_file(path), commented


def test_every_setting_has_a_line_in_the_example_file():
    """AGENTS.md says so, and an operator reads the example as the list of what can be set. Six
    settings had no line; a new one arrives without one unless something checks."""
    written, commented = example_lines(ENV_EXAMPLES["face"])
    missing = sorted(
        f"FSA_{name.upper()}"
        for name in Settings.model_fields
        if f"FSA_{name.upper()}" not in written and f"FSA_{name.upper()}" not in commented
    )

    assert missing == []


def test_the_example_file_names_no_setting_the_application_does_not_have():
    written, commented = example_lines(ENV_EXAMPLES["face"])
    unknown = sorted(
        name for name in {*written, *commented} if setting_name(name) not in Settings.model_fields
    )

    assert unknown == []


def test_a_value_the_example_file_writes_is_the_value_the_code_would_use_anyway(monkeypatch):
    """Copied to `.env`, the example must not change what the service does: a number in it that
    differs from the default is a number an operator set without knowing."""
    written, _ = example_lines(ENV_EXAMPLES["face"])
    for name in list(written):
        if written[name] == "":
            del written[name]  # an empty line is "not set", and is checked by booting from it
    from_example = settings_from(written, monkeypatch)
    by_default = settings_from({}, monkeypatch)
    different = {
        name: (getattr(from_example, setting_name(name)), getattr(by_default, setting_name(name)))
        for name in written
        if getattr(from_example, setting_name(name)) != getattr(by_default, setting_name(name))
    }

    assert different == {}


@pytest.mark.parametrize("role", ["face", "speech", "ocr", "all"])
def test_the_example_file_boots_in_every_role(role, monkeypatch):
    written, _ = example_lines(ENV_EXAMPLES["face"])
    written["FSA_RUNTIME_ROLE"] = role

    assert settings_from(written, monkeypatch).runtime_role.value == role
