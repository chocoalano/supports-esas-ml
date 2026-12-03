from __future__ import annotations

import json

import pytest

from controlpanel import config
from controlpanel.config import ServiceSpec


def spec(**kw):
    base = {"name": "a", "role": "face", "port": 18001}
    return ServiceSpec(**{**base, **kw})


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Bad Name"}, {"name": ""}, {"port": 80}, {"port": 70000}, {"port": True},
        {"workers": 0}, {"host": "not a host!"}, {"environment": "x"}, {"log_level": "LOUD"},
        {"restart_delay": -1}, {"startup_timeout": 0}, {"role": "nope"},
        {"role": None, "command": None}, {"command": ["x"]}, {"health_url": "ftp://x"},
        {"gpu_device": "abc"}, {"mode": "daemon"}, {"depends_on": ["a"]},
        {"env": {"FSA_API_KEYS": "x"}}, {"env": {"A": "x\ny"}}, {"api_prefix": "v1"},
    ],
)  # fmt: skip
def test_invalid_values_are_rejected(change):
    assert config.validate_spec(spec(**change)), change


def test_valid_spec_and_defaults_are_loopback():
    assert config.validate_spec(spec()) == []
    assert ServiceSpec(name="x", role="face").host == "127.0.0.1"
    assert not spec().exposed_to_network()
    assert spec(host="0.0.0.0").exposed_to_network()


def test_duplicate_names_ports_and_unknown_dependencies():
    problems = config.validate_all(
        [spec(), spec(), spec(name="b", port=18001), spec(name="c", port=18003, depends_on=["zz"])]
    )
    text = " | ".join(problems)
    assert (
        "duplicate service name" in text
        and "already assigned" in text
        and "unknown service" in text
    )


def test_dependency_order_and_cycle():
    specs = [
        spec(name="c", port=18003, depends_on=["b"]),
        spec(name="b", port=18002, depends_on=["a"]),
        spec(),
    ]
    assert config.startup_order(specs) == ["a", "b", "c"]
    cyc = [spec(depends_on=["b"]), spec(name="b", port=18002, depends_on=["a"])]
    assert any("cycle" in p for p in config.validate_all(cyc))


def test_first_run_writes_defaults_and_roundtrips():
    first = config.load()
    assert [s.name for s in first] == ["face", "speech", "ocr"]
    assert config.config_path().exists()
    first[0].port = 18555
    config.save(first)
    assert config.load()[0].port == 18555


def test_invalid_file_is_not_applied_and_save_is_atomic(tmp_path):
    config.load()
    bad = json.loads(config.config_path().read_text())
    bad["services"][0]["port"] = 5
    config.config_path().write_text(json.dumps(bad))
    with pytest.raises(config.ConfigError):
        config.load()
    before = config.config_path().read_text()
    good = config.default_specs()
    good[0].port = 80
    with pytest.raises(config.ConfigError):
        config.save(good)
    assert config.config_path().read_text() == before  # a rejected save leaves the file alone
    assert not list(config.config_path().parent.glob(".services-*"))


def test_unknown_field_is_an_error_not_ignored():
    with pytest.raises(config.ConfigError):
        ServiceSpec.from_dict({"name": "a", "role": "face", "prot": 1})
