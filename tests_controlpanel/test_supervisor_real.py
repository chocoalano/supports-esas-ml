"""Integration: the real Face runtime (the production API, no stand-in) under the real Supervisor."""

from __future__ import annotations

import socket
import time

import psutil
import pytest

from controlpanel import config, logs, netcheck, procs, secrets_store
from controlpanel.supervisor import Status, Supervisor, stop_everything_blocking

pytestmark = pytest.mark.integration


def build(port, **kw):
    spec = config.ServiceSpec(
        name="face", role="face", port=port, startup_timeout=90, restart_delay=0.5,
        health_interval=0.5, shutdown_timeout=20, **kw,
    )  # fmt: skip
    config.save([spec])
    secrets_store.add_api_key("face", "test")
    secrets_store.ensure_challenge_secret("face")
    events = []
    sup = Supervisor(config.load(), lambda n, lvl, t: events.append((lvl, t)))
    sup.start_monitoring()
    return sup, events


@pytest.fixture
def sup_factory():
    made = []

    def make(port, **kw):
        sup, events = build(port, **kw)
        made.append(sup)
        return sup, events

    yield make
    for sup in made:
        sup.shutdown()
    if made:  # whatever a test left running is stopped by a fresh supervisor, so nothing leaks
        cleaner = Supervisor(config.load())
        stop_everything_blocking(cleaner)
        cleaner.shutdown()


def test_lifecycle_auth_duplicate_logs(sup_factory, port):
    sup, _ = sup_factory(port)
    sup.start("face")
    assert sup.wait_for("face", Status.RUNNING, 90)
    state = sup.snapshot()[0]
    assert state.health_ok and state.pid
    assert netcheck.auth_probe(state.spec.base_url(), "face")[0] == "ok"  # 401 without a key
    # duplicate prevention: a second start does not create a second process
    pid = state.pid
    sup.start("face")
    time.sleep(2)
    assert sup.snapshot()[0].pid == pid
    assert len([p for p in psutil.process_iter(["cmdline"]) if "api_host" in " ".join(p.info["cmdline"] or [])
                and "--service face" in " ".join(p.info["cmdline"] or [])]) == 1  # fmt: skip
    time.sleep(1)
    sup.stop("face")
    assert sup.wait_for("face", Status.STOPPED, 40)
    assert netcheck.port_free("127.0.0.1", port) and procs.read_owned("face") is None
    logdir = logs.service_log_dir("face")
    assert {"app.log", "startup.log"} <= {p.name for p in logdir.iterdir()}
    key = secrets_store.secret_values("face")[0]
    assert all(key not in p.read_text(errors="replace") for p in logdir.iterdir())


def test_crash_is_detected_and_recovered_then_limit_is_respected(sup_factory, port):
    sup, events = sup_factory(port, max_restart_attempts=1)
    sup.start("face")
    assert sup.wait_for("face", Status.RUNNING, 90)
    psutil.Process(sup.snapshot()[0].pid).kill()
    deadline = time.time() + 120
    while time.time() < deadline and sup.snapshot()[0].restarts < 1:
        time.sleep(0.3)
    assert sup.snapshot()[0].restarts == 1
    assert sup.wait_for("face", Status.RUNNING, 90)  # recovered
    time.sleep(1)
    psutil.Process(sup.snapshot()[0].pid).kill()  # second crash exceeds max_restart_attempts=1
    assert sup.wait_for("face", Status.ERROR, 60)
    assert any("restart limit reached" in t for _, t in events)


def test_port_conflict_is_reported_and_the_stranger_is_left_alone(sup_factory, port):
    with socket.socket() as stranger:
        stranger.bind(("127.0.0.1", port))
        stranger.listen()
        sup, _ = sup_factory(port)
        sup.start("face")
        assert sup.wait_for("face", Status.ERROR, 30)
        state = sup.snapshot()[0]
        assert "already in use" in state.last_error
        assert stranger.fileno() != -1  # still ours, still bound


def test_a_new_panel_adopts_a_running_service_and_can_stop_it(sup_factory, port):
    sup, _ = sup_factory(port)
    sup.start("face")
    assert sup.wait_for("face", Status.RUNNING, 90)
    sup.shutdown()  # the panel closes; the service keeps running
    assert procs.read_owned("face") is not None
    fresh = Supervisor(config.load())
    fresh.start_monitoring()
    assert fresh.wait_for("face", Status.RUNNING, 30)
    fresh.stop("face")
    assert fresh.wait_for("face", Status.STOPPED, 40)
    fresh.shutdown()
