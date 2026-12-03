from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import psutil

from controlpanel import logs, monitor, netcheck, procs


def test_port_detection_and_owner(port):
    assert netcheck.port_free("127.0.0.1", port)
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
        s.listen()
        assert not netcheck.port_free("127.0.0.1", port)
        owner = netcheck.port_owner(port)
        assert owner is None or owner[0] == os.getpid()


def test_health_check_needs_an_answer_not_a_process(port):
    down = netcheck.check_health(f"http://127.0.0.1:{port}/health", timeout=0.5)
    assert not down.ok and down.status is None


def test_instance_lock_is_exclusive_and_released_with_its_holder():
    first, second = procs.InstanceLock("svc"), procs.InstanceLock("svc")
    assert first.acquire() and not second.acquire() and procs.lock_held("svc")
    first.release()
    assert second.acquire() and second.release() is None and not procs.lock_held("svc")


def test_ownership_requires_matching_creation_time(monkeypatch):
    me = psutil.Process()
    procs.write_state("own", me, "manual")
    assert procs.read_owned("own")[0].pid == me.pid
    # a recycled pid has a different creation time: it must not be recognised as ours
    data = (
        procs.state_file("own")
        .read_text()
        .replace(str(me.create_time()), str(me.create_time() - 500))
    )
    procs.state_file("own").write_text(data)
    assert procs.read_owned("own") is None
    assert procs.read_owned("never-started") is None


def test_kill_tree_ends_children_but_only_ours():
    parent = subprocess.Popen(
        [sys.executable, "-c", "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);time.sleep(60)"],
        **procs.spawn_flags(),
    )  # fmt: skip
    bystander = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
    time.sleep(1.0)
    kids = psutil.Process(parent.pid).children(recursive=True)
    assert kids
    procs.kill_tree(psutil.Process(parent.pid))
    parent.wait(timeout=5)
    assert not any(k.is_running() and k.status() != psutil.STATUS_ZOMBIE for k in kids)
    assert bystander.poll() is None  # an unrelated process is untouched
    bystander.kill()


def test_tail_survives_rotation_and_masks(tmp_path):
    path = tmp_path / "a.log"
    tail = logs.Tail("svc", "app", path)
    assert tail.poll() == []
    path.write_text("one\nERROR boom token=abcdef123456\npartial")
    got = tail.poll()
    assert [x.text.split()[0] for x in got] == ["one", "ERROR"] and got[1].level == "ERROR"
    assert "abcdef123456" not in got[1].text
    path.write_text("fresh\n")  # rotated/truncated: starts over rather than going silent
    assert [x.text for x in tail.poll()] == ["fresh"]


def test_rotation_caps_disk_use(tmp_path):
    import logging

    handler = logs.SafeRotatingFileHandler(tmp_path / "r.log", maxBytes=2000, backupCount=2)
    log = logging.getLogger("rot-test")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    for i in range(500):
        log.info("line %d %s", i, "x" * 60)
    handler.close()
    files = list(tmp_path.glob("r.log*"))
    assert len(files) <= 3 and sum(f.stat().st_size for f in files) < 3 * 2200


def test_formatters_and_gpu_probe_never_raise():
    assert monitor.human_bytes(1536) == "1.5 KB" and monitor.human_duration(3661) == "01:01:01"
    probe = monitor.GpuProbe().init()  # no NVIDIA GPU here: must degrade, not fail
    assert probe.samples() == [] or probe.available
    s = monitor.SystemMonitor().sample()
    assert 0 <= s.ram_percent <= 100 and s.disk_total > 0
