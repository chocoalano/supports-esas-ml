"""Service Management Engine. No Qt: the GUI, the tests and a headless run all use this class.

Truth about a service comes from three independent sources, never from one:
  * the OS process the service recorded for itself (pid + creation time, so a recycled pid is not
    mistaken for it) - this also finds a service started by an earlier panel or by Windows;
  * an HTTP health check - "running" means the API answered, not that a pid exists;
  * the panel's own intent (`wanted`) - to tell a crash from a stop somebody asked for.

Only processes the panel can prove are its service are ever signalled; a stranger on the port is
reported, never killed.
"""

from __future__ import annotations

import contextlib
import enum
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import psutil

from . import config, launch, logs, monitor, netcheck, paths, procs
from .config import ServiceSpec
from .sanitize import Sanitizer


class Status(str, enum.Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"  # process alive AND health check passing
    UNHEALTHY = "unhealthy"  # process alive, health check failing
    RESTARTING = "restarting"
    STOPPING = "stopping"
    ERROR = "error"


HEALTH_FAILS_TO_UNHEALTHY = 3
STABLE_AFTER = 60.0  # seconds healthy before earlier crashes stop counting against the limit


@dataclass
class ServiceState:
    spec: ServiceSpec
    status: Status = Status.STOPPED
    wanted: bool = False  # the panel is supposed to keep it up
    pid: int | None = None
    mode: str | None = None
    health_ok: bool | None = None
    health_ms: float | None = None
    health_detail: str = ""
    health_fails: int = 0
    last_health: float = 0.0
    healthy_since: float | None = None
    restarts: int = 0
    last_error: str = ""
    process: monitor.ProcessSample = field(default_factory=monitor.ProcessSample)
    lock: threading.RLock = field(default_factory=threading.RLock)
    sampler: monitor.TreeSampler = field(default_factory=monitor.TreeSampler)
    child: subprocess.Popen | None = None


class Supervisor:
    def __init__(
        self,
        specs: list[ServiceSpec],
        on_event: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self._on_event = on_event or (lambda *_: None)
        self._lock = threading.RLock()
        self._states: dict[str, ServiceState] = {}
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="svc")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.set_specs(specs)

    # -- configuration ---------------------------------------------------------------------
    def set_specs(self, specs: list[ServiceSpec]) -> None:
        """Apply a new configuration. Running services keep running with the settings they were
        started with; the new ones take effect at their next start."""
        if problems := config.validate_all(specs):
            raise config.ConfigError(problems)
        with self._lock:
            old = self._states
            self._states = {}
            for spec in specs:
                state = old.get(spec.name) or ServiceState(spec)
                state.spec = spec
                self._states[spec.name] = state

    def spec(self, name: str) -> ServiceSpec:
        return self._state(name).spec

    def _state(self, name: str) -> ServiceState:
        with self._lock:
            if name not in self._states:
                raise KeyError(name)
            return self._states[name]

    def names(self) -> list[str]:
        with self._lock:
            return config.startup_order([s.spec for s in self._states.values()])

    def _emit(self, name: str, level: str, text: str) -> None:
        self._on_event(name, level, text)

    # -- lifecycle of the supervisor itself --------------------------------------------------
    def start_monitoring(self) -> None:
        if self._thread:
            return
        self.sync()
        self._thread = threading.Thread(target=self._loop, name="supervisor", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        """Stop watching. Services are left running unless the caller stops them first."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self.sync()
            except Exception as exc:  # noqa: BLE001 - the watcher must outlive any one bad poll
                self._emit("panel", "ERROR", f"status sync failed: {exc}")

    # -- status synchronisation --------------------------------------------------------------
    def sync(self) -> None:
        for name in self.names():
            state = self._state(name)
            if state.lock.acquire(blocking=False):
                try:
                    self._sync_one(state)
                finally:
                    state.lock.release()

    def _sync_one(self, state: ServiceState) -> None:
        owned = procs.read_owned(state.spec.name)
        transitional = state.status in (Status.STARTING, Status.RESTARTING, Status.STOPPING)
        if owned is None:
            state.process = state.sampler.sample(None)
            state.pid = state.mode = None
            state.health_ok = state.health_ms = None
            state.healthy_since = None
            if not transitional:
                if state.wanted and state.status in (Status.RUNNING, Status.UNHEALTHY):
                    self._crashed(state)
                elif state.status in (Status.RUNNING, Status.UNHEALTHY):
                    state.status = Status.STOPPED
            return
        info, proc = owned
        state.pid, state.mode = info.pid, info.mode
        state.process = state.sampler.sample(proc)
        if state.status == Status.STOPPED or state.status == Status.ERROR:
            # Found alive without us starting it (earlier panel, Windows service): adopt it.
            state.status = Status.UNHEALTHY
            state.wanted = True
            self._emit(
                state.spec.name, "INFO", f"adopted running {info.mode} instance pid {info.pid}"
            )
        if state.status == Status.STOPPING:
            return
        if time.monotonic() - state.last_health >= state.spec.health_interval:
            self._check_health(state)
        if state.status == Status.STARTING:
            return  # `_launch` decides when startup is over
        if state.health_ok:
            state.status = Status.RUNNING
            state.healthy_since = state.healthy_since or time.monotonic()
        elif state.health_fails >= HEALTH_FAILS_TO_UNHEALTHY or state.status == Status.UNHEALTHY:
            state.status = Status.UNHEALTHY

    def _check_health(self, state: ServiceState) -> None:
        result = netcheck.check_health(state.spec.effective_health_url())
        state.last_health = time.monotonic()
        state.health_ok, state.health_ms, state.health_detail = result.ok, result.ms, result.detail
        state.health_fails = 0 if result.ok else state.health_fails + 1
        if not result.ok:
            state.healthy_since = None

    # -- crash recovery -----------------------------------------------------------------------
    def _crashed(self, state: ServiceState) -> None:
        spec = state.spec
        code = state.child.poll() if state.child else None
        tail = self._startup_tail(spec.name)
        state.last_error = f"process exited unexpectedly (code {code}); {tail}".strip("; ")
        self._emit(spec.name, "ERROR", state.last_error)
        stable = state.healthy_since is not None
        if stable:
            state.restarts = 0
        if not spec.auto_restart or state.restarts >= spec.max_restart_attempts:
            state.status, state.wanted = Status.ERROR, False
            reason = "auto-restart is off" if not spec.auto_restart else "restart limit reached"
            self._emit(spec.name, "ERROR", f"not restarting: {reason}")
            return
        state.restarts += 1
        state.status = Status.RESTARTING
        self._emit(
            spec.name,
            "WARNING",
            f"restart {state.restarts}/{spec.max_restart_attempts} in {spec.restart_delay:g}s",
        )
        self._pool.submit(self._recover, spec.name, state.restarts)

    def _recover(self, name: str, attempt: int) -> None:
        state = self._state(name)
        if self._stop.wait(state.spec.restart_delay):
            return
        with state.lock:
            if not state.wanted and state.status != Status.RESTARTING:
                return
            self._launch(state, restarting=True)

    # -- operations (each runs on a worker thread; the GUI never blocks) ----------------------
    def start(self, name: str) -> None:
        self._pool.submit(self._run_start, [name])

    def stop(self, name: str) -> None:
        self._pool.submit(self._run_stop, [name])

    def restart(self, name: str) -> None:
        self._pool.submit(self._run_restart, [name])

    def start_all(self) -> None:
        self._pool.submit(self._run_start, self.names())

    def stop_all(self) -> None:
        self._pool.submit(self._run_stop, list(reversed(self.names())))

    def restart_all(self) -> None:
        self._pool.submit(self._run_restart, self.names())

    def start_auto(self) -> None:
        wanted = [
            n
            for n in self.names()
            if self._state(n).spec.auto_start and self._state(n).spec.enabled
        ]
        if wanted:
            self._pool.submit(self._run_start, wanted)

    def _run_start(self, names: list[str]) -> None:
        for name in names:
            state = self._state(name)
            with state.lock:
                for dep in self._with_dependencies(name):
                    dep_state = self._state(dep)
                    if dep != name:
                        with dep_state.lock:
                            if not self._launch(dep_state):
                                self._emit(name, "ERROR", f"dependency {dep} did not start")
                                break
                else:
                    self._launch(state)

    def _with_dependencies(self, name: str) -> list[str]:
        order = config.startup_order([s.spec for s in self._states.values()])
        needed: set[str] = set()

        def add(n: str) -> None:
            needed.add(n)
            for d in self._state(n).spec.depends_on:
                add(d)

        add(name)
        return [n for n in order if n in needed]

    def _dependents(self, name: str) -> list[str]:
        """Services that need `name`, outermost first - they must stop before it does."""
        out: list[str] = []
        for n in reversed(self.names()):
            if n != name and name in self._closure(n):
                out.append(n)
        return out

    def _closure(self, name: str) -> set[str]:
        seen: set[str] = set()
        stack = [name]
        while stack:
            for d in self._state(stack.pop()).spec.depends_on:
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def _run_stop(self, names: list[str]) -> None:
        for name in names:
            for dependent in self._dependents(name):
                if dependent not in names:
                    self._halt(self._state(dependent))
            self._halt(self._state(name))

    def _run_restart(self, names: list[str]) -> None:
        for name in reversed(names):
            self._halt(self._state(name), status=Status.RESTARTING)
        for name in names:
            state = self._state(name)
            with state.lock:
                self._launch(state, restarting=True)

    def _halt(self, state: ServiceState, status: Status = Status.STOPPING) -> None:
        spec = state.spec
        with state.lock:
            state.wanted = False
            owned = procs.read_owned(spec.name)
            if owned is None:
                state.status = Status.STOPPED
                return
            info, proc = owned
            if info.mode != "manual":
                state.status = Status.UNHEALTHY
                self._emit(spec.name, "WARNING", "runs as a Windows service: stop it from there")
                return
            state.status = status
            self._emit(spec.name, "INFO", f"stopping pid {info.pid}")
            procs.request_stop(spec.name)
            try:
                proc.wait(timeout=spec.shutdown_timeout)
                self._emit(spec.name, "INFO", "stopped gracefully")
            except (psutil.TimeoutExpired, psutil.Error):
                self._emit(spec.name, "WARNING", "did not stop in time: ending its process tree")
                procs.kill_tree(proc)
            procs.clear_stop(spec.name)
            procs.clear_state(spec.name)
            state.status = Status.STOPPED if status == Status.STOPPING else status
            state.pid = None

    def _launch(self, state: ServiceState, restarting: bool = False) -> bool:
        """Start one service and wait until its API answers. True when it is up."""
        spec = state.spec
        name = spec.name

        def fail(message: str) -> bool:
            state.status, state.wanted, state.last_error = Status.ERROR, False, message
            self._emit(name, "ERROR", message)
            return False

        if not spec.enabled:
            return fail("service is disabled in its configuration")
        if spec.mode == "windows-service":
            return fail("configured for Windows Service mode: start it from the Windows service")
        if (owned := procs.read_owned(name)) is not None:
            state.wanted, state.pid = True, owned[0].pid
            self._emit(name, "INFO", f"already running (pid {owned[0].pid}, {owned[0].mode})")
            return True
        if procs.lock_held(name):
            return fail(
                "another instance holds this service's lock (Windows service or other panel)"
            )
        if not netcheck.port_free(spec.host, spec.port):
            who = netcheck.port_owner(spec.port)
            return fail(
                f"port {spec.port} is already in use"
                + (f" by {who[1]} (pid {who[0]})" if who else "")
                + "; the panel does not stop processes it did not start"
            )
        argv = launch.command_for(spec)
        try:
            env = launch.build_env(spec)
            cwd = launch.working_dir(spec)
        except OSError as exc:
            return fail(f"cannot prepare the environment: {exc}")
        env["CP_MODE"] = "manual"
        state.status = Status.RESTARTING if restarting else Status.STARTING
        state.wanted, state.last_error, state.health_fails = True, "", 0
        self._emit(name, "INFO", f"starting: {' '.join(argv[:1])} ...")
        # Failures before the host has set up its own logging (bad import, missing file) land here.
        early = open(logs.service_log_dir(name) / "launch.log", "wb")  # noqa: SIM115
        try:
            child = subprocess.Popen(  # noqa: S603 - argument list from validated config, no shell
                argv,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=early,
                stderr=subprocess.STDOUT,
                close_fds=True,
                **procs.spawn_flags(),
            )
        except OSError as exc:
            early.close()
            return fail(f"cannot start the process: {exc}")
        early.close()  # the child holds its own copy
        state.child = child
        deadline = time.monotonic() + spec.startup_timeout
        while time.monotonic() < deadline:
            if self._stop.is_set():
                return False
            if (code := child.poll()) is not None:
                tail = self._startup_tail(name)
                return fail(
                    f"exited during startup with code {code}" + (f": {tail}" if tail else "")
                )
            if procs.read_owned(name) is not None:
                self._check_health(state)
                if state.health_ok:
                    state.pid = child.pid
                    state.healthy_since = time.monotonic()
                    state.status = Status.RUNNING
                    self._emit(name, "INFO", f"running and healthy ({state.health_ms:.0f} ms)")
                    return True
            time.sleep(0.5)
        with contextlib.suppress(psutil.Error):
            procs.kill_tree(psutil.Process(child.pid))
        return fail(
            f"no healthy answer from {spec.effective_health_url()} within {spec.startup_timeout:g}s"
        )

    def _startup_tail(self, name: str) -> str:
        """Last line of what the host said while failing to start (scrubbed of credentials)."""
        for file in (logs.STREAMS["startup"], "launch.log"):
            try:
                text = (logs.service_log_dir(name) / file).read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                continue
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if lines:
                return Sanitizer(launch.secret_values_for(name)).clean(lines[-1])[:240]
        return ""

    # -- read side --------------------------------------------------------------------------------
    def snapshot(self) -> list[ServiceState]:
        with self._lock:
            return [self._states[n] for n in self.names()]

    def any_wanted_or_running(self) -> bool:
        return any(s.status not in (Status.STOPPED, Status.ERROR) for s in self.snapshot())

    def wait_for(self, name: str, status: Status, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._state(name).status == status:
                return True
            time.sleep(0.1)
        return False


def stop_everything_blocking(sup: Supervisor) -> None:
    for name in reversed(sup.names()):
        sup._halt(sup._state(name))  # noqa: SLF001 - used by the panel's own exit path


__all__ = ["Status", "Supervisor", "ServiceState", "paths"]
