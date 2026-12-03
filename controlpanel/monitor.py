"""Resource sampling: the machine, one process tree, and (optionally) NVIDIA GPUs.

GPU support is strictly optional: `pynvml` is imported on first use and any failure - no library,
no driver, no device - leaves `GpuProbe.available` False and the panel simply hides the section.
"""

from __future__ import annotations

import contextlib
import shutil
import time
from dataclasses import dataclass, field

import psutil

from . import paths


@dataclass
class SystemSample:
    cpu_percent: float = 0.0
    ram_percent: float = 0.0
    ram_used: int = 0
    ram_total: int = 0
    disk_percent: float = 0.0
    disk_free: int = 0
    disk_total: int = 0
    net_down_bps: float = 0.0
    net_up_bps: float = 0.0


@dataclass
class GpuSample:
    index: int
    name: str
    util_percent: float
    mem_used: int
    mem_total: int
    temperature_c: float | None
    power_w: float | None


@dataclass
class ProcessSample:
    pid: int | None = None
    cpu_percent: float = 0.0
    rss: int = 0
    threads: int = 0
    processes: int = 0
    uptime: float = 0.0


class SystemMonitor:
    def __init__(self) -> None:
        self._last_net = psutil.net_io_counters()
        self._last_time = time.monotonic()
        psutil.cpu_percent(None)  # prime: the first call has no interval to measure

    def sample(self) -> SystemSample:
        now = time.monotonic()
        net = psutil.net_io_counters()
        span = max(now - self._last_time, 1e-6)
        down = (net.bytes_recv - self._last_net.bytes_recv) / span
        up = (net.bytes_sent - self._last_net.bytes_sent) / span
        self._last_net, self._last_time = net, now
        mem = psutil.virtual_memory()
        target = paths.home() if paths.home().exists() else paths.home().anchor or "/"
        disk = shutil.disk_usage(target)
        return SystemSample(
            cpu_percent=psutil.cpu_percent(None),
            ram_percent=mem.percent,
            ram_used=mem.used,
            ram_total=mem.total,
            disk_percent=disk.used / disk.total * 100 if disk.total else 0.0,
            disk_free=disk.free,
            disk_total=disk.total,
            net_down_bps=max(down, 0.0),
            net_up_bps=max(up, 0.0),
        )


class TreeSampler:
    """CPU/RSS of a process and its children. Keeps `Process` objects between calls because
    psutil measures CPU as the change since the previous call on the same object."""

    def __init__(self) -> None:
        self._known: dict[int, psutil.Process] = {}

    def sample(self, root: psutil.Process | None) -> ProcessSample:
        if root is None:
            self._known.clear()
            return ProcessSample()
        try:
            members = [root, *root.children(recursive=True)]
        except psutil.Error:
            return ProcessSample()
        live: dict[int, psutil.Process] = {}
        cpu = rss = threads = 0.0
        for member in members:
            proc = self._known.get(member.pid) or member
            live[member.pid] = proc
            with contextlib.suppress(psutil.Error):
                cpu += proc.cpu_percent(None)
                rss += proc.memory_info().rss
                threads += proc.num_threads()
        self._known = live
        with contextlib.suppress(psutil.Error):
            return ProcessSample(
                pid=root.pid,
                cpu_percent=cpu / (psutil.cpu_count() or 1),  # share of the whole machine
                rss=int(rss),
                threads=int(threads),
                processes=len(members),
                uptime=max(time.time() - root.create_time(), 0.0),
            )
        return ProcessSample()


@dataclass
class GpuProbe:
    available: bool = False
    reason: str = "not initialised"
    _nvml: object | None = field(default=None, repr=False)

    def init(self) -> GpuProbe:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml, self.available, self.reason = pynvml, True, ""
        except Exception as exc:  # noqa: BLE001 - missing library, driver or device alike
            self.available, self.reason = False, f"{type(exc).__name__}: {exc}"[:200]
        return self

    def samples(self) -> list[GpuSample]:
        if not self.available or self._nvml is None:
            return []
        n = self._nvml
        out: list[GpuSample] = []
        try:
            for i in range(n.nvmlDeviceGetCount()):
                h = n.nvmlDeviceGetHandleByIndex(i)
                name = n.nvmlDeviceGetName(h)
                mem = n.nvmlDeviceGetMemoryInfo(h)
                temp = power = None
                with contextlib.suppress(Exception):
                    temp = float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU))
                with contextlib.suppress(Exception):
                    power = n.nvmlDeviceGetPowerUsage(h) / 1000.0
                out.append(
                    GpuSample(
                        i,
                        name.decode() if isinstance(name, bytes) else str(name),
                        float(n.nvmlDeviceGetUtilizationRates(h).gpu),
                        int(mem.used),
                        int(mem.total),
                        temp,
                        power,
                    )
                )
        except Exception:  # noqa: BLE001 - a GPU that vanishes mid-run must not break the panel
            return out
        return out


def human_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def human_duration(seconds: float) -> str:
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
