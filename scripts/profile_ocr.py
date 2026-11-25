#!/usr/bin/env python
"""What the OCR runtime costs, measured over its whole process tree.

    PYTHONPATH=. .venv/bin/python scripts/profile_ocr.py prepare  --docs DIR
    PYTHONPATH=. .venv/bin/python scripts/profile_ocr.py stages   --tessdata DIR
    PYTHONPATH=. .venv/bin/python scripts/profile_ocr.py run      --tessdata DIR --docs DIR \
        [--profile low_resource] [--semantic-dir DIR] [--output result.json]

`run` starts the service the way the unit file does (one `uvicorn app.main:app` process, from this
repository), drives it over real HTTP from this process - which is not part of what is measured -
and samples the *tree*: uvicorn, Tesseract, the PDF worker, whatever else it spawns. A parent's RSS
alone says nothing here, because the memory that matters is mostly in children.

What the numbers are and are not. RSS counts a shared library once per process that maps it, so a
tree total is an upper bound on what the host loses. CPU time is the sum over every process the
tree ever contained, taken from samples, so a process that lives less than one sample can be
missed by a few tens of milliseconds. On macOS none of this is a 1 vCPU / 1 GB machine: no limit
is enforced, only measured. The Linux branch (`/proc`, cgroup v2 `memory.current|peak|events`) is
written for the target host and has NOT been run on one by the author.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import platform
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

API = "/api/v1"
LINUX = sys.platform.startswith("linux")
SAMPLE_SECONDS = 0.04


# --- reading the process tree --------------------------------------------------------------------


def _snapshot() -> dict[int, tuple[int, int, float, int]]:
    """pid -> (ppid, rss_kib, cpu_seconds, threads) for every process on the host."""
    out: dict[int, tuple[int, int, float, int]] = {}
    if LINUX:
        page = os.sysconf("SC_PAGE_SIZE") // 1024
        ticks = os.sysconf("SC_CLK_TCK")
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                stat = Path(entry.path, "stat").read_text().rsplit(")", 1)[1].split()
                rss = int(Path(entry.path, "statm").read_text().split()[1]) * page
                out[int(entry.name)] = (
                    int(stat[1]),
                    rss,
                    (int(stat[11]) + int(stat[12])) / ticks,
                    int(stat[17]),
                )
            except (OSError, IndexError, ValueError):
                continue  # gone while being read

        return out

    text = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,rss=,time="], capture_output=True, text=True, check=False
    ).stdout
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        seconds = 0.0
        for piece in parts[3].split(":"):
            seconds = seconds * 60 + float(piece)
        out[int(parts[0])] = (int(parts[1]), int(parts[2]), seconds, 0)

    return out


def _footprints(pids: list[int]) -> dict[int, int]:
    """macOS: pid -> KiB of `phys_footprint`, which counts the memory the system has compressed.

    `ps rss` is not usable there: an idle process's pages are compressed within seconds and its RSS
    falls to a third of what it holds (measured: 22 -> 12 MiB while the footprint stayed 50 MB).
    """
    args = ["footprint", "-f", "bytes", "--noCategories"]
    for pid in pids:
        args += ["-p", str(pid)]
    text = subprocess.run(args, capture_output=True, text=True, check=False).stdout
    out: dict[int, int] = {}
    for line in text.splitlines():
        if "[" in line and "Footprint:" in line:
            pid = int(line.split("[", 1)[1].split("]", 1)[0])
            out[pid] = int(line.split("Footprint:", 1)[1].split()[0]) // 1024

    return out


def descendants(root: int, snap: dict[int, tuple[int, int, float, int]]) -> list[int]:
    children: dict[int, list[int]] = {}
    for pid, (ppid, *_rest) in snap.items():
        children.setdefault(ppid, []).append(pid)
    found, stack = [], [root]
    while stack:
        pid = stack.pop()
        if pid in snap:
            found.append(pid)
        stack.extend(children.get(pid, []))

    return found


def cgroup_files(pid: int) -> Path | None:
    """The cgroup v2 directory the process lives in, when it has one with memory accounting."""
    if not LINUX:
        return None
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                return path if (path / "memory.current").exists() else None
    except OSError:
        return None

    return None


def folder_bytes(path: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(base, name))

    return total


class Sampler(threading.Thread):
    """Polls the tree of `root`: aggregate RSS, CPU of every process it ever held, scratch bytes."""

    def __init__(self, root: int, scratch: Path | None) -> None:
        super().__init__(daemon=True)
        self.root, self.scratch = root, scratch
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cpu: dict[int, float] = {}
        self.peak_rss = self.peak_children = self.peak_threads = self.peak_scratch = 0
        self.peak_child_rss = 0
        self.rss_now = 0
        self._cgroup = cgroup_files(root)

    def run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            time.sleep(SAMPLE_SECONDS)

    def sample(self) -> None:
        snap = _snapshot()
        pids = descendants(self.root, snap)
        memory = {p: snap[p][1] for p in pids}
        if not LINUX:
            memory.update(_footprints(pids))
        rss = sum(memory.values())
        child_rss = sum(v for p, v in memory.items() if p != self.root)
        with self._lock:
            self.rss_now = rss
            self.peak_rss = max(self.peak_rss, rss)
            self.peak_child_rss = max(self.peak_child_rss, child_rss)
            self.peak_children = max(self.peak_children, len(pids) - 1)
            self.peak_threads = max(self.peak_threads, sum(snap[p][3] for p in pids))
            for p in pids:
                self._cpu[p] = max(self._cpu.get(p, 0.0), snap[p][2])
            if self.scratch is not None:
                self.peak_scratch = max(self.peak_scratch, folder_bytes(self.scratch))

    def stop(self) -> None:
        self._stop.set()

    def mark(self) -> dict:
        with self._lock:
            self.peak_rss = self.rss_now
            self.peak_child_rss = self.peak_children = self.peak_threads = self.peak_scratch = 0

            return {"cpu": dict(self._cpu)}

    def since(self, start: dict) -> dict:
        self.sample()
        with self._lock:
            cpu = sum(v - start["cpu"].get(p, 0.0) for p, v in self._cpu.items())

            return {
                "peak_tree_mem_mib": round(self.peak_rss / 1024, 1),
                "peak_children_mem_mib": round(self.peak_child_rss / 1024, 1),
                "peak_processes": self.peak_children + 1,
                "cpu_seconds": round(cpu, 2),
                "peak_scratch_mib": round(self.peak_scratch / 1048576, 2),
            }

    def cgroup(self) -> dict | None:
        if self._cgroup is None:
            return None
        out = {}
        for name in ("memory.current", "memory.peak", "memory.events"):
            with contextlib.suppress(OSError):
                out[name] = (self._cgroup / name).read_text().strip().replace("\n", " ")

        return out


# --- the service under test ----------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))

        return s.getsockname()[1]


class Service:
    #: What answers 200 once the service can do its work; `profile_face.py` reads another.
    ready_path = f"{API}/ocr/ready"

    def __init__(self, env: dict[str, str]) -> None:
        self.port = free_port()
        self.env = {**os.environ, **env}
        self.process: subprocess.Popen | None = None
        #: The service's own log. A file, not a pipe: nobody reads a pipe here, and a service that
        #: fills one blocks on its next log line - which looks exactly like a stalled service.
        self.log_path = Path(tempfile.mkstemp(prefix="fsa-profile-log-")[1])

    def start(self) -> float:
        started = time.perf_counter()
        log = open(self.log_path, "wb")  # noqa: SIM115 - lives as long as the service
        self.process = subprocess.Popen(
            [
                sys.executable, "-X", "faulthandler", "-m", "uvicorn", "app.main:app",
                "--app-dir", str(ROOT), "--host", "127.0.0.1", "--port", str(self.port),
                "--log-level", "warning",
            ],
            # Not the repository: its `.env` lists every FSA_OCR_* setting explicitly, and an
            # explicit setting beats a profile - a run from here would measure the settings of
            # that file and call them low_resource. A directory with nothing in it reads only
            # the environment this run gives.
            cwd=tempfile.mkdtemp(prefix="fsa-profile-cwd-"),
            env=self.env,
            stdout=log,
            stderr=log,
        )  # fmt: skip
        deadline = time.time() + 90
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"service exited: {self.log_path.read_bytes()[-600:]!r}")
            with contextlib.suppress(OSError):
                if self.get(self.ready_path)[0] == 200:
                    return time.perf_counter() - started
            time.sleep(0.1)

        raise RuntimeError("service did not become ready")

    def get(self, path: str) -> tuple[int, dict, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path)
            r = conn.getresponse()

            return r.status, dict(r.getheaders()), r.read()
        finally:
            conn.close()

    def post(
        self, path: str, file: tuple[str, bytes], fields: dict[str, str], timeout: float = 150
    ) -> tuple[int, dict, bytes]:
        body, ctype = multipart(file, fields)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(
                "POST", path, body=body,
                headers={"Content-Type": ctype, "X-API-Key": "profile-key"},
            )  # fmt: skip
            r = conn.getresponse()

            return r.status, dict(r.getheaders()), r.read()
        finally:
            conn.close()

    def dump_and_stop(self) -> None:
        """SIGABRT with faulthandler on: the stack of every thread goes to the log, then it dies."""
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGABRT)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def multipart(file: tuple[str, bytes], fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            ).encode()
        )
    filename, data = file
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n".encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())

    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


# --- documents -----------------------------------------------------------------------------------

INVOICE = [
    "Nomor Faktur : INV/2026/0417",
    "Tanggal : 14 Maret 2026",
    "Penerima : PT Sumber Makmur Sentosa",
    "Alamat : Jl. Merdeka No. 12, Bandung",
    "Total : Rp 1.250.000,00",
    "Keterangan : pembayaran termin kedua",
]


def prepare(directory: Path) -> None:
    """Writes the benchmark documents. Runs in its own process so the service's tree is clean."""
    import field_corpus
    import field_corpus_independent

    from tests import ocr_samples as samples

    directory.mkdir(parents=True, exist_ok=True)

    def write(name: str, data: bytes) -> None:
        (directory / name).write_bytes(data)

    def schema_of(case) -> str:
        return json.dumps(case.schema)

    dev = [c for c in field_corpus.build_all() if c.split == "dev"]
    simple = next(c for c in dev if c.fmt == "png")
    write("png_single.png", field_corpus.render(simple)[0])
    write("fields_simple.png", field_corpus.render(simple)[0])
    write("fields_simple.schema.json", schema_of(simple).encode())

    native = next(c for c in dev if c.fmt == "native_pdf")
    write("pdf_native.pdf", field_corpus.render(native)[0])
    write("pdf_native.schema.json", schema_of(native).encode())

    page = samples.render_text(INVOICE, size=(1700, 2200))
    write("pdf_scan_1.pdf", samples.scanned_pdf(page))
    write("pdf_scan_5.pdf", samples.scanned_pdf(*[page] * 5))
    # about 11 megapixels: the largest picture the low resource profile accepts
    big = samples.render_text(INVOICE, size=(4000, 2750), font_px=90)
    write("png_big.png", samples.png(big))

    independent = field_corpus_independent.build_all()
    for label, pick in (
        ("nested", lambda c: c.id.startswith("independent-01")),
        ("table", lambda c: c.id.startswith("independent-27")),
        ("glyph", lambda c: c.id.startswith("independent-21")),
    ):
        case = next(c for c in independent if pick(c))
        data, ext = field_corpus.render(case)
        write(f"fields_{label}.{ext}", data)
        write(f"fields_{label}.schema.json", schema_of(case).encode())
        (directory / f"fields_{label}.options.json").write_text(json.dumps(case.options))


# --- stages of memory ----------------------------------------------------------------------------

STAGES = [
    ("interpreter alone", "pass"),
    ("numpy, Pillow, OpenCV", "import numpy, cv2; from PIL import Image"),
    ("import app.main", "import app.main"),
    ("create_app()", "import app.main; app.main.create_app()"),
    (
        "TestClient start-up (lifespan)",
        "import app.main; from fastapi.testclient import TestClient;"
        " c = TestClient(app.main.create_app()); c.__enter__()",
    ),
    (
        "+ tokenizer and ONNX Runtime imported",
        "import app.main, onnxruntime, tokenizers; app.main.create_app()",
    ),
]


def stages(tessdata: str, semantic_dir: str | None) -> list[dict]:
    env = {
        **os.environ,
        "FSA_RUNTIME_ROLE": "ocr",
        "FSA_OCR_ENABLED": "true",
        "FSA_OCR_TESSDATA_DIR": tessdata,
        "FSA_API_KEYS": "profile:profile-key",
        "PYTHONPATH": str(ROOT),
    }
    out = []
    for name, code in STAGES:
        wrapper = (
            f"{code}\nimport resource, subprocess, os, sys\n"
            "rss = subprocess.run(['ps','-o','rss=','-p',str(os.getpid())],"
            "capture_output=True,text=True).stdout\n"
            "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
            "peak = peak / (1048576 if sys.platform=='darwin' else 1024)\n"
            "print(int(rss), int(peak))"
        )
        done = subprocess.run(
            [sys.executable, "-c", wrapper], capture_output=True, text=True, env=env, cwd=ROOT
        )
        try:
            rss, peak = done.stdout.split()[-2:]
            out.append({"stage": name, "rss_mib": round(int(rss) / 1024, 1), "peak_mib": int(peak)})
        except ValueError:
            out.append({"stage": name, "error": done.stderr[-200:]})

    return out


# --- the run -------------------------------------------------------------------------------------


def summarise(values: list[float]) -> dict:
    ordered = sorted(values)

    return {
        "n": len(values),
        "p50_s": round(statistics.median(values), 2),
        "p95_s": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2),
        "max_s": round(ordered[-1], 2),
    }


def orphans() -> int:
    """Tesseract or PDF-worker processes that outlived the service that spawned them."""
    text = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,comm="], capture_output=True, text=True
    ).stdout
    count = 0
    for line in text.splitlines():
        parts = line.split(None, 2)
        if (
            len(parts) == 3
            and parts[1] == "1"
            and ("tesseract" in parts[2] or "pdf_worker" in parts[2])
        ):
            count += 1

    return count


def main_run(args: argparse.Namespace) -> dict:
    docs = Path(args.docs)
    scratch = Path(tempfile.mkdtemp(prefix="fsa-profile-"))
    work = scratch / "ocr-temp"
    work.mkdir()
    env = {
        "FSA_RUNTIME_ROLE": "ocr",
        "FSA_OCR_ENABLED": "true",
        "FSA_OCR_TESSDATA_DIR": args.tessdata,
        "FSA_API_KEYS": "profile:profile-key",
        "FSA_RATE_LIMIT_PER_MINUTE": "0",
        "FSA_OCR_TEMP_DIR": str(work),
    }
    if args.profile:
        env["FSA_OCR_PROFILE"] = args.profile
    if args.semantic_dir:
        env.update(FSA_OCR_SEMANTIC_ENABLED="true", FSA_OCR_SEMANTIC_MODEL_DIR=args.semantic_dir)
    env.update(dict(item.split("=", 1) for item in args.env or []))

    service = Service(env)
    report: dict = {
        "host": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "limits_enforced": "none (measured only)" if not LINUX else "see cgroup",
        },
        "memory_metric": "RSS (/proc)" if LINUX else "phys_footprint (macOS footprint)",
        "profile": args.profile or "default",
        "semantic": bool(args.semantic_dir),
        "scenarios": {},
    }
    startup = service.start()
    sampler = Sampler(service.process.pid, work)
    sampler.start()
    time.sleep(3)
    sampler.sample()
    report["cold_start_s"] = round(startup, 2)
    report["idle_tree_mem_mib"] = round(sampler.rss_now / 1024, 1)
    report["idle_processes"] = len(descendants(service.process.pid, _snapshot()))

    def read(name: str) -> bytes:
        return (docs / name).read_bytes()

    def raw(file: str, pages: str = "") -> tuple:
        return (f"{API}/ocr/extract", (file, read(file)), {"detail": "page"})

    def fields(label: str, ext: str) -> tuple:
        options = docs / f"fields_{label}.options.json"
        return (
            f"{API}/ocr/extract-fields",
            (f"{label}.{ext}", read(f"fields_{label}.{ext}")),
            {
                "schema": (docs / f"fields_{label}.schema.json").read_text(),
                "options": options.read_text() if options.exists() else "{}",
            },
        )

    table_ext = next(p.suffix[1:] for p in docs.glob("fields_table.*") if p.suffix != ".json")
    nested_ext = next(p.suffix[1:] for p in docs.glob("fields_nested.*") if p.suffix != ".json")
    glyph_ext = next(p.suffix[1:] for p in docs.glob("fields_glyph.*") if p.suffix != ".json")
    simple = (
        f"{API}/ocr/extract-fields",
        ("simple.png", read("fields_simple.png")),
        {"schema": (docs / "fields_simple.schema.json").read_text()},
    )
    jobs = {
        "png_single": raw("png_single.png"),
        "png_big_11mp": raw("png_big.png"),
        "pdf_native": raw("pdf_native.pdf"),
        "pdf_scan_1page": raw("pdf_scan_1.pdf"),
        "pdf_scan_5pages": raw("pdf_scan_5.pdf"),
        "fields_simple": simple,
        "fields_nested": fields("nested", nested_ext),
        "fields_table": fields("table", table_ext),
        "fields_glyph": fields("glyph", glyph_ext),
    }

    def one(job: tuple) -> tuple[int, float, dict]:
        started = time.perf_counter()
        status, headers, body = service.post(*job)

        return status, time.perf_counter() - started, headers

    for name, job in jobs.items():
        start = sampler.mark()
        runs = [one(job) for _ in range(args.repeat)]
        if any(r[0] == 503 for r in runs):
            # One request at a time, so nothing else holds the slot: a 503 here is a stall. Take
            # the stacks of every thread of the service, and its log, before anything moves on.
            service.dump_and_stop()
            report["stall"] = {"scenario": name, "statuses": [r[0] for r in runs]}
            report["stall_log_tail"] = service.log_path.read_text(errors="replace")[-6000:]
            print(f"STALL in {name}: {[r[0] for r in runs]} - stacks in the report")
            sampler.stop()
            return report
        time.sleep(1.2)
        entry = sampler.since(start)
        entry.update(
            statuses=sorted({r[0] for r in runs}),
            latency=summarise([r[1] for r in runs]),
            orphans_after=orphans(),
            scratch_left_files=sum(len(f) for _, _, f in os.walk(work)),
        )
        report["scenarios"][name] = entry
        print(
            f"{name:18s} {entry['statuses']} {entry['latency']['p50_s']:>6.2f}s "
            f"peak {entry['peak_tree_mem_mib']:>6.1f} MiB cpu {entry['cpu_seconds']:>5.2f}s"
        )

    # three at once, then the queue pushed past what it holds
    for name, count in (("three_simultaneous", 3), ("queue_saturation_x10", 10)):
        start = sampler.mark()
        results: list = []

        def fire(bucket: list) -> None:
            bucket.append(one(jobs["pdf_scan_1page"]))

        threads = [threading.Thread(target=fire, args=(results,)) for _ in range(count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        time.sleep(1.2)
        entry = sampler.since(start)
        entry["statuses"] = {
            s: sum(1 for r in results if r[0] == s) for s in sorted({r[0] for r in results})
        }
        refused = [r for r in results if r[0] == 503]
        entry["retry_after_on_503"] = (
            all("retry-after" in {k.lower() for k in r[2]} for r in refused) if refused else None
        )
        entry["latency"] = summarise([r[1] for r in results])
        entry["orphans_after"] = orphans()
        report["scenarios"][name] = entry
        print(f"{name:18s} {entry['statuses']} peak {entry['peak_tree_mem_mib']} MiB")

    # a client that hangs up mid-request
    start = sampler.mark()
    body, ctype = multipart(("scan.pdf", read("pdf_scan_5.pdf")), {"detail": "page"})
    sock = socket.create_connection(("127.0.0.1", service.port))
    head = (f"POST {API}/ocr/extract HTTP/1.1\r\nHost: x\r\nX-API-Key: profile-key\r\n"
            f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n\r\n").encode()  # fmt: skip
    sock.sendall(head + body)
    time.sleep(0.8)
    sock.close()
    time.sleep(8)
    entry = sampler.since(start)
    entry.update(
        children_left=len(descendants(service.process.pid, _snapshot())) - 1,
        orphans_after=orphans(),
        scratch_left_files=sum(len(f) for _, _, f in os.walk(work)),
    )
    report["scenarios"]["client_disconnect"] = entry
    print(f"{'client_disconnect':18s} children_left={entry['children_left']}")

    # many in a row: does the tree grow?
    series = []
    for i in range(args.sequential):
        one(jobs["pdf_scan_1page"] if i % 2 else jobs["fields_simple"])
        if (i + 1) % 5 == 0:
            time.sleep(0.5)
            sampler.sample()
            series.append(round(sampler.rss_now / 1024, 1))
    report["sequential"] = {
        "requests": args.sequential,
        "tree_mem_mib_every_5": series,
        "growth_first_to_last_mib": round(series[-1] - series[0], 1) if len(series) > 1 else None,
    }
    report["final_orphans"] = orphans()
    report["cgroup"] = sampler.cgroup()
    sampler.stop()
    service.stop()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--docs", required=True)
    s = sub.add_parser("stages")
    s.add_argument("--tessdata", required=True)
    s.add_argument("--semantic-dir")
    r = sub.add_parser("run")
    r.add_argument("--tessdata", required=True)
    r.add_argument("--docs", required=True)
    r.add_argument("--profile")
    r.add_argument("--semantic-dir")
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--sequential", type=int, default=40)
    r.add_argument("--env", action="append", help="KEY=VALUE for the service")
    r.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(Path(args.docs))
        return
    if args.command == "stages":
        print(json.dumps(stages(args.tessdata, args.semantic_dir), indent=1))
        return
    report = main_run(args)
    print(json.dumps({k: v for k, v in report.items() if k != "scenarios"}, indent=1))
    if args.output:
        args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
