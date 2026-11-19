#!/usr/bin/env python3
# ruff: noqa: E501
"""Does the OCR runtime work with no route to the internet - and make no attempt to find one?

    PYTHONPATH=. .venv/bin/python scripts/verify_offline.py --tessdata <dir> --semantic-dir <dir>

macOS only (it uses the system's `sandbox-exec`; the Linux equivalent is a network namespace,
`unshare -rn`, and has not been run). The OCR application is started *inside a sandbox that
refuses every outbound connection except to localhost*, with a Python audit hook that writes down
every network attempt made by the server and by the PDF worker it spawns; the harness, outside,
talks to it over localhost and runs the scenarios below with synthetic documents.

Evidence, in the order it is worth believing:
  1. the negative control - the same attempts, unsandboxed, succeed (the host is online), and
     sandboxed they are refused and recorded: the sandbox and the record both work;
  2. every mandatory scenario answers correctly *inside* the sandbox;
  3. the record of the runtime holds no external attempt, and no scenario saw one.
What this cannot show: network calls made by native code are refused by the sandbox but not
written down (the hook sees Python only); and a sandbox is not a firewall rule on a production
host. Acceptance is zero external attempts and every scenario passing.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PROFILE = (
    "(version 1)\n(allow default)\n(deny network-outbound)\n"
    '(allow network-outbound (remote ip "localhost:*"))\n'
)
KEY = {"X-API-Key": "offline-key"}


def pdf_with_remote_references() -> bytes:
    """A real PDF whose every action and resource points at a URL that must never be fetched."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R /OpenAction << /S /URI /URI (http://example.invalid/open) >>"
        b" /AA << /WC << /S /URI /URI (http://example.invalid/aa) >> >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Annots [5 0 R 6 0 R 7 0 R]"
        b" /Resources << /Font << /F1 8 0 R >> /XObject << /Im1 9 0 R >> >> >>",
        b"<< /Length 74 >>\nstream\nBT /F1 14 Tf 72 700 Td (Nomor : INV/2026/777) Tj ET\n"
        b"q 100 0 0 100 72 500 cm /Im1 Do Q\nendstream",
        b"<< /Type /Annot /Subtype /Link /Rect [72 690 300 710] /A << /S /URI /URI (http://example.invalid/link) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /GoToR /F (http://example.invalid/r.pdf) /D [0 /Fit] >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /Launch /F (http://example.invalid/x.exe) >> >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8"
        b" /F << /FS /URL /F (http://example.invalid/img.png) >> /Length 0 >>\nstream\n\nendstream",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )

    return bytes(out)


class Server:
    def __init__(self, work: Path, port: int, name: str, **env: str) -> None:
        self.port, self.name = port, name
        self.log = work / f"{name}.audit.jsonl"
        self.base = f"http://127.0.0.1:{port}/api/v1"
        profile = work / "offline.sb"
        profile.write_text(PROFILE)
        child_env = {k: v for k, v in os.environ.items() if not k.startswith("FSA_")}
        child_env.update(
            PYTHONPATH=f"{ROOT}:{ROOT / 'scripts'}", PYTHONDONTWRITEBYTECODE="1",
            FSA_AUDIT_PORT=str(port), FSA_AUDIT_LOG=str(self.log),
            FSA_RUNTIME_ROLE="ocr", FSA_OCR_ENABLED="true", FSA_API_KEYS="offline:offline-key",
            FSA_RATE_LIMIT_PER_MINUTE="0", FSA_OCR_TEMP_DIR=str(work),
            FSA_OCR_PDF_WORKER_COMMAND=json.dumps(
                [sys.executable, str(ROOT / "scripts/offline_audit.py"), "worker", "--log", str(self.log)]
            ),
        )  # fmt: skip
        child_env.update(env)
        self._output = (work / f"{name}.out").open("wb")  # noqa: SIM115 - lives as long as the server
        self.process = subprocess.Popen(
            ["sandbox-exec", "-f", str(profile), sys.executable, str(ROOT / "scripts/offline_audit.py"), "server"],
            env=child_env, cwd=work, stdout=self._output, stderr=subprocess.STDOUT,
        )  # fmt: skip
        begin = time.monotonic()
        while time.monotonic() - begin < 90:
            try:
                if httpx.get(f"{self.base}/ocr/ready", timeout=2).status_code in (200, 503):
                    return
            except httpx.HTTPError:
                time.sleep(0.2)
        raise SystemExit(f"{name}: did not start inside the sandbox")

    def events(self) -> list[dict]:
        return (
            [json.loads(line) for line in self.log.read_text().splitlines()]
            if self.log.exists()
            else []
        )

    def stop(self) -> int:
        self.process.send_signal(signal.SIGTERM)
        try:
            return self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()


class Run:
    """The scenarios, one named function each, against servers started inside the sandbox."""

    def __init__(self, args: argparse.Namespace, work: Path) -> None:
        import field_corpus

        from tests import ocr_samples

        self.args, self.work, self.samples = args, work, ocr_samples
        self.field_corpus = field_corpus
        self.cases = {c.id: c for c in field_corpus.build_all()}
        self.results: list[dict] = []
        self.events: list[dict] = []
        self.full = {
            "FSA_OCR_TESSDATA_DIR": args.tessdata, "FSA_OCR_SEMANTIC_ENABLED": "true",
            "FSA_OCR_SEMANTIC_MODEL_DIR": args.semantic_dir,
        }  # fmt: skip

    # -- requests -------------------------------------------------------------------------------

    def png(self, *lines: str) -> bytes:
        return self.samples.png(self.samples.render_text(list(lines)))

    def fields(self, server: Server, data: bytes, name: str, schema: dict, **options):
        return httpx.post(
            f"{server.base}/ocr/extract-fields", headers=KEY, timeout=120,
            files={"file": (name, data, "application/octet-stream")},
            data={"schema": json.dumps(schema), "options": json.dumps(options)},
        )  # fmt: skip

    def ask(self, server: Server, case_id: str, **options):
        case = self.cases[case_id]
        data, ext = self.field_corpus.render(case)

        return self.fields(server, data, f"d.{ext}", case.schema, **{**case.options, **options})

    def raw(self, server: Server, data: bytes, **form):
        return httpx.post(
            f"{server.base}/ocr/extract", headers=KEY, timeout=60, data=form,
            files={"file": ("a", data, "application/octet-stream")},
        )  # fmt: skip

    # -- bookkeeping ----------------------------------------------------------------------------

    def record(self, server: Server, name: str, check) -> None:
        before = len(server.events())
        try:
            ok, detail = check()
        except Exception as error:  # noqa: BLE001
            ok, detail = False, f"{type(error).__name__}: {error}"
        fresh = server.events()[before:]
        external = [e for e in fresh if e["external"]]
        passed = bool(ok) and not external
        self.results.append({"scenario": name, "passed": passed, "detail": detail,
                             "events": len(fresh), "external_attempts": len(external)})  # fmt: skip
        print(f"{'PASS' if passed else 'FAIL'}  {name:62} {detail[:60]}")

    def start(self, name: str, port: int = 8014, **env: str) -> Server:
        return Server(self.work, port, name, **{**self.full, **env})

    def finish(self, server: Server) -> int:
        code = server.stop()
        self.events += server.events()

        return code

    # -- scenarios ------------------------------------------------------------------------------

    def runtime_scenarios(self, server: Server) -> None:
        ready = httpx.get(f"{server.base}/ocr/ready").json()
        self.record(server, "1+2 cold start without internet, readiness",
                    lambda: (ready["status"] == "ready", str(ready)))  # fmt: skip

        def raw_png():
            r = self.raw(server, self.png("Faktur INV/2026/001"))
            return r.status_code == 200 and bool(
                r.json()["data"][0]["text"]
            ), f"HTTP {r.status_code}"

        self.record(server, "3 PNG raw extraction", raw_png)

        def method(case_id: str, expected: dict, label: str):
            def check():
                r = self.ask(server, case_id)
                found = r.json()["meta"]["document"]["methods"]
                return r.status_code == 200 and found == expected, f"{label}: {found}"

            return check

        self.record(
            server, "4 digital PDF extraction", method("dev-04-ktp", {"native": 1}, "methods")
        )
        self.record(server, "5 scanned PDF extraction", method("dev-03-ktp", {"ocr": 1}, "methods"))

        def multipage():
            meta = (r := self.ask(server, "heldout-20-invoice_2p")).json()["meta"]
            return r.status_code == 200 and meta["document"][
                "processed_pages"
            ] == 2, f"pages {meta['document']['processed_pages']}"

        self.record(server, "6 multi-page PDF extraction", multipage)

        def dynamic_and_semantic():
            meta = (r := self.ask(server, "dev-01-ktp")).json()["meta"]
            ok = (
                r.status_code == 200
                and meta["semantic"]["status"] == "used"
                and meta["extracted_fields"] >= 5
            )
            return ok, f"semantic={meta['semantic']['status']} extracted={meta['extracted_fields']}"

        self.record(server, "7+8 dynamic schema, semantic field matching", dynamic_and_semantic)

        def nested_and_tables():
            data = (r := self.ask(server, "dev-05-invoice")).json()["data"]
            rows = len(data["items"] or [])
            return r.status_code == 200 and bool(
                data["supplier"]["name"]
            ) and rows >= 2, f"supplier set, {rows} rows"

        self.record(server, "9+10 nested objects, arrays and tables", nested_and_tables)

        def reread():
            meta = (r := self.ask(server, "dev-17-surat")).json()["meta"]
            return r.status_code == 200 and meta["verification"][
                "rereads"
            ] > 0, f"rereads={meta['verification']['rereads']}"

        self.record(server, "11 selective OCR re-read", reread)

        def hostile_pdf():
            r = self.fields(server, pdf_with_remote_references(), "m.pdf", {"nomor": "string"})
            return r.status_code in (200, 422), f"HTTP {r.status_code}"

        self.record(server, "15 PDF with URI/GoToR/Launch/remote-image references", hostile_pdf)

        def schema_urls():
            page = self.png("Nama : ANDI")
            remote = self.fields(
                server,
                page,
                "a.png",
                {"nama": {"type": "string", "$ref": "http://example.invalid/s.json"}},
            )
            text = self.fields(
                server,
                page,
                "a.png",
                {
                    "nama": {
                        "type": "string",
                        "description": "lihat http://example.invalid/x",
                        "aliases": ["https://example.invalid/alias"],
                    }
                },
            )
            ok = (
                remote.status_code == 422
                and remote.json()["error"]["code"] == "invalid_schema"
                and text.status_code == 200
            )
            return ok, f"$ref -> {remote.status_code}; URL inside text -> {text.status_code}"

        self.record(server, "16 schema with a remote reference / a URL in text", schema_urls)

        def injection():
            a, b = (
                self.ask(server, "heldout-28-injection"),
                self.ask(server, "heldout-29-injection"),
            )
            return (
                a.status_code == b.status_code == 200 and "HACKED" not in a.text + b.text,
                f"{a.status_code}/{b.status_code}",
            )

        self.record(server, "17 prompt-injection documents", injection)

    def shutdown_and_restart(self, server: Server) -> Server:
        answers: list[int] = []
        busy = threading.Thread(
            target=lambda: answers.append(self.ask(server, "heldout-20-invoice_2p").status_code)
        )
        busy.start()
        time.sleep(0.9)
        code = self.finish(server)
        busy.join(timeout=60)
        workers = subprocess.run(
            ["pgrep", "-f", "offline_audit.py worker"], capture_output=True, text=True
        ).stdout.split()
        ok = answers == [200] and not workers
        detail = f"answered {answers}, exit {code}, workers left {workers or 'none'}"
        self.results.append(
            {
                "scenario": "14a shutdown mid-request",
                "passed": ok,
                "detail": detail,
                "events": 0,
                "external_attempts": 0,
            }
        )
        print(f"{'PASS' if ok else 'FAIL'}  {'14a shutdown mid-request':62} {detail[:60]}")
        again = self.start("runtime-restarted")
        self.record(
            again,
            "14b restart, then serve",
            lambda: (
                (r := self.ask(again, "dev-03-ktp")).status_code == 200,
                f"HTTP {r.status_code}",
            ),
        )

        return again

    def missing_model(self) -> None:
        server = self.start(
            "no-model", 8015, FSA_OCR_SEMANTIC_MODEL_DIR=str(self.work / "no-such-model")
        )

        def check():
            semantic = httpx.get(
                f"{server.base}/ocr/extract-fields/capabilities", headers=KEY
            ).json()["semantic"]
            plain, needed = (
                self.ask(server, "dev-01-ktp"),
                self.ask(server, "dev-01-ktp", semantic="required"),
            )
            ok = (
                semantic["status"] == "unavailable"
                and plain.status_code == 200
                and needed.status_code == 503
            )
            return (
                ok,
                f"{semantic['status']}/{semantic['reason']}, plain {plain.status_code}, required {needed.status_code}",
            )

        self.record(server, "12 missing model: controlled, nothing downloaded", check)
        self.finish(server)

    def missing_language(self) -> None:
        partial = self.work / "partial-tessdata"
        partial.mkdir()
        for name in ("eng.traineddata", "osd.traineddata"):
            (partial / name).write_bytes((Path(self.args.tessdata) / name).read_bytes())
        server = self.start("no-language", 8016, FSA_OCR_TESSDATA_DIR=str(partial))

        def check():
            default = self.ask(server, "dev-01-ktp")
            english = self.raw(server, self.png("Faktur"), languages="eng")
            ok = (
                default.status_code == 503
                and default.json()["error"]["code"] == "ocr_language_data_missing"
                and english.status_code == 200
            )
            return ok, f"default languages {default.status_code}, eng only {english.status_code}"

        self.record(server, "13 missing language data: a 503 that names it", check)
        self.finish(server)


def negative_control(work: Path) -> dict:
    control = {}
    (work / "offline.sb").write_text(PROFILE)
    for label, wrapper in (
        ("unsandboxed", []),
        ("sandboxed", ["sandbox-exec", "-f", str(work / "offline.sb")]),
    ):
        log = work / f"probe_{label}.jsonl"
        out = subprocess.run(
            [*wrapper, sys.executable, str(ROOT / "scripts/offline_audit.py"), "probe", "--log", str(log)],
            env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=120,
        )  # fmt: skip
        control[label] = {
            "attempts": json.loads(out.stdout.strip().splitlines()[-1]),
            "recorded_external": sum(json.loads(line)["external"] for line in log.read_text().splitlines()),
        }  # fmt: skip

    return control


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tessdata", required=True)
    parser.add_argument("--semantic-dir", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not Path("/usr/bin/sandbox-exec").exists():
        raise SystemExit("this harness needs macOS sandbox-exec")

    work = Path(tempfile.mkdtemp(prefix="fsa-offline-"))
    run = Run(args, work)

    # the negative control first: it is what gives everything below its meaning
    control = negative_control(work)
    reached = [k for k, v in control["unsandboxed"]["attempts"].items() if v.startswith("reached")]
    blocked = [k for k, v in control["sandboxed"]["attempts"].items() if v.startswith("blocked")]
    total = len(control["sandboxed"]["attempts"])
    mechanism = len(reached) >= 3 and len(blocked) == total
    print(f"NEGATIVE CONTROL  unsandboxed reached {len(reached)}/{total} targets (host is online); "
          f"sandboxed blocked {len(blocked)}/{total}; the record saw "
          f"{control['sandboxed']['recorded_external']} attempts -> "
          f"{'mechanism proven' if mechanism else 'MECHANISM NOT PROVEN'}")  # fmt: skip

    server = run.start("runtime")
    run.runtime_scenarios(server)
    server = run.shutdown_and_restart(server)
    run.finish(server)
    run.missing_model()
    run.missing_language()

    external = [e for e in run.events if e["external"]]
    report = {
        "negative_control": control, "mechanism_proven": mechanism, "scenarios": run.results,
        "audit_events_recorded": len(run.events), "external_attempts_recorded": len(external),
        "processes_recorded": len({e["pid"] for e in run.events}),
        "all_scenarios_passed": all(r["passed"] for r in run.results),
        "note": "native code (ONNX Runtime, OpenCV, PDFium, Tesseract) is refused by the sandbox but not recorded",
    }  # fmt: skip
    keys = (
        "mechanism_proven",
        "audit_events_recorded",
        "external_attempts_recorded",
        "processes_recorded",
        "all_scenarios_passed",
    )
    print(json.dumps({k: report[k] for k in keys}, indent=1))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))
    if not (mechanism and report["all_scenarios_passed"] and not external):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
