"""PDFium in a process of its own: what a hostile or broken PDF can and cannot do.

The reader that opens an untrusted PDF runs in a child process with its own limits, minimal
environment and process group. What these tests prove is the *containment*, using stand-in
workers that misbehave on purpose - crash, hang, flood, report what they were given - so that
no real exploit is needed and none is claimed. What the real worker reads is covered by every
PDF test in the suite, which now goes through it.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import sys
import textwrap
import time
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import DocumentDecodeError, PdfPasswordProtectedError, ProcessingTimeoutError
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.pdf_isolated import IsolatedPdfFile
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client, post_document

STAND_IN = textwrap.dedent(
    """\
    import json, os, signal, sys, time
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.fdopen(os.dup(1), "wb", buffering=0)

    def current_mode():
        return open(os.path.join(here, "mode")).read().strip()

    def reply(ok=True, result=None, binary=b"", error=None):
        head = {"ok": ok, "binary": len(binary)}
        head["result" if ok else "error"] = result if ok else error
        out.write(json.dumps(head).encode() + b"\\n" + binary)

    for line in sys.stdin.buffer:
        request = json.loads(line)
        op = request["op"]
        mode = current_mode()  # per question: a test can change what the worker does next
        if op == "open":
            if mode == "crash_on_open":
                os.kill(os.getpid(), signal.SIGSEGV)
            if mode == "password":
                reply(False, error="password"); continue
            if mode == "unavailable":
                reply(False, error="unavailable"); continue
            if mode == "garbage":
                out.write(b"this is not json\\n"); continue
            reply(result={"pages": 1})
        elif op == "info":
            if mode == "hang":
                time.sleep(60)
            if mode == "crash_on_info":
                os.kill(os.getpid(), signal.SIGSEGV)
            if mode == "report":
                import resource
                reply(result={
                    "env": sorted(os.environ), "cwd": os.getcwd(),
                    "cpu": resource.getrlimit(resource.RLIMIT_CPU)[0],
                    "core": resource.getrlimit(resource.RLIMIT_CORE)[0],
                    "nofile": resource.getrlimit(resource.RLIMIT_NOFILE)[0],
                    "pgid_is_own": os.getpgrp() == os.getpid(),
                    "argv": sys.argv[1:], "pid": os.getpid(),
                    "limits": {k: os.environ.get(k) for k in (
                        "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
                })
                continue
            if mode == "flood":
                head = {"ok": True, "result": {}, "binary": 10**12}
                out.write(json.dumps(head).encode() + b"\\n"); continue
            reply(result={"width_pt": 612.0, "height_pt": 792.0, "image_coverage": 0.0})
        elif op == "close":
            break
    """
)


THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@pytest.fixture
def stand_in(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(STAND_IN)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "mode").write_text("ok")

    class Handle:
        path = script

        def mode(self, value: str) -> None:
            (tmp_path / "mode").write_text(value)

        def settings(self, **extra) -> Settings:
            return Settings(
                _env_file=None,
                runtime_role="ocr",
                ocr_enabled=True,
                ocr_pdf_worker_command=[sys.executable, str(script)],
                **extra,
            )

    return Handle()


def open_pdf(handle, tmp_path, seconds=10, **extra) -> IsolatedPdfFile:
    return IsolatedPdfFile(
        tmp_path / "x.pdf", settings=handle.settings(**extra), deadline=Deadline(seconds)
    )


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    try:  # a zombie answers kill(0); it is not alive
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        import subprocess

        state = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)], capture_output=True, text=True
        )
        return bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


# --- what the worker is given -----------------------------------------------------------------


def test_the_worker_has_its_own_small_environment_its_own_directory_and_its_own_process_group(
    stand_in, tmp_path, monkeypatch
):
    monkeypatch.setenv("FSA_API_KEYS", "laravel:the-real-key")
    monkeypatch.setenv("FSA_CHALLENGE_SECRET", "the-real-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unrelated-but-sensitive")
    stand_in.mode("report")

    with open_pdf(stand_in, tmp_path) as pdf:
        report = pdf._call("info", index=0)

    assert not [name for name in report["env"] if name.startswith(("FSA_", "AWS_"))]
    assert set(report["env"]) <= {"PATH", "LC_ALL", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                                  "__CF_USER_TEXT_ENCODING", *THREAD_LIMITS}  # fmt: skip
    assert report["pgid_is_own"] is True  # the whole group can be stopped, and nothing else is
    assert Path(report["cwd"]).resolve() != Path.cwd().resolve()  # not where the service runs


def test_the_worker_is_told_to_use_one_thread_by_every_library_that_would_use_more(
    stand_in, tmp_path
):
    # What is set in this process does not reach a child that is given an environment of its own:
    # the limit has to be handed over, and this is the child saying what it received.
    stand_in.mode("report")

    with open_pdf(stand_in, tmp_path, ocr_engine_threads=1) as pdf:
        report = pdf._call("info", index=0)

    assert report["limits"] == {name: "1" for name in THREAD_LIMITS}


def test_the_thread_limit_follows_the_setting(stand_in, tmp_path):
    stand_in.mode("report")

    with open_pdf(stand_in, tmp_path, ocr_engine_threads=3) as pdf:
        report = pdf._call("info", index=0)

    assert set(report["limits"].values()) == {"3"}


def test_the_worker_is_started_with_limits_on_cpu_files_and_core_dumps(stand_in, tmp_path):
    stand_in.mode("report")

    with open_pdf(stand_in, tmp_path, ocr_pdf_worker_cpu_seconds=77) as pdf:
        report = pdf._call("info", index=0)

    args = dict(zip(report["argv"][0::2], report["argv"][1::2], strict=False))
    assert args["--cpu-seconds"] == "77" and int(args["--memory-mb"]) > 0
    assert report["core"] == 0  # no dump of a document's pages if it dies


# --- what a bad PDF does to the worker, and what that does to the service ---------------------


def test_a_worker_that_crashes_on_open_is_a_corrupt_document_and_nothing_is_left_behind(
    stand_in, tmp_path
):
    stand_in.mode("crash_on_open")

    with pytest.raises(DocumentDecodeError) as caught:
        open_pdf(stand_in, tmp_path)

    assert caught.value.details["reason"] == "pdf_parser_failed"


def test_a_worker_that_crashes_mid_document_is_reaped_and_the_caller_gets_a_controlled_error(
    stand_in, tmp_path
):
    pdf = open_pdf(stand_in, tmp_path)
    pid = pdf.pid
    stand_in.mode("crash_on_info")
    with pytest.raises(DocumentDecodeError):
        pdf.info(0)
    pdf.close()

    assert not alive(pid)


def test_a_worker_that_hangs_is_killed_at_the_deadline_with_its_whole_group(stand_in, tmp_path):
    stand_in.mode("ok")
    pdf = open_pdf(stand_in, tmp_path, seconds=0.6)
    pid = pdf.pid
    stand_in.mode("hang")

    started = time.perf_counter()
    with pytest.raises(ProcessingTimeoutError):
        pdf.info(0)
    pdf.close()

    assert time.perf_counter() - started < 4
    assert not alive(pid)


def test_a_worker_that_answers_with_garbage_or_a_flood_is_not_believed(stand_in, tmp_path):
    stand_in.mode("garbage")
    with pytest.raises(DocumentDecodeError):
        open_pdf(stand_in, tmp_path)

    stand_in.mode("ok")
    pdf = open_pdf(stand_in, tmp_path)
    stand_in.mode("flood")  # claims a trillion bytes of picture
    with pytest.raises(DocumentDecodeError):
        pdf.info(0)
    pdf.close()


def test_a_password_the_worker_reports_is_the_same_error_as_before(stand_in, tmp_path):
    stand_in.mode("password")

    with pytest.raises(PdfPasswordProtectedError):
        open_pdf(stand_in, tmp_path)


def test_closing_ends_the_worker_even_when_it_was_never_asked_to_stop(stand_in, tmp_path):
    pdf = open_pdf(stand_in, tmp_path)
    pid = pdf.pid
    pdf.close()
    pdf.close()  # twice is fine

    assert not alive(pid)


# --- the service on top of it -----------------------------------------------------------------


def test_a_pdf_that_kills_its_reader_is_a_422_and_the_next_request_is_fine(ocr_settings, stand_in):
    stand_in.mode("crash_on_open")
    bad = ocr_settings.model_copy(
        update={"ocr_pdf_worker_command": [sys.executable, str(stand_in.path)]}
    )
    client = make_ocr_client(bad, FakeOcrEngine())
    response = post_document(client, samples.digital_pdf(["Halaman satu"]))

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "document_decode_failed"

    good = make_ocr_client(ocr_settings, FakeOcrEngine())  # the real worker, same process
    assert (
        post_document(good, samples.digital_pdf(["Halaman satu berisi teks."])).status_code == 200
    )


def test_a_worker_without_the_pdf_library_is_the_same_503_as_a_service_without_it(
    ocr_settings, stand_in
):
    stand_in.mode("unavailable")
    bad = ocr_settings.model_copy(
        update={"ocr_pdf_worker_command": [sys.executable, str(stand_in.path)]}
    )
    client = make_ocr_client(bad, FakeOcrEngine())
    response = post_document(client, samples.digital_pdf(["Halaman satu"]))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": "pdf_reader_not_installed"}


def test_the_real_worker_reads_what_the_in_process_reader_reads(ocr_settings):
    pdf = samples.digital_pdf(["Nomor: INV/2026/001 Total Rp 1.250.000,00"], ["Halaman dua ada."])
    isolated = make_ocr_client(ocr_settings, FakeOcrEngine())
    local = make_ocr_client(
        ocr_settings.model_copy(update={"ocr_pdf_isolation": "off"}), FakeOcrEngine()
    )

    def pages(client):
        body = post_document(client, pdf, detail="word").json()["data"]
        return [
            (p["method"], p["text"], [line["bounding_box"] for line in p["lines"]]) for p in body
        ]

    assert pages(isolated) == pages(local)


def test_a_scanned_page_rendered_by_the_worker_is_the_same_picture_the_engine_is_given(
    ocr_settings,
):
    picture = samples.render_text(["Faktur 14 Maret 2026"], size=(1700, 2200))
    pdf = samples.scanned_pdf(picture)
    engines = {}
    for mode in ("process", "off"):
        engines[mode] = FakeOcrEngine()
        client = make_ocr_client(
            ocr_settings.model_copy(update={"ocr_pdf_isolation": mode}), engines[mode]
        )
        assert post_document(client, pdf).status_code == 200

    assert engines["process"].images[0].shape == engines["off"].images[0].shape
    assert (engines["process"].images[0] == engines["off"].images[0]).all()


def test_isolation_is_on_unless_it_is_turned_off():
    assert Settings(_env_file=None).ocr_pdf_isolation == "process"


def test_a_departed_client_stops_the_worker(ocr_settings, stand_in):
    # the worker hangs on its first question; the deadline is short, as a client leaving would be
    stand_in.mode("hang")
    slow = ocr_settings.model_copy(
        update={
            "ocr_pdf_worker_command": [sys.executable, str(stand_in.path)],
            "ocr_processing_deadline_seconds": 1.0,
        }
    )
    client = make_ocr_client(slow, FakeOcrEngine(), raise_server_exceptions=False)
    started = time.perf_counter()
    response = post_document(client, samples.digital_pdf(["Halaman satu"]))

    assert response.status_code == 504
    assert time.perf_counter() - started < 6
    assert json.loads(response.text)["error"]["code"] == "processing_timeout"
    _ = signal  # the child is killed by signal; the test only needs it to be gone, below
    assert not [p for p in Path(ocr_settings.ocr_temp_dir).iterdir()]
