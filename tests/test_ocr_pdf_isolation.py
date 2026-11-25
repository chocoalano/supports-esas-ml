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
            if mode == "no_result":
                out.write(json.dumps({"ok": True, "binary": 0}).encode() + b"\\n"); continue
            if mode == "head_is_a_list":
                out.write(b"[1, 2, 3]\\n"); continue
            pages = {"pages_text": "many", "pages_negative": -1, "pages_bool": True,
                     "pages_float": 1.5}.get(mode, 1)
            reply(result={"pages": pages})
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
            size = {"width_inf": float("inf"), "width_nan": float("nan"), "width_text": "wide",
                    "width_negative": -5.0}.get(mode, 612.0)
            cover = {"coverage_nan": float("nan"), "coverage_huge": 40.0}.get(mode, 0.0)
            if mode == "info_is_a_list":
                reply(result=[612.0, 792.0, 0.0]); continue
            reply(result={"width_pt": size, "height_pt": 792.0, "image_coverage": cover})
        elif op == "native":
            word = {"i": 0, "t": "Total", "c": None, "b": [0.1, 0.1, 0.2, 0.05]}
            line = dict(word, w=[word])
            if mode == "line_without_text":
                line = {"i": 0}
            if mode == "text_is_a_number":
                line = dict(line, t=5)
            if mode == "box_nan":
                line = dict(line, b=[float("nan"), 0.1, 0.2, 0.05])
            if mode == "box_off_the_page":
                line = dict(line, b=[0.1, 0.1, 7.0, 0.05])
            if mode == "box_of_three":
                line = dict(line, b=[0.1, 0.1, 0.2])
            if mode == "confidence_inf":
                line = dict(line, c=float("inf"))
            if mode == "word_is_text":
                line = dict(line, w=["Total"])
            body = {"lines": [line], "visible": 5, "boxes": True}
            if mode == "visible_text":
                body["visible"] = "five"
            if mode == "lines_missing":
                del body["lines"]
            frame = b"not json at all" if mode == "frame_not_json" else json.dumps(body).encode()
            reply(result={"framed": "json"}, binary=frame)
        elif op == "render":
            shape = {"shape_text": "xx", "shape_of_three": [1, 2, 3], "shape_negative": [-2, -3],
                     "shape_wrong": [4, 4]}.get(mode, [2, 3])
            reply(result={"shape": shape}, binary=bytes(6))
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


def test_a_worker_that_has_been_collected_is_not_signalled_afterwards(
    stand_in, tmp_path, monkeypatch
):
    """Once a dead worker has been collected its process id - which is its group's - is free
    for the system to give to something else. Signalling the group after that could reach a
    stranger; before it, the id cannot have moved."""
    from app.services.ocr import pdf_isolated

    pdf = open_pdf(stand_in, tmp_path)
    process = pdf._process
    signalled: list[int | None] = []
    real = os.killpg

    def watching(pid: int, sig: int) -> None:
        signalled.append(process.returncode)  # None: not collected yet
        real(pid, sig)

    monkeypatch.setattr(pdf_isolated.os, "killpg", watching)
    stand_in.mode("crash_on_info")

    with pytest.raises(DocumentDecodeError):
        pdf.info(0)
    pdf.close()

    assert not alive(process.pid)
    assert all(code is None for code in signalled)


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


# A worker that answers in well-formed JSON of the wrong shape is no more to be believed than one
# that answers in garbage - a parser that was taken over would write exactly that. Each of these
# used to leave as a KeyError, ValueError or OverflowError: a 500, not the 422 this module names.

AT_OPEN = ["no_result", "head_is_a_list", "pages_text", "pages_negative", "pages_bool"]
AT_OPEN += ["pages_float"]
AT_INFO = ["width_inf", "width_nan", "width_text", "width_negative", "coverage_nan"]
AT_INFO += ["coverage_huge", "info_is_a_list"]
AT_NATIVE = ["line_without_text", "text_is_a_number", "box_nan", "box_off_the_page"]
AT_NATIVE += ["box_of_three", "confidence_inf", "word_is_text", "visible_text", "lines_missing"]
AT_NATIVE += ["frame_not_json"]
AT_RENDER = ["shape_text", "shape_of_three", "shape_negative", "shape_wrong"]


def ask(pdf: IsolatedPdfFile, question: str):
    if question == "info":
        return pdf.info(0)
    if question == "native":
        return pdf.native(0, with_words=True)
    return pdf.render_gray(0, 72)


@pytest.mark.parametrize("mode", AT_OPEN)
def test_an_answer_to_open_that_is_not_the_protocol_is_a_document_that_cannot_be_read(
    stand_in, tmp_path, mode
):
    stand_in.mode(mode)

    with pytest.raises(DocumentDecodeError) as refusal:
        open_pdf(stand_in, tmp_path)

    assert refusal.value.details == {"reason": "pdf_worker_protocol"}


@pytest.mark.parametrize(
    ("question", "mode"),
    [("info", m) for m in AT_INFO]
    + [("native", m) for m in AT_NATIVE]
    + [("render", m) for m in AT_RENDER],
)
def test_an_answer_of_the_wrong_shape_is_not_believed_and_its_worker_is_gone(
    stand_in, tmp_path, question, mode
):
    pdf = open_pdf(stand_in, tmp_path)
    pid = pdf.pid
    stand_in.mode(mode)

    with pytest.raises(DocumentDecodeError) as refusal:
        ask(pdf, question)
    pdf.close()

    assert refusal.value.details == {"reason": "pdf_worker_protocol"}
    assert not alive(pid)


@pytest.mark.parametrize("question", ["info", "native", "render"])
def test_an_answer_of_the_right_shape_is_still_believed(stand_in, tmp_path, question):
    with open_pdf(stand_in, tmp_path) as pdf:
        answer = ask(pdf, question)

    if question == "native":
        assert [line.text for line in answer.lines] == ["Total"]
        assert answer.lines[0].words[0].box.width == 0.2
    if question == "render":
        assert answer.shape == (2, 3)


def test_a_worker_that_cannot_be_started_is_the_reader_unavailable_not_a_500(tmp_path):
    """EAGAIN under a task limit, ENOMEM, no file descriptors left - or simply a command that
    is not there. The engine's equivalent was already a 503; this one was an OSError."""
    from app.core.errors import OcrEngineUnavailableError

    settings = Settings(
        _env_file=None,
        runtime_role="ocr",
        ocr_enabled=True,
        ocr_pdf_worker_command=[str(tmp_path / "no-such-program")],
    )

    with pytest.raises(OcrEngineUnavailableError) as refusal:
        IsolatedPdfFile(tmp_path / "x.pdf", settings=settings, deadline=Deadline(10))

    assert refusal.value.details == {"reason": "pdf_reader_failed_to_start"}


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


# --- a page with a great deal of text ---------------------------------------------------------
#
# A page's text layer used to travel in the JSON header line of the worker's answer, which is
# capped at 1 MiB whatever FSA_OCR_PDF_MAX_FRAME_MB says. About fourteen thousand short words -
# a spreadsheet printed to fit one sheet - went over it, and a valid PDF was refused as one
# that "could not be read", with the worker killed, while the in-process reader read it.

DENSE = samples.build_pdf(
    [
        samples.PdfPage(
            # 180 lines of 100 two-digit words, small enough that every one is on the page
            # and so has a box to send.
            text=[" ".join(f"{(r * 7 + c) % 90 + 10}" for c in range(100)) for r in range(180)],
            text_origin=(10, 780),
            font_size=3,
            leading=4,
        )
    ]
)


def real_worker(**extra) -> Settings:
    return Settings(_env_file=None, runtime_role="ocr", ocr_enabled=True, **extra)


def test_a_page_dense_with_text_is_read_through_the_worker_as_it_is_in_process(tmp_path):
    from app.services.ocr.pdf import PdfFile

    path = tmp_path / "dense.pdf"
    path.write_bytes(DENSE)

    with IsolatedPdfFile(path, settings=real_worker(), deadline=Deadline(120)) as pdf:
        isolated = pdf.native(0, with_words=True)
    with PdfFile(path) as pdf:
        local = pdf.native(0, with_words=True)

    words = [word for line in local.lines for word in line.words]
    assert len(words) == 18_000 and all(word.box is not None for word in words)
    assert isolated == local


def test_text_over_the_frame_limit_is_a_named_size_limit_and_not_a_corrupt_document(tmp_path):
    from app.core.errors import PayloadTooLargeError

    path = tmp_path / "dense.pdf"
    path.write_bytes(DENSE)
    pdf = IsolatedPdfFile(
        path, settings=real_worker(ocr_pdf_max_frame_mb=1), deadline=Deadline(120)
    )
    pid = pdf.pid

    with pytest.raises(PayloadTooLargeError) as refusal:
        pdf.native(0, with_words=True)
    pdf.close()

    assert refusal.value.details == {"limit": "pdf_frame_bytes", "max": 1024 * 1024, "page": 1}
    assert not alive(pid)  # what it was about to send is not read, so it is not kept either


def test_a_picture_over_the_frame_limit_is_the_same_named_size_limit(tmp_path):
    from app.core.errors import PayloadTooLargeError

    path = tmp_path / "page.pdf"
    path.write_bytes(samples.digital_pdf(["Halaman satu"]))

    with (
        IsolatedPdfFile(
            path, settings=real_worker(ocr_pdf_max_frame_mb=1), deadline=Deadline(120)
        ) as pdf,
        pytest.raises(PayloadTooLargeError) as refusal,
    ):
        pdf.render_gray(0, 150)  # 1275 x 1650 pixels: 2.1 MB of grey

    assert refusal.value.details["limit"] == "pdf_frame_bytes"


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
