"""The Tesseract wrapper, run against a stand-in executable so the process handling is real.

The stand-in is a small Python script the test writes and points `FSA_OCR_TESSERACT_BINARY`
at. What it does is chosen by a `mode` file beside it: answer with TSV, hang, fail, or just
record how it was called. That lets these tests prove what matters about a child process - how
it is started, what it can see, and that it does not outlive its request - without depending on
Tesseract's reading. The real engine is exercised by `scripts/verify_ocr.py`.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Settings
from app.core.disconnect import tracking
from app.core.errors import (
    ClientDisconnectedError,
    OcrEngineFailedError,
    OcrEngineUnavailableError,
    OcrLanguageDataMissingError,
    PayloadTooLargeError,
    ProcessingTimeoutError,
)
from app.services.ocr.lifecycle import Deadline
from app.services.ocr.tesseract import TesseractEngine, parse_tsv

HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)
SAMPLE_TSV = "\n".join(
    [
        HEADER,
        "1\t1\t0\t0\t0\t0\t0\t0\t1600\t900\t-1\t",
        "5\t1\t1\t1\t1\t1\t160\t90\t320\t45\t96.43\tFaktur",
        "5\t1\t1\t1\t1\t2\t560\t90\t480\t45\t80.0\tINV/2026/001",
        "5\t1\t1\t1\t2\t1\t160\t180\t320\t45\t-1\tTotal",
        "5\t1\t1\t1\t2\t2\t500\t180\t10\t45\t55.5\t   ",
    ]
)

FAKE = textwrap.dedent(
    """\
    import json, os, sys, time
    from pathlib import Path

    here = Path(__file__).parent
    mode = (here / "mode").read_text().strip()
    argv = sys.argv[1:]
    picture = Path(argv[0]) if argv and not argv[0].startswith("--") else None
    exists = picture is not None and picture.exists()
    record = {
        "argv": argv,
        "env": sorted(os.environ),
        "mode": mode,
        "omp": os.environ.get("OMP_THREAD_LIMIT"),
        "pid": os.getpid(),
        "picture_exists": exists,
        "picture_mode": oct(picture.stat().st_mode & 0o777) if exists else None,
        "dir_mode": oct(picture.parent.stat().st_mode & 0o777) if exists else None,
    }
    with open(here / "calls.log", "a") as log:
        log.write(json.dumps(record) + "\\n")

    if "--version" in argv:
        print("tesseract 9.8.7\\n leptonica-1.0")
        sys.exit(0)
    if "--list-langs" in argv:
        print('List of available languages in "/x" (' + str(len(mode.split(","))) + "):")
        print("\\n".join(mode.split(",")))
        sys.exit(0)
    unloadable = here / "unloadable"
    if "-l" in argv and unloadable.exists():
        if argv[argv.index("-l") + 1] in unloadable.read_text().split(","):
            sys.stderr.write("Error opening data file /x/it.traineddata\\n")
            sys.stderr.write("Failed loading language 'it'\\n")
            sys.exit(1)
    if mode == "sleep":
        time.sleep(60)
    elif mode in ("tsv", "osd"):
        sys.stdout.write((here / "answer").read_text())
    elif mode == "no_language":
        sys.stderr.write("Error opening data file /x/ind.traineddata\\n")
        sys.stderr.write("Failed loading language 'ind'\\n")
        sys.exit(1)
    elif mode == "crash":
        sys.stderr.write("Segmentation fault while reading: Rahasia Dokumen 31740101\\n")
        sys.exit(139)
    elif mode == "image_too_large":
        sys.stderr.write("Image too large: (5, 60000)\\nError during processing.\\n")
        sys.exit(1)
    elif mode == "too_few":
        sys.stderr.write("Too few characters. Skipping this page\\n")
        sys.exit(1)
    elif (here / "reads").exists() and "--psm" in argv and argv[argv.index("--psm") + 1] == "3":
        sys.stdout.write((here / "reads").read_text())  # what any page reads as, when set
    """
)


def install_fake(folder: Path, *, python: str = sys.executable) -> Path:
    """Write the stand-in into `folder` and return the executable to point the setting at."""
    # Two files, not one script with `#!<python>`: a `#!` line is split at the first space, and a
    # checkout under a directory whose name has one ("PT SINERGI ABADI SENTOSA") puts spaces in
    # the interpreter's path. `/bin/sh` has none, and `exec` keeps one process - the pid the
    # stand-in records is the pid the engine started, which the kill tests rely on.
    program = folder / "tesseract.py"
    program.write_text(FAKE)
    script = folder / "tesseract"
    script.write_text(f'#!/bin/sh\nexec {shlex.quote(python)} {shlex.quote(str(program))} "$@"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)

    return script


@pytest.fixture
def fake(tmp_path):
    folder = tmp_path / "bin"
    folder.mkdir()
    script = install_fake(folder)

    class Fake:
        path = script

        def mode(self, mode: str, answer: str = "") -> None:
            (folder / "mode").write_text(mode)
            (folder / "answer").write_text(answer)

        def unloadable(self, *codes: str) -> None:
            """Languages the stand-in lists but cannot load, as an unreadable file would be."""
            (folder / "unloadable").write_text(",".join(codes))

        def calls(self) -> list[dict]:
            log = folder / "calls.log"
            return (
                [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            )

    return Fake()


def engine_for(fake, tmp_path, **settings) -> TesseractEngine:
    return TesseractEngine(
        Settings(
            _env_file=None,
            ocr_tesseract_binary=str(fake.path),
            ocr_tessdata_dir=str(tmp_path / "tessdata"),
            ocr_temp_dir=str(tmp_path),
            **settings,
        )
    )


PICTURE = np.full((90, 160), 255, np.uint8)


def test_the_stand_in_runs_when_the_interpreter_path_has_a_space_in_it(tmp_path):
    """A `#!` line cannot hold a path with a space: the kernel splits it there. A checkout under
    a directory like "PT SINERGI ABADI SENTOSA" has a venv whose interpreter path has several,
    and every test that used this stand-in then failed with PermissionError."""
    spaced = tmp_path / "with space"
    spaced.mkdir()
    python = spaced / "python"
    python.symlink_to(sys.executable)
    folder = tmp_path / "bin"
    folder.mkdir()
    script = install_fake(folder, python=str(python))
    (folder / "mode").write_text("eng,ind")

    done = subprocess.run([str(script), "--version"], capture_output=True, text=True, timeout=30)

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("tesseract 9.8.7")


# -- reading the answer --------------------------------------------------------------------------


def test_words_come_from_the_word_rows_with_their_own_figures(fake, tmp_path):
    fake.mode("tsv", SAMPLE_TSV)

    words = engine_for(fake, tmp_path).recognize(
        np.full((900, 1600), 255, np.uint8), ("ind", "eng"), Deadline(10)
    )

    assert [(w.text, w.confidence) for w in words] == [
        ("Faktur", 0.9643),  # 96.43 of 100
        ("INV/2026/001", 0.8),
        ("Total", None),  # -1 is "no figure", not a confidence of -0.01
    ]
    assert [w.group for w in words] == [(1, 1, 1), (1, 1, 1), (1, 1, 2)]  # block, paragraph, line
    assert (words[0].left, words[0].top, words[0].width, words[0].height) == (160, 90, 320, 45)


def test_a_box_that_falls_off_the_picture_is_clamped_and_junk_rows_are_skipped():
    tsv = "\n".join(
        [
            HEADER,
            "5\t1\t1\t1\t1\t1\t1500\t850\t400\t200\t90\tEdge",  # runs off the right and bottom
            "5\t1\t1\t1\t1\t2\tnot\ta\tnumber\t1\t90\tBroken",  # not numbers
            "4\t1\t1\t1\t1\t0\t0\t0\t10\t10\t90\tLine-level row",
            "5\t1\t1\t1\t1\t3\t10\t10\t10\t10\t140\tTooSure",  # over 100: no figure, not 1.4
            "short\trow",
        ]
    )

    words = parse_tsv(tsv, 1600, 900)

    assert [(w.text, w.left + w.width, w.top + w.height) for w in words[:1]] == [
        ("Edge", 1600, 900)
    ]
    assert [w.text for w in words] == ["Edge", "TooSure"]
    assert words[1].confidence is None


def test_a_stray_control_character_in_a_word_is_dropped():
    tsv = f"{HEADER}\n5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t90\tTo\x07tal\x00"

    assert parse_tsv(tsv, 100, 100)[0].text == "Total"


# -- how the child is started --------------------------------------------------------------------


def test_the_command_is_an_argument_list_with_the_picture_in_a_private_file(fake, tmp_path):
    fake.mode("tsv", SAMPLE_TSV)

    engine_for(fake, tmp_path).recognize(PICTURE, ("ind", "eng"), Deadline(10))

    (call,) = fake.calls()
    picture, *options = call["argv"]
    assert call["picture_exists"] and Path(picture).name == "page.png"  # a name this code chose
    assert options == [
        "stdout",
        "-l",
        "ind+eng",
        "--psm",
        "3",
        "--tessdata-dir",
        str(tmp_path / "tessdata"),
        "-c",
        "tessedit_create_tsv=1",
    ]
    assert call["picture_mode"] == "0o600" and call["dir_mode"] == "0o700"


def test_the_engine_is_given_the_real_path_of_the_picture_not_one_through_a_link(
    fake, tmp_path
):
    """On macOS `/tmp` is a link to `/private/tmp`, and Leptonica rewrites a path that starts
    with `/tmp` to the user's own temporary directory - where the picture is not. With
    FSA_OCR_TEMP_DIR under `/tmp`, or TMPDIR unset, every read was a 500 `ocr_engine_failed`."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    fake.mode("tsv", SAMPLE_TSV)
    engine = TesseractEngine(
        Settings(
            _env_file=None,
            ocr_tesseract_binary=str(fake.path),
            ocr_temp_dir=str(tmp_path / "link"),
        )
    )

    engine.recognize(PICTURE, ("eng",), Deadline(10))

    (call,) = fake.calls()
    assert call["picture_exists"]
    assert call["argv"][0].startswith(str(real.resolve()) + os.sep)


def test_the_picture_is_gone_when_the_call_returns(fake, tmp_path):
    fake.mode("tsv", SAMPLE_TSV)

    engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(10))

    (picture,) = [Path(c["argv"][0]) for c in fake.calls()]
    assert not picture.exists() and not picture.parent.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("fsa-ocr")] == []


def test_the_child_gets_its_own_small_environment_and_none_of_ours(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("FSA_API_KEYS", "laravel:the-real-key-value")
    monkeypatch.setenv("FSA_CHALLENGE_SECRET", "the-real-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unrelated-but-sensitive")
    fake.mode("tsv", SAMPLE_TSV)

    engine_for(fake, tmp_path, ocr_engine_threads=3).recognize(PICTURE, ("eng",), Deadline(10))

    (call,) = fake.calls()
    assert call["omp"] == "3"  # the thread limit is what the setting says
    assert set(call["env"]) <= {"PATH", "LC_ALL", "OMP_THREAD_LIMIT", "OMP_NUM_THREADS"} | {
        "__CF_USER_TEXT_ENCODING",  # added by macOS itself
        "PWD",
        "SHLVL",
        "_",
    }
    assert not [name for name in call["env"] if name.startswith(("FSA_", "AWS_"))]


@pytest.mark.parametrize(
    "hostile",
    ["ind; touch /tmp/pwned", "ind eng", "../../etc/passwd", "ind\n--version", "-l", "ind+eng", ""],
)
def test_a_language_that_is_not_a_language_code_never_reaches_the_command_line(
    fake, tmp_path, hostile
):
    fake.mode("tsv", SAMPLE_TSV)

    with pytest.raises(OcrEngineFailedError):
        engine_for(fake, tmp_path).recognize(PICTURE, (hostile,), Deadline(10))

    assert fake.calls() == []  # the program was not even started


# -- the child does not outlive its request ------------------------------------------------------


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A process that has exited but not been collected is still "there" to `kill`; it is a
    # zombie, which is exactly what must not be left behind.
    state = os.popen(f"ps -o stat= -p {pid}").read().strip()

    return bool(state) and not state.startswith("Z")


def wait_for_call(fake, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fake.calls():
            return fake.calls()[0]
        time.sleep(0.02)
    raise AssertionError("the child never started")


def test_a_child_still_running_when_the_deadline_passes_is_killed_and_collected(fake, tmp_path):
    fake.mode("sleep")
    started = time.perf_counter()

    with pytest.raises(ProcessingTimeoutError):
        engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(0.4))

    pid = fake.calls()[0]["pid"]
    assert time.perf_counter() - started < 5  # it stopped at the deadline, not after 60 s
    assert not alive(pid)


def test_a_child_is_killed_when_the_client_goes_away_mid_read(fake, tmp_path):
    fake.mode("sleep")
    outcome: list[BaseException] = []

    def read() -> None:
        with tracking() as state:
            threading.Timer(0.4, state.gone.set).start()
            try:
                engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(30))
            except BaseException as exc:  # noqa: BLE001
                outcome.append(exc)

    thread = threading.Thread(target=read)
    started = time.perf_counter()
    thread.start()
    pid = wait_for_call(fake)["pid"]
    thread.join(timeout=10)

    assert isinstance(outcome[0], ClientDisconnectedError)
    assert time.perf_counter() - started < 5
    assert not alive(pid)


def test_a_wrapper_that_does_not_exec_is_killed_together_with_what_it_started(fake, tmp_path):
    """FSA_OCR_TESSERACT_BINARY may be an operator's wrapper (nice, taskset, an environment). The
    child was started in a session of its own and then only *it* was killed: the wrapper died,
    the engine it had started read on for nobody, and the call returned five seconds late -
    waiting for pipes the survivor still held."""
    wrapper = tmp_path / "wrapper"
    wrapper.write_text(f'#!/bin/sh\n{shlex.quote(str(fake.path))} "$@"\nexit $?\n')
    wrapper.chmod(0o755)
    fake.mode("sleep")
    engine = TesseractEngine(
        Settings(_env_file=None, ocr_tesseract_binary=str(wrapper), ocr_temp_dir=str(tmp_path))
    )
    started = time.perf_counter()

    with pytest.raises(ProcessingTimeoutError):
        engine.recognize(PICTURE, ("eng",), Deadline(1.5))

    took = time.perf_counter() - started
    survivor = wait_for_call(fake)["pid"]  # the program the wrapper started, not the wrapper
    assert not alive(survivor)
    assert took < 4.5  # the deadline, not the deadline and five seconds more


def test_the_picture_is_removed_even_when_the_child_was_killed(fake, tmp_path):
    fake.mode("sleep")

    with pytest.raises(ProcessingTimeoutError):
        engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(0.3))

    assert [p for p in tmp_path.iterdir() if p.name.startswith("fsa-ocr")] == []


# -- when it fails -------------------------------------------------------------------------------


def test_missing_language_data_is_named_and_the_cached_language_list_is_dropped(fake, tmp_path):
    fake.mode("no_language")
    engine = engine_for(fake, tmp_path)

    with pytest.raises(OcrLanguageDataMissingError) as refusal:
        engine.recognize(PICTURE, ("ind",), Deadline(10))

    assert refusal.value.details == {"reason": "language_data_missing"}
    assert engine._languages is None


def test_a_crash_is_a_controlled_error_that_does_not_repeat_what_the_engine_said(
    fake, tmp_path, caplog
):
    fake.mode("crash")

    with caplog.at_level("DEBUG"), pytest.raises(OcrEngineFailedError) as refusal:
        engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(10))

    assert "Rahasia" not in str(refusal.value) and "31740101" not in str(refusal.value)
    assert "Rahasia" not in caplog.text and "31740101" not in caplog.text  # nor in the log


@pytest.mark.parametrize("shape", [(40_000, 5), (5, 32_768)])
def test_a_picture_longer_than_the_engine_takes_is_a_size_limit_and_is_not_even_started(
    fake, tmp_path, shape
):
    """Tesseract refuses a side over 32767 pixels ("Image too large"). A PDF page one point wide
    and 200 inches long renders to 5 x 60000 - far under any pixel-count limit - and the request
    was a 500 `ocr_engine_failed`."""
    fake.mode("tsv", SAMPLE_TSV)
    engine = engine_for(fake, tmp_path)

    with pytest.raises(PayloadTooLargeError) as refusal:
        engine.recognize(np.full(shape, 255, np.uint8), ("eng",), Deadline(10))

    assert refusal.value.details == {"limit": "image_side_pixels", "max": 32_767}
    assert engine.detect_rotation(np.full(shape, 255, np.uint8), Deadline(10)) is None
    assert fake.calls() == []


def test_an_engine_that_says_the_picture_is_too_large_is_believed(fake, tmp_path):
    fake.mode("image_too_large")

    with pytest.raises(PayloadTooLargeError) as refusal:
        engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(10))

    assert refusal.value.details["limit"] == "image_side_pixels"


def test_a_binary_that_does_not_exist_is_the_engine_being_unavailable(tmp_path):
    engine = TesseractEngine(Settings(_env_file=None, ocr_tesseract_binary=str(tmp_path / "nope")))

    with pytest.raises(OcrEngineUnavailableError) as refusal:
        engine.recognize(PICTURE, ("eng",), Deadline(10))

    assert refusal.value.details == {"reason": "engine_not_installed"}


# -- orientation ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "Orientation in degrees: 270\nRotate: 90\nOrientation confidence: 2.36\n",
            90,
        ),
        ("Rotate: 180\nOrientation confidence: 14.20\n", 180),
        ("Rotate: 0\nOrientation confidence: 9.00\n", 0),
        ("Rotate: 90\nOrientation confidence: 1.10\n", None),  # not sure enough to turn a page
        ("Rotate: 45\nOrientation confidence: 9.00\n", None),  # not a quarter turn
        ("nothing useful", None),
    ],
)
def test_the_orientation_is_trusted_only_when_the_engine_is_sure(fake, tmp_path, answer, expected):
    fake.mode("osd", answer)

    estimate = engine_for(fake, tmp_path).detect_rotation(PICTURE, Deadline(10))

    assert (estimate.degrees if estimate else None) == expected


def test_a_page_the_engine_cannot_orient_is_not_an_error(fake, tmp_path):
    fake.mode("too_few")

    assert engine_for(fake, tmp_path).detect_rotation(PICTURE, Deadline(10)) is None


# -- readiness and versions ----------------------------------------------------------------------


def test_the_version_is_the_engines_own(fake, tmp_path):
    fake.mode("eng,ind,osd")

    assert engine_for(fake, tmp_path).version() == "9.8.7"


@pytest.mark.parametrize(
    ("installed", "ready", "reason"),
    [
        ("eng,ind,osd", True, None),
        ("eng,osd", False, "language_data_missing"),  # Indonesian is a default language
    ],
)
def test_ready_means_the_default_languages_are_installed(fake, tmp_path, installed, ready, reason):
    fake.mode(installed)

    status = engine_for(fake, tmp_path).readiness()

    assert (status.ready, status.reason) == (ready, reason)


# `--list-langs` lists file names. A file the service user cannot read (the provisioning script
# once installed them mode 0600, as root), or one that is not a model at all, is listed all the
# same - and readiness said "ready" while every request was refused with 503.


def loads(fake) -> list[str]:
    """The language of every call that asked the stand-in to read with one."""
    return [
        c["argv"][c["argv"].index("-l") + 1]
        for c in fake.calls()
        if "-l" in c["argv"] and "--list-langs" not in c["argv"]
    ]


def test_ready_means_each_default_language_loads_not_that_a_file_has_its_name(fake, tmp_path):
    fake.mode("eng,ind,osd")
    fake.unloadable("ind")

    status = engine_for(fake, tmp_path).readiness()

    assert (status.ready, status.reason) == (False, "language_data_not_loadable")
    assert "ind" in loads(fake)  # it was asked to read with it, which is how it knows


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_language_file_this_process_cannot_read_is_named_without_starting_the_engine(
    fake, tmp_path
):
    fake.mode("eng,ind,osd")
    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()
    for code in ("eng", "ind"):
        (tessdata / f"{code}.traineddata").write_bytes(b"model")
    (tessdata / "ind.traineddata").chmod(0o000)

    status = engine_for(fake, tmp_path).readiness()

    assert (status.ready, status.reason) == (False, "language_data_unreadable")
    assert loads(fake) == []


def test_the_proof_that_a_language_loads_is_kept_until_its_file_changes(fake, tmp_path):
    fake.mode("eng,ind,osd")
    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()
    for code in ("eng", "ind"):
        (tessdata / f"{code}.traineddata").write_bytes(b"model")
    engine = engine_for(fake, tmp_path)

    for _ in range(5):
        assert engine.readiness().ready
    # Once each, not once per probe - `osd` among them: it is what turns a page upright.
    assert sorted(loads(fake)) == ["eng", "ind", "osd"]

    (tessdata / "ind.traineddata").write_bytes(b"another model, another size")
    assert engine.readiness().ready
    assert sorted(loads(fake)) == ["eng", "ind", "ind", "osd"]  # the changed one, again


def test_a_language_that_did_not_load_is_asked_again_once_a_request_has_failed_on_it(
    fake, tmp_path
):
    """What a request finds out beats what was proved earlier: the data may have been removed."""
    fake.mode("eng,ind,osd")
    engine = engine_for(fake, tmp_path)
    assert engine.readiness().ready

    fake.unloadable("ind", "eng")
    with pytest.raises(OcrLanguageDataMissingError):
        engine.recognize(PICTURE, ("ind",), Deadline(10))

    assert engine.readiness().reason == "language_data_not_loadable"


@pytest.mark.parametrize(
    ("auto_rotate", "degraded"), [(True, "orientation_data_missing"), (False, None)]
)
def test_without_orientation_data_the_engine_is_ready_but_says_pages_are_not_turned(
    fake, tmp_path, auto_rotate, degraded
):
    """`osd` is what turns a sideways page upright. Without it documents are still read - a
    sideways one as nonsense - so this is not "not ready", but it is not nothing either."""
    fake.mode("eng,ind")

    status = engine_for(fake, tmp_path, ocr_auto_rotate=auto_rotate).readiness()

    assert (status.ready, status.reason, status.degraded) == (True, None, degraded)


def test_orientation_data_that_is_listed_but_does_not_load_is_said_too(fake, tmp_path):
    fake.mode("eng,ind,osd")
    fake.unloadable("osd")

    status = engine_for(fake, tmp_path).readiness()

    assert (status.ready, status.degraded) == (True, "orientation_data_not_loadable")


def test_a_temporary_directory_that_is_not_there_is_the_engine_unavailable_with_a_reason(
    fake, tmp_path
):
    fake.mode("tsv", SAMPLE_TSV)
    engine = TesseractEngine(
        Settings(
            _env_file=None,
            ocr_tesseract_binary=str(fake.path),
            ocr_temp_dir=str(tmp_path / "not" / "there"),
        )
    )

    with pytest.raises(OcrEngineUnavailableError) as refusal:
        engine.recognize(PICTURE, ("eng",), Deadline(10))

    assert refusal.value.details == {"reason": "temp_dir_unusable"}


def test_without_the_engine_readiness_says_so_and_does_not_raise(tmp_path):
    engine = TesseractEngine(Settings(_env_file=None, ocr_tesseract_binary=str(tmp_path / "nope")))

    status = engine.readiness()

    assert (status.ready, status.reason) == (False, "engine_not_installed")


def test_the_language_list_is_asked_for_once_not_on_every_request(fake, tmp_path):
    fake.mode("eng,ind,osd")
    engine = engine_for(fake, tmp_path)

    for _ in range(5):
        engine.installed_languages()

    assert len([c for c in fake.calls() if "--list-langs" in c["argv"]]) == 1


def test_language_lists_asked_for_at_the_same_moment_start_one_process(fake, tmp_path):
    """A cold cache and a burst of requests used to start one `--list-langs` each, outside the
    gate. The first asks; the rest wait for its answer."""
    fake.mode("eng,ind,osd")
    engine = engine_for(fake, tmp_path)
    start = threading.Barrier(8)
    answers: list[frozenset[str]] = []

    def ask() -> None:
        start.wait(timeout=10)
        answers.append(engine.installed_languages())

    threads = [threading.Thread(target=ask) for _ in range(8)]
    [thread.start() for thread in threads]
    [thread.join(timeout=30) for thread in threads]

    assert answers == [frozenset({"eng", "ind", "osd"})] * 8
    assert len([c for c in fake.calls() if "--list-langs" in c["argv"]]) == 1


def test_a_single_line_can_be_asked_for_with_its_own_segmentation_mode(fake, tmp_path):
    fake.mode("tsv", SAMPLE_TSV)

    engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(10), psm=7)

    (call,) = fake.calls()
    assert call["argv"][call["argv"].index("--psm") + 1] == "7"


@pytest.mark.parametrize("hostile", [99, 0, -1, "7; rm -rf /", "3 -c debug_file=/etc/x", None])
def test_only_the_known_segmentation_modes_are_ever_passed_to_the_child(fake, tmp_path, hostile):
    fake.mode("tsv", SAMPLE_TSV)

    with pytest.raises(OcrEngineFailedError):
        engine_for(fake, tmp_path).recognize(PICTURE, ("eng",), Deadline(10), psm=hostile)
    assert fake.calls() == []
