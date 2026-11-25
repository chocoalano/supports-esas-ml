"""`scripts/provision_ocr_languages.py`: what it leaves on disk, and what its "ready" is worth.

Nothing here reaches the network: the download is a function the tests replace, and the pinned
hashes are replaced with the hashes of small stand-in files. The engine is the stand-in program
of `tests/test_ocr_engine.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from tests.test_ocr_engine import HEADER, install_fake

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import provision_ocr_languages as provision  # noqa: E402

MODELS = {code: f"the {code} model".encode() for code in ("eng", "ind", "osd")}


@pytest.fixture
def pinned(monkeypatch):
    """The script, pinned to the stand-in models and unable to reach anything."""
    monkeypatch.setattr(
        provision,
        "SHA256",
        {code: hashlib.sha256(data).hexdigest() for code, data in MODELS.items()},
    )
    served: list[str] = []

    def download(language: str) -> bytes:
        served.append(language)
        return MODELS[language]

    monkeypatch.setattr(provision, "download", download)

    return served


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_an_installed_model_can_be_read_by_another_user(pinned, tmp_path):
    """`mkstemp` makes a file only its owner can read. Run as root, the script left models the
    service user could not open - listed by the engine, "ready" by the probe, refused on every
    request."""
    assert provision.fetch("ind", tmp_path).startswith("downloaded")

    assert mode_of(tmp_path / "ind.traineddata") == 0o644
    assert (tmp_path / "ind.traineddata").read_bytes() == MODELS["ind"]
    assert [p.name for p in tmp_path.iterdir()] == ["ind.traineddata"]  # no `.part` left


def test_a_model_an_earlier_run_left_unreadable_is_opened_up_without_a_download(pinned, tmp_path):
    target = tmp_path / "eng.traineddata"
    target.write_bytes(MODELS["eng"])
    target.chmod(0o600)

    assert "already present" in provision.fetch("eng", tmp_path)

    assert mode_of(target) == 0o644
    assert pinned == []


def test_a_download_that_is_not_the_pinned_file_is_not_installed(pinned, tmp_path, monkeypatch):
    monkeypatch.setattr(provision, "download", lambda language: b"something else")

    with pytest.raises(SystemExit, match="does not match the pinned hash"):
        provision.fetch("ind", tmp_path)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("on_disk", "verdict"),
    [
        (MODELS["ind"], "hash verified"),
        (b"a model somebody edited", "hash does not match"),
        (None, "missing"),
    ],
)
def test_verifying_checks_the_pinned_hash_of_what_is_on_disk(pinned, tmp_path, on_disk, verdict):
    """`--verify-only` used to skip the files altogether and ask the engine for their names."""
    if on_disk is not None:
        (tmp_path / "ind.traineddata").write_bytes(on_disk)

    ok, said = provision.verify("ind", tmp_path)

    assert ok is (verdict == "hash verified")
    assert verdict in said
    assert pinned == []  # verifying never downloads


def test_a_language_without_a_pinned_hash_is_said_to_be_unchecked_not_verified(pinned, tmp_path):
    (tmp_path / "jav.traineddata").write_bytes(b"provisioned by hand")

    ok, said = provision.verify("jav", tmp_path)

    assert ok and "not pinned" in said


# -- the run as a whole ------------------------------------------------------------------------


#: What the stand-in engine "reads" from any page: the two words the script draws.
READS_THE_PICTURE = "\n".join(
    [
        HEADER,
        "5\t1\t1\t1\t1\t1\t30\t25\t120\t56\t96\tOCR",
        "5\t1\t1\t1\t1\t2\t170\t25\t150\t56\t95\t2026",
    ]
)


def run(
    tmp_path,
    monkeypatch,
    capsys,
    *args: str,
    unloadable: tuple[str, ...] = (),
    reads: str = READS_THE_PICTURE,
):
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    binary = install_fake(folder)
    (folder / "mode").write_text("eng,ind,osd")
    (folder / "reads").write_text(reads)
    if unloadable:
        (folder / "unloadable").write_text(",".join(unloadable))
    tessdata = tmp_path / "tessdata"
    env = tmp_path / "ocr.env"
    env.write_text(
        f"FSA_OCR_TESSDATA_DIR={tessdata}\n"
        f"FSA_OCR_TESSERACT_BINARY={binary}\n"
        f"FSA_OCR_TEMP_DIR={tmp_path}\n"
    )
    monkeypatch.setattr(sys, "argv", ["provision_ocr_languages.py", "--env-file", str(env), *args])
    code = 0
    try:
        provision.main()
    except SystemExit as stop:
        code = stop.code
    out = capsys.readouterr().out

    return code, json.loads(out[out.index("{") : out.rindex("}") + 1]), tessdata


def test_a_run_installs_reads_with_every_language_and_says_so(
    pinned, tmp_path, monkeypatch, capsys
):
    code, report, tessdata = run(tmp_path, monkeypatch, capsys)

    assert code == 0
    assert sorted(pinned) == ["eng", "ind", "osd"]
    assert {p.name: mode_of(p) for p in tessdata.iterdir()} == {
        "eng.traineddata": 0o644,
        "ind.traineddata": 0o644,
        "osd.traineddata": 0o644,
    }
    assert report["ready"] is True
    # Each language was asked to read a picture - which is what "prove it reads" means.
    assert set(report["read"]) == {"eng", "ind", "osd"}
    assert report["read"] == {
        "eng": "loaded; read 'OCR 2026'",
        "ind": "loaded; read 'OCR 2026'",
        "osd": "loaded",  # it does not read text: it is asked to load
    }


def test_a_language_that_loads_and_reads_nothing_from_the_picture_fails_the_run(
    pinned, tmp_path, monkeypatch, capsys
):
    """A model that loads is not yet a model that reads: the picture says "OCR 2026"."""
    code, report, _ = run(tmp_path, monkeypatch, capsys, reads=HEADER)

    assert code not in (0, None)
    assert report["read"]["ind"].startswith("FAILED: loaded, but read ''")


def test_a_language_the_engine_cannot_load_fails_the_run_and_is_named(
    pinned, tmp_path, monkeypatch, capsys
):
    code, report, _ = run(tmp_path, monkeypatch, capsys, unloadable=("osd",))

    assert code not in (0, None)
    assert report["read"]["osd"].startswith("FAILED")
    assert report["read"]["eng"].startswith("loaded")


def test_verify_only_fails_on_a_file_that_is_not_the_pinned_one(
    pinned, tmp_path, monkeypatch, capsys
):
    run(tmp_path, monkeypatch, capsys)
    (tmp_path / "tessdata" / "ind.traineddata").write_bytes(b"replaced since")

    code, report, _ = run(tmp_path, monkeypatch, capsys, "--verify-only")

    assert code not in (0, None)
    assert "hash does not match" in report["files"]["ind"]
    assert report["files"]["eng"] == "hash verified"


def test_the_usage_names_the_user_and_paths_the_deployment_files_use():
    """The example once said `sudo -u fsa /opt/fsa/...` and `/etc/fsa/ocr.env`: names that
    deploy/ has never used."""
    text = provision.__doc__
    unit = (Path(__file__).resolve().parent.parent / "deploy/systemd/fsa-ocr.service").read_text()

    assert "User=faceapi" in unit and "sudo -u faceapi" in text
    assert "EnvironmentFile=/opt/face-api/ocr.env" in unit and "/opt/face-api/ocr.env" in text
    assert "/opt/fsa" not in text and "/etc/fsa" not in text
    assert os.path.basename(provision.__file__) in text or "provision_ocr_languages.py" in text
