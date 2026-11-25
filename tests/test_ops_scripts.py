"""The operational scripts, as far as they can be exercised without a server, a model or Linux.

They are run rarely and by hand, usually on a host nobody can log into twice, so what breaks in
them is found at the worst moment. What is pure in them is tested here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


# --- smoke_deploy: what a running unit was really started with --------------------------------


def test_the_role_check_reads_the_environment_of_the_process_not_of_the_unit_file():
    """`systemctl show -p Environment` prints the unit's `Environment=` lines and nothing else:
    not the EnvironmentFile that replaces them, and not what env(1) set on the command line. A
    check built on it passed whatever the process had really been given."""
    import smoke_deploy

    raw = b"PATH=/usr/bin\0FSA_RUNTIME_ROLE=speech\0HF_HUB_OFFLINE=1\0FSA_API_KEYS=a:b=c\0\0"

    assert smoke_deploy.parse_environ(raw) == {
        "PATH": "/usr/bin",
        "FSA_RUNTIME_ROLE": "speech",
        "HF_HUB_OFFLINE": "1",
        "FSA_API_KEYS": "a:b=c",
    }


def test_a_process_whose_environment_cannot_be_read_fails_the_check_instead_of_passing(tmp_path):
    import smoke_deploy

    assert smoke_deploy.process_environment("0", proc=tmp_path) == {}
    assert smoke_deploy.process_environment("", proc=tmp_path) == {}

    (tmp_path / "41").mkdir()
    (tmp_path / "41" / "environ").write_bytes(b"FSA_RUNTIME_ROLE=ocr\0")
    assert smoke_deploy.process_environment("41", proc=tmp_path) == {"FSA_RUNTIME_ROLE": "ocr"}
