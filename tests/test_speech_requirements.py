"""The TTS provider's library is pinned to a release the provider still answers.

edge-tts speaks Microsoft Edge's read-aloud protocol, and the service on the other end
changes what it accepts. Measured on 2026-11-25 from one host, minutes apart, with the same
voice and the text "tes satu dua tiga":

    edge-tts 7.2.8   WSServerHandshakeError status=403 'Invalid response status'
    edge-tts 7.3.1   12672 bytes of MP3

7.3.0 added the token scheme the service now requires ("Sec-MS-GEC v2"); 7.3.1 fixed a
date-parsing fault in it. `edge-tts~=7.2.8` could never resolve to either: every synthesis
was a 502 until somebody edited the pin. A pin that excludes the working release is worse
than no pin, so the floor is asserted here.
"""

from __future__ import annotations

import re
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def edge_tts_specifier() -> str:
    for line in REQUIREMENTS.read_text().splitlines():
        if line.startswith("edge-tts"):
            return line[len("edge-tts") :].split("#")[0].strip()

    raise AssertionError("requirements.txt does not name edge-tts")


def test_the_pin_admits_only_releases_the_provider_still_answers():
    specifier = edge_tts_specifier()

    compatible = re.fullmatch(r"~=(\d+)\.(\d+)\.(\d+)", specifier)
    assert compatible, f"expected a compatible-release pin (~=X.Y.Z), found {specifier!r}"
    assert tuple(map(int, compatible.groups())) >= (7, 3, 1), (
        f"edge-tts{specifier} admits a release the provider refuses with 403"
    )
