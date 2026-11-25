#!/usr/bin/env python
"""What the Face and Speech models cost to hold and to use - measured, read-only.

    PYTHONPATH=. .venv/bin/python scripts/profile_models.py --stt-root <dir with the HF cache> \
        [--audio file.wav] [--output result.json]

Each model is loaded by the application's own engine class in a process of its own, and sampled
(`phys_footprint` on macOS, RSS on Linux) at four points: the interpreter with its libraries,
after the model is loaded, and the peak while it works. Nothing here changes Face or Speech, and
nothing downloads: the STT model must already be provisioned, offline, as in production.

Why it exists: an OCR server of 1 GB cannot be said to share its host with Face and Speech until
the three footprints have been added up. The numbers are of this host (macOS, Apple silicon), a
guide to the order of magnitude and not a capacity certificate; the Linux branch is untested.
"""

# ruff: noqa: E501 - the child programs below are source text, written as one line per step
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHILD = textwrap.dedent(
    """
    import json, os, subprocess, sys, threading, time
    sys.path.insert(0, {root!r})
    LINUX = sys.platform.startswith("linux")

    def footprint_mib():
        if LINUX:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576
        out = subprocess.run(["footprint", "-f", "bytes", "--noCategories", "-p", str(os.getpid())],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "Footprint:" in line:
                return int(line.split("Footprint:", 1)[1].split()[0]) / 1048576
        return float("nan")

    peak = [0.0]; stop = threading.Event()
    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], footprint_mib()); time.sleep(0.05)
    threading.Thread(target=poll, daemon=True).start()

    result = {{"target": {target!r}}}
    {body}
    stop.set()
    result["peak_mib"] = round(peak[0], 1)
    print("RESULT " + json.dumps(result))
    """
)

FACE = """
import numpy as np
from app.core.config import Settings
result["imports_mib"] = round(footprint_mib(), 1)
from app.services.face_engine import InsightFaceEngine
engine = InsightFaceEngine(Settings(_env_file=None, runtime_role="face"))
t = time.perf_counter(); engine.load(); result["load_s"] = round(time.perf_counter() - t, 2)
result["loaded_mib"] = round(footprint_mib(), 1)
image = (np.random.default_rng(1).random((480, 640, 3)) * 255).astype("uint8")
cpu = time.process_time(); t = time.perf_counter()
for _ in range(5): engine.detect(image)
result["detect_s_each"] = round((time.perf_counter() - t) / 5, 2)
result["detect_cpu_s_each"] = round((time.process_time() - cpu) / 5, 2)
result["after_inference_mib"] = round(footprint_mib(), 1)
result["note"] = "detector on a picture with no face: the recognition network is loaded but not exercised"
"""

STT = """
import wave, struct, math, tempfile
from pathlib import Path
from app.core.config import Settings
from app.services.speech.audio import decode_audio
from app.services.speech.stt import TranscribeOptions
result["imports_mib"] = round(footprint_mib(), 1)
from app.services.speech.providers.faster_whisper import FasterWhisperEngine
settings = Settings(_env_file=None, runtime_role="speech", stt_enabled=True, stt_model_root={root!r})
engine = FasterWhisperEngine(settings)
t = time.perf_counter(); engine.load(); result["load_s"] = round(time.perf_counter() - t, 2)
result["loaded_mib"] = round(footprint_mib(), 1)
path = {audio!r}
if not path:
    path = str(Path(tempfile.mkdtemp()) / "tone.wav")
    with wave.open(path, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000))) for i in range(16000 * 5)))
cpu = time.process_time(); t = time.perf_counter()
engine.transcribe(decode_audio(Path(path), max_seconds=300).audio, TranscribeOptions(language=None))
result["transcribe_s"] = round(time.perf_counter() - t, 2)
result["transcribe_cpu_s"] = round(time.process_time() - cpu, 2)
result["after_inference_mib"] = round(footprint_mib(), 1)
result["audio"] = "a 5 s tone (no speech)" if not {audio!r} else {audio!r}
"""


def run(target: str, body: str, env: dict[str, str]) -> dict:
    code = CHILD.format(root=str(ROOT), target=target, body=body.strip("\n"))
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        cwd=ROOT,
        timeout=600,
        check=False,
    )
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])

    return {"target": target, "error": (done.stderr or done.stdout)[-500:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stt-root", required=True, help="directory holding the provisioned model")
    parser.add_argument("--audio", default="")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    insightface = Path.home() / ".insightface" / "models" / "buffalo_l"
    weights = (
        sum(f.stat().st_size for f in insightface.glob("*.onnx")) / 1048576
        if insightface.exists()
        else None
    )
    report = {
        "host": {"platform": platform.platform(), "cpus": os.cpu_count()},
        "face": {
            **run("face", FACE, {"FSA_RUNTIME_ROLE": "face"}),
            "weights_on_disk_mib": round(weights, 1) if weights else None,
        },
        "stt": run(
            "stt",
            STT.format(root=args.stt_root, audio=args.audio),
            {"HF_HUB_OFFLINE": "1", "FSA_RUNTIME_ROLE": "speech", "FSA_STT_ENABLED": "true"},
        ),
        "tts": {
            "local_weights": None,
            "note": "Edge TTS is Microsoft's online service: nothing is loaded here, and nothing "
            "works without the network.",
        },
    }
    print(json.dumps(report, indent=1))
    if args.output:
        args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
