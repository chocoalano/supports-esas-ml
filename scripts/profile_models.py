#!/usr/bin/env python
"""What the Face and Speech models cost to hold and to use - measured, read-only.

    .venv/bin/python scripts/profile_models.py --stt-root <dir with the HF cache> \
        --face-model-dir <dir from provision_face_models.py> --accept-license-risk \
        [--face-provider opencv_sface|insightface] [--audio file.wav] [--output result.json]

Each model is loaded by the application's own engine class in a process of its own, and sampled
(`phys_footprint` on macOS, RSS on Linux) at four points: the interpreter with its libraries,
after the model is loaded, and the peak while it works. Nothing here changes Face or Speech, and
nothing downloads: every model must already be provisioned, offline, as in production.

Face is the engine the service runs by default - OpenCV YuNet + SFace - and the result says
which one it was (`provider`, `model`). The legacy InsightFace `buffalo_l` is measured only when
asked for by name (`--face-provider insightface`, with requirements-legacy-insightface.txt
installed) and is labelled legacy: the two differ about fivefold in memory, and a figure for one
quoted as "Face" is wrong for the other. The default engine does not load without the operator's
licence acknowledgement; this script never supplies it on its own - `--accept-license-risk` is
the operator saying so for this run (README, "Face engine").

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

#: How each provider's engine is built; what follows (`FACE_MEASURE`) is the same for both.
FACE = {
    "opencv_sface": """
import numpy as np
from app.core.config import Settings
from app.services import face_models
result["provider"] = "opencv_sface"
result["imports_mib"] = round(footprint_mib(), 1)
from app.services.face_opencv import OpenCvFaceEngine
engine = OpenCvFaceEngine(Settings(_env_file=None, runtime_role="face", face_provider="opencv_sface", face_model_dir={model_dir!r}, face_model_license_ack=face_models.LICENSE_ACK))
""",
    "insightface": """
import numpy as np
from app.core.config import Settings
result["provider"] = "insightface (legacy)"
result["imports_mib"] = round(footprint_mib(), 1)
from app.services.face_engine import InsightFaceEngine
engine = InsightFaceEngine(Settings(_env_file=None, runtime_role="face", face_provider="insightface"))
""",
}

FACE_MEASURE = """
result["model"] = getattr(engine, "name", None)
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


def face(args: argparse.Namespace) -> dict:
    """The Face engine that was asked for, or why it was not measured."""
    if args.face_provider == "insightface":
        weights_dir = Path.home() / ".insightface" / "models" / "buffalo_l"
        body = FACE["insightface"]
    else:
        missing = [
            flag
            for flag, given in (
                ("--face-model-dir", args.face_model_dir),
                ("--accept-license-risk", args.accept_license_risk),
            )
            if not given
        ]
        if missing:
            return {
                "target": "face",
                "provider": "opencv_sface",
                "not_measured": "needs " + " and ".join(missing) + ": the default engine loads "
                "only from provisioned files and with the operator's licence acknowledgement "
                "(README, 'Face engine')",
            }
        weights_dir = Path(args.face_model_dir).expanduser()
        body = FACE["opencv_sface"].format(model_dir=str(weights_dir))

    weights = (
        sum(f.stat().st_size for f in weights_dir.glob("*.onnx")) / 1048576
        if weights_dir.exists()
        else None
    )

    return {
        **run("face", body + FACE_MEASURE, {"FSA_RUNTIME_ROLE": "face"}),
        "weights_on_disk_mib": round(weights, 1) if weights else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stt-root", required=True, help="directory holding the provisioned model")
    parser.add_argument(
        "--face-provider",
        choices=sorted(FACE),
        default="opencv_sface",
        help="opencv_sface (the default engine) or insightface (legacy buffalo_l, labelled so)",
    )
    parser.add_argument("--face-model-dir", help="directory from scripts/provision_face_models.py")
    parser.add_argument(
        "--accept-license-risk",
        action="store_true",
        help="load the default Face models for this run although their commercial terms are "
        "unverified; without it Face is reported as not measured",
    )
    parser.add_argument("--audio", default="")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {
        "host": {"platform": platform.platform(), "cpus": os.cpu_count()},
        "face": face(args),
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
