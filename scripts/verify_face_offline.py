#!/usr/bin/env python3
"""Does the Face runtime work with no route to the internet - and make no attempt to find one?

    FSA_SMOKE_IMAGES=<dir> PYTHONPATH=. .venv/bin/python scripts/verify_face_offline.py \
        --model-dir <dir from provision_face_models.py> [--output result.json]

The same harness as `verify_offline.py` (which does it for OCR), pointed at the Face runtime with
the OpenCV provider: macOS `sandbox-exec` refuses every outbound connection except to localhost,
a Python audit hook writes down every network attempt the server makes, and this process, outside,
drives it over localhost. The order of evidence is the same: the negative control first (the same
attempts succeed unsandboxed and are refused, and recorded, sandboxed), then every scenario inside
the sandbox, then the record.

What it shows for Face: the two models load from the pinned local files and nothing is fetched; a
genuine capture matches and an impostor does not; a clip is verified; a challenge is issued; and
the three ways of having no model - no acknowledgement, no directory, wrong files - are refused
with a reason, with no attempt to get one from anywhere.

What it cannot show: native code (OpenCV's DNN, ONNX) is refused by the sandbox but not recorded
(the hook sees Python only), and a sandbox is not a firewall rule on a production host. The Linux
equivalent is `unshare -rn` and has not been run. Acceptance: zero external attempts recorded and
every scenario passing.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import smoke_face  # noqa: E402 - the photographs and the clip builder
import verify_offline  # noqa: E402 - the sandbox profile and the negative control

KEY = {"X-API-Key": "offline-key"}


class FaceServer:
    def __init__(self, work: Path, name: str, **env: str) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.name = name
        self.log = work / f"{name}.audit.jsonl"
        self.base = f"http://127.0.0.1:{self.port}/api/v1"
        profile = work / "offline.sb"
        profile.write_text(verify_offline.PROFILE)
        child_env = {k: v for k, v in os.environ.items() if not k.startswith("FSA_")}
        child_env.update(
            PYTHONPATH=f"{ROOT}:{ROOT / 'scripts'}",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            FSA_AUDIT_PORT=str(self.port),
            FSA_AUDIT_LOG=str(self.log),
            FSA_RUNTIME_ROLE="face",
            FSA_FACE_PROVIDER="opencv_sface",
            FSA_API_KEYS="offline:offline-key",
            FSA_CHALLENGE_SECRET="offline-secret",
            FSA_RATE_LIMIT_PER_MINUTE="0",
            FSA_WARM_UP_ON_STARTUP="true",
        )
        child_env.update(env)
        self._output = (work / f"{name}.out").open("wb")  # noqa: SIM115 - lives as long as the server
        self.process = subprocess.Popen(
            [
                "sandbox-exec",
                "-f",
                str(profile),
                sys.executable,
                str(ROOT / "scripts/offline_audit.py"),
                "server",
            ],
            env=child_env,
            cwd=work,
            stdout=self._output,
            stderr=subprocess.STDOUT,
        )
        begin = time.monotonic()
        while time.monotonic() - begin < 120:
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.2)
        raise SystemExit(f"{name}: did not start inside the sandbox")

    def events(self) -> list[dict]:
        if not self.log.exists():
            return []

        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def stop(self) -> int:
        self.process.send_signal(signal.SIGTERM)
        try:
            return self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()

            return self.process.wait()


def parts(references: list[bytes], field: str, name: str, payload: bytes, mime: str) -> list:
    files = [("images", (f"r{i}.png", data, "image/png")) for i, data in enumerate(references)]
    files.append((field, (name, payload, mime)))

    return files


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not Path("/usr/bin/sandbox-exec").exists():
        raise SystemExit("this harness needs macOS sandbox-exec")
    # The two photographs (FSA_SMOKE_IMAGES). The impostor is cut from a fixed region of
    # `t1`, so this harness wants the original insightface sample of that name, not any picture.
    smoke_face.require_images()

    from app.services import face_models

    work = Path(tempfile.mkdtemp(prefix="fsa-face-offline-"))
    control = verify_offline.negative_control(work)
    reached = [k for k, v in control["unsandboxed"]["attempts"].items() if v.startswith("reached")]
    blocked = [k for k, v in control["sandboxed"]["attempts"].items() if v.startswith("blocked")]
    total = len(control["sandboxed"]["attempts"])
    mechanism = len(reached) >= 3 and len(blocked) == total
    print(
        f"NEGATIVE CONTROL  unsandboxed reached {len(reached)}/{total} targets (host is online); "
        f"sandboxed blocked {len(blocked)}/{total}; the record saw "
        f"{control['sandboxed']['recorded_external']} attempts -> "
        f"{'mechanism proven' if mechanism else 'MECHANISM NOT PROVEN'}"
    )

    person, enrolment, capture = smoke_face.enrolled_person()
    references = [smoke_face.png(image) for image in enrolment]
    group = smoke_face.get_image("t1")
    stranger = smoke_face.png(group[266 - 40 : 416 + 40, 463 - 40 : 576 + 40].copy())
    results: list[dict] = []
    events: list[dict] = []

    def record(name: str, passed: bool, detail: object) -> None:
        results.append({"scenario": name, "passed": bool(passed), "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")

    ready = {
        "FSA_FACE_MODEL_DIR": args.model_dir,
        "FSA_FACE_MODEL_LICENSE_ACK": face_models.LICENSE_ACK,
    }
    server = FaceServer(work, "runtime", **ready)
    try:
        health = httpx.get(f"{server.base}/health").json()
        record(
            "1 the pinned models load from local files",
            health["model_loaded"] and health["model"] == face_models.MODEL_ID,
            {"model": health["model"], "loaded": health["model_loaded"]},
        )

        own = httpx.post(
            f"{server.base}/face/verify-image",
            headers=KEY,
            timeout=120,
            files=parts(references, "image", "c.png", smoke_face.png(capture), "image/png"),
        ).json()
        record(
            "2 the enrolled person matches",
            own["decision"] == "match" and own["passed"],
            own["decision"],
        )

        other = httpx.post(
            f"{server.base}/face/verify-image",
            headers=KEY,
            timeout=120,
            files=parts(references, "image", "c.png", stranger, "image/png"),
        ).json()
        record(
            "3 a stranger does not",
            other["decision"] == "no_match" and not other["passed"],
            other["decision"],
        )

        clip = httpx.post(
            f"{server.base}/face/verify",
            headers=KEY,
            timeout=240,
            files=parts(
                references, "video", "c.mp4", smoke_face.clip(capture, frames=30), "video/mp4"
            ),
        )
        record(
            "4 a clip is verified",
            clip.status_code == 200 and clip.json()["decision"] == "match",
            {"status": clip.status_code, "decision": clip.json().get("decision")},
        )

        challenge = httpx.post(f"{server.base}/liveness/challenge", headers=KEY, timeout=30)
        actions = challenge.json().get("actions", [])
        record(
            "5 a challenge is issued, from head movements only",
            challenge.status_code == 200
            and bool(actions)
            and {a if isinstance(a, str) else a.get("action") for a in actions}
            <= {"turn_left", "turn_right", "look_up", "look_down"},
            actions,
        )
    finally:
        server.stop()
        events += server.events()

    # three ways of having no model: each is refused with a reason and nothing is fetched
    empty = work / "empty"
    empty.mkdir()
    ack = face_models.LICENSE_ACK
    refusals = (
        (
            "6 no acknowledgement",
            {"FSA_FACE_MODEL_DIR": args.model_dir},
            "model_license_unverified",
        ),
        ("7 no model directory", {"FSA_FACE_MODEL_LICENSE_ACK": ack}, "model_dir_not_set"),
        (
            "8 an empty directory",
            {"FSA_FACE_MODEL_LICENSE_ACK": ack, "FSA_FACE_MODEL_DIR": str(empty)},
            "detector_file_missing",
        ),
    )
    for label, env, reason in refusals:
        broken = FaceServer(work, f"broken-{label[0]}", **env)
        try:
            answer = httpx.post(
                f"{broken.base}/face/verify-image",
                headers=KEY,
                timeout=120,
                files=parts(references, "image", "c.png", smoke_face.png(capture), "image/png"),
            )
            got = answer.json().get("error", {}).get("details", {}).get("reason")
            record(
                f"{label} -> refused",
                answer.status_code == 503 and got == reason,
                {"status": answer.status_code, "reason": got},
            )
        finally:
            broken.stop()
            events += broken.events()

    external = [e for e in events if e["external"]]
    report = {
        "negative_control": control,
        "mechanism_proven": mechanism,
        "scenarios": results,
        "audit_events_recorded": len(events),
        "external_attempts_recorded": len(external),
        "processes_recorded": len({e["pid"] for e in events}),
        "all_scenarios_passed": all(r["passed"] for r in results),
        "note": "native code (OpenCV DNN, ONNX) is refused by the sandbox but not recorded",
    }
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
