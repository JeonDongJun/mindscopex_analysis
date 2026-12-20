"""Extend the owned batch only at a fully collected, stopped-controller boundary."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    atomic_json,
    fingerprint,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts.append_targeted_validation_batch_20261007 import append_jobs  # noqa: E402
from scripts.prepare_targeted_validation_20261007 import (  # noqa: E402
    NATIVE_STATE,
    PREFIX,
    QUEUE,
    SNAPSHOT,
)

DEADLINE = "2026-10-07T07:30:00+09:00"
CLI_PYTHON = "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python"


def extend_stopped(plan, state, additions, *, deadline=DEADLINE):
    if (
        plan.get("session_prefix") != PREFIX
        or state.get("session_prefix") != PREFIX
        or state.get("supervisor_status") not in {"queue_exhausted", "deadline"}
        or state.get("active_sessions")
        or state.get("protected_sessions")
    ):
        raise ValueError("Only_a_stopped_unprotected_owned_batch_can_be_extended")
    if plan["deadline"] != state["deadline"]:
        raise ValueError("Original_deadlines_must_match")
    if parse_deadline(deadline) <= parse_deadline(plan["deadline"]):
        raise ValueError("User_authorized_extension_must_be_later")
    existing = {j["id"]: j for j in plan["jobs"]}
    if set(existing) != set(state["jobs"]):
        raise ValueError("Every_original_job_must_have_a_terminal_receipt")
    for name, prior in state["jobs"].items():
        if prior["status"] not in TERMINAL or prior["fingerprint"] != fingerprint(existing[name]):
            raise ValueError("No_in_progress_or_changed_job_may_be_handed_off")
    result, names = append_jobs(plan, additions)
    result["deadline"] = deadline
    result["queue_extension_grace_seconds"] = 1800
    resumed = copy.deepcopy(state)
    resumed.update(
        deadline=deadline,
        supervisor_status="prepared",
        owned_sessions=[],
        unavailable_sessions=[],
        session_retry_at={},
        active_sessions={},
        protected_sessions={},
    )
    resumed["deadline_extension"] = {
        "from": plan["deadline"],
        "to": deadline,
        "authorization": (
            "User requested meaningful experiments through at least 2026-10-07 07:00 KST"
        ),
        "at_safe_collected_boundary": True,
        "no_model_execution_replayed": True,
        "new_job_ids": names,
    }
    return result, resumed


def running_owner(native):
    """Read process argv only, never signal a controller or an external session."""
    target = str(native)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if (
            any(a.endswith("/experiments/runners/overnight_research.py") for a in argv)
            and "--state" in argv
            and argv[argv.index("--state") + 1] == target
        ):
            return True
    return False


def handoff(proposal_paths, *, wait=False, apply=False):
    if not sys.platform.startswith("linux"):
        raise ValueError("Use_the_owned_native_WSL_controller_environment")
    native = NATIVE_STATE
    last_notice = 0.0
    while True:
        state = json.loads(native.read_bytes())
        stopped = state.get("supervisor_status") in {"queue_exhausted", "deadline"}
        if stopped and not running_owner(native):
            break
        if not wait:
            return {"status": "waiting_for_safe_boundary", "model_execution_interrupted": False}
        if utc_now() >= parse_deadline(DEADLINE):
            raise TimeoutError("Safe_handoff_not_available_before_extended_deadline")
        if time.monotonic() - last_notice >= 60:
            print(
                json.dumps(
                    {"status": "waiting_for_collected_boundary", "utc": utc_now().isoformat()}
                ),
                flush=True,
            )
            last_notice = time.monotonic()
        time.sleep(5)
    additions = []
    for path in proposal_paths:
        proposal = json.loads(Path(path).read_bytes())
        additions.extend(proposal.get("new_jobs", proposal.get("jobs", [])))
    queue_path = ROOT / QUEUE
    before = queue_path.read_bytes()
    plan, resumed = extend_stopped(json.loads(before), state, additions)
    validate_plan(plan, ROOT)
    if not apply:
        return {"status": "safe_boundary_ready", "deadline": DEADLINE, "new_jobs": len(additions)}
    from experiments.runners.artifact_transport import probe_existing_kernel

    health = {s: probe_existing_kernel(s, timeout=10) for s in state["owned_sessions"]}
    if any(h.get("health_code") != "local_session_missing" for h in health.values()):
        raise ValueError("Prior_owned_sessions_must_be_confirmed_stopped_before_handoff")
    with StateLock(native.with_suffix(".handoff.lock")):
        if (
            running_owner(native)
            or queue_path.read_bytes() != before
            or json.loads(native.read_bytes()) != state
        ):
            raise ValueError("Controller_or_queue_changed_during_safe_handoff")
        resumed["deadline_extension"]["at_utc"] = datetime.now().astimezone().isoformat()
        atomic_json(native, resumed)
        atomic_json(ROOT / SNAPSHOT, resumed)
        atomic_json(queue_path, plan)
        atomic_json(
            native.parent / "deadline_extension_receipt.json", resumed["deadline_extension"]
        )
        argv = [
            CLI_PYTHON,
            str(ROOT / "experiments/runners/overnight_research.py"),
            "--plan",
            str(queue_path),
            "--state",
            str(native),
            "--status-snapshot",
            str(ROOT / SNAPSHOT),
            "--watchdog",
        ]
        child = subprocess.Popen(
            argv,
            cwd=ROOT,
            start_new_session=True,
            stdout=(native.parent / "supervisor.stdout.log").open("ab"),
            stderr=(native.parent / "supervisor.stderr.log").open("ab"),
        )
    return {
        "status": "extended_controller_started",
        "pid": child.pid,
        "deadline": DEADLINE,
        "new_jobs": len(additions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, action="append", required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(handoff(args.proposal, wait=args.wait, apply=args.apply)), flush=True)


if __name__ == "__main__":
    main()
