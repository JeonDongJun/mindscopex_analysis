"""Run the owned finite Opus behavioral batch and publish its completion report."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/queues/opus_type_behavior_20261007.json"
OUTPUT = ROOT / "results/analysis/opus_type_behavior_20261007"
SNAPSHOT = OUTPUT / "state.json"
DATASET = ROOT / "experiments/assets/opus_type_expansion_20261007_v2.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/opus_type_behavior_20261007")
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
SESSIONS = ["opus1007-a", "opus1007-b", "opus1007-c"]


def commands(plan, *, now=None):
    now = now or datetime.now(UTC)
    deadline = datetime.fromisoformat(plan["deadline"].replace("Z", "+00:00"))
    if deadline.tzinfo is None or not now < deadline <= now + timedelta(hours=6):
        raise ValueError("Finite_timezone_aware_deadline_within_six_hours_required")
    if plan.get("sessions") != SESSIONS or plan.get("adopt_sessions") != []:
        raise ValueError("Only_three_exact_owned_new_sessions_allowed")
    if plan.get("remote_health_probes") is not True:
        raise ValueError("Exact_read_only_kernel_health_probes_required")
    controller = [
        str(CLI_PYTHON),
        str(ROOT / "experiments/runners/overnight_research.py"),
        "--plan",
        str(PLAN),
        "--state",
        str(NATIVE / "state.json"),
        "--status-snapshot",
        str(SNAPSHOT),
        "--watchdog",
    ]
    refresher = [
        str(CLI_PYTHON),
        str(ROOT / "scripts/refresh_colab_proxy_tokens.py"),
        "--sessions",
        *SESSIONS,
        "--apply",
        "--watch-until",
        (deadline + timedelta(minutes=10)).isoformat(),
        "--interval-seconds",
        "120",
        "--expiry-margin-seconds",
        "600",
    ]
    report = [
        str(CLI_PYTHON),
        str(ROOT / "scripts/summarize_opus_behavior_20261007.py"),
        "--dataset",
        DATASET.relative_to(ROOT).as_posix(),
        "--state",
        str(SNAPSHOT),
        "--output-dir",
        str(OUTPUT),
        "--save",
    ]
    return {"controller": controller, "credential_watch": refresher, "report": report}


def finish_owned(child):
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            # Only the Popen child created by this wrapper, never a cached VM/PID.
            child.kill()
            child.wait(timeout=10)


def run(*, dry_run=False):
    plan = json.loads(PLAN.read_bytes())
    argv = commands(plan)
    if dry_run:
        return {"dry_run": True, "commands": argv, "GPU_or_API_calls": 0}
    if not sys.platform.startswith("linux") or not CLI_PYTHON.is_file():
        raise ValueError("Run_only_in_owned_Colab_enabled_WSL_environment")
    import fcntl

    NATIVE.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        PATH="/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPYCACHEPREFIX=str(NATIVE / "cpu_pycache"),
    )
    controller = refresher = None
    with (NATIVE / "batch_wrapper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            (NATIVE / "batch_controller.log").open("a") as controller_log,
            (NATIVE / "batch_credential_watch.log").open("a") as credential_log,
        ):
            try:
                controller = subprocess.Popen(
                    argv["controller"],
                    cwd=ROOT,
                    env=env,
                    stdout=controller_log,
                    stderr=subprocess.STDOUT,
                )
                refresher = subprocess.Popen(
                    argv["credential_watch"],
                    cwd=ROOT,
                    env=env,
                    stdout=credential_log,
                    stderr=subprocess.STDOUT,
                )
                print(
                    json.dumps(
                        {
                            "status": "finite_batch_started",
                            "sessions": SESSIONS,
                            "controller_pid": controller.pid,
                            "deadline": plan["deadline"],
                            "same_input_models": ["2B", "9B", "27B", "35B-A3B"],
                            "automatic_completion_report": True,
                        }
                    ),
                    flush=True,
                )
                returncode = controller.wait()
            finally:
                finish_owned(controller)
                finish_owned(refresher)
        result = subprocess.run(
            argv["report"],
            cwd=ROOT,
            env=env,
            timeout=180,
            check=False,
        )
    return {
        "status": "batch_wrapper_finished",
        "controller_returncode": returncode,
        "report_returncode": result.returncode,
        "report": str(OUTPUT / "report.html"),
        "completion_requires_full_report_audits": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(dry_run=args.dry_run), ensure_ascii=False))
