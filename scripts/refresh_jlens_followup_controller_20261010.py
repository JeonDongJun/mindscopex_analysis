"""One-time idle-only controller refresh; preserve every owned Colab kernel.

An already imported auditor cannot acquire its on-disk bugfix in the original
controller. Wait for all current computations and collections to finish, verify
the exact local process roles and read-only remote IDLE state, then replace only
the local controller/watchdog. The new controller performs CPU-only re-audits.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.artifact_transport import probe_existing_kernel  # noqa: E402
from experiments.runners.overnight_research import TERMINAL, StateLock  # noqa: E402
from scripts import run_jlens_followup_20261010 as runner  # noqa: E402

OUTPUT = runner.OUTPUT / "controller_refresh_status.json"


def idle_snapshot(state):
    return (
        state.get("supervisor_status") == "running"
        and state.get("producer_error") == "ValueError:Fresh_parent_artifact_audit_not_verified"
        and not state.get("active_sessions")
        and not state.get("cpu_analysis_active_job_ids")
        and not state.get("cpu_analysis_waiting_job_ids")
        and not state.get("protected_sessions")
        and set(state.get("owned_sessions", [])) == set(runner.SESSIONS)
        and bool(state.get("jobs"))
        and all(row.get("status") in TERMINAL for row in state["jobs"].values())
    )


def exact_role(pid, option):
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return option.encode() in argv and str(Path(runner.__file__).resolve()).encode() in argv
    except OSError:
        return False


def inactive(pid):
    try:
        # A zombie no longer holds locks or executes any code.
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].startswith("Z ")
    except FileNotFoundError:
        return True


def wait_inactive(pid):
    limit = time.monotonic() + 5
    while not inactive(pid) and time.monotonic() < limit:
        time.sleep(0.1)
    if not inactive(pid):
        raise RuntimeError("Exact_owned_helper_did_not_exit_within_bound")


def refresh_if_idle():
    if (runner.NATIVE / "stop_requested.json").exists():
        return {"status": "cancelled_by_user_stop"}
    state = runner.read(runner.NATIVE / "state.json")
    if not idle_snapshot(state):
        return {"status": "waiting_for_all_current_GPU_and_collection_jobs"}
    plan = runner.validate_plan(runner.read(runner.QUEUE), runner.ROOT)
    if (
        plan["sessions"] != runner.SESSIONS
        or plan.get("adopt_sessions") != []
        or runner.parse_deadline(plan["deadline"]) != runner.DEADLINE
        or runner.sha(runner.JOB_PATH) != plan["frozen_worker_sha256"]
    ):
        raise ValueError("Exact_owned_protocol_and_frozen_worker_required")
    record = runner.read(runner.NATIVE / "launch_pid.json")
    watchdog = record["pids"]["controller_watchdog"]
    if not exact_role(watchdog, "--watch"):
        raise ValueError("Refusing_to_signal_unverified_watchdog_PID")
    children = Path(f"/proc/{watchdog}/task/{watchdog}/children").read_text().split()
    controllers = [int(pid) for pid in children if exact_role(int(pid), "--launch")]
    if len(controllers) != 1:
        raise ValueError("Exactly_one_owned_controller_child_required")
    controller = controllers[0]
    os.kill(controller, signal.SIGSTOP)
    committed = False
    try:
        # Freeze only dispatch, then recheck to close its launch/state-write race.
        if not idle_snapshot(runner.read(runner.NATIVE / "state.json")):
            return {"status": "deferred_controller_state_changed"}
        health = {
            session: probe_existing_kernel(session, timeout=10).get("health_code")
            for session in runner.SESSIONS
        }
        if set(health.values()) != {"remote_idle"}:
            return {"status": "deferred_unverified_remote_idle", "health_codes": health}
        if (runner.NATIVE / "stop_requested.json").exists():
            return {"status": "cancelled_by_user_stop"}
        if not exact_role(watchdog, "--watch") or not exact_role(controller, "--launch"):
            raise ValueError("Owned_process_identity_changed_before_refresh")
        os.kill(watchdog, signal.SIGTERM)
        wait_inactive(watchdog)
        # Do not leave the old narrow credential refresher running twice.
        children = Path(f"/proc/{controller}/task/{controller}/children").read_text().split()
        helper_path = str(runner.ROOT / "scripts/refresh_colab_proxy_tokens.py").encode()
        for pid in children:
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if helper_path in argv and b"--sessions" in argv:
                    start = argv.index(b"--sessions") + 1
                    names = []
                    for argument in argv[start:]:
                        if argument.startswith(b"--"):
                            break
                        names.append(argument.decode())
                    if names == runner.SESSIONS:
                        os.kill(int(pid), signal.SIGTERM)
            except (OSError, ValueError):
                continue
        os.kill(controller, signal.SIGKILL)
        committed = True
        wait_inactive(controller)
        env = {
            **os.environ,
            "PATH": "/home/jdj98/.local/bin:/usr/local/bin:/usr/bin:/bin",
            "PYTHONPYCACHEPREFIX": str(runner.NATIVE / "pycache"),
        }
        with (runner.NATIVE / "controller_watchdog.log").open("a") as stream:
            child = subprocess.Popen(
                [str(runner.CLI_PYTHON), str(Path(runner.__file__).resolve()), "--watch"],
                cwd=runner.ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        # Read again to preserve the independent deadline reporter's PID.
        record = runner.read(runner.NATIVE / "launch_pid.json")
        record["pids"]["controller_watchdog"] = child.pid
        receipt = {
            "status": "idle_only_local_controller_refreshed",
            "at_utc": runner.utc_now().isoformat(),
            "old_watchdog_pid": watchdog,
            "old_controller_pid": controller,
            "new_watchdog_pid": child.pid,
            "remote_kernels_stopped": False,
            "GPU_reexecuted": False,
            "pending_CPU_reaudit": True,
            "deadline_reporter_pid_preserved": record["pids"]["deadline_report"],
        }
        record.setdefault("idle_controller_refreshes", []).append(receipt)
        runner.atomic_json(runner.NATIVE / "launch_pid.json", record)
        runner.atomic_json(OUTPUT, receipt)
        return receipt
    finally:
        if not committed and exact_role(controller, "--launch"):
            os.kill(controller, signal.SIGCONT)


def main():
    if not sys.platform.startswith("linux"):
        raise ValueError("Native_WSL_only_controller_refresh")
    with StateLock(runner.NATIVE / "controller_refresh.lock"):
        while runner.utc_now() < runner.DEADLINE - timedelta(minutes=20):
            try:
                result = refresh_if_idle()
            except (OSError, ValueError, RuntimeError) as exc:
                result = {"status": "refresh_deferred", "error_class": type(exc).__name__}
            runner.atomic_json(OUTPUT, {**result, "checked_at_utc": runner.utc_now().isoformat()})
            if result["status"] in {
                "idle_only_local_controller_refreshed",
                "cancelled_by_user_stop",
            }:
                print(json.dumps(result))
                return
            time.sleep(15)
        runner.atomic_json(OUTPUT, {"status": "bounded_refresh_window_ended"})


if __name__ == "__main__":
    main()
