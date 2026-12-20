"""Reload only the jweek1024 local controller at a verified idle boundary.

Never allocate, execute, interrupt, or stop a Colab kernel. The existing watchdog
is not signalled: it notices the killed controller and loads the new source on
its ordinary bounded restart. Run only after fixing and freezing the controller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.artifact_transport import probe_existing_kernel  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    atomic_json,
    parse_deadline,
    utc_now,
)

CLI_PYTHON = "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python"
SESSIONS = ("jweek1024-a", "jweek1024-b", "jweek1024-c")
FINAL_STATUSES = {
    "controller_killed_for_watchdog_reload",
    "stopped_by_user_no_commit",
    "lease_expired_no_commit",
    "controller_source_mismatch_no_commit",
    "controller_no_longer_running_no_signals",
}


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    native: Path = Path("/home/jdj98/mindscopex_supervision/weekend_mechanism_20261024")
    output: Path = ROOT / "results/analysis/weekend_mechanism_20261024"

    @property
    def controller(self):
        return self.root / "scripts/run_weekend_mechanism_20261024.py"

    @property
    def queue(self):
        return self.root / "experiments/queues/weekend_mechanism_20261024.json"

    @property
    def assets(self):
        return self.root / "experiments/assets/jlens_followup_20261010/weekend_mechanism_20261024"

    @property
    def lease(self):
        return self.output / "lease.json"

    @property
    def stop(self):
        return self.native / "stop_requested.json"

    @property
    def receipt(self):
        return self.output / "idle_reload_receipt.json"


class ProcessAPI:
    """Small process interface that tests replace entirely; no shell is used."""

    def argv(self, pid):
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return [part.decode() for part in raw.split(b"\0") if part]

    def identity(self, pid):
        # PPID and start ticks distinguish reused PIDs even with identical argv.
        raw = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return {"ppid": int(raw[1]), "start_ticks": int(raw[19])}

    def children(self, pid):
        return [int(item) for item in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]

    def is_stopped(self, pid):
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
        return state in {"T", "t"}

    def send(self, pid, action):
        os.kill(pid, action)


def read(path):
    return json.loads(Path(path).read_bytes())


def source_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def idle_snapshot(state):
    jobs = state.get("jobs")
    return (
        state.get("supervisor_status") == "running"
        and isinstance(jobs, dict)
        and bool(jobs)
        and all(isinstance(row, dict) and row.get("status") in TERMINAL for row in jobs.values())
        and not state.get("active_sessions")
        and not state.get("protected_sessions")
        and not state.get("cpu_analysis_active_job_ids")
        and not state.get("cpu_analysis_waiting_job_ids")
        and isinstance(state.get("owned_sessions"), list)
        and len(state["owned_sessions"]) == len(SESSIONS)
        and set(state["owned_sessions"]) == set(SESSIONS)
    )


def no_staged_future_cohort(paths, plan):
    """A future cycle directory may precede its cohort's atomic JSON commit.

    Never interrupt the old controller between immutable asset/config creation
    and queue publication: otherwise an old configuration could be stranded for
    the replacement controller to inherit. Unknown/symlinked cycle dirs fail shut.
    """
    cycles = plan.get("cycles")
    if not isinstance(cycles, list) or not cycles:
        return False
    indices = [c.get("index") for c in cycles if isinstance(c, dict)]
    if (
        len(indices) != len(cycles)
        or any(type(i) is not int or not 0 <= i <= 255 for i in indices)
        or len(set(indices)) != len(indices)
    ):
        return False
    if not paths.assets.is_dir() or paths.assets.is_symlink():
        return False
    for entry in paths.assets.iterdir():
        match = re.fullmatch(r"c([0-9]{2,3})", entry.name)
        if match is None:
            continue
        index = int(match[1])
        if (
            entry.is_symlink()
            or not entry.is_dir()
            or entry.name != f"c{index:02d}"
            or index not in indices
        ):
            return False
    return True


def boundary(paths, deadline):
    """The native dispatch state is authoritative; its public mirror must agree."""
    native = read(paths.native / "state.json")
    public = read(paths.output / "state.json")
    plan = read(paths.queue)
    jobs = {job["id"] for job in plan["jobs"]}
    return (
        len(jobs) == len(plan["jobs"])
        and all(
            re.fullmatch(
                r"research_20261024_weekend_c[0-9]{2,3}_mechanism_(?:discovery|confirmation)_"
                r"(?:2b|9b|27b|35ba3b)",
                name,
            )
            for name in jobs
        )
        and plan.get("session_prefix") == "jweek1024"
        and native.get("pending_cycle_transition") is None
        and public.get("pending_cycle_transition") is None
        and no_staged_future_cohort(paths, plan)
        and idle_snapshot(native)
        and idle_snapshot(public)
        and set(native["jobs"]) == set(public["jobs"]) == jobs
        and plan.get("sessions") == list(SESSIONS)
        and plan.get("adopt_sessions", []) == []
        and parse_deadline(plan["deadline"]) == deadline
    )


def same_process(api, pid, argv, identity):
    try:
        return api.argv(pid) == argv and api.identity(pid) == identity
    except (OSError, ValueError, UnicodeError):
        return False


def credential_argv(paths, deadline):
    return [
        CLI_PYTHON,
        str(paths.root / "scripts/refresh_colab_proxy_tokens.py"),
        "--sessions",
        *SESSIONS,
        "--apply",
        "--watch-until",
        (deadline + timedelta(minutes=5)).isoformat(),
        "--interval-seconds",
        "120",
    ]


def helper_children(api, controller, expected):
    """Only proven direct credential children may survive the idle boundary."""
    helpers = []
    for pid in api.children(controller):
        identity = api.identity(pid)
        if api.argv(pid) != expected or identity["ppid"] != controller:
            return None
        helpers.append((pid, identity))
    return helpers


def idle_health(probe):
    # Never emit arbitrary probe bodies, URLs, credentials, or error messages.
    health = {}
    for name in SESSIONS:
        response = probe(name, timeout=10)
        code = response.get("health_code") if isinstance(response, dict) else None
        health[name] = (
            code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,70}", code) else "unverified"
        )
    return health


def stop_reason(paths, deadline, now):
    if paths.stop.exists():
        return "stopped_by_user_no_commit"
    if now() >= deadline:
        return "lease_expired_no_commit"
    return None


def upgrade_once(expected_sha256, *, paths=None, processes=None, probe=None, now=utc_now):
    """One fail-closed observation/upgrade; every signal target is injectable."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Frozen_controller_SHA256_argument_required")
    paths = paths or Paths()
    api = processes or ProcessAPI()
    probe = probe or probe_existing_kernel
    paused, killed = False, False
    controller = None
    controller_argv = [CLI_PYTHON, str(paths.controller), "--launch"]
    controller_identity = None
    try:
        deadline = parse_deadline(read(paths.lease)["deadline"])
        reason = stop_reason(paths, deadline, now)
        if reason:
            return {"status": reason}
        if source_sha(paths.controller) != expected_sha256:
            return {"status": "controller_source_mismatch_no_commit"}
        if not boundary(paths, deadline):
            return {"status": "waiting_for_all_jobs_terminal_and_collection_idle"}
        record = read(paths.native / "launch_pid.json")
        if (
            record.get("sessions") != list(SESSIONS)
            or parse_deadline(record["deadline"]) != deadline
        ):
            return {"status": "deferred_process_record_scope_mismatch"}
        watchdog = record["pids"]["controller_watchdog"]
        if type(watchdog) is not int or watchdog < 1:
            return {"status": "deferred_invalid_watchdog_PID"}
        watchdog_argv = [CLI_PYTHON, str(paths.controller), "--watch"]
        if api.argv(watchdog) != watchdog_argv:
            return {"status": "deferred_exact_watchdog_identity_not_verified"}
        watchdog_identity = api.identity(watchdog)
        controllers = []
        for pid in api.children(watchdog):
            if api.argv(pid) == controller_argv and api.identity(pid)["ppid"] == watchdog:
                controllers.append(pid)
        if len(controllers) != 1:
            return {"status": "deferred_exactly_one_controller_child_required"}
        controller = controllers[0]
        controller_identity = api.identity(controller)
        helper_argv = credential_argv(paths, deadline)
        if helper_children(api, controller, helper_argv) is None:
            return {"status": "deferred_controller_has_unverified_live_children"}
        pre_pause_health = idle_health(probe)
        if any(code != "remote_idle" for code in pre_pause_health.values()):
            return {
                "status": "deferred_remote_not_verified_idle",
                "health_codes": pre_pause_health,
                "health_probe_phase": "before_local_pause",
            }
        reason = stop_reason(paths, deadline, now)
        if reason:
            return {"status": reason}
        if not same_process(api, controller, controller_argv, controller_identity):
            return {"status": "deferred_controller_identity_changed"}
        if not same_process(api, watchdog, watchdog_argv, watchdog_identity):
            return {"status": "deferred_watchdog_identity_changed_before_pause"}
        if source_sha(paths.controller) != expected_sha256:
            return {"status": "controller_source_mismatch_no_commit"}
        if not boundary(paths, deadline):
            return {"status": "deferred_dispatch_state_changed_before_pause"}
        api.send(controller, signal.SIGSTOP)
        paused = True
        for _ in range(20):
            if not same_process(api, controller, controller_argv, controller_identity):
                return {"status": "deferred_controller_identity_changed_during_pause"}
            if api.is_stopped(controller):
                break
            time.sleep(0.01)
        else:
            return {"status": "deferred_actual_local_pause_not_verified"}
        if not boundary(paths, deadline):
            return {"status": "deferred_dispatch_state_changed_after_pause"}
        health = idle_health(probe)
        if any(code != "remote_idle" for code in health.values()):
            return {
                "status": "deferred_remote_not_verified_idle",
                "health_codes": health,
                "health_probe_phase": "after_local_pause",
            }
        reason = stop_reason(paths, deadline, now)
        if reason:
            return {"status": reason}
        if source_sha(paths.controller) != expected_sha256:
            return {"status": "controller_source_mismatch_no_commit"}
        if parse_deadline(read(paths.lease)["deadline"]) != deadline:
            return {"status": "deferred_persisted_lease_changed"}
        if (
            not same_process(api, watchdog, watchdog_argv, watchdog_identity)
            or not same_process(api, controller, controller_argv, controller_identity)
            or controller not in api.children(watchdog)
        ):
            return {"status": "deferred_process_identity_changed_before_commit"}
        if not boundary(paths, deadline):
            return {"status": "deferred_state_changed_before_commit"}
        # Save only verified credential child identities. Never inspect or print
        # their credentials, connection cache, URLs, or runtime response bodies.
        helpers = helper_children(api, controller, helper_argv)
        if helpers is None:
            return {"status": "deferred_controller_has_unverified_live_children_after_pause"}
        reason = stop_reason(paths, deadline, now)
        if reason:
            return {"status": reason}
        if source_sha(paths.controller) != expected_sha256 or not same_process(
            api, controller, controller_argv, controller_identity
        ):
            return {"status": "deferred_controller_changed_at_commit"}
        api.send(controller, signal.SIGKILL)
        killed = True
        stopped_helpers = []
        for pid, identity in helpers:
            # A killed parent's child can be reparented; compare start ticks
            # and exact argv, not its now-possibly-changed parent identifier.
            try:
                current = api.identity(pid)
                if (
                    api.argv(pid) == helper_argv
                    and current["start_ticks"] == identity["start_ticks"]
                ):
                    api.send(pid, signal.SIGTERM)
                    stopped_helpers.append(pid)
            except (OSError, ValueError, UnicodeError):
                continue
        return {
            "status": "controller_killed_for_watchdog_reload",
            "at_utc": now().isoformat(),
            "controller_pid": controller,
            "watchdog_pid_preserved": watchdog,
            "controller_source_sha256": expected_sha256,
            "pre_pause_health_codes": pre_pause_health,
            "health_codes": health,
            "credential_helper_PIDs_terminated": stopped_helpers,
            "credential_helper_identity_receipts": [
                {
                    "pid": pid,
                    "ppid_before_reload": identity["ppid"],
                    "start_ticks": identity["start_ticks"],
                    "exact_ARGV_verified": True,
                    "terminated": pid in stopped_helpers,
                }
                for pid, identity in helpers
            ],
            "remote_kernels_stopped": False,
            "GPU_reexecuted": False,
            "watchdog_signalled": False,
            "deadline_reporter_signalled": False,
            "report_watch_signalled": False,
            "new_controller_running_verified": False,
            "next_action": "existing_watchdog_should_restart_within_its_bounded_retry_delay",
        }
    except (OSError, ValueError, KeyError, TypeError, UnicodeError, RuntimeError) as exc:
        return {"status": "deferred_unverified_state_no_commit", "error_class": type(exc).__name__}
    finally:
        if (
            paused
            and not killed
            and same_process(api, controller, controller_argv, controller_identity)
        ):
            api.send(controller, signal.SIGCONT)


def wait_for_idle(
    expected_sha256,
    *,
    paths=None,
    processes=None,
    probe=None,
    now=utc_now,
    sleep=time.sleep,
    write=atomic_json,
):
    paths = paths or Paths()
    while True:
        result = upgrade_once(
            expected_sha256, paths=paths, processes=processes, probe=probe, now=now
        )
        write(paths.receipt, {**result, "checked_at_utc": now().isoformat()})
        if result["status"] in FINAL_STATUSES:
            return result
        sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        raise ValueError("Native_WSL_process_identity_and_signals_required")
    paths = Paths()
    with StateLock(paths.native / "idle_reload.lock"):
        result = wait_for_idle(args.expected_sha256, paths=paths)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
