"""All process and kernel operations are fakes; these tests cannot kill a PID."""

from __future__ import annotations

import copy
import signal
from datetime import UTC, datetime, timedelta

import pytest

from scripts import reload_feature_campaign_at_idle as reload


@pytest.fixture(autouse=True)
def posix_signal_tokens_for_injected_fakes(monkeypatch):
    # Windows lacks these POSIX enum names. Tests still use only FakeProcesses;
    # the real entrypoint rejects non-Linux execution before touching a PID.
    for name, value in (("SIGSTOP", 19), ("SIGCONT", 18), ("SIGKILL", 9)):
        if not hasattr(signal, name):
            monkeypatch.setattr(signal, name, value, raising=False)


class FakeProcesses:
    def __init__(self, paths, deadline):
        self.argv_by_pid = {
            100: [reload.CLI_PYTHON, str(paths.controller), "--watch"],
            101: [reload.CLI_PYTHON, str(paths.controller), "--launch"],
            102: [
                reload.CLI_PYTHON,
                str(paths.root / "scripts/refresh_colab_proxy_tokens.py"),
                "--sessions",
                *reload.SESSIONS,
                "--apply",
                "--watch-until",
                (deadline + timedelta(minutes=5)).isoformat(),
                "--interval-seconds",
                "120",
            ],
            103: [reload.CLI_PYTHON, "foreign.py"],
        }
        self.identities = {
            100: {"ppid": 1, "start_ticks": 1000},
            101: {"ppid": 100, "start_ticks": 1100},
            102: {"ppid": 101, "start_ticks": 1200},
            103: {"ppid": 101, "start_ticks": 1300},
        }
        self.child_map = {100: [101], 101: [102, 103]}
        self.signals = []
        self.on_signal = None

    def argv(self, pid):
        return list(self.argv_by_pid[pid])

    def identity(self, pid):
        return dict(self.identities[pid])

    def children(self, pid):
        return list(self.child_map.get(pid, []))

    def send(self, pid, action):
        self.signals.append((pid, action))
        if self.on_signal:
            self.on_signal(pid, action)


@pytest.fixture
def workspace(tmp_path):
    paths = reload.Paths(root=tmp_path, native=tmp_path / "native", output=tmp_path / "output")
    paths.controller.parent.mkdir(parents=True)
    paths.controller.write_text("# frozen new controller fixture\n")
    current = datetime(2026, 10, 19, 0, 0, tzinfo=UTC)
    deadline = current + timedelta(hours=8)
    state = {
        "supervisor_status": "running",
        "jobs": {"job": {"status": "succeeded"}},
        "active_sessions": {},
        "protected_sessions": {},
        "owned_sessions": list(reload.SESSIONS),
    }
    for path in (paths.native / "state.json", paths.output / "state.json"):
        reload.atomic_json(path, state)
    reload.atomic_json(paths.lease, {"deadline": deadline.isoformat()})
    reload.atomic_json(
        paths.queue,
        {
            "deadline": deadline.isoformat(),
            "sessions": list(reload.SESSIONS),
            "adopt_sessions": [],
            "jobs": [{"id": "job"}],
        },
    )
    reload.atomic_json(
        paths.native / "launch_pid.json",
        {
            "deadline": deadline.isoformat(),
            "sessions": list(reload.SESSIONS),
            "pids": {"controller_watchdog": 100},
        },
    )
    return paths, FakeProcesses(paths, deadline), current, deadline


def run(workspace, probe=None, **kwargs):
    paths, processes, current, _deadline = workspace
    return reload.upgrade_once(
        reload.source_sha(paths.controller),
        paths=paths,
        processes=processes,
        probe=probe or (lambda name, **_: {"health_code": "remote_idle"}),
        now=kwargs.pop("now", lambda: current),
        **kwargs,
    )


def test_exact_idle_controller_only_killed_watchdog_and_foreign_untouched(workspace):
    result = run(workspace)
    assert result["status"] == "controller_killed_for_watchdog_reload"
    assert workspace[1].signals == [
        (101, signal.SIGSTOP),
        (101, signal.SIGKILL),
        (102, signal.SIGTERM),
    ]
    assert result["watchdog_signalled"] is False
    assert result["GPU_reexecuted"] is False
    assert result["remote_kernels_stopped"] is False
    assert result["new_controller_running_verified"] is False


@pytest.mark.parametrize(
    "code", ["remote_busy", "remote_starting", "probe_unavailable", "remote_kernel_missing", None]
)
def test_busy_or_unknown_kernel_always_resumes_without_killing(workspace, code):
    result = run(workspace, probe=lambda name, **_: {"health_code": code})
    assert result["status"] == "deferred_remote_not_verified_idle"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_missing_local_registration_is_allowed_only_at_terminal_owned_boundary(workspace):
    result = run(workspace, probe=lambda name, **_: {"health_code": "local_session_missing"})
    assert result["status"] == "controller_killed_for_watchdog_reload"


@pytest.mark.parametrize("status", sorted(reload.TERMINAL))
def test_every_existing_terminal_status_is_used(workspace, status):
    paths = workspace[0]
    for path in (paths.native / "state.json", paths.output / "state.json"):
        state = reload.read(path)
        state["jobs"]["job"]["status"] = status
        reload.atomic_json(path, state)
    assert run(workspace)["status"] == "controller_killed_for_watchdog_reload"


@pytest.mark.parametrize(
    "field",
    [
        "active_sessions",
        "protected_sessions",
        "cpu_analysis_active_job_ids",
        "cpu_analysis_waiting_job_ids",
    ],
)
def test_active_collection_or_CPU_jobs_prevent_any_signal(workspace, field):
    paths = workspace[0]
    state = reload.read(paths.native / "state.json")
    state[field] = ["busy"]
    reload.atomic_json(paths.native / "state.json", state)
    assert run(workspace)["status"].startswith("waiting_for")
    assert workspace[1].signals == []


def test_new_pending_queue_inventory_prevents_dispatch_race(workspace):
    paths = workspace[0]
    queue = reload.read(paths.queue)
    queue["jobs"].append({"id": "new_pending"})
    reload.atomic_json(paths.queue, queue)
    assert run(workspace)["status"].startswith("waiting_for")
    assert workspace[1].signals == []


def test_dispatch_race_after_pause_resumes(workspace):
    paths, api, _current, _deadline = workspace

    def change(_pid, action):
        if action == signal.SIGSTOP:
            state = reload.read(paths.native / "state.json")
            state["jobs"]["job"]["status"] = "running"
            reload.atomic_json(paths.native / "state.json", state)

    api.on_signal = change
    assert run(workspace)["status"] == "deferred_dispatch_state_changed_after_pause"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_stop_and_expired_lease_before_pause_never_signal(workspace):
    paths, api, _current, deadline = workspace
    assert run(workspace, now=lambda: deadline)["status"] == "lease_expired_no_signals"
    reload.atomic_json(paths.stop, {"stop": True})
    assert run(workspace)["status"] == "stopped_by_user_no_signals"
    assert api.signals == []


def test_stop_arriving_during_health_probe_resumes_instead_of_killing(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        reload.atomic_json(paths.stop, {"stop": True})
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "stopped_by_user_no_signals"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_controller_SHA_changed_during_probe_resumes(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        paths.controller.write_text("# newer unexpected controller\n")
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "controller_source_mismatch_no_signals"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_expiry_during_probe_resumes_without_killing(workspace):
    _paths, api, current, deadline = workspace
    clock = [current]

    def probe(name, **kwargs):
        clock[0] = deadline
        return {"health_code": "remote_idle"}

    assert run(workspace, probe, now=lambda: clock[0])["status"] == "lease_expired_no_signals"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_wrong_source_SHA_before_pause_never_signals(workspace):
    paths, api, current, _deadline = workspace
    result = reload.upgrade_once("0" * 64, paths=paths, processes=api, now=lambda: current)
    assert result["status"] == "controller_source_mismatch_no_signals"
    assert api.signals == []


def test_probe_exception_always_resumes_controller(workspace):
    api = workspace[1]

    def probe(name, **kwargs):
        raise OSError("fake transport failure without sensitive data")

    assert run(workspace, probe)["status"] == "deferred_unverified_state_no_commit"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_mismatched_watchdog_or_ambiguous_child_never_signalled(workspace):
    api = workspace[1]
    original = copy.deepcopy(api.argv_by_pid)
    api.argv_by_pid[100][-1] = "--foreign"
    assert run(workspace)["status"] == "deferred_exact_watchdog_identity_not_verified"
    assert api.signals == []
    api.argv_by_pid = original
    api.argv_by_pid[104] = api.argv_by_pid[101][:]
    api.identities[104] = {"ppid": 100, "start_ticks": 1400}
    api.child_map[100].append(104)
    assert run(workspace)["status"] == "deferred_exactly_one_controller_child_required"
    assert api.signals == []


def test_reused_controller_PID_is_never_signalled_after_identity_change(workspace):
    api = workspace[1]

    def probe(name, **kwargs):
        api.identities[101]["start_ticks"] = 9999
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "deferred_process_identity_changed_before_commit"
    assert api.signals == [(101, signal.SIGSTOP)]


def test_different_credential_session_or_reused_helper_is_not_terminated(workspace):
    api = workspace[1]
    api.argv_by_pid[102][3] = "foreign-session"
    assert run(workspace)["credential_helper_PIDs_terminated"] == []
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGKILL)]


def test_credential_PID_reused_after_controller_kill_is_not_signalled(workspace):
    api = workspace[1]

    def reused(pid, action):
        if pid == 101 and action == signal.SIGKILL:
            api.identities[102]["start_ticks"] = 99999

    api.on_signal = reused
    assert run(workspace)["credential_helper_PIDs_terminated"] == []
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGKILL)]


def test_wait_loop_is_one_second_and_writes_atomic_receipt_without_real_processes(workspace):
    paths, api, current, _deadline = workspace
    codes = iter(["remote_busy"] * 3 + ["remote_idle"] * 3)
    sleeps, writes = [], []
    result = reload.wait_for_idle(
        reload.source_sha(paths.controller),
        paths=paths,
        processes=api,
        probe=lambda name, **_: {"health_code": next(codes)},
        now=lambda: current,
        sleep=sleeps.append,
        write=lambda path, value: writes.append((path, value)),
    )
    assert result["status"] == "controller_killed_for_watchdog_reload"
    assert sleeps == [1]
    assert len(writes) == 2 and all(path == paths.receipt for path, _ in writes)
    assert all("health_codes" in value for _, value in writes)
