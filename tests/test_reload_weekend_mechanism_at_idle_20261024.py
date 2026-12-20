"""All process and kernel operations are fakes; these tests cannot kill a PID."""

from __future__ import annotations

import copy
import signal
from datetime import UTC, datetime, timedelta

import pytest

from scripts import reload_weekend_mechanism_at_idle_20261024 as reload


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
            103: {"ppid": 999, "start_ticks": 1300},
        }
        self.child_map = {100: [101], 101: [102]}
        self.signals = []
        self.stopped = set()
        self.on_signal = None

    def argv(self, pid):
        return list(self.argv_by_pid[pid])

    def identity(self, pid):
        return dict(self.identities[pid])

    def children(self, pid):
        return list(self.child_map.get(pid, []))

    def send(self, pid, action):
        self.signals.append((pid, action))
        if action == signal.SIGSTOP:
            self.stopped.add(pid)
        elif action in {signal.SIGCONT, signal.SIGKILL}:
            self.stopped.discard(pid)
        if self.on_signal:
            self.on_signal(pid, action)

    def is_stopped(self, pid):
        return pid in self.stopped


@pytest.fixture
def workspace(tmp_path):
    paths = reload.Paths(root=tmp_path, native=tmp_path / "native", output=tmp_path / "output")
    paths.controller.parent.mkdir(parents=True)
    paths.controller.write_text("# frozen new controller fixture\n")
    current = datetime(2026, 10, 24, 0, 0, tzinfo=UTC)
    deadline = current + timedelta(hours=8)
    state = {
        "supervisor_status": "running",
        "jobs": {"research_20261024_weekend_c00_mechanism_discovery_9b": {"status": "succeeded"}},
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
            "session_prefix": "jweek1024",
            "cycles": [{"index": 0}],
            "adopt_sessions": [],
            "jobs": [{"id": "research_20261024_weekend_c00_mechanism_discovery_9b"}],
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
    reload.atomic_json(paths.assets / "c00/cohort.json", {"CPU_fixture": True})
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
    assert workspace[1].signals == []
    assert result["health_probe_phase"] == "before_local_pause"


def test_missing_local_registration_is_not_proof_of_remote_idle(workspace):
    result = run(workspace, probe=lambda name, **_: {"health_code": "local_session_missing"})
    assert result["status"] == "deferred_remote_not_verified_idle"
    assert workspace[1].signals == []


@pytest.mark.parametrize("status", sorted(reload.TERMINAL))
def test_every_existing_terminal_status_is_used(workspace, status):
    paths = workspace[0]
    for path in (paths.native / "state.json", paths.output / "state.json"):
        state = reload.read(path)
        state["jobs"]["research_20261024_weekend_c00_mechanism_discovery_9b"]["status"] = status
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
            state["jobs"]["research_20261024_weekend_c00_mechanism_discovery_9b"]["status"] = (
                "running"
            )
            reload.atomic_json(paths.native / "state.json", state)

    api.on_signal = change
    assert run(workspace)["status"] == "deferred_dispatch_state_changed_after_pause"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_stop_and_expired_lease_before_pause_never_signal(workspace):
    paths, api, _current, deadline = workspace
    assert run(workspace, now=lambda: deadline)["status"] == "lease_expired_no_commit"
    reload.atomic_json(paths.stop, {"stop": True})
    assert run(workspace)["status"] == "stopped_by_user_no_commit"
    assert api.signals == []


def test_stop_arriving_during_health_probe_resumes_instead_of_killing(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        reload.atomic_json(paths.stop, {"stop": True})
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "stopped_by_user_no_commit"
    assert api.signals == []


def test_controller_SHA_changed_during_probe_resumes(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        paths.controller.write_text("# newer unexpected controller\n")
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "controller_source_mismatch_no_commit"
    assert api.signals == []


def test_expiry_during_probe_resumes_without_killing(workspace):
    _paths, api, current, deadline = workspace
    clock = [current]

    def probe(name, **kwargs):
        clock[0] = deadline
        return {"health_code": "remote_idle"}

    assert run(workspace, probe, now=lambda: clock[0])["status"] == "lease_expired_no_commit"
    assert api.signals == []


def test_wrong_source_SHA_before_pause_never_signals(workspace):
    paths, api, current, _deadline = workspace
    result = reload.upgrade_once("0" * 64, paths=paths, processes=api, now=lambda: current)
    assert result["status"] == "controller_source_mismatch_no_commit"
    assert api.signals == []


def test_probe_exception_always_resumes_controller(workspace):
    api = workspace[1]

    def probe(name, **kwargs):
        raise OSError("fake transport failure without sensitive data")

    assert run(workspace, probe)["status"] == "deferred_unverified_state_no_commit"
    assert api.signals == []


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

    assert run(workspace, probe)["status"] == "deferred_controller_identity_changed"
    assert api.signals == []


def test_different_credential_session_or_reused_helper_is_not_terminated(workspace):
    api = workspace[1]
    api.argv_by_pid[102][3] = "foreign-session"
    assert run(workspace)["status"] == "deferred_controller_has_unverified_live_children"
    assert api.signals == []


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
    codes = iter(["remote_busy"] * 3 + ["remote_idle"] * 6)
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


def test_remote_busy_appearing_after_actual_pause_resumes_without_kill(workspace):
    api = workspace[1]
    names = []

    def probe(name, **kwargs):
        names.append(name)
        return {"health_code": "remote_busy" if api.is_stopped(101) else "remote_idle"}

    value = run(workspace, probe)
    assert value["status"] == "deferred_remote_not_verified_idle"
    assert value["health_probe_phase"] == "after_local_pause"
    assert names == list(reload.SESSIONS) * 2
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_unobserved_actual_pause_is_never_committed(workspace):
    api = workspace[1]
    api.is_stopped = lambda pid: False
    assert run(workspace)["status"] == "deferred_actual_local_pause_not_verified"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_source_change_after_pause_aborts_and_resumes(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        if api.is_stopped(101):
            paths.controller.write_text("# unexpected changed source after pause\n")
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "controller_source_mismatch_no_commit"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_reused_controller_after_pause_is_neither_killed_nor_resumed(workspace):
    api = workspace[1]

    def probe(name, **kwargs):
        if api.is_stopped(101):
            api.identities[101]["start_ticks"] = 99999
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "deferred_process_identity_changed_before_commit"
    assert api.signals == [(101, signal.SIGSTOP)]


def test_noncredential_child_race_after_pause_resumes_without_signalling_child(workspace):
    api = workspace[1]

    def appeared(pid, action):
        if pid == 101 and action == signal.SIGSTOP:
            api.child_map[101].append(103)

    api.on_signal = appeared
    assert (
        run(workspace)["status"] == "deferred_controller_has_unverified_live_children_after_pause"
    )
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_queue_change_during_pre_pause_health_prevents_any_signal(workspace):
    paths, api, _current, _deadline = workspace

    def probe(name, **kwargs):
        plan = reload.read(paths.queue)
        if len(plan["jobs"]) == 1:
            plan["jobs"].append({"id": "research_20261024_weekend_c01_mechanism_discovery_9b"})
            reload.atomic_json(paths.queue, plan)
        return {"health_code": "remote_idle"}

    assert run(workspace, probe)["status"] == "deferred_dispatch_state_changed_before_pause"
    assert api.signals == []


def test_health_output_is_whitelisted_never_arbitrary_runtime_body(workspace):
    value = run(workspace, lambda name, **kwargs: {"health_code": "not-a-health-code?fake"})
    assert value["health_codes"] == dict.fromkeys(reload.SESSIONS, "unverified")
    assert workspace[1].signals == []


def test_exact_credential_ownership_receipt_is_kept_and_watchdog_never_signalled(workspace):
    value = run(workspace)
    assert value["credential_helper_identity_receipts"] == [
        {
            "pid": 102,
            "ppid_before_reload": 101,
            "start_ticks": 1200,
            "exact_ARGV_verified": True,
            "terminated": True,
        }
    ]
    assert value["watchdog_pid_preserved"] == 100
    assert 100 not in [pid for pid, _ in workspace[1].signals]
    assert (
        value["pre_pause_health_codes"]
        == value["health_codes"]
        == dict.fromkeys(
            reload.SESSIONS,
            "remote_idle",
        )
    )


def test_old_campaign_or_foreign_sessions_are_rejected_before_probe_or_signal(workspace):
    paths, api, _current, _deadline = workspace
    queue = reload.read(paths.queue)
    queue["sessions"] = ["jiter1018-a", "jiter1018-b", "jiter1018-c"]
    reload.atomic_json(paths.queue, queue)

    def forbidden(*args, **kwargs):
        raise AssertionError("foreign campaign must not trigger any kernel probe")

    assert run(workspace, forbidden)["status"].startswith("waiting_for")
    assert api.signals == []


@pytest.mark.parametrize("where", ["native", "output"])
def test_pending_cycle_journal_prevents_reload_before_probe(workspace, where):
    paths, api, _current, _deadline = workspace
    state_path = getattr(paths, where) / "state.json"
    state = reload.read(state_path)
    state["pending_cycle_transition"] = {"plan": "not_yet_committed"}
    reload.atomic_json(state_path, state)
    assert run(workspace)["status"].startswith("waiting_for")
    assert api.signals == []


@pytest.mark.parametrize("cohort_written", [False, True])
def test_future_cycle_directory_or_cohort_prevents_reload(workspace, cohort_written):
    paths, api, _current, _deadline = workspace
    (paths.assets / "c01").mkdir()
    if cohort_written:
        reload.atomic_json(paths.assets / "c01/cohort.json", {"future": True})
    assert run(workspace)["status"].startswith("waiting_for")
    assert api.signals == []


def test_staged_future_cohort_created_during_pause_resumes_controller(workspace):
    paths, api, _current, _deadline = workspace

    def staged(pid, action):
        if pid == 101 and action == signal.SIGSTOP:
            reload.atomic_json(paths.assets / "c01/cohort.json", {"future": True})

    api.on_signal = staged
    assert run(workspace)["status"] == "deferred_dispatch_state_changed_after_pause"
    assert api.signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_committed_historical_cycle_directory_is_not_staged_future_work(workspace):
    paths, _api, _current, _deadline = workspace
    reload.atomic_json(paths.assets / "c01/cohort.json", {"now_committed": True})
    plan = reload.read(paths.queue)
    plan["cycles"].append({"index": 1})
    reload.atomic_json(paths.queue, plan)
    assert run(workspace)["status"] == "controller_killed_for_watchdog_reload"
