"""CPU-only no-GPU-stop and exact local process identity guard tests."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import refresh_jlens_followup_controller_20261010 as refresh


@pytest.fixture(autouse=True)
def linux_signal_constants_for_mocked_windows_checks(monkeypatch):
    for name, number in (("SIGSTOP", 19), ("SIGCONT", 18), ("SIGKILL", 9)):
        if not hasattr(refresh.signal, name):
            monkeypatch.setattr(refresh.signal, name, number, raising=False)


def idle_state():
    return {
        "supervisor_status": "running",
        "producer_error": "ValueError:Fresh_parent_artifact_audit_not_verified",
        "owned_sessions": list(refresh.runner.SESSIONS),
        "active_sessions": {},
        "cpu_analysis_active_job_ids": [],
        "cpu_analysis_waiting_job_ids": [],
        "protected_sessions": {},
        "jobs": {"completed": {"status": "succeeded"}, "cpu_error": {"status": "failed"}},
    }


def test_refresh_only_after_every_compute_and_collection_ends():
    assert refresh.idle_snapshot(idle_state())
    for field, value in (
        ("active_sessions", {"jfollow1010-a": "still_computing"}),
        ("cpu_analysis_active_job_ids", ["cpu_running"]),
        ("cpu_analysis_waiting_job_ids", ["audit_waiting"]),
        ("protected_sessions", {"jfollow1010-a": "uncollected"}),
        ("owned_sessions", ["foreign"]),
        ("producer_error", None),
        ("supervisor_status", "interrupted"),
    ):
        state = idle_state()
        state[field] = value
        assert not refresh.idle_snapshot(state)
    state = idle_state()
    state["jobs"]["new_pending"] = {"status": "pending"}
    assert not refresh.idle_snapshot(state)


@pytest.mark.parametrize("state", [idle_state(), copy.deepcopy(idle_state())])
def test_busy_controller_snapshot_never_signals_process_or_remote(state):
    state["active_sessions"] = {"jfollow1010-a": "running"}
    with (
        patch.object(refresh.runner.Path, "exists", return_value=False),
        patch.object(refresh.runner, "read", return_value=state),
        patch.object(refresh.os, "kill") as kill,
        patch.object(refresh, "probe_existing_kernel") as probe,
    ):
        result = refresh.refresh_if_idle()
    assert result["status"] == "waiting_for_all_current_GPU_and_collection_jobs"
    kill.assert_not_called()
    probe.assert_not_called()


def test_user_stop_never_signals_or_restarts():
    with (
        patch.object(refresh.runner.Path, "exists", return_value=True),
        patch.object(refresh.os, "kill") as kill,
        patch.object(refresh.subprocess, "Popen") as spawn,
    ):
        assert refresh.refresh_if_idle()["status"] == "cancelled_by_user_stop"
    kill.assert_not_called()
    spawn.assert_not_called()


def test_role_identity_checks_exact_script_not_only_flag():
    path = str(refresh.runner.Path(refresh.runner.__file__).resolve()).encode()
    with patch.object(
        refresh.Path, "read_bytes", return_value=b"python\0" + path + b"\0--launch\0"
    ):
        assert refresh.exact_role(100, "--launch")
        assert not refresh.exact_role(100, "--watch")
    with patch.object(refresh.Path, "read_bytes", return_value=b"python\0/foreign.py\0--launch\0"):
        assert not refresh.exact_role(100, "--launch")


@pytest.mark.parametrize("health_code", ["remote_busy", "local_session_missing", None])
def test_unverified_or_busy_remote_never_terminates_controller(health_code):
    plan = {
        "sessions": refresh.runner.SESSIONS,
        "adopt_sessions": [],
        "deadline": refresh.runner.DEADLINE.isoformat(),
        "frozen_worker_sha256": "fixed",
    }
    record = {"pids": {"controller_watchdog": 200, "deadline_report": 300}}
    with (
        patch.object(refresh.Path, "exists", return_value=False),
        patch.object(
            refresh.runner, "read", side_effect=[idle_state(), plan, record, idle_state()]
        ),
        patch.object(refresh.runner, "validate_plan", return_value=plan),
        patch.object(refresh.runner, "sha", return_value="fixed"),
        patch.object(refresh.Path, "read_text", return_value="201"),
        patch.object(refresh, "exact_role", return_value=True),
        patch.object(refresh, "probe_existing_kernel", return_value={"health_code": health_code}),
        patch.object(refresh.os, "kill") as kill,
        patch.object(refresh.subprocess, "Popen") as spawn,
    ):
        result = refresh.refresh_if_idle()
    assert result["status"] == "deferred_unverified_remote_idle"
    assert kill.call_args_list == [
        ((201, refresh.signal.SIGSTOP),),
        ((201, refresh.signal.SIGCONT),),
    ]
    spawn.assert_not_called()


def test_success_refresh_signals_only_exact_local_roles_and_preserves_deadline_pid(tmp_path):
    plan = {
        "sessions": refresh.runner.SESSIONS,
        "adopt_sessions": [],
        "deadline": refresh.runner.DEADLINE.isoformat(),
        "frozen_worker_sha256": "fixed",
    }
    record = {"pids": {"controller_watchdog": 200, "deadline_report": 300}}
    with (
        patch.object(refresh.Path, "exists", return_value=False),
        patch.object(
            refresh.runner, "read", side_effect=[idle_state(), plan, record, idle_state(), record]
        ),
        patch.object(refresh.runner, "validate_plan", return_value=plan),
        patch.object(refresh.runner, "sha", return_value="fixed"),
        patch.object(refresh.runner, "NATIVE", tmp_path),
        patch.object(refresh.Path, "read_text", return_value="201"),
        patch.object(refresh.Path, "read_bytes", side_effect=OSError),
        patch.object(refresh, "exact_role", return_value=True),
        patch.object(refresh, "probe_existing_kernel", return_value={"health_code": "remote_idle"}),
        patch.object(refresh, "wait_inactive"),
        patch.object(refresh.os, "kill") as kill,
        patch.object(refresh.subprocess, "Popen", return_value=SimpleNamespace(pid=400)) as spawn,
        patch.object(refresh.runner, "atomic_json"),
    ):
        result = refresh.refresh_if_idle()
    assert result["status"] == "idle_only_local_controller_refreshed"
    assert result["deadline_reporter_pid_preserved"] == 300
    assert result["remote_kernels_stopped"] is False
    assert result["GPU_reexecuted"] is False
    assert [args[0][0] for args in kill.call_args_list] == [201, 200, 201]
    assert spawn.call_args.args[0][-1] == "--watch"
