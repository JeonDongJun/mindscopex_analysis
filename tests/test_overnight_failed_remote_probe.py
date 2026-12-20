"""CPU-only failure diagnostics: exact kernel reads must never prune CLI state."""

from __future__ import annotations

import io
import json
import subprocess
from datetime import UTC, datetime

import pytest

from experiments.runners import artifact_transport, overnight_research
from experiments.runners.overnight_research import Active, Supervisor, atomic_json


@pytest.fixture
def failed_context(tmp_path, monkeypatch):
    (tmp_path / "screen.toml").write_text(
        '[run]\nname="screen"\njob="sae_causal_screen"\n', encoding="utf-8"
    )
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00",
        "session_prefix": "greedy1006",
        "sessions": ["greedy1006-a", "greedy1006-b", "greedy1006-c"],
        "remote_health_probes": True,
        "session_retry_seconds": 600,
        "jobs": [{"id": "screen", "config": "screen.toml", "max_attempts": 2}],
    }
    atomic_json(tmp_path / "queue.json", plan)
    supervisor = Supervisor(tmp_path / "queue.json", tmp_path / "state.json", tmp_path)
    supervisor.state["owned_sessions"] = ["greedy1006-a"]
    state = supervisor.state["jobs"]["screen"]
    state.update(status="running", session="greedy1006-a", attempts=1)
    active = Active(
        "greedy1006-a", plan["jobs"][0], object(), io.StringIO(), "launch", 0, 100
    )
    supervisor.active[active.session] = active
    records = {"events": [], "stops": [], "kills": [], "partials": [], "saves": []}
    monkeypatch.setattr(
        overnight_research, "utc_now", lambda: datetime(2026, 10, 6, 0, tzinfo=UTC)
    )
    monkeypatch.setattr(
        supervisor, "event", lambda kind, **fields: records["events"].append((kind, fields))
    )
    monkeypatch.setattr(supervisor, "save", lambda: records["saves"].append(True))
    monkeypatch.setattr(
        supervisor, "command", lambda *_args, **_kwargs: pytest.fail("unexpected CLI command")
    )

    def stop(session):
        assert session in supervisor.plan["sessions"]
        assert session in supervisor.state["owned_sessions"]
        records["stops"].append(session)
        return True

    monkeypatch.setattr(supervisor, "stop_session", stop)
    monkeypatch.setattr(supervisor, "kill_process", records["kills"].append)
    monkeypatch.setattr(supervisor, "capture_partial", records["partials"].append)
    return supervisor, active, records


def status_event(records):
    return next(fields for name, fields in records["events"] if name == "failed_remote_status")


@pytest.mark.parametrize(
    "health",
    [
        {"health_code": "remote_busy", "execution_state": "busy", "local_running": True},
        {"health_code": "remote_idle", "execution_state": "idle", "local_running": False},
        {"health_code": "remote_kernel_missing", "http_status": 404},
        {"health_code": "remote_auth_rejected", "http_status": 403},
        {"health_code": "remote_state_unknown"},
        {"health_code": "local_session_missing"},
        {"health_code": "probe_unavailable", "error_class": "TimeoutExpired"},
    ],
)
def test_failure_reads_only_exact_owned_kernel_without_cli_status(
    failed_context, monkeypatch, health
):
    supervisor, active, records = failed_context
    probes = []

    def probe(session, *, timeout):
        probes.append((session, timeout))
        return {"source": "jupyter_rest", **health}

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", probe)
    supervisor.failed(active, "model failed")
    assert probes == [("greedy1006-a", 15)]
    assert status_event(records) == {
        "session": "greedy1006-a", "health": {"source": "jupyter_rest", **health}
    }
    assert records["stops"] == ["greedy1006-a"]
    assert supervisor.state["jobs"]["screen"]["status"] == "failed"
    assert supervisor.state["jobs"]["screen"]["attempts"] == 1
    assert active.handle.closed
    assert not supervisor.active


@pytest.mark.parametrize(
    "exception",
    [
        RuntimeError("https://signed.invalid/?token=do-not-log"),
        OSError("Bearer do-not-log"),
        subprocess.TimeoutExpired(["secret-token-command"], 15, output="do-not-log"),
    ],
)
def test_probe_exception_logs_class_only_and_never_falls_back_to_cli(
    failed_context, monkeypatch, exception
):
    supervisor, active, records = failed_context

    def probe(session, *, timeout):
        assert (session, timeout) == ("greedy1006-a", 15)
        raise exception

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", probe)
    supervisor.failed(active, "transport failure")
    assert status_event(records)["health"] == {
        "source": "jupyter_rest",
        "health_code": "probe_unavailable",
        "error_class": type(exception).__name__,
    }
    logged = json.dumps(records["events"])
    assert "do-not-log" not in logged
    assert "signed.invalid" not in logged
    assert "secret-token-command" not in logged
    assert records["stops"] == ["greedy1006-a"]


@pytest.mark.parametrize("health", [None, [], True])
def test_malformed_probe_result_is_typed_unavailable_not_cli_fallback(
    failed_context, monkeypatch, health
):
    supervisor, active, records = failed_context
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *_args, **_kw: health)
    supervisor.failed(active, "model failed")
    assert status_event(records)["health"]["health_code"] == "probe_unavailable"
    assert status_event(records)["health"]["error_class"] == "AttributeError"
    assert records["stops"] == ["greedy1006-a"]


def test_failure_event_filters_unexpected_credentials_and_unsafe_metadata(
    failed_context, monkeypatch
):
    supervisor, active, records = failed_context
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda *_args, **_kwargs: {
            "health_code": "https://invalid/?token=secret",
            "source": "Bearer secret",
            "url": "https://signed.invalid",
            "token": "secret",
            "body": "secret",
            "execution_state": "Bearer secret",
            "local_running": "secret",
            "http_status": True,
            "error_class": "RuntimeError: secret",
        },
    )
    supervisor.failed(active, "model failed")
    assert status_event(records)["health"] == {
        "source": "jupyter_rest", "health_code": "probe_unverified_metadata"
    }
    assert "secret" not in json.dumps(records["events"])


@pytest.mark.parametrize("registration", ["not_owned", "outside_plan", "prefix_lookalike"])
def test_remote_diagnostics_refuse_unowned_names_before_any_side_effect(
    failed_context, monkeypatch, registration
):
    supervisor, active, records = failed_context
    if registration == "not_owned":
        supervisor.state["owned_sessions"] = []
    elif registration == "outside_plan":
        supervisor.plan["sessions"].remove(active.session)
    else:
        active.session = "greedy1006-a-external"
        supervisor.state["owned_sessions"] = [active.session]
    monkeypatch.setattr(
        artifact_transport, "probe_existing_kernel", lambda *_args, **_kw: pytest.fail("probe")
    )
    with pytest.raises(ValueError, match="unowned remote kernel"):
        supervisor.failed(active, "model failed", timed_out=True)
    assert records == {"events": [], "stops": [], "kills": [], "partials": [], "saves": []}
    assert not active.handle.closed
    assert supervisor.state["jobs"]["screen"]["status"] == "running"


def test_timeout_keeps_existing_kill_partial_stop_and_capacity_retry_policy(
    failed_context, monkeypatch
):
    supervisor, active, records = failed_context
    monkeypatch.setattr(
        artifact_transport, "probe_existing_kernel",
        lambda *_args, **_kw: {"health_code": "remote_busy", "execution_state": "busy"},
    )
    supervisor.failed(active, "launch timeout", timed_out=True)
    assert records["kills"] == [active]
    assert records["partials"] == [active]
    assert records["stops"] == [active.session]
    assert supervisor.state["jobs"]["screen"]["status"] == "failed"
    assert supervisor.state["jobs"]["screen"]["attempts"] == 1


@pytest.mark.parametrize("remote_stopped", [True, False])
def test_optional_legacy_retry_math_is_unchanged(failed_context, monkeypatch, remote_stopped):
    supervisor, active, _records = failed_context
    supervisor.plan["session_retry_seconds"] = 0
    monkeypatch.setattr(supervisor, "stop_session", lambda _session: remote_stopped)
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda *_args, **_kw: {"health_code": "remote_idle"},
    )
    supervisor.failed(active, "failure")
    state = supervisor.state["jobs"]["screen"]
    assert state["status"] == ("retry_wait" if remote_stopped else "failed")
    assert state["attempts"] == 1
    assert state["retry_at"] == "2026-10-06T00:00:30+00:00"


@pytest.mark.parametrize("phase", ["collect", "analysis"])
def test_nonlaunch_failures_do_not_probe_or_stop_remote(failed_context, monkeypatch, phase):
    supervisor, active, records = failed_context
    active.phase = phase
    monkeypatch.setattr(
        artifact_transport, "probe_existing_kernel", lambda *_args, **_kw: pytest.fail("probe")
    )
    supervisor.failed(active, "local failure")
    assert records["stops"] == []
    assert all(event != "failed_remote_status" for event, _fields in records["events"])
    assert supervisor.state["jobs"]["screen"]["status"] == "failed"


def test_disabled_remote_health_probes_preserves_legacy_cli_diagnostic(
    failed_context, monkeypatch
):
    supervisor, active, records = failed_context
    supervisor.plan["remote_health_probes"] = False
    calls = []

    def command(argv):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "Status: BUSY", "legacy stderr")

    monkeypatch.setattr(supervisor, "command", command)
    monkeypatch.setattr(
        artifact_transport, "probe_existing_kernel", lambda *_args, **_kw: pytest.fail("probe")
    )
    supervisor.failed(active, "model failed")
    assert calls == [["colab", "status", "-s", "greedy1006-a"]]
    assert status_event(records) == {
        "session": "greedy1006-a", "output": "Status: BUSYlegacy stderr"
    }
    assert records["stops"] == ["greedy1006-a"]


@pytest.mark.parametrize("exception", [OSError("legacy"), subprocess.TimeoutExpired("colab", 20)])
def test_disabled_remote_probe_keeps_legacy_diagnostic_exception_behavior(
    failed_context, monkeypatch, exception
):
    supervisor, active, records = failed_context
    supervisor.plan["remote_health_probes"] = False

    def command(_argv):
        raise exception

    monkeypatch.setattr(supervisor, "command", command)
    monkeypatch.setattr(
        artifact_transport, "probe_existing_kernel", lambda *_args, **_kw: pytest.fail("probe")
    )
    supervisor.failed(active, "model failed")
    assert all(event != "failed_remote_status" for event, _fields in records["events"])
    assert records["stops"] == ["greedy1006-a"]
    assert supervisor.state["jobs"]["screen"]["status"] == "failed"
