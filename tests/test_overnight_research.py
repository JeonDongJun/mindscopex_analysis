from __future__ import annotations

import io
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from experiments.runners.overnight_research import (
    Active,
    PersistenceUnavailable,
    StateLock,
    Supervisor,
    allocation_denied_before_execution,
    atomic_json,
    condition_matches,
    dependency_status,
    parse_deadline,
    validate_plan,
    watchdog,
)


def make_plan(root: Path) -> dict:
    config = root / "screen.toml"
    config.write_text('[run]\nname="screen"\njob="sae_causal_screen"\n', encoding="utf-8")
    return {
        "deadline": "2026-10-05T08:00:00+09:00",
        "session_prefix": "overnight-1004",
        "sessions": ["overnight-1004-a"],
        "jobs": [{"id": "screen", "config": "screen.toml"}],
    }


def make_supervisor(root: Path) -> Supervisor:
    plan = make_plan(root)
    atomic_json(root / "queue.json", plan)
    return Supervisor(root / "queue.json", root / "state.json", root)


def test_deadline_requires_timezone_and_normalizes_to_utc() -> None:
    assert parse_deadline("2026-10-05T08:00:00+09:00") == datetime(2026, 10, 4, 23, tzinfo=UTC)
    with pytest.raises(ValueError, match="timezone"):
        parse_deadline("2026-10-05T08:00:00")


def test_exact_session_allowlist_rejects_prefix_lookalike(tmp_path: Path) -> None:
    plan = make_plan(tmp_path)
    plan["sessions"] = ["overnight-1004-unrelated", "overnight-1004foo"]
    with pytest.raises(ValueError, match="outside supervisor prefix"):
        validate_plan(plan, tmp_path)
    plan["sessions"] = [f"overnight-1004-{i}" for i in range(4)]
    with pytest.raises(ValueError, match="three"):
        validate_plan(plan, tmp_path)


def test_rejects_cycles_and_conditions_outside_artifacts(tmp_path: Path) -> None:
    plan = make_plan(tmp_path)
    plan["jobs"].append({"id": "followup", "config": "screen.toml", "depends_on": ["screen"]})
    plan["jobs"][0]["depends_on"] = ["followup"]
    with pytest.raises(ValueError, match="cycle"):
        validate_plan(plan, tmp_path)
    plan["jobs"][0].pop("depends_on")
    plan["jobs"][1]["when"] = {
        "job": "screen",
        "relative_path": "../private.json",
        "json_key": "rescues",
        "op": ">",
        "value": 0,
    }
    with pytest.raises(ValueError, match="within"):
        validate_plan(plan, tmp_path)


def test_conditional_followup_waits_then_uses_recorded_evidence(tmp_path: Path) -> None:
    atomic_json(tmp_path / "analysis.json", {"summary": {"rescues": 3}})
    condition = {
        "job": "screen",
        "relative_path": "analysis.json",
        "json_key": "summary.rescues",
        "op": ">=",
        "value": 2,
    }
    job = {"id": "replication", "when": condition}
    predecessor = {"status": "running", "run_dir": str(tmp_path)}
    assert dependency_status(job, {"screen": predecessor}) == "waiting"
    predecessor["status"] = "succeeded"
    assert dependency_status(job, {"screen": predecessor}) == "ready"
    condition["value"] = 4
    assert dependency_status(job, {"screen": predecessor}) == "skipped_condition"
    predecessor["status"] = "failed"
    assert dependency_status(job, {"screen": predecessor}) == "blocked_dependency"


def test_condition_symlink_cannot_escape_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    atomic_json(tmp_path / "outside.json", {"rescues": 2})
    try:
        (run / "linked.json").symlink_to(tmp_path / "outside.json")
    except OSError:
        pytest.skip("symlink permission unavailable")
    condition = {"relative_path": "linked.json", "json_key": "rescues", "op": ">", "value": 0}
    with pytest.raises(ValueError, match="escaped"):
        condition_matches(condition, {"run_dir": str(run)})


def test_resume_retains_successes_and_accepts_only_appended_jobs(tmp_path: Path) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.state["jobs"]["screen"]["status"] = "succeeded"
    supervisor.save()
    resumed = Supervisor(tmp_path / "queue.json", tmp_path / "state.json", tmp_path)
    assert resumed.state["jobs"]["screen"]["status"] == "succeeded"
    extended = json.loads((tmp_path / "queue.json").read_text())
    extended["jobs"].append(
        {"id": "replication", "config": "screen.toml", "depends_on": ["screen"]}
    )
    resumed.merge_plan(extended)
    assert [job["id"] for job in resumed.ready_jobs()] == ["replication"]
    extended["jobs"][0]["timeout_seconds"] = 10
    with pytest.raises(ValueError, match="definition changed"):
        resumed.merge_plan(extended)


def test_existing_busy_session_is_never_adopted_even_if_handoff_listed(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.plan["adopt_sessions"] = ["overnight-1004-a"]
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "Status: BUSY", ""),
    )
    with pytest.raises(RuntimeError, match="refusing to adopt"):
        supervisor.reserve("overnight-1004-a")
    assert supervisor.state["owned_sessions"] == []


def test_explicit_idle_handoff_is_owned_and_only_that_session_can_stop(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.plan["adopt_sessions"] = ["overnight-1004-a"]
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "Status: IDLE", "")

    monkeypatch.setattr(supervisor, "command", command)
    supervisor.reserve("overnight-1004-a")
    assert supervisor.stop_session("overnight-1004-a")
    with pytest.raises(ValueError, match="exactly owned"):
        supervisor.stop_session("overnight-1004-b")
    assert calls[-1] == ["colab", "stop", "-s", "overnight-1004-a"]


def test_failed_stop_disables_session_reuse(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.state["owned_sessions"].append("overnight-1004-a")
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, "transport failure", ""),
    )
    assert not supervisor.stop_session("overnight-1004-a")
    assert supervisor.state["unavailable_sessions"] == ["overnight-1004-a"]


def test_recovery_stops_old_remote_before_retry(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.state["owned_sessions"] = ["overnight-1004-a"]
    state = supervisor.state["jobs"]["screen"]
    state.update(status="running", session="overnight-1004-a", attempts=1, max_attempts=2)
    calls = []
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: (
            calls.append(argv) or subprocess.CompletedProcess(argv, 0, "stopped", "")
        ),
    )
    supervisor.recover()
    assert calls == [["colab", "stop", "-s", "overnight-1004-a"]]
    assert state["status"] == "retry_wait"


def test_collection_failure_retries_only_retrieval_without_stopping_vm(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    state = supervisor.state["jobs"]["screen"]
    state.update(
        status="running",
        session="overnight-1004-a",
        attempts=1,
        run_dir=str(tmp_path / "results/runs/run"),
    )
    active = Active(
        "overnight-1004-a", supervisor.plan["jobs"][0], object(), io.StringIO(), "launch", 0, 100
    )
    supervisor.active[active.session] = active
    calls = []
    monkeypatch.setattr(supervisor, "stop_session", lambda _: pytest.fail("stopped completed VM"))
    monkeypatch.setattr(supervisor, "launch", lambda *_: pytest.fail("recomputed answers"))
    monkeypatch.setattr(
        supervisor, "collect", lambda session, job: calls.append((session, job["id"]))
    )
    supervisor.collection_failed(active, "artifact not found")
    assert calls == [(active.session, "screen")]
    assert state["attempts"] == 1


def test_recovery_retains_idle_completed_vm_for_collection(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    run_dir = tmp_path / "results/runs/run"
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / "collection_status.json", {"compute_status": "complete"})
    supervisor.state["owned_sessions"] = ["overnight-1004-a"]
    state = supervisor.state["jobs"]["screen"]
    state.update(
        status="collecting",
        session="overnight-1004-a",
        run_dir=str(run_dir),
        attempts=1,
        max_attempts=2,
    )
    monkeypatch.setattr(supervisor, "stop_session", lambda _: pytest.fail("stopped recoverable VM"))
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Status: IDLE", ""),
    )
    calls = []
    monkeypatch.setattr(supervisor, "collect", lambda session, job: calls.append(session))
    supervisor.recover()
    assert calls == ["overnight-1004-a"]
    assert state["attempts"] == 1


def test_partial_checkpoint_keeps_valid_snapshot_if_new_json_is_incomplete(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    state = supervisor.state["jobs"]["screen"]
    state["attempts"] = 1
    active = Active(
        "overnight-1004-a", supervisor.plan["jobs"][0], object(), io.StringIO(), "launch", 0, 100
    )
    partial = tmp_path / "state_partial/screen"
    partial.mkdir(parents=True)
    atomic_json(partial / "baselines.json", [{"valid": True}])
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )

    def download(argv, **kwargs):
        Path(argv[-1]).write_text("[", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(supervisor, "command", download)
    supervisor.capture_partial(active)
    assert json.loads((partial / "baselines.json").read_text()) == [{"valid": True}]
    assert not list(partial.glob("*.pending"))


def test_lock_prevents_two_supervisors_on_same_manifest(tmp_path: Path) -> None:
    with StateLock(tmp_path / "supervisor.lock"):
        with pytest.raises(OSError):
            with StateLock(tmp_path / "supervisor.lock"):
                pytest.fail("second owner acquired lock")


def test_launch_cannot_overlap_same_session(tmp_path: Path) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.active["overnight-1004-a"] = object()
    with pytest.raises(RuntimeError, match="already"):
        supervisor.spawn("overnight-1004-a", supervisor.plan["jobs"][0], ["unused"], "launch", 1)


def test_scheduler_dispatches_three_sessions_then_advances_without_rerunning_successes(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    plan = supervisor.plan
    plan["sessions"] = [f"overnight-1004-{letter}" for letter in "abc"]
    plan["jobs"] = [{"id": f"job{i}", "config": "screen.toml"} for i in range(5)]
    plan["queue_extension_grace_seconds"] = 0
    # A fresh manifest is used because live edits may not change the session allowlist.
    atomic_json(tmp_path / "queue2.json", plan)
    supervisor = Supervisor(tmp_path / "queue2.json", tmp_path / "state2.json", tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    monkeypatch.setattr("experiments.runners.overnight_research.time.sleep", lambda _: None)
    launches = []
    peaks = []

    class FinishedProcess:
        pid = 0

        def poll(self):
            return 0

    def launch(session, job):
        assert session not in supervisor.active
        launches.append(job["id"])
        state = supervisor.state["jobs"][job["id"]]
        state.update(status="running", attempts=1)
        supervisor.active[session] = Active(
            session, job, FinishedProcess(), io.StringIO(), "launch", 0, 1800
        )
        peaks.append(len(supervisor.active))

    monkeypatch.setattr(supervisor, "launch", launch)
    monkeypatch.setattr(supervisor, "locate_run", lambda _: tmp_path)
    supervisor.run()
    assert max(peaks) == 3
    assert launches == [f"job{i}" for i in range(5)]
    assert all(state["status"] == "succeeded" for state in supervisor.state["jobs"].values())
    assert supervisor.state["supervisor_status"] == "queue_exhausted"


def test_recovery_collection_requests_full_archive_without_model_launch(tmp_path, monkeypatch):
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    state = supervisor.state["jobs"]["screen"]
    state["run_dir"] = str(tmp_path / "results/runs/frozen-completed")
    captured = []
    monkeypatch.setattr(
        supervisor, "spawn",
        lambda session, job, argv, phase, timeout: captured.append((argv, phase)),
    )
    monkeypatch.setattr(supervisor, "launch", lambda *_: pytest.fail("model recomputed"))
    supervisor.collect("overnight-1004-a", supervisor.plan["jobs"][0])
    argv, phase = captured[0]
    assert phase == "collect"
    assert "--collect-only" in argv and "--kernel-full-archive" in argv
    assert argv[argv.index("--collect-only") + 1] == state["run_dir"]
    assert "screen.toml" not in argv
    assert state["collection_attempts"] == 1


def test_deadline_prevents_dispatch_and_marks_pending_work(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 23, tzinfo=UTC),
    )
    monkeypatch.setattr(supervisor, "launch", lambda *_: pytest.fail("started past deadline"))
    supervisor.run()
    assert supervisor.state["supervisor_status"] == "deadline"
    assert supervisor.state["jobs"]["screen"]["status"] == "skipped_deadline"


def test_unknown_remote_after_failed_stop_prevents_retry_anywhere(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    state = supervisor.state["jobs"]["screen"]
    state.update(status="running", session="overnight-1004-a", attempts=1, max_attempts=2)
    job = {**supervisor.plan["jobs"][0], "max_attempts": 2}
    active = Active("overnight-1004-a", job, object(), io.StringIO(), "launch", 0, 1)
    supervisor.active[active.session] = active
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Status: BUSY", ""),
    )
    monkeypatch.setattr(supervisor, "stop_session", lambda _: False)
    supervisor.failed(active, "connection lost")
    assert state["status"] == "failed"


def test_recovery_handles_launcher_spawn_before_state_persisted(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.state["owned_sessions"] = ["overnight-1004-a"]
    assert supervisor.state["jobs"]["screen"]["status"] == "pending"
    calls = []
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: (
            calls.append(argv) or subprocess.CompletedProcess(argv, 0, "stopped", "")
        ),
    )
    supervisor.recover()
    assert calls == [["colab", "stop", "-s", "overnight-1004-a"]]


def test_atomic_replace_retries_reader_lock_without_recreating_temp(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "state.json"
    atomic_json(path, {"old": 1})
    real_replace = os.replace
    sources = []
    pauses = []

    def locked_replace(source, target):
        sources.append(source)
        assert json.loads(Path(source).read_text()) == {"new": 2}
        if len(sources) < 4:
            assert json.loads(path.read_text()) == {"old": 1}
            raise PermissionError(13, "reader lock")
        real_replace(source, target)

    monkeypatch.setattr("experiments.runners.overnight_research.os.replace", locked_replace)
    monkeypatch.setattr("experiments.runners.overnight_research.time.sleep", pauses.append)
    atomic_json(path, {"new": 2})
    assert len(set(sources)) == 1
    assert pauses == [0.1, 0.2, 0.4]
    assert json.loads(path.read_text()) == {"new": 2}
    assert not sources[0].exists()


def test_atomic_replace_failure_preserves_old_state_and_complete_temp(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "state.json"
    atomic_json(path, {"old": 1})
    monkeypatch.setattr(
        "experiments.runners.overnight_research.os.replace",
        lambda *_: (_ for _ in ()).throw(PermissionError(13, "reader lock")),
    )
    monkeypatch.setattr("experiments.runners.overnight_research.time.sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic_json(path, {"new": 2}, replace_attempts=3)
    assert json.loads(path.read_text()) == {"old": 1}
    remaining = list(tmp_path.glob("tmp*"))
    assert len(remaining) == 1
    assert json.loads(remaining[0].read_text()) == {"new": 2}


def test_status_save_lock_does_not_stop_or_fail_active_work(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    state = supervisor.state["jobs"]["screen"]
    state.update(status="running", attempts=1)
    active = Active(
        "overnight-1004-a", supervisor.plan["jobs"][0], object(), io.StringIO(), "launch", 0, 1800
    )
    supervisor.active[active.session] = active
    monkeypatch.setattr(
        "experiments.runners.overnight_research.atomic_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError(13, "reader lock")),
    )
    monkeypatch.setattr(
        supervisor, "stop_session", lambda _: pytest.fail("stopped GPU for state lock")
    )
    assert supervisor.save() is False
    assert not supervisor.persistence_ok
    assert state["status"] == "running"
    assert supervisor.active[active.session] is active
    monkeypatch.setattr(
        "experiments.runners.overnight_research.atomic_json", lambda *_args, **_kwargs: None
    )
    assert supervisor.save() is True
    assert supervisor.persistence_ok


def test_failed_public_snapshot_does_not_block_durable_controller(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    supervisor.status_snapshot = tmp_path / "public.json"
    writes = []

    def write(path, payload, **kwargs):
        writes.append(path)
        if path == supervisor.status_snapshot:
            raise PermissionError(13, "Windows reader lock")

    monkeypatch.setattr("experiments.runners.overnight_research.atomic_json", write)
    assert supervisor.save() is True
    assert supervisor.persistence_ok
    assert writes == [supervisor.state_path, supervisor.status_snapshot]


def test_failed_ownership_write_keeps_job_pending_without_spawning(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, "Session not found", ""),
    )
    monkeypatch.setattr(supervisor, "save", lambda: False)
    with pytest.raises(PersistenceUnavailable):
        supervisor.reserve("overnight-1004-a")
    assert supervisor.state["jobs"]["screen"]["status"] == "pending"
    assert not supervisor.active


def test_watchdog_restarts_unexpected_exit_and_propagates_native_snapshot_paths(
    tmp_path: Path, monkeypatch
) -> None:
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    monkeypatch.setattr("experiments.runners.overnight_research.time.sleep", lambda _: None)
    calls = []

    class FinishedChild:
        pid = 42

        def __init__(self, code):
            self.returncode = code

        def poll(self):
            return self.returncode

    def launch(argv, **kwargs):
        calls.append(argv)
        state = json.loads(supervisor.state_path.read_text())
        state["supervisor_status"] = "supervisor_error" if len(calls) == 1 else "queue_exhausted"
        atomic_json(supervisor.state_path, state)
        return FinishedChild(1 if len(calls) == 1 else 0)

    monkeypatch.setattr("experiments.runners.overnight_research.subprocess.Popen", launch)
    outcome = watchdog(
        supervisor.plan_path,
        supervisor.state_path,
        root=tmp_path,
        status_snapshot=tmp_path / "public.json",
        max_restarts=2,
        retry_delay=0,
    )
    assert outcome == "queue_exhausted"
    assert len(calls) == 2
    assert "--watchdog" not in calls[0]
    assert calls[0][-2:] == ["--status-snapshot", str(tmp_path / "public.json")]


def test_watchdog_never_starts_controller_past_deadline(tmp_path: Path, monkeypatch) -> None:
    supervisor = make_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 5, 12, tzinfo=UTC),
    )
    monkeypatch.setattr(
        "experiments.runners.overnight_research.subprocess.Popen",
        lambda *_args, **_kwargs: pytest.fail("started past deadline"),
    )
    assert watchdog(supervisor.plan_path, supervisor.state_path, root=tmp_path) == "deadline"


def test_allocation_denial_requires_exact_new_session_and_no_remote_execution():
    log = (
        "+ colab new -s overnight-1004-a --gpu G4 (allocation attempt 1/2)\n"
        "[colab] Backend rejected accelerator 'G4'. You may not have quota or "
        "entitlement for this accelerator on your account.\n"
    )
    assert allocation_denied_before_execution(log, "overnight-1004-a")
    assert not allocation_denied_before_execution(log, "overnight-1004-b")
    assert not allocation_denied_before_execution(
        log + "+ colab exec -s overnight-1004-a -f x\n", "overnight-1004-a"
    )
    assert not allocation_denied_before_execution(log + "DONE: model\n", "overnight-1004-a")
    assert not allocation_denied_before_execution(
        log + "+ colab upload -s overnight-1004-a source.zip /content/source.zip\n",
        "overnight-1004-a",
    )
    assert not allocation_denied_before_execution(
        "quota or entitlement for this accelerator", "overnight-1004-a"
    )
    assert not allocation_denied_before_execution(
        "+ colab new -s overnight-1004-a --gpu G4\nAuthentication failed\n", "overnight-1004-a"
    )


def capacity_supervisor(root: Path) -> Supervisor:
    plan = make_plan(root)
    plan["session_retry_seconds"] = 600
    atomic_json(root / "queue.json", plan)
    return Supervisor(root / "queue.json", root / "state.json", root)


def test_capacity_failure_does_not_spend_compute_attempt_or_stop_vm(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    job = supervisor.plan["jobs"][0]
    state = supervisor.state["jobs"][job["id"]]
    log = tmp_path / "allocation.log"
    log.write_text(
        "+ colab new -s overnight-1004-a --gpu G4\n"
        "[colab] Backend rejected accelerator 'G4'. You may not have quota or "
        "entitlement for this accelerator on your account.\n"
    )
    state.update(status="running", attempts=1, log=str(log))
    active = Active("overnight-1004-a", job, object(), io.StringIO(), "launch", 0, 100)
    supervisor.active[active.session] = active
    monkeypatch.setattr(
        supervisor, "stop_session", lambda _: pytest.fail("must not stop capacity VM")
    )
    assert supervisor.capacity_failed(active)
    assert state["status"] == "retry_wait"
    assert state["attempts"] == 0
    assert state["allocation_failures"] == 1
    assert not supervisor.active
    assert supervisor.state["unavailable_sessions"] == []
    # Another already available session may run this same waiting job: only the
    # rejected session, not the entire scientific job, has a cooldown.
    assert supervisor.ready_jobs() == [job]


def test_too_many_assignments_is_capacity_not_scientific_failure():
    assert allocation_denied_before_execution(
        "+ colab new -s overnight-1004-a --gpu G4\nHTTP 412 TooManyAssignmentsError\n",
        "overnight-1004-a",
    )


def test_collection_limit_quarantines_owned_vm_without_recompute(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    job = {**supervisor.plan["jobs"][0], "max_collection_attempts": 1}
    session = "overnight-1004-a"
    supervisor.state["owned_sessions"] = [session]
    state = supervisor.state["jobs"]["screen"]
    state.update(
        status="collecting", run_dir=str(tmp_path), attempts=1, collection_cycle_attempts=1
    )
    active = Active(session, job, object(), io.StringIO(), "collect", 0, 100)
    supervisor.active[session] = active
    monkeypatch.setattr(supervisor, "capture_partial", lambda _: None)
    monkeypatch.setattr(
        supervisor, "stop_session", lambda _: pytest.fail("uncollected VM must be kept")
    )
    monkeypatch.setattr(supervisor, "launch", lambda *_: pytest.fail("must not recompute"))
    supervisor.collection_failed(active, "transfer timeout")
    assert state["status"] == "awaiting_collection"
    assert state["attempts"] == 1
    assert supervisor.state["protected_sessions"] == {session: "screen"}
    assert not supervisor.session_dispatchable(session)
    calls = []
    monkeypatch.setattr(supervisor, "collect", lambda s, j: calls.append((s, j["id"])))
    state["collection_retry_at"] = "2026-10-04T14:00:00+00:00"
    supervisor.retry_preserved_collections()
    assert calls == [(session, "screen")]


def test_remote_health_probe_does_not_call_pruning_cli_status(tmp_path, monkeypatch):
    import experiments.runners.artifact_transport as transport

    supervisor = capacity_supervisor(tmp_path)
    supervisor.plan["remote_health_probes"] = True
    monkeypatch.setattr(
        transport, "probe_existing_kernel", lambda *a, **k: {"health_code": "local_session_missing"}
    )
    monkeypatch.setattr(
        supervisor, "command", lambda *_a, **_k: pytest.fail("CLI status is not a health probe")
    )
    assert supervisor.session_dispatchable("overnight-1004-a")
    supervisor.reserve("overnight-1004-a")
    assert supervisor.state["owned_sessions"] == ["overnight-1004-a"]


def test_capacity_probe_never_dispatches_or_stops_external_busy_or_idle_vm(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "Status: BUSY", "")

    monkeypatch.setattr(supervisor, "command", command)
    assert not supervisor.session_dispatchable("overnight-1004-a")
    assert not supervisor.session_dispatchable("overnight-1004-a")
    assert len(calls) == 1  # bounded cooldown, not one probe every scheduler tick
    assert supervisor.state["owned_sessions"] == []
    assert supervisor.state["jobs"]["screen"]["status"] == "pending"
    supervisor.state["session_retry_at"].clear()
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Status: IDLE", ""),
    )
    assert not supervisor.session_dispatchable("overnight-1004-a")  # idle but external


def test_owned_idle_or_notfound_session_is_reenabled_after_cooldown(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    supervisor.state["owned_sessions"] = ["overnight-1004-a"]
    supervisor.state["unavailable_sessions"] = ["overnight-1004-a"]
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Status: IDLE", ""),
    )
    assert supervisor.session_dispatchable("overnight-1004-a")
    assert supervisor.state["unavailable_sessions"] == []
    supervisor.state["owned_sessions"] = []
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 1, "Session 'overnight-1004-a' not found.", ""
        ),
    )
    assert supervisor.session_dispatchable("overnight-1004-a")


def test_capacity_mode_does_not_retry_model_or_general_error(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    monkeypatch.setattr(
        "experiments.runners.overnight_research.utc_now",
        lambda: datetime(2026, 10, 4, 15, tzinfo=UTC),
    )
    state = supervisor.state["jobs"]["screen"]
    state.update(status="running", attempts=1, max_attempts=2)
    job = {**supervisor.plan["jobs"][0], "max_attempts": 2}
    log = tmp_path / "model.log"
    log.write_text("+ colab exec -s overnight-1004-a -f model.py\nJOB_FAILED returncode=1\n")
    state["log"] = str(log)
    active = Active("overnight-1004-a", job, object(), io.StringIO(), "launch", 0, 100)
    supervisor.active[active.session] = active
    assert not supervisor.capacity_failed(active)
    monkeypatch.setattr(
        supervisor,
        "command",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Status: IDLE", ""),
    )
    monkeypatch.setattr(supervisor, "stop_session", lambda _: True)
    supervisor.failed(active, "launch returned 1")
    assert state["status"] == "failed"
    assert state["attempts"] == 1


def test_all_unavailable_waits_then_dispatches_when_owned_vm_becomes_idle(tmp_path, monkeypatch):
    supervisor = capacity_supervisor(tmp_path)
    supervisor.plan["queue_extension_grace_seconds"] = 0
    atomic_json(supervisor.plan_path, supervisor.plan)
    supervisor.state["owned_sessions"] = ["overnight-1004-a"]
    supervisor.state["unavailable_sessions"] = ["overnight-1004-a"]
    monkeypatch.setattr(supervisor, "recover", lambda: None)
    clock = [datetime(2026, 10, 4, 15, tzinfo=UTC)]
    monkeypatch.setattr("experiments.runners.overnight_research.utc_now", lambda: clock[0])

    def advance(_):
        from datetime import timedelta

        clock[0] += timedelta(seconds=601)

    monkeypatch.setattr("experiments.runners.overnight_research.time.sleep", advance)
    probes = []

    def command(argv, **kwargs):
        probes.append(argv)
        status = "BUSY" if len(probes) == 1 else "IDLE"
        return subprocess.CompletedProcess(argv, 0, "Status: " + status, "")

    monkeypatch.setattr(supervisor, "command", command)
    monkeypatch.setattr(supervisor, "stop_session", lambda _: True)

    class Finished:
        pid = 0

        def poll(self):
            return 0

    launches = []

    def launch(session, job):
        launches.append(job["id"])
        supervisor.state["jobs"][job["id"]].update(status="running", attempts=1)
        supervisor.active[session] = Active(
            session, job, Finished(), io.StringIO(), "launch", 0, 100
        )

    monkeypatch.setattr(supervisor, "launch", launch)
    monkeypatch.setattr(supervisor, "locate_run", lambda _: tmp_path)
    supervisor.run()
    assert launches == ["screen"]
    assert len(probes) == 2
    assert all(argv[1] == "status" for argv in probes)
    assert supervisor.state["jobs"]["screen"]["status"] == "succeeded"
    assert supervisor.state["supervisor_status"] == "queue_exhausted"
