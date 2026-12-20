"""Lightweight fake-process coverage; no Colab, models, or real auditors run."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.runners import overnight_research as engine


class Process:
    def __init__(self, pid=100, returncode=None):
        self.pid = pid
        self.returncode = returncode

    def poll(self):
        return self.returncode


def supervisor(tmp_path, monkeypatch, steps=1):
    now = datetime(2030, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(engine, "utc_now", lambda: now)
    jobs = []
    for index in range(3):
        name = f"job{index}"
        (tmp_path / f"{name}.toml").write_text(
            f'[run]\nname="{name}"\njob="fake_science"\n', encoding="utf8")
        jobs.append({"id": name, "config": f"{name}.toml", "max_attempts": 2,
                     "analysis": [{"argv": ["{python}", "audit.py", "{run_dir}", str(step)],
                                   "timeout_seconds": 300} for step in range(steps)]})
    plan = {"deadline": (now + timedelta(hours=3)).isoformat(), "session_prefix": "test-cpu",
            "sessions": [f"test-cpu-{i}" for i in range(3)], "jobs": jobs}
    engine.atomic_json(tmp_path / "queue.json", plan)
    value = engine.Supervisor(tmp_path / "queue.json", tmp_path / "state.json", tmp_path)
    monkeypatch.setattr(value, "event", lambda *args, **kwargs: None)
    value.state["owned_sessions"] = plan["sessions"][:]
    for index, job in enumerate(value.plan["jobs"]):
        run = tmp_path / "results/runs" / f"run{index}"
        run.mkdir(parents=True)
        value.state["jobs"][job["id"]].update(run_dir=str(run), attempts=1,
                                              session=plan["sessions"][index])
    return value


def fake_spawn(monkeypatch):
    calls = []

    def popen(argv, **kwargs):
        process = Process(100 + len(calls))
        calls.append((argv, kwargs, process))
        return process

    monkeypatch.setattr(engine.subprocess, "Popen", popen)
    return calls


def enqueue_all(value):
    for session, job in zip(value.plan["sessions"], value.plan["jobs"], strict=True):
        value.queue_analysis(engine.AnalysisWaiting(session, job, 0))


def test_three_finished_launches_start_one_cpu_and_retain_all_leases(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    original = copy.deepcopy(value.plan["jobs"])
    fingerprints = {k: v["fingerprint"] for k, v in value.state["jobs"].items()}
    calls = fake_spawn(monkeypatch)
    for session, job in zip(value.plan["sessions"], value.plan["jobs"], strict=True):
        value.active[session] = engine.Active(session, job, Process(returncode=0), io.StringIO(),
                                               "launch", 0, 100)
    monkeypatch.setattr(value, "locate_run",
                        lambda active: Path(value.state["jobs"][active.job["id"]]["run_dir"]))
    value.poll_active()
    assert len(calls) == 1
    assert len(value.active) == 1 and len(value.analysis_waiting) == 2
    assert value.state["cpu_analysis_active_job_ids"] == ["job0"]
    assert value.state["cpu_analysis_waiting_job_ids"] == ["job1", "job2"]
    assert all(not value.session_dispatchable(session) for session in value.plan["sessions"])
    assert value.plan["jobs"] == original
    assert {k: v["fingerprint"] for k, v in value.state["jobs"].items()} == fingerprints
    assert calls[0][0] == [sys.executable, "audit.py", str(tmp_path / "results/runs/run0"), "0"]


def test_wait_does_not_consume_timeout_and_fifo_preserves_multistep_order(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch, steps=2)
    calls = fake_spawn(monkeypatch)
    clock = [1.0]
    monkeypatch.setattr(engine.time, "monotonic", lambda: clock[0])
    enqueue_all(value)
    clock[0] = 100000.0
    value.start_waiting_analysis()
    assert value.active["test-cpu-0"].started == 100000.0
    assert value.active["test-cpu-0"].timeout == 300
    calls[0][2].returncode = 0
    value.poll_active()
    assert calls[1][0][-2:] == [str(tmp_path / "results/runs/run1"), "0"]
    assert value.state["jobs"]["job0"]["status"] == "analysis_waiting"
    assert value.analysis_waiting["test-cpu-0"].analysis_index == 1
    for _ in range(5):
        calls[-1][2].returncode = 0
        value.poll_active()
    assert [argv[-1] for argv, _, _ in calls] == ["0", "0", "0", "1", "1", "1"]
    assert all(v["status"] == "succeeded" for v in value.state["jobs"].values())


@pytest.mark.parametrize("returncode", [1, 75])
def test_analysis_failure_never_stops_or_reexecutes_completed_model(
        tmp_path, monkeypatch, returncode):
    value = supervisor(tmp_path, monkeypatch)
    calls = fake_spawn(monkeypatch)
    monkeypatch.setattr(value, "stop_session", lambda *_: pytest.fail("remote stop"))
    monkeypatch.setattr(value, "launch", lambda *_: pytest.fail("model reexecution"))
    monkeypatch.setattr(value, "collect", lambda *_: pytest.fail("unneeded GPU retrieval"))
    enqueue_all(value)
    value.start_waiting_analysis()
    calls[0][2].returncode = returncode
    value.poll_active()
    assert value.state["jobs"]["job0"]["status"] == "failed"
    assert value.state["jobs"]["job0"]["attempts"] == 1
    assert calls[1][0][2].endswith("run1")


def test_direct_second_cpu_spawn_is_rejected(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    calls = fake_spawn(monkeypatch)
    value.queue_analysis(engine.AnalysisWaiting("test-cpu-0", value.plan["jobs"][0], 0))
    value.start_waiting_analysis()
    with pytest.raises(RuntimeError, match="only one"):
        value.spawn("test-cpu-1", value.plan["jobs"][1], ["never"], "analysis", 300)
    assert len(calls) == 1


@pytest.mark.parametrize("reason", ["persistence", "stopping", "deadline"])
def test_waiting_is_not_spawned_when_guard_denies(tmp_path, monkeypatch, reason):
    value = supervisor(tmp_path, monkeypatch)
    calls = fake_spawn(monkeypatch)
    enqueue_all(value)
    if reason == "persistence":
        value.persistence_ok = False
    elif reason == "stopping":
        value.stopping = True
    else:
        value.stop_at = engine.utc_now()
    value.start_waiting_analysis()
    assert calls == [] and len(value.analysis_waiting) == 3


def test_timeout_is_capped_at_real_start_deadline(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    fake_spawn(monkeypatch)
    value.stop_at = engine.utc_now() + timedelta(seconds=123)
    value.queue_analysis(engine.AnalysisWaiting("test-cpu-0", value.plan["jobs"][0], 0))
    value.start_waiting_analysis()
    assert value.active["test-cpu-0"].timeout == 123


def test_cleanup_waiting_keeps_full_files_and_never_kills_nonexistent_cpu(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    marker = tmp_path / "results/runs/run0/full.bin"
    marker.write_bytes(b"preserved")
    enqueue_all(value)
    monkeypatch.setattr(value, "kill_process", lambda *_: pytest.fail("no CPU was started"))
    monkeypatch.setattr(value, "stop_session", lambda *_: True)
    value.cleanup("deadline")
    assert marker.read_bytes() == b"preserved"
    assert not value.analysis_waiting
    assert all(v["status"] == "skipped_deadline" for v in value.state["jobs"].values())


def raw_json(value):
    return json.dumps(value, sort_keys=True).encode()


def full_fixture(value, index=0):
    job = value.plan["jobs"][index]
    state = value.state["jobs"][job["id"]]
    run = Path(state["run_dir"])
    config_raw = (value.root / job["config"]).read_bytes()
    driver = "fake_job.py"
    (value.root / driver).write_bytes(b"# frozen driver\n")
    (run / "config.toml").write_bytes(config_raw)
    with zipfile.ZipFile(run / "source.zip", "w") as packed:
        packed.writestr(job["config"], config_raw)
        packed.writestr(driver, b"# frozen driver\n")
    remote = f"/content/mindscopex_artifacts/{job['id']}"
    payloads = {"progress.json": raw_json({"stage": "complete", "completed": 2, "total": 2}),
                "summary.json": raw_json({"actual": 2}), "job.log": b"DONE fake science\n"}
    payloads["artifact_manifest.json"] = raw_json({
        "run_name": job["id"], "job": "fake_science", "job_returncode": 0,
        "remote_run_dir": remote,
        "files": [{"name": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                  for name, raw in payloads.items()]})
    (run / "artifacts").mkdir(exist_ok=True)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as packed:
        for name, raw in payloads.items():
            packed.writestr(name, raw)
            (run / "artifacts" / name).write_bytes(raw)
    archive = (run / "artifacts.zip").read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    metadata = {
        "launcher_manifest.json": {"session": state["session"],
                                   "config": str(value.root / job["config"]),
                                   "payload": {"source": "archive", "run_name": job["id"],
                                               "job": "fake_science", "job_path": driver,
                                               "remote_source_archive": "/content/source.zip"}},
        "collection_status.json": {"status": "collected", "compute_status": "validated_complete",
                                   "session": state["session"], "remote_run_dir": remote},
        "exec_status.json": {"returncode": 0, "done_marker_seen": True,
                             "failure_codes": [], "archive_sha256": digest},
        "collection_receipt.json": {"scope": "full", "archive_bytes": len(archive),
                                    "archive_sha256": digest,
                                    "remote_file_manifest_available": True,
                                    "not_collected_from_full_manifest": [],
                                    "json_files": {name: {"size": len(raw),
                                                          "sha256": hashlib.sha256(raw).hexdigest()}
                                                   for name, raw in payloads.items()
                                                   if name.endswith(".json")}},
        "source_upload_receipt.json": {"status": "verified_complete_source_upload",
                                       "session": state["session"],
                                       "source_sha256": hashlib.sha256(
                                           (run / "source.zip").read_bytes()).hexdigest(),
                                       "source_size_bytes": (run / "source.zip").stat().st_size,
                                       "original_source_bytes_changed": False,
                                       "remote": "/content/source.zip"}}
    for name, document in metadata.items():
        engine.atomic_json(run / name, document)
    return job, state, run


def test_full_transport_proof_has_no_scientific_success_authority(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    job, state, run = full_fixture(value)
    proof = value.local_full_analysis_ready(run, job, state)
    assert proof["scientific_audit_passed"] is False
    assert proof["model_reexecuted"] is False
    assert proof["archive_sha256"] == hashlib.sha256(
        (run / "artifacts.zip").read_bytes()).hexdigest()


@pytest.mark.parametrize("name,key,bad", [
    ("exec_status.json", "returncode", False),
    ("exec_status.json", "returncode", 1),
    ("exec_status.json", "done_marker_seen", False),
    ("exec_status.json", "failure_codes", [1]),
    ("collection_receipt.json", "scope", "critical"),
    ("collection_receipt.json", "archive_bytes", 1.0),
    ("collection_receipt.json", "archive_sha256", "0" * 64),
    ("collection_receipt.json", "remote_file_manifest_available", False),
    ("collection_receipt.json", "not_collected_from_full_manifest", ["missing"]),
    ("collection_status.json", "session", "foreign"),
    ("collection_status.json", "compute_status", "running"),
    ("collection_status.json", "remote_run_dir", None),
    ("source_upload_receipt.json", "source_sha256", "0" * 64),
    ("source_upload_receipt.json", "source_size_bytes", True),
    ("source_upload_receipt.json", "original_source_bytes_changed", True),
])
def test_partial_or_tampered_transport_not_reused(tmp_path, monkeypatch, name, key, bad):
    value = supervisor(tmp_path, monkeypatch)
    job, state, run = full_fixture(value)
    document = json.loads((run / name).read_bytes())
    document[key] = bad
    engine.atomic_json(run / name, document)
    assert value.local_full_analysis_ready(run, job, state) is None


@pytest.mark.parametrize("target", ["config", "driver", "local_member", "zip", "source_zip"])
def test_raw_source_mutation_cannot_grant_local_recovery(tmp_path, monkeypatch, target):
    value = supervisor(tmp_path, monkeypatch)
    job, state, run = full_fixture(value)
    path = {"config": run / "config.toml", "driver": value.root / "fake_job.py",
            "local_member": run / "artifacts/summary.json", "zip": run / "artifacts.zip",
            "source_zip": run / "source.zip"}[target]
    path.write_bytes(path.read_bytes() + b"changed")
    assert value.local_full_analysis_ready(run, job, state) is None


@pytest.mark.parametrize("health", [
    "remote_idle", "remote_kernel_missing", "local_session_missing"])
def test_restart_full_only_reaudits_no_remote_stop_collect_or_model(tmp_path, monkeypatch, health):
    value = supervisor(tmp_path, monkeypatch)
    job, state, run = full_fixture(value)
    state.update(status="analyzing", pid=None)
    value.state["owned_sessions"] = [state["session"]]
    value.state["protected_sessions"] = {state["session"]: job["id"]}
    value.plan["remote_health_probes"] = True
    fake_spawn(monkeypatch)
    monkeypatch.setattr("experiments.runners.artifact_transport.probe_existing_kernel",
                        lambda *args, **kwargs: {"health_code": health})
    monkeypatch.setattr(value, "stop_recorded_analysis", lambda *args: None)
    for forbidden in ("stop_session", "stop_recorded_launcher", "collect", "launch"):
        monkeypatch.setattr(value, forbidden, lambda *args: pytest.fail("no remote operation"))
    before = (run / "artifacts.zip").read_bytes()
    value.recover()
    assert state["status"] == "analyzing" and value.active[state["session"]].phase == "analysis"
    assert value.active[state["session"]].analysis_index == 0
    assert state["local_full_analysis_recovery"]["scientific_audit_passed"] is False
    assert (run / "artifacts.zip").read_bytes() == before
    assert not value.state["protected_sessions"]
    assert (state["session"] in value.state["unavailable_sessions"]) == (
        health == "remote_kernel_missing")


def test_any_busy_refuses_before_stopping_surviving_process(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    job, state, _ = full_fixture(value)
    state.update(status="analyzing")
    value.plan["remote_health_probes"] = True
    monkeypatch.setattr("experiments.runners.artifact_transport.probe_existing_kernel",
                        lambda *args, **kwargs: {"health_code": "remote_busy"})
    monkeypatch.setattr(value, "stop_recorded_analysis", lambda *args: pytest.fail("BUSY stop"))
    monkeypatch.setattr(value, "stop_recorded_launcher", lambda *args: pytest.fail("BUSY stop"))
    with pytest.raises(RuntimeError, match="BUSY"):
        value.recover()
    assert state["status"] == "analyzing"


def test_unverified_unknown_without_full_keeps_original_fail_closed(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    value.plan["remote_health_probes"] = True
    monkeypatch.setattr("experiments.runners.artifact_transport.probe_existing_kernel",
                        lambda *args, **kwargs: {"health_code": "remote_kernel_missing"})
    with pytest.raises(RuntimeError, match="unverified"):
        value.recover()


def test_unrecorded_or_multiple_surviving_auditors_refuse_before_kill(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    job = value.plan["jobs"][0]
    state = value.state["jobs"][job["id"]]
    monkeypatch.setattr(engine, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(value, "surviving_analysis_processes", lambda _: {777: ["same"]})
    with pytest.raises(RuntimeError, match="unrecorded"):
        value.stop_recorded_analysis(state, job)
    state["pid"] = 777
    monkeypatch.setattr(value, "surviving_analysis_processes",
                        lambda _: {777: ["same"], 778: ["same"]})
    with pytest.raises(RuntimeError, match="unrecorded"):
        value.stop_recorded_analysis(state, job)


def test_exact_recorded_owned_cpu_group_only_may_be_stopped(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    job = value.plan["jobs"][0]
    state = value.state["jobs"][job["id"]]
    argv = [sys.executable, "audit.py", state["run_dir"], "0"]
    state["pid"] = 777
    killed = []
    monkeypatch.setattr(engine, "signal", SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(engine, "os", SimpleNamespace(
        name="posix", getpgid=lambda _: 777, killpg=lambda *args: killed.append(args)))
    monkeypatch.setattr(value, "surviving_analysis_processes", lambda _: {777: argv})
    value.stop_recorded_analysis(state, job)
    assert killed == [(777, engine.signal.SIGKILL)]
    monkeypatch.setattr(engine.os, "getpgid", lambda _: 888)
    with pytest.raises(RuntimeError, match="unverified"):
        value.stop_recorded_analysis(state, job)
    assert len(killed) == 1


def test_terminal_failed_history_is_not_promoted_by_full_transport(tmp_path, monkeypatch):
    value = supervisor(tmp_path, monkeypatch)
    _, state, _ = full_fixture(value)
    state["status"] = "failed"
    value.state["owned_sessions"] = []
    value.recover()
    assert state["status"] == "failed" and not value.analysis_waiting and not value.active
