"""Auxiliary controller tests: local files only, never Colab or model calls."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import zipfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_trap_readability_pilot_20261031 as pilot

NOW = datetime(2026, 11, 1, 1, tzinfo=UTC)
MODELS = ["Qwen/Qwen3.5-" + size for size in ("2B", "9B", "27B", "35B-A3B")]


@pytest.fixture
def local(tmp_path, monkeypatch):
    for key, value in {
        "ROOT": tmp_path, "OUTPUT": tmp_path / "output", "QUEUE": tmp_path / "queue.json",
        "NATIVE": tmp_path / "native", "SNAPSHOT": tmp_path / "output/state.json",
        "LEASE_FILE": tmp_path / "output/lease.json", "MAIN_LEASE": tmp_path / "main_lease.json",
    }.items():
        monkeypatch.setattr(pilot, key, value)
    monkeypatch.setattr(pilot, "utc_now", lambda: NOW)
    source = tmp_path / "frozen.py"
    source.write_text("frozen controller and helper", encoding="utf-8")
    monkeypatch.setattr(pilot, "SOURCE_PATHS", ("frozen.py",))
    pilot.atomic_json(pilot.MAIN_LEASE, {"deadline": pilot.DEADLINE.isoformat()})

    def make(index, root=tmp_path):
        dataset_sha = hashlib.sha256(str(index).encode()).hexdigest()
        jobs = []
        for chunk in (1, 2):
            for n, mid in enumerate(MODELS):
                name = f"pilot_b{index}_c{chunk}_m{n}"
                path = tmp_path / "experiments/configs" / (name + ".toml")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f'[run]\nname="{name}"\n')
                jobs.append({
                    "id": name, "config": path.relative_to(tmp_path).as_posix(),
                    "model_id": mid, "chunk": chunk, "batch_index": index,
                    "dataset_sha256": dataset_sha, "depends_on": [], "max_attempts": 1,
                })
        return {"index": index, "cohort_path": f"assets/b{index}.json",
                "cohort_sha256": dataset_sha, "cases": 64, "chunks": 2, "jobs": jobs}

    audits = {}
    recipe = SimpleNamespace(make_batch=Mock(side_effect=make))
    reporter = SimpleNamespace(
        audit_run=Mock(side_effect=lambda run, root: audits[str(run)]),
        summarize_batch=Mock(return_value={"three_lines": ["one", "two", "three"]}),
    )
    real_import = pilot.importlib.import_module
    monkeypatch.setattr(pilot.importlib, "import_module", lambda name: (
        recipe if name == pilot.PREPARER else reporter if name == pilot.REPORTER
        else real_import(name)
    ))
    return SimpleNamespace(root=tmp_path, recipe=recipe, reporter=reporter, audits=audits)


def supervisor(local):
    pilot.prepare()
    obj = object.__new__(pilot.PilotSupervisor)
    obj.plan = pilot.read(pilot.QUEUE)
    obj.state = {"jobs": {j["id"]: {"status": "pending"} for j in obj.plan["jobs"]},
                 "owned_sessions": [], "protected_sessions": {}}
    obj.stop_at = pilot.DEADLINE - timedelta(seconds=180)
    obj.persistence_ok = True
    obj.active, obj.analysis_waiting = {}, {}
    obj.save, obj.event = Mock(return_value=True), Mock()
    obj.ensure_bound_transport = Mock(return_value=True)

    def merge(plan):
        obj.plan = copy.deepcopy(plan)
        for job in plan["jobs"]:
            obj.state["jobs"].setdefault(job["id"], {"status": "pending"})

    obj.merge_plan = Mock(side_effect=merge)
    return obj


def complete(local, obj, mid=MODELS[0], batch=0, chunks=(1, 2)):
    for job in obj.plan["jobs"]:
        if job["model_id"] == mid and job["batch_index"] == batch and job["chunk"] in chunks:
            run = "local/" + job["id"]
            obj.state["jobs"][job["id"]].update(status="succeeded", run_dir=run)
            local.audits[run] = {"verified": True, "FULL_verified": True, "model_id": mid,
                                 "batch_index": batch, "chunk": job["chunk"],
                                 "cohort_sha256": job["dataset_sha256"]}


def test_prepare_is_separate_from_start_and_same_input_for_four_models(local):
    result = pilot.prepare()
    plan = pilot.read(pilot.QUEUE)
    assert result["status"] == "prepared_not_started"
    assert plan["sessions"] == ["jread1031-a", "jread1031-b", "jread1031-c"]
    assert plan["adopt_sessions"] == []
    assert len(plan["jobs"]) == 8
    assert len({j["dataset_sha256"] for j in plan["jobs"]}) == 1
    assert all(j["requested_gpu"] == ("T4" if j["model_id"] == MODELS[0] else "G4")
               for j in plan["jobs"])
    assert pilot.read(pilot.LEASE_FILE)["renewal_requires_explicit_action"] is True
    assert not (pilot.NATIVE / "launch_pid.json").exists()


def test_existing_lease_is_never_renewed(local):
    pilot.prepare()
    before = pilot.LEASE_FILE.read_bytes()
    with pytest.raises(ValueError, match="Never_replace"):
        pilot.prepare()
    assert pilot.LEASE_FILE.read_bytes() == before


def test_main_deadline_must_match_and_remain_unchanged(local):
    before = pilot.MAIN_LEASE.read_bytes()
    pilot.prepare()
    assert pilot.MAIN_LEASE.read_bytes() == before
    assert pilot.read(pilot.QUEUE)["deadline"] == "2026-11-01T08:00:00+00:00"


def test_mismatched_main_lease_is_rejected_before_auxiliary_writes(local):
    pilot.atomic_json(pilot.MAIN_LEASE, {"deadline": "2026-11-02T08:00:00+00:00"})
    with pytest.raises(ValueError, match="Existing_main_user_lease"):
        pilot.prepare()
    assert not pilot.LEASE_FILE.exists()


@pytest.mark.parametrize("change", ["sessions", "adopt", "deadline"])
def test_scope_never_accepts_main_names_foreign_adoption_or_later_end(local, change):
    pilot.prepare()
    plan = pilot.read(pilot.QUEUE)
    if change == "sessions":
        plan["sessions"][0] = "jfactor1031-d"
    elif change == "adopt":
        plan["adopt_sessions"] = ["jread1031-a"]
    else:
        plan["deadline"] = "2026-11-02T08:00:00+00:00"
    with pytest.raises(ValueError):
        pilot.check_scope(plan)


def test_frozen_sources_guard_dispatch(local):
    pilot.prepare()
    plan = pilot.read(pilot.QUEUE)
    pilot.source_guard(plan)
    (local.root / "frozen.py").write_text("changed")
    with pytest.raises(ValueError, match="Frozen_auxiliary"):
        pilot.source_guard(plan)


def test_any_one_model_two_full_chunks_can_advance_without_large_model_quota(local):
    obj = supervisor(local)
    old = copy.deepcopy(obj.plan["jobs"])
    complete(local, obj)
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 2
    assert len(obj.plan["jobs"]) == 16
    assert obj.plan["jobs"][:8] == old
    assert len({j["dataset_sha256"] for j in obj.plan["jobs"][8:]}) == 1
    assert obj.plan["batches"][0]["cohort_sha256"] != obj.plan["batches"][1]["cohort_sha256"]
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 2
    assert local.reporter.audit_run.call_count == 2


def test_one_chunk_only_never_claims_full_64case_batch(local):
    obj = supervisor(local)
    complete(local, obj, chunks=(1,))
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 1
    assert len(obj.state["pilot_reviews"]) == 1


@pytest.mark.parametrize("boundary", [1, 2, 3])
def test_append_save_failures_resume_idempotently(local, boundary):
    obj = supervisor(local)
    complete(local, obj)
    calls = 0

    def save():
        nonlocal calls
        calls += 1
        return calls != boundary

    obj.save = save
    with pytest.raises(OSError, match="save_deferred"):
        obj.extend_batches()
    assert pilot.JOURNAL in obj.state
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 2
    assert pilot.JOURNAL not in obj.state
    assert local.reporter.audit_run.call_count == 2


def test_build_intent_precedes_frozen_asset_write_and_is_not_reselected(local):
    obj = supervisor(local)
    complete(local, obj)
    original = local.recipe.make_batch.side_effect

    def fail(index, root):
        assert pilot.JOURNAL in obj.state
        raise OSError("partial asset write")

    local.recipe.make_batch.side_effect = fail
    with pytest.raises(OSError, match="partial asset"):
        obj.extend_batches()
    local.recipe.make_batch.side_effect = original
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 2
    assert local.reporter.audit_run.call_count == 2


def test_cutoff_prevents_more_batches_without_renewing_deadline(local):
    obj = supervisor(local)
    complete(local, obj)
    obj.stop_at = NOW + timedelta(seconds=1799)
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 1
    assert obj.plan["deadline"] == pilot.DEADLINE.isoformat()


def test_finite_batch_cap_is_respected(local):
    obj = supervisor(local)
    complete(local, obj)
    obj.plan["max_batches"] = 1
    obj.extend_batches()
    assert len(obj.plan["batches"]) == 1


def test_two_compute_errors_quarantine_but_capacity_retries_do_not(local):
    obj = supervisor(local)
    jobs = [j for j in obj.plan["jobs"] if j["model_id"] == MODELS[0]]
    obj.state["jobs"][jobs[0]["id"]]["status"] = "retry_wait"
    obj.state["jobs"][jobs[1]["id"]]["status"] = "retry_wait"
    obj.extend_batches()
    assert not obj.state.get("pilot_quarantined_models")
    for job in jobs:
        obj.state["jobs"][job["id"]]["status"] = "failed"
    obj.extend_batches()
    assert MODELS[0] in obj.state["pilot_quarantined_models"]
    assert MODELS[1] not in obj.state["pilot_quarantined_models"]


def test_invalid_audit_cannot_advance(local):
    obj = supervisor(local)
    complete(local, obj)
    next(iter(local.audits.values()))["FULL_verified"] = False
    with pytest.raises(ValueError, match="Exact_FULL"):
        obj.extend_batches()
    assert len(obj.plan["batches"]) == 1


def test_exact_gpu_slot_reorders_the_shared_ready_list_without_foreign_probes(local, monkeypatch):
    obj = supervisor(local)
    jobs = obj.plan["jobs"]
    small = next(j for j in jobs if j["model_id"] == MODELS[0])
    large = next(j for j in jobs if j["model_id"] == MODELS[1])
    ready = [large, small]
    obj._pilot_ready_jobs = ready
    parent = Mock(return_value=True)
    monkeypatch.setattr(pilot.recovery.IdleRuntimeRecoveryMixin, "session_dispatchable", parent)
    assert obj.session_dispatchable("jread1031-a") is True
    assert ready[0] is small
    assert obj._pilot_ready_jobs is ready
    with pytest.raises(ValueError, match="Exact_auxiliary"):
        obj.session_dispatchable("jfactor1031-d")
    assert parent.call_count == 1


def test_launch_never_puts_large_model_on_t4_or_touches_main_slot(local, monkeypatch):
    obj = supervisor(local)
    small = next(j for j in obj.plan["jobs"] if j["model_id"] == MODELS[0])
    large = next(j for j in obj.plan["jobs"] if j["model_id"] == MODELS[1])
    parent = Mock()
    monkeypatch.setattr(pilot.BoundedSupervisor, "launch", parent)
    for session, job in (("jread1031-a", large), ("jread1031-b", small),
                         ("jfactor1031-d", small)):
        with pytest.raises(ValueError, match="Exact_model_to_GPU"):
            obj.launch(session, job)
    obj.launch("jread1031-a", small)
    assert parent.call_count == 1


def test_historical_sealed_producer_is_never_called(local, monkeypatch):
    obj = supervisor(local)
    obj.last_producer = time.monotonic()
    ready = obj.plan["jobs"]
    monkeypatch.setattr(pilot.Supervisor, "ready_jobs", lambda self: ready)
    monkeypatch.setattr(pilot.BoundedSupervisor, "ready_jobs", lambda self: pytest.fail("sealed"))
    assert obj.ready_jobs() == ready
    assert obj._pilot_ready_jobs is not ready  # accepted list is shared with the caller


def test_private_recovery_allowlist_does_not_mutate_main_recovery_module(local):
    from scripts import runtime_factorial_recovery_20261031 as main

    assert main.OWNED == frozenset(f"jfactor1031-{x}" for x in "abcd")
    assert pilot.recovery.OWNED == frozenset(pilot.SESSIONS)
    assert not pilot.recovery.OWNED & main.OWNED


def disconnected(local):
    obj = supervisor(local)
    job = obj.plan["jobs"][0]
    active = SimpleNamespace(
        job=job, session="jread1031-a", phase="launch", handle=Mock(),
        process=SimpleNamespace(poll=lambda: 1),
    )
    obj.active[active.session] = active
    obj.state["jobs"][job["id"]]["status"] = "running"
    obj.capture_partial = Mock()
    obj.locate_run = Mock(side_effect=ValueError("no complete receipt yet"))
    return obj, active


def test_disconnected_or_auth_unknown_compute_is_protected_not_stopped(local, monkeypatch):
    obj, active = disconnected(local)
    monkeypatch.setattr(pilot.BoundedSupervisor, "failed", Mock(
        side_effect=AssertionError("old fallback would stop GPU")
    ))
    obj.failed(active, "remote_auth_rejected or CLI disconnect")
    row = obj.state["jobs"][active.job["id"]]
    assert row["status"] == "awaiting_remote_completion"
    assert row["unknown_remote_compute_preserved"] is True
    assert obj.state["protected_sessions"][active.session] == active.job["id"]
    assert active.session not in obj.active
    active.handle.close.assert_called_once()


@pytest.mark.parametrize("error", [False, OSError("locked"), RuntimeError("deferred")])
def test_disconnect_preservation_is_durable_before_closing_collector(local, error):
    obj, active = disconnected(local)
    before = copy.deepcopy(obj.state["jobs"][active.job["id"]])
    obj.save = Mock(return_value=False) if error is False else Mock(side_effect=error)
    obj.failed(active, "unknown remote compute")
    assert obj.state["jobs"][active.job["id"]] == before
    assert obj.active[active.session] is active
    assert active.session not in obj.state["protected_sessions"]
    active.handle.close.assert_not_called()


def test_explicit_timeout_uses_scoped_parent_timeout_path(local, monkeypatch):
    obj, active = disconnected(local)
    parent = Mock()
    monkeypatch.setattr(pilot.BoundedSupervisor, "failed", parent)
    obj.failed(active, "actual configured timeout", timed_out=True)
    assert parent.call_args.kwargs["timed_out"] is True


def test_quota_preallocation_happens_before_source_pack_or_job_launch(local, monkeypatch):
    obj = supervisor(local)
    small = next(j for j in obj.plan["jobs"] if j["model_id"] == MODELS[0])
    obj._pilot_ready_jobs = [small]
    monkeypatch.setattr(pilot.recovery.IdleRuntimeRecoveryMixin, "session_dispatchable",
                        lambda self, session: True)
    obj.ensure_bound_transport = Mock(return_value=False)
    assert obj.session_dispatchable("jread1031-a") is False
    obj.ensure_bound_transport.assert_called_once_with("jread1031-a", small)


def test_private_preallocation_scope_does_not_modify_main_model_slots(local):
    from scripts import runtime_factorial_slots_20261031 as main

    assert set(main.SLOT_MODELS) == {f"jfactor1031-{x}" for x in "abcd"}
    assert set(pilot.preallocation.SLOT_MODELS) == set(pilot.SESSIONS)
    with pytest.raises(ValueError):
        pilot.preallocation.assert_slot_job("jread1031-a", {
            "model_id": MODELS[1], "requested_gpu": "G4",
        })


def failed_fixture(local):
    obj = supervisor(local)
    job = obj.plan["jobs"][0]
    run = local.root / "results/runs" / job["id"]
    run.mkdir(parents=True)
    worker = local.root / "worker.py"
    worker.write_text("# authenticated failed worker\n")
    raw_config = (
        f'[run]\nname="{job["id"]}"\njob="trap_readability_behavior_20261031"\n'
        f'[model]\nid="{job["model_id"]}"\n'
        f'[provenance]\njob_source_path="worker.py"\njob_source_sha256="{pilot.sha(worker)}"\n'
    ).encode()
    (local.root / job["config"]).write_bytes(raw_config)
    (run / "config.toml").write_bytes(raw_config)
    with zipfile.ZipFile(run / "source.zip", "w") as zipped:
        zipped.writestr("experiments/configs/" + job["id"] + ".toml", raw_config)
        zipped.writestr("worker.py", worker.read_bytes())
    pilot.atomic_json(run / "source_upload_receipt.json", {
        "status": "verified_complete_source_upload", "source_sha256": pilot.sha(run / "source.zip"),
        "source_size_bytes": (run / "source.zip").stat().st_size,
    })
    files = {"progress.json": b'{"failed":true,"complete":false}',
             "job.log": b"RuntimeError: actual remote computation failed\n"}
    manifest = {"run_name": job["id"], "job_returncode": 1, "files": [
        {"name": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in files.items()
    ]}
    files["artifact_manifest.json"] = json.dumps(manifest).encode()
    (run / "artifacts").mkdir()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as zipped:
        for name, raw in files.items():
            zipped.writestr(name, raw)
            (run / "artifacts" / name).write_bytes(raw)
    archive_sha = pilot.sha(run / "artifacts.zip")
    pilot.atomic_json(run / "collection_status.json", {
        "status": "collected", "compute_status": "failed_or_incomplete",
        "failure_kind": "remote_computation", "session": "jread1031-a", "scope": "full",
        "sha256": archive_sha, "crc_verified": True, "remote_sha256_verified": True,
    })
    pilot.atomic_json(run / "collection_receipt.json", {
        "scope": "full", "archive_sha256": archive_sha,
        "archive_bytes": (run / "artifacts.zip").stat().st_size,
        "remote_file_manifest_available": True, "not_collected_from_full_manifest": [],
    })
    pilot.atomic_json(run / "exec_status.json", {
        "archive_sha256": archive_sha, "done_marker_seen": False, "failure_codes": [1],
    })
    obj.state["jobs"][job["id"]].update(status="failed", run_dir=str(run),
                                        session="jread1031-a", pid=None)
    obj.state["owned_sessions"] = ["jread1031-a"]
    obj.state["protected_sessions"] = {"jread1031-a": job["id"]}
    return obj, job, run


def test_full_failed_compute_is_not_a_scientific_success(local):
    _, job, run = failed_fixture(local)
    proof = pilot.failed_compute_proof(run, job, "jread1031-a")
    assert proof["FULL_transport_verified"] is True
    assert proof["scientific_success"] is False
    assert proof["old_GPU_observation_will_not_be_reexecuted"] is True


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("scope", "critical_json"), ("remote_sha256_verified", False),
    ("crc_verified", False), ("session", "jfactor1031-d"), ("compute_status", "completed"),
])
def test_ambiguous_or_incomplete_transport_never_releases_protection(local, field, value):
    _, job, run = failed_fixture(local)
    status = pilot.read(run / "collection_status.json")
    status[field] = value
    pilot.atomic_json(run / "collection_status.json", status)
    with pytest.raises(ValueError, match="FULL_remote"):
        pilot.failed_compute_proof(run, job, "jread1031-a")


def test_release_requires_idle_evidence_and_preserves_failed_status(local, monkeypatch):
    from experiments.runners import artifact_transport

    obj, job, run = failed_fixture(local)
    probe = Mock(return_value={"health_code": "remote_idle", "source": "jupyter_rest",
                               "local_running": False})
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", probe)
    assert obj._release_failure(job, "jread1031-a", run) is True
    assert "jread1031-a" not in obj.state["protected_sessions"]
    assert obj.state["jobs"][job["id"]]["status"] == "failed"
    assert obj.state["jobs"][job["id"]]["scientific_result_missing"] is True
    assert probe.call_count == 3


def test_busy_or_unknown_kernel_remains_protected(local, monkeypatch):
    from experiments.runners import artifact_transport

    obj, job, run = failed_fixture(local)
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", Mock(return_value={
        "health_code": "remote_busy", "source": "jupyter_rest", "local_running": False,
    }))
    assert obj._release_failure(job, "jread1031-a", run) is False
    assert obj.state["protected_sessions"]["jread1031-a"] == job["id"]


def test_release_save_failure_rolls_back_protected_state(local, monkeypatch):
    from experiments.runners import artifact_transport

    obj, job, run = failed_fixture(local)
    before = copy.deepcopy(obj.state)
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", Mock(return_value={
        "health_code": "remote_idle", "source": "jupyter_rest", "local_running": False,
    }))
    obj.save = Mock(return_value=False)
    with pytest.raises(OSError, match="release_state_save_deferred"):
        obj._release_failure(job, "jread1031-a", run)
    assert obj.state == before


def test_final_report_uses_cache_and_keeps_three_line_summaries(local):
    obj = supervisor(local)
    pilot.atomic_json(pilot.SNAPSHOT, obj.state)
    pilot.refresh_report()
    pilot.refresh_report()
    assert local.reporter.summarize_batch.call_count == 1
    report = pilot.read(pilot.OUTPUT / "batch_report.json")
    assert len(report["batches"][0]["three_lines"]) == 3
    assert (pilot.OUTPUT / "index.html").is_file()


def test_start_refuses_stop_or_expired_lease_before_process_creation(local, monkeypatch):
    pilot.prepare()
    pilot.atomic_json(pilot.NATIVE / "stop_requested.json", {})
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda *a, **k: pytest.fail("no process"))
    with pytest.raises(ValueError, match="Stopped_or_expired"):
        pilot.start()


def test_actual_supervisor_constructor_and_authoritative_save_are_cpu_only(local):
    pilot.prepare()
    obj = pilot.PilotSupervisor(pilot.QUEUE, pilot.NATIVE / "state.json", root=local.root,
                                status_snapshot=pilot.SNAPSHOT)
    assert len(obj.plan["jobs"]) == 8
    assert len(obj.state["jobs"]) == 8
    assert obj.state["owned_sessions"] == []
    assert obj.save() is True
    assert pilot.read(pilot.NATIVE / "state.json")["jobs"]
    assert pilot.read(pilot.SNAPSHOT)["jobs"]
    assert not obj.active


def test_cli_path_is_explicit_idempotent_and_checked_before_children(local, monkeypatch):
    interpreter = local.root / "cli-tools/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("test interpreter")
    monkeypatch.setattr(pilot, "CLI_PYTHON", interpreter)
    monkeypatch.setattr(pilot.sys, "platform", "linux")
    monkeypatch.setenv("PATH", "/usr/bin")
    observed = []

    def which(name):
        observed.append((name, os.environ["PATH"]))
        return "/home/jdj98/.local/bin/colab"

    monkeypatch.setattr(pilot.shutil, "which", which)
    pilot.ensure_cli_path()
    first = os.environ["PATH"]
    pilot.ensure_cli_path()
    assert os.environ["PATH"] == first
    assert first.startswith(str(interpreter.parent) + ":/home/jdj98/.local/bin:")
    assert [name for name, _ in observed] == ["colab", "colab"]


def test_unresolvable_colab_cli_prevents_start_processes(local, monkeypatch):
    pilot.prepare()
    interpreter = local.root / "python"
    interpreter.write_text("test interpreter")
    monkeypatch.setattr(pilot, "CLI_PYTHON", interpreter)
    monkeypatch.setattr(pilot.sys, "platform", "linux")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(pilot.shutil, "which", lambda _: None)
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda *a, **k: pytest.fail("no process"))
    with pytest.raises(ValueError, match="Colab_CLI_must_resolve"):
        pilot.start()
