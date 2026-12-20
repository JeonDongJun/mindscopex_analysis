"""CPU-only asynchronous catalogue and exactly-once evidence tests."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import model_local_factorial_stream_20261031 as stream

MODELS = ["Qwen/Qwen3.5-" + size for size in ("2B", "9B", "27B", "35B-A3B")]
NOW = datetime(2026, 11, 1, 1, tzinfo=UTC)


def policy(mid=MODELS[0], identity="new2b"):
    return {"policy_id": identity, "model_id": mid, "training_rule": stream.TRAINING_RULE,
            "candidates": [{"kind": "dense_direction", "layer": 20, "direction": [1, 0]}]}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job_id(index, model):
    return f"c{index:02d}_{model.split('Qwen3.5-')[-1]}"


@pytest.fixture
def harness(tmp_path, monkeypatch):
    historical = policy(MODELS[-1], "historical_c12")
    cycles = [{
        "index": index, "training_rule": stream.TRAINING_RULE,
        "fixed_policies": [historical], "dataset_sha256": str(index) * 64,
    } for index in (0, 1)]
    jobs = [{
        "id": job_id(index, mid), "model_id": mid, "cycle_index": index,
        "phase": "mechanism_confirmation" if mid == MODELS[-1] else "mechanism_discovery",
        "dataset_sha256": str(index) * 64,
        "depends_on": [job_id(0, mid)] if index else [], "min_remaining_seconds": 5400,
    } for index in (0, 1) for mid in MODELS]
    plan = {
        "cycles": cycles, "jobs": jobs, "max_cycles": 256,
        "deadline": "2026-11-01T08:00:00+00:00",
        "sessions": [f"jfactor1031-{c}" for c in "abcd"], "adopt_sessions": [],
    }
    obj = SimpleNamespace(
        plan=copy.deepcopy(plan),
        state={"jobs": {j["id"]: {"status": "pending"} for j in jobs}},
        stop_at=NOW + timedelta(hours=6), persistence_ok=True,
        save=Mock(return_value=True), event=Mock(), retry_cpu_audits=Mock(),
    )

    def merge(target):
        obj.plan = copy.deepcopy(target)
        for job in target["jobs"]:
            obj.state["jobs"].setdefault(job["id"], {"status": "pending"})

    obj.merge_plan = Mock(side_effect=merge)
    ctl = SimpleNamespace(
        ROOT=tmp_path, QUEUE=tmp_path / "queue.json", OUTPUT=tmp_path / "output",
        ASSETS=tmp_path / "assets", REPORTER="test_stream_reporter", MODELS=[
            "2B", "9B", "27B", "35B-A3B",
        ], worker_guard=Mock(), validate_plan=Mock(side_effect=lambda p, r: p),
        atomic_json=atomic, read=read, sha=sha, utc_now=lambda: NOW,
        relative=lambda p: Path(p).relative_to(tmp_path).as_posix(),
    )
    audits = {}
    reporter = SimpleNamespace(
        audit_run=Mock(side_effect=lambda path: copy.deepcopy(audits[str(path)])),
        gate_policy=lambda e: {"eligible": e.get("strong", False),
                               "replication_candidate": e.get("pass", False)},
        confirmation_gate=lambda s, p: s["runs"][0].get("pass", False),
        select_frozen_policy=lambda s: [s["runs"][0]["nominee"]]
        if s["runs"][0].get("nominee") else [],
    )
    monkeypatch.setattr(stream.importlib, "import_module", lambda name: reporter)

    def complete(index, mid, *, nominee=None, passed=False, gpu="Tesla T4"):
        key = job_id(index, mid)
        job = next(j for j in obj.plan["jobs"] if j["id"] == key)
        run = tmp_path / "runs" / key
        proof = run / "artifacts/native_proof.json"
        atomic(proof, {"gpu": [{"index": 0, "name": gpu,
                                "total_memory_bytes": 16_000_000_000}],
                       "head_dtype": "torch.bfloat16"})
        entry = {
            "verified": True, "FULL_verified": True, "native_proof_verified": True,
            "model_id": mid, "phase": job["phase"],
            "dataset_sha256": job["dataset_sha256"], "training_rule": stream.TRAINING_RULE,
            "run_dir": str(run.relative_to(tmp_path)), "archive_sha256": "a" * 64,
            "artifact_sha256": {"native_proof.json": sha(proof)}, "pass": passed,
        }
        if nominee:
            entry["nominee"] = nominee
        if job["phase"] == "mechanism_confirmation":
            entry["fixed_policy"] = stream._job_policy(obj.plan, job)
        audits[str(run)] = entry
        obj.state["jobs"][key].update(status="succeeded", run_dir=str(run))
        return entry

    def maker(plan, index, policies):
        digest = hashlib.sha256(str(index).encode()).hexdigest()
        cycle = {"index": index, "training_rule": stream.TRAINING_RULE,
                 "fixed_policies": copy.deepcopy(policies), "dataset_sha256": digest}
        bound = {p["model_id"] for p in policies}
        additions = [{
            "id": job_id(index, mid), "model_id": mid, "cycle_index": index,
            "phase": "mechanism_confirmation" if mid in bound else "mechanism_discovery",
            "dataset_sha256": digest,
        } for mid in MODELS]
        return cycle, additions

    return SimpleNamespace(obj=obj, control=ctl, audits=audits, reporter=reporter,
                           complete=complete, maker=Mock(side_effect=maker), initial=plan)


def advance(h):
    stream.extend_curriculum(h.obj, h.control, h.maker)


def finish_small_initial(h, nominee=True):
    h.complete(0, MODELS[0], nominee=policy() if nominee else None)
    h.complete(1, MODELS[0])


def test_small_model_appends_while_all_large_models_are_capacity_blocked(harness):
    h = harness
    finish_small_initial(h)
    before = copy.deepcopy(h.obj.plan["jobs"])
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.obj.plan["jobs"][:8] == before
    assert h.obj.plan["deadline"] == h.initial["deadline"]
    assert h.obj.plan["sessions"] == h.initial["sessions"]
    additions = h.obj.plan["jobs"][8:]
    assert len(additions) == 4
    assert len({j["dataset_sha256"] for j in additions}) == 1
    assert {j["model_id"] for j in additions} == set(MODELS)
    assert all(j["depends_on"] == [] for j in additions)
    assert all(j["min_remaining_seconds"] == 1800 for j in additions)
    assert all(j["stream_predecessor_id"] == job_id(1, j["model_id"]) for j in additions)
    assert h.obj.state["policy_confirmation_successes"] == {}
    active = h.obj.state[stream.STATE_KEY]["registry"]["active_policies"]
    assert active[MODELS[0]]["policy_id"] == "new2b"
    assert h.obj.plan["cycles"][-1]["training_rule"] == stream.TRAINING_RULE


def test_same_completed_tail_does_not_append_again_and_is_audited_once(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    advance(h)
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.reporter.audit_run.call_count == 2
    assert h.maker.call_count == 1


def test_two_fresh_confirmations_not_discovery_or_repeated_audit_count_as_two(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    h.complete(2, MODELS[0], passed=True)
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"new2b": 1}
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"new2b": 1}
    h.complete(3, MODELS[0], passed=True)
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"new2b": 2}
    evidence = read(h.control.OUTPUT / "stream_candidate_evidence.json")["candidates"]
    assert len(evidence) == 1
    assert evidence[0]["not_universal_feature_proof"]
    assert "weak" in evidence[0]["evidence_level"]


def test_historical_c12_requires_two_new_batches_and_is_not_counted_as_discovery(harness):
    h = harness
    h.complete(0, MODELS[-1], passed=True)
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"historical_c12": 1}
    assert len(h.obj.plan["cycles"]) == 2
    h.complete(1, MODELS[-1], passed=True)
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"historical_c12": 2}
    assert len(h.obj.plan["cycles"]) == 3


def test_hardware_families_are_not_pooled_as_two_replicates(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    h.complete(2, MODELS[0], passed=True, gpu="Tesla T4")
    advance(h)
    h.complete(3, MODELS[0], passed=True, gpu="NVIDIA A100")
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"new2b": 1}
    assert sorted(h.obj.state["policy_confirmation_hardware_counts"]["new2b"].values()) == [1, 1]
    assert read(h.control.OUTPUT / "stream_candidate_evidence.json")["candidates"] == []


def test_same_dataset_with_two_job_ids_does_not_count_twice(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    h.complete(2, MODELS[0], passed=True)
    advance(h)
    second = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(3, MODELS[0]))
    prior = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(2, MODELS[0]))
    second["dataset_sha256"] = prior["dataset_sha256"]
    h.complete(3, MODELS[0], passed=True)
    advance(h)
    assert h.obj.state["policy_confirmation_successes"] == {"new2b": 1}


def test_failed_fixed_policy_is_retired_and_next_cohort_returns_to_discovery(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    h.complete(2, MODELS[0], passed=False)
    advance(h)
    assert "new2b" in h.obj.state[stream.STATE_KEY]["registry"]["retired_policies"]
    assert MODELS[0] not in h.obj.state[stream.STATE_KEY]["registry"]["active_policies"]
    nxt = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(3, MODELS[0]))
    assert nxt["phase"] == "mechanism_discovery"
    assert nxt["stream_policy_id"] is None


def test_two_actual_failures_quarantine_only_that_model(harness):
    h = harness
    for index in (0, 1):
        h.obj.state["jobs"][job_id(index, MODELS[0])].update(status="failed")
    advance(h)
    assert MODELS[0] in h.obj.state["quarantined_models"]
    assert len(h.obj.plan["cycles"]) == 2
    h.complete(0, MODELS[1])
    h.complete(1, MODELS[1])
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.obj.state["campaign_status"] == "model_local_stream_running"


def test_one_failure_then_blocked_dependency_allows_new_fresh_data_not_recompute(harness):
    h = harness
    h.obj.state["jobs"][job_id(0, MODELS[0])].update(status="failed")
    h.obj.state["jobs"][job_id(1, MODELS[0])].update(status="blocked_dependency")
    advance(h)
    job = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(2, MODELS[0]))
    assert stream.filter_ready_jobs(h.obj, [job]) == [job]
    assert job["depends_on"] == []
    assert h.obj.state["policy_confirmation_successes"] == {}


def test_late_policy_applies_only_to_new_catalogue_not_prepared_configs(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    preserved = copy.deepcopy(h.obj.plan["jobs"])
    h.complete(0, MODELS[1], nominee=policy(MODELS[1], "late9b"))
    h.complete(1, MODELS[1])
    advance(h)
    assert h.obj.plan["jobs"] == preserved
    h.complete(2, MODELS[0], passed=True)
    advance(h)
    newest = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(3, MODELS[1]))
    assert newest["stream_policy_id"] == "late9b"
    assert h.obj.plan["jobs"][:12] == preserved


@pytest.mark.parametrize("boundary", [1, 2, 3])
def test_false_save_keeps_journal_and_retry_exactly_once(harness, boundary):
    h = harness
    finish_small_initial(h)
    calls = 0

    def save():
        nonlocal calls
        calls += 1
        return calls != boundary

    h.obj.save = save
    with pytest.raises(OSError, match="save_deferred"):
        advance(h)
    assert stream.JOURNAL_KEY in h.obj.state
    assert stream.STATE_KEY not in h.obj.state
    assert stream.filter_ready_jobs(h.obj, []) == []
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert stream.JOURNAL_KEY not in h.obj.state
    assert h.obj.state["policy_confirmation_successes"] == {}
    assert h.reporter.audit_run.call_count == 2


@pytest.mark.parametrize("error", [OSError("locked"), RuntimeError("deferred")])
def test_raised_final_save_rolls_back_and_retry_does_not_recount(harness, error):
    h = harness
    finish_small_initial(h)
    h.obj.save = Mock(side_effect=[True, True, error, True, True])
    with pytest.raises(type(error), match=str(error)):
        advance(h)
    assert stream.STATE_KEY not in h.obj.state
    assert stream.JOURNAL_KEY in h.obj.state
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.reporter.audit_run.call_count == 2


def test_builder_failure_preserves_frozen_policy_intent_before_asset_writes(harness):
    h = harness
    finish_small_initial(h)
    original = h.maker.side_effect
    seen = []

    def broken(plan, index, policies):
        assert stream.JOURNAL_KEY in h.obj.state
        seen.append(copy.deepcopy(policies))
        raise OSError("partial immutable config write")

    h.maker.side_effect = broken
    with pytest.raises(OSError, match="partial immutable"):
        advance(h)
    assert stream.JOURNAL_KEY in h.obj.state
    # A new result arrived while local writes were unavailable. It cannot
    # change the already frozen new-cohort selection on the next attempt.
    h.complete(0, MODELS[1], nominee=policy(MODELS[1], "arrived_later"))
    h.maker.side_effect = original
    advance(h)
    assert h.maker.call_args.args[2] == seen[0]
    assert "arrived_later" not in {
        p["policy_id"] for p in h.obj.plan["cycles"][-1]["fixed_policies"]
    }


def test_atomic_queue_failure_resumes_without_generating_a_new_batch(harness):
    h = harness
    finish_small_initial(h)
    original = h.control.atomic_json
    fail = True

    def write(path, payload):
        nonlocal fail
        if Path(path) == h.control.QUEUE and fail:
            fail = False
            raise OSError("queue locked")
        return original(path, payload)

    h.control.atomic_json = write
    with pytest.raises(OSError, match="queue locked"):
        advance(h)
    advance(h)
    assert h.maker.call_count == 1
    assert len(h.obj.plan["cycles"]) == 3
    assert h.reporter.audit_run.call_count == 2


def test_merge_persistence_failure_keeps_journal_and_retries(harness):
    h = harness
    finish_small_initial(h)
    original = h.obj.merge_plan.side_effect
    calls = 0

    def merge(plan):
        nonlocal calls
        original(plan)
        calls += 1
        h.obj.persistence_ok = calls > 1

    h.obj.merge_plan.side_effect = merge
    with pytest.raises(OSError, match="merge_save_deferred"):
        advance(h)
    assert stream.JOURNAL_KEY in h.obj.state
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.maker.call_count == 1


@pytest.mark.parametrize("remaining", [0, 1799, -1])
def test_lease_cutoff_does_not_append_or_renew(harness, remaining):
    h = harness
    finish_small_initial(h)
    h.obj.stop_at = NOW + timedelta(seconds=remaining)
    deadline = h.obj.plan["deadline"]
    advance(h)
    assert len(h.obj.plan["cycles"]) == 2
    assert h.obj.state["campaign_status"] == "lease_ending_results_saved"
    assert h.obj.plan["deadline"] == deadline
    assert h.maker.call_count == 0


def test_finite_max_cycles_does_not_append(harness):
    h = harness
    finish_small_initial(h)
    h.obj.plan["max_cycles"] = 2
    advance(h)
    assert h.obj.state["campaign_status"] == "curriculum_exhausted_no_discovery_claim"
    assert h.maker.call_count == 0


def test_dispatch_requires_terminal_and_reviewed_same_model_predecessor(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    job = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(2, MODELS[1]))
    assert stream.filter_ready_jobs(h.obj, [job]) == []
    previous = job_id(1, MODELS[1])
    h.obj.state["jobs"][previous]["status"] = "blocked_dependency"
    assert stream.filter_ready_jobs(h.obj, [job]) == []
    advance(h)
    assert stream.filter_ready_jobs(h.obj, [job]) == [job]


def test_already_active_model_is_not_dispatched_twice(harness):
    h = harness
    finish_small_initial(h)
    advance(h)
    job = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(2, MODELS[0]))
    h.obj.state["jobs"][job_id(0, MODELS[0])]["status"] = "analyzing"
    assert stream.filter_ready_jobs(h.obj, [job]) == []


def test_retired_prepared_policy_is_skipped_not_counted_as_failed_replication(harness):
    h = harness
    h.complete(0, MODELS[-1], passed=False)
    advance(h)
    queued = next(j for j in h.obj.plan["jobs"] if j["id"] == job_id(1, MODELS[-1]))
    assert stream.filter_ready_jobs(h.obj, [queued]) == []
    row = h.obj.state["jobs"][queued["id"]]
    assert row["status"] == "skipped_condition"
    assert row["scientific_result_missing"] is True
    assert row["failure_kind"] == "stream_policy_retired"
    assert h.obj.state["policy_confirmation_successes"] == {}


def test_invalid_full_audit_never_promotes_or_counts(harness):
    h = harness
    entry = h.complete(0, MODELS[0], nominee=policy())
    entry["FULL_verified"] = False
    before = copy.deepcopy(h.obj.state)
    with pytest.raises(ValueError, match="fresh_FULL_native"):
        advance(h)
    assert h.obj.state == before
    assert h.maker.call_count == 0


def test_audit_must_match_exact_model_dataset_and_training_rule(harness):
    h = harness
    entry = h.complete(0, MODELS[0], nominee=policy())
    entry["dataset_sha256"] = "wrong"
    with pytest.raises(ValueError, match="exact_job_model_dataset"):
        advance(h)
    assert stream.STATE_KEY not in h.obj.state


def test_native_hardware_artifact_cannot_change_after_audit(harness):
    h = harness
    entry = h.complete(0, MODELS[0])
    atomic(h.control.ROOT / entry["run_dir"] / "artifacts/native_proof.json", {
        "gpu": [{"index": 0, "name": "forged", "total_memory_bytes": 16_000_000_000}],
        "head_dtype": "torch.bfloat16",
    })
    with pytest.raises(ValueError, match="native_hardware_proof"):
        advance(h)


@pytest.mark.parametrize("inventory", [
    {}, [], [{"index": True, "name": "T4", "total_memory_bytes": 16}],
    [{"index": 0, "name": "", "total_memory_bytes": 16}],
    [{"index": 0, "name": "T4", "total_memory_bytes": 0}],
    [{"index": 0, "name": "T4", "total_memory_bytes": "16"}],
    [{"index": 0, "name": "T4", "total_memory_bytes": 16}] * 2,
])
def test_gpu_inventory_requires_actual_list_with_strict_unique_typed_fields(harness, inventory):
    h = harness
    entry = h.complete(0, MODELS[0])
    path = h.control.ROOT / entry["run_dir"] / "artifacts/native_proof.json"
    atomic(path, {"gpu": inventory, "head_dtype": "torch.bfloat16"})
    entry["artifact_sha256"]["native_proof.json"] = sha(path)
    with pytest.raises(ValueError, match="gpu_inventory"):
        advance(h)


def test_real_historical_native_proof_gpu_schema_is_supported(harness):
    h = harness
    repository = Path(__file__).resolve().parents[1]
    run = repository / (
        "results/runs/20261024-164210_research_20261024_"
        "weekend_c12_mechanism_discovery_35ba3b"
    )
    proof = run / "artifacts/native_proof.json"
    if not proof.is_file():
        pytest.skip("Historical FULL artifacts are not in this checkout")
    entry = {"run_dir": str(run), "artifact_sha256": {"native_proof.json": sha(proof)}}
    observed = stream._hardware(entry, h.control, {})
    actual = read(proof)
    assert isinstance(actual["gpu"], list)
    assert observed["gpu_names"] == sorted(g["name"] for g in actual["gpu"])
    assert observed["dtype"] == "bfloat16"


def test_t4_numerical_stratum_is_explicit_and_separate(harness):
    h = harness
    entry = h.complete(0, MODELS[0])
    observed = stream._hardware(entry, h.control, {})
    assert observed["numerical_mode"] == "T4_hardware_emulated_BF16"
    assert observed["gpu_names"] == ["Tesla T4"]


def test_mutable_cycle_publication_status_does_not_deadlock_journal_resume(harness):
    h = harness
    finish_small_initial(h)
    original = h.control.atomic_json
    failed = False

    def write(path, payload):
        nonlocal failed
        if Path(path) == h.control.QUEUE and not failed:
            failed = True
            raise OSError("deferred after publication status changed")
        original(path, payload)

    def save():
        for cycle in h.obj.plan["cycles"]:
            cycle["status"] = "running"
            cycle["decision"] = "PENDING"
        return True

    h.control.atomic_json = write
    h.obj.save = save
    with pytest.raises(OSError, match="publication"):
        advance(h)
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.maker.call_count == 1


@pytest.mark.parametrize("target", ["deadline", "sessions", "source", "job"])
def test_journal_identity_still_rejects_scientific_or_scope_changes(harness, target):
    h = harness
    finish_small_initial(h)
    h.obj.save = Mock(return_value=False)
    with pytest.raises(OSError):
        advance(h)
    if target == "deadline":
        h.obj.plan["deadline"] = "2026-11-02T08:00:00+00:00"
    elif target == "sessions":
        h.obj.plan["sessions"].append("foreign")
    elif target == "source":
        h.obj.plan["frozen_worker_sha256"] = "tampered"
    else:
        h.obj.plan["jobs"][0]["dataset_sha256"] = "tampered"
    h.obj.save = Mock(return_value=True)
    with pytest.raises(ValueError, match="exact_journalled_queue"):
        advance(h)


def test_actual_parent_save_with_mutable_publication_survives_partial_queue_write(
    harness, monkeypatch,
):
    from scripts import run_factorial_mechanism_20261031 as campaign

    h = harness
    finish_small_initial(h)
    template = next(cls for cls in campaign.CampaignSupervisor.__mro__
                    if cls.__module__ == "factorial_1031_private_scheduler")
    actual = object.__new__(campaign.CampaignSupervisor)
    h.obj.plan["protocol"] = {}
    for cycle in h.obj.plan["cycles"]:
        cycle["state_path"] = f"parent/c{cycle['index']}/state.json"
    original_maker = h.maker.side_effect

    def maker(plan, index, policies):
        cycle, jobs = original_maker(plan, index, policies)
        cycle["state_path"] = f"parent/c{index}/state.json"
        return cycle, jobs

    h.maker.side_effect = maker

    def native_save(obj):
        for cycle in obj.plan["cycles"]:
            cycle["status"] = "running"
        return True

    monkeypatch.setattr(campaign.control.base.FeatureSupervisor, "save", native_save)
    monkeypatch.setattr(campaign.control, "ROOT", h.control.ROOT)
    monkeypatch.setattr(campaign.control, "CAMPAIGN", h.control.OUTPUT / "parent_campaign.json")
    monkeypatch.setattr(campaign.control, "atomic_json", atomic)

    def parent_save():
        actual.plan, actual.state = h.obj.plan, h.obj.state
        return template.save(actual)

    h.obj.save = parent_save
    original_write = h.control.atomic_json
    blocked = False

    def write(path, payload):
        nonlocal blocked
        if Path(path) == h.control.QUEUE and not blocked:
            blocked = True
            raise OSError("partial queue write after real parent save")
        original_write(path, payload)

    h.control.atomic_json = write
    with pytest.raises(OSError, match="real parent"):
        advance(h)
    advance(h)
    assert len(h.obj.plan["cycles"]) == 3
    assert h.maker.call_count == 1
    assert (h.control.OUTPUT / "parent_campaign.json").exists()


def test_external_state_and_initial_prepared_jobs_remain_unchanged(harness):
    h = harness
    h.obj.state["foreign_unrelated_metadata"] = {"preserve": [1, 2, 3]}
    h.obj.plan["foreign_plan_notes"] = {"user": "keep"}
    before_jobs = copy.deepcopy(h.obj.plan["jobs"])
    finish_small_initial(h)
    advance(h)
    assert h.obj.plan["jobs"][:8] == before_jobs
    assert h.obj.plan["foreign_plan_notes"] == {"user": "keep"}
    assert h.obj.state["foreign_unrelated_metadata"] == {"preserve": [1, 2, 3]}
    assert not hasattr(h.control, "_stream_plan")


def test_global_and_stream_journals_cannot_run_together(harness):
    h = harness
    h.obj.state["pending_cycle_transition"] = {}
    with pytest.raises(ValueError, match="Cannot_mix_global"):
        advance(h)


def test_real_builder_cycle_stays_inverse_without_a_fixed_candidate(harness):
    h = harness

    def immutable(path, value):
        if Path(path).exists():
            assert read(path) == value
        else:
            atomic(path, value)
        return path

    h.control.immutable_json = immutable
    h.control.make_job = lambda plan, size, cycle, fixed: {
        "id": job_id(cycle["index"], "Qwen/Qwen3.5-" + size),
        "model_id": "Qwen/Qwen3.5-" + size, "cycle_index": cycle["index"],
        "phase": "mechanism_confirmation" if fixed else "mechanism_discovery",
        "dataset_sha256": cycle["dataset_sha256"],
    }
    cycle, jobs = stream.make_cycle(h.obj.plan, 2, [], control=h.control)
    assert cycle["training_rule"] == stream.TRAINING_RULE
    cohort = read(h.control.ROOT / cycle["dataset_path"])
    assert cohort["training_rule"] == stream.TRAINING_RULE
    assert cohort["n_cases"] == 324
    assert cohort["feature_evaluation_cases"] == 162
    assert all(j["depends_on"] == [] for j in jobs)
