"""Local orchestration tests; never create or query a Colab runtime."""

import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_feature_iteration_campaign as campaign


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    keys = (
        "OUTPUT",
        "QUEUE",
        "NATIVE",
        "SNAPSHOT",
        "SESSIONS",
        "ASSETS",
        "REPORTER",
        "JOB",
        "JOB_PATH",
    )
    for module in (campaign.base, campaign.base.previous, campaign.base.transport):
        for key in keys:
            if hasattr(module, key):
                monkeypatch.setattr(module, key, getattr(module, key))
            else:
                monkeypatch.setattr(module, key, None, raising=False)
    for module, extra in (
        (campaign.base, ("DEADLINE",)),
        (campaign.base.previous, ("DEADLINE", "__file__", "FollowupSupervisor", "refresh_report")),
    ):
        for key in extra:
            monkeypatch.setattr(module, key, getattr(module, key))
    for key, value in {
        "ROOT": tmp_path,
        "OUTPUT": tmp_path / "output",
        "QUEUE": tmp_path / "queue.json",
        "NATIVE": tmp_path / "native",
        "SNAPSHOT": tmp_path / "output/state.json",
        "CAMPAIGN": tmp_path / "output/campaign_state.json",
        "ASSETS": tmp_path / "assets",
        "LEASE_FILE": tmp_path / "output/lease.json",
        "JOB_PATH": tmp_path / "worker.py",
    }.items():
        monkeypatch.setattr(campaign, key, value)
    campaign.JOB_PATH.write_text("frozen new worker")
    builder = tmp_path / "scripts/prepare_feature_iteration_dataset.py"
    builder.parent.mkdir()
    builder.write_text("frozen builder")
    return tmp_path


def setup_inputs(root):
    manifest = root / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest.parent.mkdir(parents=True)
    models = {
        "Qwen/Qwen3.5-" + size: {"revision": "frozen", "num_hidden_layers": depth}
        for size, depth in (("2B", 24), ("9B", 32), ("27B", 64), ("35B-A3B", 40))
    }
    manifest.write_text(json.dumps({"models": models}))
    preparation = (
        root / "experiments/assets/jlens_followup_20261010/features_20261018/preparation.json"
    )
    preparation.parent.mkdir(parents=True)
    preparation.write_text(
        json.dumps(
            {
                "banks": {
                    mid: {
                        "bank_path": "assets/bank.pt",
                        "bank_sha256": "a" * 64,
                        "bank_manifest_path": "assets/bank.json",
                        "bank_manifest_sha256": "b" * 64,
                    }
                    for mid in models
                }
            }
        )
    )
    for path in campaign.base.CONTRACT_SOURCES:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("frozen scientific helper")
    return {
        "frozen_worker_sha256": campaign.sha(campaign.JOB_PATH),
        "frozen_builder_sha256": campaign.sha(
            root / "scripts/prepare_feature_iteration_dataset.py"
        ),
        "cycles": [],
        "jobs": [],
    }


def test_four_models_share_one_frozen_cohort(isolated):
    plan = setup_inputs(isolated)
    cycle, jobs = campaign.new_cycle(plan, 0, [])
    assert len(jobs) == 4
    assert len({job["dataset_sha256"] for job in jobs}) == 1
    assert cycle["n_cases"] == 216
    assert cycle["kind"] == "discovery"
    assert {j["phase"] for j in jobs} == {"causal_sae_discovery"}
    config = tomllib.loads((isolated / jobs[0]["config"]).read_text())
    assert config["probe"]["sae_regions"] == ["last_prefill"]
    assert config["probe"]["max_disc_candidates"] == 6
    assert config["probe"]["max_sae_features"] == 1
    assert len(config["provenance"]["worker_contract_sources"]) == 8
    assert config["run"]["job"] == "lure_feature_iteration_v1"


def test_same_policy_bound_before_confirmation_generation(isolated):
    plan = setup_inputs(isolated)
    policy = {
        "policy_id": "fixed_candidate_1",
        "model_id": "Qwen/Qwen3.5-9B",
        "candidates": [{"feature_id": 3, "layer": 23}],
    }
    cycle, jobs = campaign.new_cycle(plan, 1, [policy])
    assert cycle["kind"] == "confirmation"
    assert cycle["policy_id"] == policy["policy_id"]
    assert jobs[0]["phase"] == "sae_confirmation"
    assert all(j["phase"] == "causal_sae_discovery" for j in jobs[1:])
    assert len({j["dataset_sha256"] for j in jobs}) == 1
    cfg = tomllib.loads((isolated / jobs[0]["config"]).read_text())
    assert campaign.read(isolated / cfg["probe"]["fixed_policy_path"]) == policy


def test_no_duplicate_cohort_greedy_repetition(isolated):
    plan = setup_inputs(isolated)
    cycle, _ = campaign.new_cycle(plan, 0, [])
    plan["cycles"] = [cycle]
    with pytest.raises(ValueError, match="identical_greedy"):
        campaign.new_cycle(plan, 0, [])


def test_worker_or_builder_mutation_stops_dispatch(isolated):
    plan = setup_inputs(isolated)
    campaign.worker_guard(plan)
    campaign.JOB_PATH.write_text("changed worker")
    with pytest.raises(ValueError, match="worker_changed"):
        campaign.worker_guard(plan)
    plan["frozen_worker_sha256"] = campaign.sha(campaign.JOB_PATH)
    (isolated / "scripts/prepare_feature_iteration_dataset.py").write_text("changed builder")
    with pytest.raises(ValueError, match="builder_changed"):
        campaign.worker_guard(plan)


def test_restart_cannot_renew_lease(isolated):
    deadline = datetime(2026, 10, 20, tzinfo=UTC)
    campaign.atomic_json(campaign.LEASE_FILE, {"deadline": deadline.isoformat()})
    raw = campaign.LEASE_FILE.read_bytes()
    campaign.configure()
    assert campaign.lease_deadline() == deadline
    assert campaign.base.previous.DEADLINE == deadline
    assert campaign.base.previous.__file__ == campaign.__file__
    assert campaign.base.previous.FollowupSupervisor is campaign.CampaignSupervisor
    assert campaign.LEASE_FILE.read_bytes() == raw


@pytest.mark.parametrize("hours", [-1, 0, 25, 72])
def test_unapproved_long_initial_lease_rejected(hours):
    with pytest.raises(ValueError, match="bounded"):
        campaign.prepare(hours)


def test_existing_campaign_lease_not_overwritten(isolated):
    campaign.atomic_json(campaign.LEASE_FILE, {"deadline": "2026-10-20T00:00:00+00:00"})
    raw = campaign.LEASE_FILE.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        campaign.prepare()
    assert campaign.LEASE_FILE.read_bytes() == raw


def test_watchdog_spawns_only_new_campaign_entrypoint(isolated, monkeypatch):
    deadline = datetime.now(UTC) + timedelta(hours=23)
    campaign.atomic_json(campaign.LEASE_FILE, {"deadline": deadline.isoformat()})
    campaign.configure()
    monkeypatch.setattr(campaign.base.previous.sys, "platform", "linux")
    monkeypatch.setattr(
        campaign.base.previous, "read", lambda _: {"deadline": deadline.isoformat()}
    )
    monkeypatch.setattr(campaign.base.previous, "validate_plan", lambda value, _: value)
    calls = []

    def spawn(args, **kwargs):
        assert kwargs["start_new_session"] is True
        calls.append(args)
        return SimpleNamespace(pid=80 + len(calls))

    monkeypatch.setattr(campaign.base.previous.subprocess, "Popen", spawn)
    campaign.base.previous.start()
    assert {call[-1] for call in calls} == {"--watch", "--deadline-report"}
    assert all(Path(call[1]).name == "run_feature_iteration_campaign.py" for call in calls)


def test_finite_plan_has_no_foreign_sessions(isolated):
    setup_inputs(isolated)
    result = campaign.prepare(hours=24)
    plan = campaign.read(campaign.QUEUE)
    assert plan["adopt_sessions"] == []
    assert plan["remote_health_probes"] is True
    assert len(plan["sessions"]) == 3
    assert plan["max_cycles"] == 12
    assert len(plan["cycles"]) == 1
    assert len(plan["jobs"]) == 4
    assert result["status"] == "prepared_not_started"
    deadline = campaign.parse_deadline(plan["deadline"])
    assert 23.9 < (deadline - campaign.utc_now()).total_seconds() / 3600 <= 24


def review_harness(monkeypatch, *, fixed=True, passed=True, successes=0):
    """In-memory control flow only: no Colab, scientific files or artifacts."""
    from types import MethodType
    from unittest.mock import Mock

    policy = {"policy_id": "one_policy", "model_id": "Qwen/Qwen3.5-9B"}
    current = {
        "index": 0,
        "fixed_policies": [policy] if fixed else [],
        "state_path": "unused/state.json",
        "report_path": "unused/report.json",
    }
    obj = SimpleNamespace(
        plan={
            "cycles": [current],
            "jobs": [{"id": str(i), "cycle_index": 0} for i in range(4)],
            "max_cycles": 12,
        },
        state={"jobs": {str(i): {"status": "succeeded"} for i in range(4)}},
        stop_at=datetime.now(UTC) + timedelta(hours=12),
        retry_cpu_audits=lambda: None,
        save=lambda: None,
        event=lambda *a, **k: None,
    )
    if successes:
        obj.state["policy_confirmation_successes"] = {policy["policy_id"]: successes}
    summary = {
        "status": "verified_completed",
        "completed_models": ["a", "b", "c", "d"],
        "decision": "CONFIRM_FROZEN_POLICY" if fixed else "NEEDS_CAUSAL_METHOD_CHANGE",
        "three_lines": ["one", "two", "three"],
    }
    reporter = SimpleNamespace(
        summarize_cycle=Mock(return_value=summary),
        confirmation_gate=Mock(return_value=passed),
        select_frozen_policy=Mock(return_value=[]),
    )
    monkeypatch.setattr(campaign, "worker_guard", lambda _: None)
    monkeypatch.setattr(campaign, "validate_plan", lambda value, _: value)
    monkeypatch.setattr(campaign, "atomic_json", lambda *args: None)
    monkeypatch.setattr(campaign.importlib, "import_module", lambda _: reporter)
    monkeypatch.setattr(campaign.importlib, "reload", lambda value: value)

    def merge(self, plan):
        self.plan = plan
        for job in plan["jobs"]:
            self.state["jobs"].setdefault(job["id"], {"status": "pending"})

    obj.merge_plan = MethodType(merge, obj)
    obj.commit_cycle_transition = MethodType(
        campaign.CampaignSupervisor.commit_cycle_transition, obj
    )
    new_cycle = Mock(
        return_value=(
            {"index": 1, "fixed_policies": [policy] if fixed and passed else []},
            [{"id": f"next{i}", "cycle_index": 1} for i in range(4)],
        )
    )
    monkeypatch.setattr(campaign, "new_cycle", new_cycle)
    return obj, reporter, new_cycle


@pytest.mark.parametrize("fixed", [False, True])
def test_transient_builder_failure_retries_without_committing_decision_or_count(monkeypatch, fixed):
    obj, reporter, next_cycle = review_harness(monkeypatch, fixed=fixed)
    prepared = next_cycle.return_value
    next_cycle.side_effect = [ValueError("transient builder failure"), prepared]
    with pytest.raises(ValueError, match="transient builder"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert "cycle_decision_0" not in obj.state
    assert "pending_cycle_transition" not in obj.state
    assert "policy_confirmation_successes" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert next_cycle.call_count == 2
    assert reporter.summarize_cycle.call_count == 2
    assert "cycle_decision_0" in obj.state
    assert obj.state["policy_confirmation_successes"] == ({"one_policy": 1} if fixed else {})
    assert "pending_cycle_transition" not in obj.state
    assert obj.plan["cycles"][-1]["index"] == 1


def test_retired_policy_is_not_duplicated_after_failed_append(monkeypatch):
    obj, _, next_cycle = review_harness(monkeypatch, passed=False)
    next_cycle.side_effect = [ValueError("transient"), next_cycle.return_value]
    with pytest.raises(ValueError):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert "retired_policies" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert len(obj.state["retired_policies"]) == 1
    assert obj.state["retired_policies"][0]["policy_id"] == "one_policy"


def test_evidence_write_failure_does_not_double_count_or_commit_discovery(monkeypatch):
    obj, _, next_cycle = review_harness(monkeypatch, successes=1)
    failed = False

    def write(path, value):
        nonlocal failed
        if Path(path).name == "candidate_evidence.json" and not failed:
            failed = True
            raise OSError("temporary evidence write failure")

    monkeypatch.setattr(campaign, "atomic_json", write)
    with pytest.raises(OSError, match="evidence write"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": 1}
    assert "cycle_decision_0" not in obj.state
    assert "campaign_status" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": 2}
    assert obj.state["campaign_status"] == "generalization_evidence_found_pending_review"
    assert "cycle_decision_0" in obj.state
    assert next_cycle.call_count == 0


def test_merge_persistence_failure_resumes_journal_after_plan_pointer_advanced(monkeypatch):
    obj, reporter, next_cycle = review_harness(monkeypatch)
    original_merge = obj.merge_plan
    first = True

    def merge(plan):
        nonlocal first
        original_merge(plan)
        if first:
            first = False
            raise OSError("save failed after self.plan assignment")

    obj.merge_plan = merge
    with pytest.raises(OSError, match="self.plan assignment"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.plan["cycles"][-1]["index"] == 1
    assert "pending_cycle_transition" in obj.state
    assert "policy_confirmation_successes" not in obj.state
    assert "cycle_decision_0" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": 1}
    assert "cycle_decision_0" in obj.state
    assert "pending_cycle_transition" not in obj.state
    assert reporter.summarize_cycle.call_count == next_cycle.call_count == 1


def test_false_journal_save_never_writes_queue_and_can_resume(monkeypatch):
    obj, reporter, next_cycle = review_harness(monkeypatch)
    writes = []
    monkeypatch.setattr(campaign, "atomic_json", lambda path, value: writes.append(Path(path)))
    saves = iter([False, True, True])
    obj.save = lambda: next(saves)
    with pytest.raises(OSError, match="journal_save_deferred"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert campaign.QUEUE not in writes
    assert "pending_cycle_transition" in obj.state
    assert "cycle_decision_0" not in obj.state
    assert "policy_confirmation_successes" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": 1}
    assert "pending_cycle_transition" not in obj.state
    assert reporter.summarize_cycle.call_count == next_cycle.call_count == 1


def test_silent_false_merge_save_preserves_journal_and_does_not_commit_counts(monkeypatch):
    obj, reporter, next_cycle = review_harness(monkeypatch)
    obj.persistence_ok = True

    def save():
        obj.persistence_ok = True
        return True

    obj.save = save
    original_merge = obj.merge_plan
    first = True

    def merge(plan):
        nonlocal first
        original_merge(plan)
        if first:
            first = False
            # Real merge_plan ignores the False returned by its internal save.
            obj.persistence_ok = False

    obj.merge_plan = merge
    with pytest.raises(OSError, match="merge_save_deferred"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.plan["cycles"][-1]["index"] == 1
    assert "pending_cycle_transition" in obj.state
    assert "cycle_decision_0" not in obj.state
    assert "policy_confirmation_successes" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": 1}
    assert "pending_cycle_transition" not in obj.state
    assert reporter.summarize_cycle.call_count == next_cycle.call_count == 1


@pytest.mark.parametrize("initial_successes", [0, 1])
def test_false_final_save_restores_previous_state_and_reattaches_journal(
    monkeypatch, initial_successes
):
    obj, reporter, _ = review_harness(monkeypatch, successes=initial_successes)
    attempts = 0

    def save():
        nonlocal attempts
        attempts += 1
        obj.persistence_ok = attempts != 2
        return obj.persistence_ok

    obj.save = save
    with pytest.raises(OSError, match="final_save_deferred"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state.get("policy_confirmation_successes", {}) == (
        {"one_policy": initial_successes} if initial_successes else {}
    )
    assert "cycle_decision_0" not in obj.state
    assert "campaign_status" not in obj.state
    assert "pending_cycle_transition" in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"one_policy": initial_successes + 1}
    assert "cycle_decision_0" in obj.state
    assert "pending_cycle_transition" not in obj.state
    assert reporter.summarize_cycle.call_count == 1


def test_pending_transition_blocks_new_dispatch_even_after_other_save_recovery(monkeypatch):
    obj = object.__new__(campaign.CampaignSupervisor)
    obj.state = {"pending_cycle_transition": {"decision_key": "cycle_decision_0"}}
    ready = [{"id": "new-cycle-job"}]
    monkeypatch.setattr(campaign.base.FeatureSupervisor, "ready_jobs", lambda self: ready)
    assert obj.ready_jobs() == []
    obj.state.pop("pending_cycle_transition")
    assert obj.ready_jobs() == ready


def test_false_authoritative_save_does_not_write_derived_campaign_snapshot(monkeypatch):
    obj = object.__new__(campaign.CampaignSupervisor)
    monkeypatch.setattr(campaign.base.FeatureSupervisor, "save", lambda self: False)
    monkeypatch.setattr(campaign, "atomic_json", lambda *a: pytest.fail("Undurable snapshot"))
    assert obj.save() is False
