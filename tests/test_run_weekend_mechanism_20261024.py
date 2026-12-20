"""Local-only weekend orchestration tests: no processes, kernels, or models."""

import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_weekend_mechanism_20261024 as campaign

NOW = datetime(2026, 10, 24, 5, tzinfo=UTC)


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
            monkeypatch.setattr(module, key, getattr(module, key, None), raising=False)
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
    monkeypatch.setattr(campaign, "utc_now", lambda: NOW)
    campaign.JOB_PATH.write_text("frozen weekend worker")
    builder = tmp_path / "scripts/prepare_weekend_mechanism_dataset_20261024.py"
    builder.parent.mkdir()
    builder.write_text("frozen weekend builder")
    indirect = {}
    for path in campaign.EXTRA_FROZEN_SOURCES:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("frozen indirect source " + path)
        indirect[path] = campaign.sha(target)
    monkeypatch.setattr(campaign, "EXTRA_FROZEN_SOURCES", indirect)
    return tmp_path


def setup_inputs(root):
    manifest = root / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    models = {
        "Qwen/Qwen3.5-" + size: {"revision": "frozen", "num_hidden_layers": depth}
        for size, depth in (("2B", 24), ("9B", 32), ("27B", 64), ("35B-A3B", 40))
    }
    manifest.write_text(json.dumps({"models": models}))
    prep = root / "experiments/assets/jlens_followup_20261010/features_20261018/preparation.json"
    prep.parent.mkdir(parents=True, exist_ok=True)
    prep.write_text(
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
        target.write_text("frozen helper " + path)
    return {
        "frozen_worker_sha256": campaign.sha(campaign.JOB_PATH),
        "frozen_builder_sha256": campaign.sha(
            root / "scripts/prepare_weekend_mechanism_dataset_20261024.py"
        ),
        "cycles": [],
        "jobs": [],
    }


def policy(
    model="Qwen/Qwen3.5-9B", training="inverse_relation_composition", identity="fixed_candidate"
):
    return {
        "policy_id": identity,
        "model_id": model,
        "training_rule": training,
        "candidates": [
            {
                "feature_id": 3,
                "layer": campaign.PUBLIC_SAE_LAYERS[model.removeprefix("Qwen/Qwen3.5-")][0],
                "families": [training, "reported_claim_scope", "locker_swaps"],
            }
        ],
    }


def test_four_models_same_cohort_and_expanded_physical_search(isolated):
    plan = setup_inputs(isolated)
    cycle, jobs = campaign.new_cycle(plan, 0, [])
    assert len(jobs) == 4
    assert len({job["dataset_sha256"] for job in jobs}) == 1
    assert cycle["training_rule"] == "inverse_relation_composition"
    assert cycle["n_cases"] == 216
    assert {job["phase"] for job in jobs} == {"mechanism_discovery"}
    for job in jobs:
        config = tomllib.loads((isolated / job["config"]).read_text())
        probe = config["probe"]
        size = job["model_id"].removeprefix("Qwen/Qwen3.5-")
        assert probe["sae_layers"] == campaign.PUBLIC_SAE_LAYERS[size]
        assert probe["sae_regions"] == ["last_prefill", "question_target", "decisive_premise"]
        assert probe["group_sizes"] == [4, 8, 16]
        assert probe["sae_alphas"] == [0.25, 0.5, 1.0]
        assert probe["off_max_new_tokens"] == 64
        assert config["model"]["dtype"] == "bfloat16"
        assert config["run"]["job"] == "lure_mechanism_search_v2_20261024"
        assert config["provenance"]["indirect_runtime_sources"] == campaign.EXTRA_FROZEN_SOURCES
        assert len(config["provenance"]["worker_contract_sources"]) == 8
        assert job["max_attempts"] == 1
        assert job["max_collection_attempts"] == 3


def test_policy_confirmation_freezes_training_rule_not_cycle_rotation(isolated):
    plan = setup_inputs(isolated)
    fixed = policy()
    for index in (1, 2, 127, 255):
        cycle, jobs = campaign.new_cycle(plan, index, [fixed])
        cohort = campaign.read(isolated / cycle["dataset_path"])
        assert cohort["training_rule"] == cycle["training_rule"] == fixed["training_rule"]
        assert cohort["curriculum_novelty"]["CONFIRM_operations"] == [
            "alias_identity_resolution",
            "role_resource_authorization",
            "field_scoped_last_write",
            "debt_snapshot",
        ]
        assert jobs[0]["phase"] == "mechanism_confirmation"
        assert {job["phase"] for job in jobs[1:]} == {"mechanism_discovery"}
        assert len({job["dataset_sha256"] for job in jobs}) == 1
        config = tomllib.loads((isolated / jobs[0]["config"]).read_text())
        assert campaign.read(isolated / config["probe"]["fixed_policy_path"]) == fixed
        assert config["probe"]["sae_layers"] == campaign.PUBLIC_SAE_LAYERS["9B"]
        assert fixed["candidates"][0]["layer"] in config["probe"]["capture_layers"]


def test_conflicting_source_training_rules_cannot_be_combined(isolated):
    plan = setup_inputs(isolated)
    with pytest.raises(ValueError, match="different_fixed_training"):
        campaign.new_cycle(
            plan, 1, [policy(), policy("Qwen/Qwen3.5-2B", "alias_identity_resolution", "second")]
        )


def test_candidate_family_fallback_is_unique_and_fail_closed(isolated):
    plan = setup_inputs(isolated)
    fixed = policy()
    fixed.pop("training_rule")
    cycle, _ = campaign.new_cycle(plan, 1, [fixed])
    assert cycle["training_rule"] == "inverse_relation_composition"
    fixed["candidates"][0]["families"].append("alias_identity_resolution")
    with pytest.raises(ValueError, match="exactly_one"):
        campaign.new_cycle(plan, 2, [fixed])


def test_no_identical_cohort_repetition(isolated):
    plan = setup_inputs(isolated)
    cycle, _ = campaign.new_cycle(plan, 0, [])
    plan["cycles"] = [cycle]
    with pytest.raises(ValueError, match="identical_greedy"):
        campaign.new_cycle(plan, 0, [])


@pytest.mark.parametrize("target", ["worker", "builder", *campaign.EXTRA_FROZEN_SOURCES])
def test_all_direct_and_indirect_frozen_sources_guard_dispatch(isolated, target):
    plan = setup_inputs(isolated)
    campaign.worker_guard(plan)
    path = (
        campaign.JOB_PATH
        if target == "worker"
        else isolated
        / (
            "scripts/prepare_weekend_mechanism_dataset_20261024.py"
            if target == "builder"
            else target
        )
    )
    path.write_text("tampered source")
    with pytest.raises(ValueError, match="Frozen_"):
        campaign.worker_guard(plan)


def test_default_end_is_sunday_2359_kst_and_bound_to_256_cycles(isolated):
    setup_inputs(isolated)
    result = campaign.prepare()
    plan = campaign.read(campaign.QUEUE)
    assert campaign.parse_deadline(plan["deadline"]) == campaign.DEFAULT_DEADLINE
    assert campaign.DEFAULT_DEADLINE.isoformat() == "2026-10-25T23:59:00+09:00"
    assert plan["max_cycles"] == 256
    assert plan["adopt_sessions"] == []
    assert plan["sessions"] == ["jweek1024-a", "jweek1024-b", "jweek1024-c"]
    assert len(plan["jobs"]) == 4
    assert result["status"] == "prepared_not_started"
    assert campaign.read(campaign.LEASE_FILE)["renewal_requires_explicit_action"]


@pytest.mark.parametrize(
    "deadline",
    [
        NOW,
        NOW - timedelta(seconds=1),
        NOW + timedelta(hours=49),
        campaign.DEFAULT_DEADLINE + timedelta(seconds=1),
    ],
)
def test_out_of_scope_deadline_rejected_before_writes(isolated, deadline):
    with pytest.raises(ValueError, match="deadline"):
        campaign.prepare(deadline)
    assert not campaign.LEASE_FILE.exists()


def test_existing_lease_never_overwritten_and_restart_does_not_renew(isolated):
    campaign.atomic_json(campaign.LEASE_FILE, {"deadline": campaign.DEFAULT_DEADLINE.isoformat()})
    original = campaign.LEASE_FILE.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        campaign.prepare()
    campaign.configure()
    assert campaign.LEASE_FILE.read_bytes() == original
    assert campaign.base.previous.DEADLINE == campaign.DEFAULT_DEADLINE
    assert Path(campaign.base.previous.__file__).name == "run_weekend_mechanism_20261024.py"


def review_harness(
    monkeypatch, *, fixed=True, passed=True, successes=0, failed_models=(), streaks=None
):
    fixed_policy = policy()
    current = {
        "index": 0,
        "fixed_policies": [fixed_policy] if fixed else [],
        "state_path": "unused/state.json",
        "report_path": "unused/report.json",
    }
    models = ["Qwen/Qwen3.5-" + size for size in campaign.MODELS]
    jobs = [{"id": str(i), "model_id": model, "cycle_index": 0} for i, model in enumerate(models)]
    obj = SimpleNamespace(
        plan={"cycles": [current], "jobs": jobs, "max_cycles": 256},
        state={
            "jobs": {
                job["id"]: {"status": "failed" if job["model_id"] in failed_models else "succeeded"}
                for job in jobs
            }
        },
        stop_at=NOW + timedelta(hours=12),
        retry_cpu_audits=lambda: None,
        save=lambda: None,
        event=lambda *args, **kwargs: None,
    )
    if successes:
        obj.state["policy_confirmation_successes"] = {fixed_policy["policy_id"]: successes}
    if streaks:
        obj.state["model_failure_streaks"] = dict(streaks)
    summary = {
        "status": "verified_completed",
        "completed_models": [model for model in models if model not in failed_models],
        "decision": "CONFIRM_FROZEN_POLICY" if fixed else "NEEDS_CAUSAL_METHOD_CHANGE",
        "three_lines": ["one", "two", "three"],
    }
    reporter = SimpleNamespace(
        summarize_cycle=Mock(return_value=summary),
        confirmation_gate=Mock(return_value=passed),
        select_frozen_policy=Mock(return_value=[]),
    )
    monkeypatch.setattr(campaign, "utc_now", lambda: NOW)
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
    next_cycle = Mock(
        return_value=(
            {"index": 1, "fixed_policies": [fixed_policy] if fixed and passed else []},
            [
                {"id": "next" + str(i), "model_id": model, "cycle_index": 1}
                for i, model in enumerate(models)
            ],
        )
    )
    monkeypatch.setattr(campaign, "new_cycle", next_cycle)
    return obj, reporter, next_cycle


def test_two_successful_fixed_batches_keep_running_same_policy(monkeypatch):
    obj, _, next_cycle = review_harness(monkeypatch, successes=1)
    writes = []
    monkeypatch.setattr(
        campaign, "atomic_json", lambda path, value: writes.append((Path(path), value))
    )
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"fixed_candidate": 2}
    assert obj.plan["cycles"][-1]["index"] == 1
    assert next_cycle.call_args.args[2][0]["policy_id"] == "fixed_candidate"
    assert any(path.name == "candidate_evidence.json" for path, _ in writes)
    assert obj.state.get("campaign_status") != "generalization_evidence_found_pending_review"


def test_second_model_failure_isolated_healthy_models_keep_next_cycle(monkeypatch):
    model = "Qwen/Qwen3.5-9B"
    obj, _, next_cycle = review_harness(
        monkeypatch, fixed=False, failed_models=(model,), streaks={model: 1}
    )
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["model_failure_streaks"][model] == 2
    assert model in obj.state["quarantined_models"]
    assert next_cycle.call_count == 1
    assert obj.state.get("campaign_status") != "all_models_quarantined_requires_review"


def test_all_models_second_failure_stops_instead_of_spinning(monkeypatch):
    models = ["Qwen/Qwen3.5-" + size for size in campaign.MODELS]
    obj, _, next_cycle = review_harness(
        monkeypatch, fixed=False, failed_models=models, streaks={model: 1 for model in models}
    )
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["campaign_status"] == "all_models_quarantined_requires_review"
    assert next_cycle.call_count == 0


def test_quarantined_jobs_skipped_as_missing_not_fake_zero(monkeypatch):
    obj = object.__new__(campaign.CampaignSupervisor)
    model = "Qwen/Qwen3.5-9B"
    ready = [{"id": "bad", "model_id": model}, {"id": "healthy", "model_id": "Qwen/Qwen3.5-2B"}]
    obj.state = {
        "jobs": {
            "failed": {"status": "failed"},
            "bad": {"status": "pending"},
            "healthy": {"status": "pending"},
        },
        "quarantined_models": {model: {"last_failed_job_id": "failed"}},
    }
    monkeypatch.setattr(campaign.base.FeatureSupervisor, "ready_jobs", lambda self: ready)
    obj.save = Mock()
    assert obj.ready_jobs() == [ready[1]]
    assert obj.state["jobs"]["bad"]["status"] == "skipped_condition"
    assert obj.state["jobs"]["bad"]["failure_kind"] == "model_quarantined"


@pytest.mark.parametrize(
    "save_at,error", [(1, "journal_save_deferred"), (2, "final_save_deferred")]
)
def test_false_save_never_commits_counts_and_journal_resumes(monkeypatch, save_at, error):
    obj, reporter, next_cycle = review_harness(monkeypatch)
    calls = 0

    def save():
        nonlocal calls
        calls += 1
        return calls != save_at

    obj.save = save
    with pytest.raises(OSError, match=error):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert "pending_cycle_transition" in obj.state
    assert "policy_confirmation_successes" not in obj.state
    assert "cycle_decision_0" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"fixed_candidate": 1}
    assert "pending_cycle_transition" not in obj.state
    assert reporter.summarize_cycle.call_count == next_cycle.call_count == 1


def test_silent_false_merge_save_keeps_journal(monkeypatch):
    obj, reporter, next_cycle = review_harness(monkeypatch)
    original_merge = obj.merge_plan
    first = True

    def merge(plan):
        nonlocal first
        original_merge(plan)
        obj.persistence_ok = not first
        first = False

    obj.merge_plan = merge
    with pytest.raises(OSError, match="merge_save_deferred"):
        campaign.CampaignSupervisor.extend_curriculum(obj)
    assert "pending_cycle_transition" in obj.state
    assert "policy_confirmation_successes" not in obj.state
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["policy_confirmation_successes"] == {"fixed_candidate": 1}
    assert reporter.summarize_cycle.call_count == next_cycle.call_count == 1


def test_pending_transition_blocks_dispatch(monkeypatch):
    obj = object.__new__(campaign.CampaignSupervisor)
    obj.state = {"pending_cycle_transition": {}}
    monkeypatch.setattr(campaign.base.FeatureSupervisor, "ready_jobs", lambda self: [{"id": "new"}])
    assert obj.ready_jobs() == []


def test_near_deadline_no_new_90_minute_jobs(monkeypatch):
    obj, _, next_cycle = review_harness(monkeypatch)
    obj.stop_at = NOW + timedelta(minutes=89)
    campaign.CampaignSupervisor.extend_curriculum(obj)
    assert obj.state["campaign_status"] == "lease_ending_results_saved"
    assert next_cycle.call_count == 0


def test_owned_recovery_rejects_foreign_and_busy_without_probing_foreign(isolated, monkeypatch):
    from experiments.runners import artifact_transport

    probe = Mock(return_value={"health_code": "remote_busy"})
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", probe)
    campaign.atomic_json(campaign.SNAPSHOT, {"owned_sessions": ["foreign-session"]})
    assert campaign.owned_recovery_is_idle()[0] is False
    assert probe.call_count == 0
    campaign.atomic_json(campaign.SNAPSHOT, {"owned_sessions": [campaign.SESSIONS[0]]})
    assert campaign.owned_recovery_is_idle() == (False, {campaign.SESSIONS[0]: "remote_busy"})
    assert probe.call_args.args == (campaign.SESSIONS[0],)
    probe.return_value = {"health_code": "remote_idle"}
    assert campaign.owned_recovery_is_idle()[0] is True


def test_watchdog_defers_second_spawn_until_existing_owned_gpu_is_idle(isolated, monkeypatch):
    campaign.atomic_json(campaign.LEASE_FILE, {"deadline": (NOW + timedelta(hours=2)).isoformat()})
    campaign.atomic_json(campaign.SNAPSHOT, {"supervisor_status": "queue_exhausted"})
    recovery = Mock(
        side_effect=[
            (False, {campaign.SESSIONS[0]: "remote_busy"}),
            (True, {campaign.SESSIONS[0]: "remote_idle"}),
        ]
    )
    monkeypatch.setattr(campaign, "owned_recovery_is_idle", recovery)
    sleeps = []
    monkeypatch.setattr(campaign.time, "sleep", sleeps.append)
    spawns = []

    def spawn(args, **kwargs):
        assert args[-1] == "--launch"
        assert Path(args[1]).name == "run_weekend_mechanism_20261024.py"
        if spawns:
            assert recovery.call_count == 2
        spawns.append(args)
        code = 1 if len(spawns) == 1 else 0
        return SimpleNamespace(poll=lambda: code, returncode=code)

    monkeypatch.setattr(campaign.subprocess, "Popen", spawn)
    assert campaign.watch()["status"] == "queue_exhausted"
    assert len(spawns) == 2
    assert recovery.call_count == 2
    assert len(sleeps) >= 2


@pytest.mark.parametrize("reason", ["stop", "deadline"])
def test_watchdog_initial_stop_or_deadline_never_spawns(isolated, monkeypatch, reason):
    campaign.atomic_json(
        campaign.LEASE_FILE,
        {
            "deadline": (
                NOW - timedelta(seconds=1) if reason == "deadline" else NOW + timedelta(hours=1)
            ).isoformat()
        },
    )
    if reason == "stop":
        campaign.atomic_json(campaign.NATIVE / "stop_requested.json", {})
    monkeypatch.setattr(
        campaign.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("No process is allowed")
    )
    assert campaign.watch()["status"] == ("deadline" if reason == "deadline" else "interrupted")


def test_false_authoritative_save_does_not_publish_undurable_snapshot(monkeypatch):
    obj = object.__new__(campaign.CampaignSupervisor)
    monkeypatch.setattr(campaign.base.FeatureSupervisor, "save", lambda self: False)
    monkeypatch.setattr(campaign, "atomic_json", lambda *args: pytest.fail("Undurable snapshot"))
    assert obj.save() is False
