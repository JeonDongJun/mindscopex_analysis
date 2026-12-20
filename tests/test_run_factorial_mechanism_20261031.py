"""CPU-only controller tests: no kernels, model loads, or real processes."""

from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_factorial_mechanism_20261031 as campaign

control = campaign.control
NOW = datetime(2026, 10, 31, 3, tzinfo=UTC)


def fixed_policy():
    return {
        "policy_id": "unchanged_historical_c12",
        "model_id": "Qwen/Qwen3.5-35B-A3B",
        "model_revision": "frozen",
        "training_rule": "inverse_relation_composition",
        "candidates": [{
            "kind": "dense_direction", "layer": 34, "region": "last_prefill", "alpha": 0.5,
            "families": ["inverse_relation_composition", "reported_claim_scope", "locker_swaps"],
            "dense_direction": [1.0, 0.0],
        }],
    }


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    keys = (
        "ROOT", "OUTPUT", "QUEUE", "NATIVE", "SNAPSHOT", "SESSIONS", "ASSETS", "REPORTER",
        "JOB", "JOB_PATH", "DEADLINE", "validate_plan", "launch", "__file__",
        "FollowupSupervisor", "refresh_report",
    )
    for module in (campaign.queue_runtime, control.base, control.base.previous,
                   control.base.transport):
        for key in keys:
            if hasattr(module, key):
                monkeypatch.setattr(module, key, getattr(module, key))
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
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
        monkeypatch.setattr(control, key, value)
    monkeypatch.setattr(control, "utc_now", lambda: NOW)
    control.JOB_PATH.write_text("frozen new worker", encoding="utf-8")
    builder = tmp_path / "scripts/prepare_factorial_mechanism_dataset_20261031.py"
    builder.parent.mkdir()
    builder.write_text("frozen new builder", encoding="utf-8")
    indirect = {}
    for path in control.EXTRA_FROZEN_SOURCES:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("frozen indirect source " + path, encoding="utf-8")
        indirect[path] = control.sha(target)
    monkeypatch.setattr(control, "EXTRA_FROZEN_SOURCES", indirect)
    monkeypatch.setattr(campaign, "original_policy", fixed_policy)
    return tmp_path


def setup_inputs(root):
    manifest = root / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    models = {
        "Qwen/Qwen3.5-" + size: {"revision": "frozen", "num_hidden_layers": depth}
        for size, depth in (("2B", 24), ("9B", 32), ("27B", 64), ("35B-A3B", 40))
    }
    manifest.write_text(json.dumps({"models": models}), encoding="utf-8")
    prep = root / "experiments/assets/jlens_followup_20261010/features_20261018/preparation.json"
    prep.parent.mkdir(parents=True, exist_ok=True)
    prep.write_text(json.dumps({"banks": {
        mid: {
            "bank_path": "assets/bank.pt", "bank_sha256": "a" * 64,
            "bank_manifest_path": "assets/bank.json", "bank_manifest_sha256": "b" * 64,
        } for mid in models
    }}), encoding="utf-8")
    for path in control.base.CONTRACT_SOURCES:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("frozen helper " + path, encoding="utf-8")
    return {
        "frozen_worker_sha256": control.sha(control.JOB_PATH),
        "frozen_builder_sha256": control.sha(
            root / "scripts/prepare_factorial_mechanism_dataset_20261031.py"
        ),
        "cycles": [], "jobs": [],
    }


def test_versioned_loader_pins_template_and_new_scope():
    assert hashlib.sha256(campaign.TEMPLATE_PATH.read_bytes()).hexdigest() == (
        campaign.TEMPLATE_SHA
    )
    assert control.DEFAULT_DEADLINE.isoformat() == "2026-11-01T17:00:00+09:00"
    assert control.JOB == "lure_mechanism_factorial_v3_20261031"
    assert control.SESSIONS == [f"jfactor1031-{letter}" for letter in "abcd"]
    assert "experiments/jobs/lure_mechanism_search_v2_20261024.py" in (
        control.EXTRA_FROZEN_SOURCES
    )


def test_modified_template_is_rejected_before_exec(tmp_path, monkeypatch):
    source = tmp_path / "template.py"
    source.write_text("raise AssertionError('must not execute')", encoding="utf-8")
    monkeypatch.setattr(campaign, "TEMPLATE_PATH", source)
    with pytest.raises(ValueError, match="Frozen_scheduler_template_changed"):
        campaign.load_controller()


def test_four_models_same_full_factorial_cohort_with_c12_first(isolated):
    plan = setup_inputs(isolated)
    cycle, jobs = campaign.new_cycle(plan, 0, [])
    assert len(jobs) == 4
    assert cycle["n_cases"] == 324
    assert cycle["fixed_policies"] == [fixed_policy()]
    assert len({j["dataset_sha256"] for j in jobs}) == 1
    assert jobs[0]["model_id"] == "Qwen/Qwen3.5-35B-A3B"
    assert jobs[0]["phase"] == "mechanism_confirmation"
    assert all(j["phase"] == "mechanism_discovery" for j in jobs[1:])
    cohort = control.read(isolated / cycle["dataset_path"])
    assert cohort["feature_evaluation_cases"] == 162
    assert all(r["feature_evaluation"] for r in cohort["cases"] if r["split"] == "CONFIRM")
    for job in jobs:
        config = tomllib.loads((isolated / job["config"]).read_text())
        assert config["run"]["job"] == control.JOB
        assert config["probe"]["max_fit_pairs"] == 81
        assert config["probe"]["max_diagnostic_pairs"] == 6
        assert config["probe"]["off_max_new_tokens"] == 64
        size = job["model_id"].removeprefix("Qwen/Qwen3.5-")
        assert config["probe"]["sae_layers"] == control.PUBLIC_SAE_LAYERS[size]
        assert config["model"]["dtype"] == "bfloat16"
        assert config["provenance"]["indirect_runtime_sources"] == (
            control.EXTRA_FROZEN_SOURCES
        )
        assert job["max_attempts"] == 1
        assert job["max_collection_attempts"] == 3
        assert job["min_remaining_seconds"] == 1800


def test_initial_c12_is_not_reinjected_after_first_cycle(isolated, monkeypatch):
    plan = setup_inputs(isolated)
    original = Mock(side_effect=AssertionError("must not reselect c12"))
    monkeypatch.setattr(campaign, "original_policy", original)
    cycle, jobs = campaign.new_cycle(plan, 2, [])
    assert cycle["fixed_policies"] == []
    assert all(j["phase"] == "mechanism_discovery" for j in jobs)
    assert original.call_count == 0


def test_frozen_policy_preserves_training_site_and_cohort_across_rotation(isolated):
    plan = setup_inputs(isolated)
    fixed = fixed_policy()
    cycle, jobs = campaign.new_cycle(plan, 1, [fixed])
    assert cycle["training_rule"] == fixed["training_rule"]
    config = tomllib.loads((isolated / jobs[0]["config"]).read_text())
    actual = control.read(isolated / config["probe"]["fixed_policy_path"])
    assert actual == fixed
    assert fixed["candidates"][0]["layer"] in config["probe"]["capture_layers"]
    assert len(config["probe"]["sae_layers"]) == 3


def test_prepare_prefetches_only_own_model_dependencies_and_fixed_two_batches(isolated):
    setup_inputs(isolated)
    result = campaign.prepare()
    plan = control.read(control.QUEUE)
    assert result["status"] == "prepared_not_started"
    assert result["initial_batches"] == 2 and result["jobs"] == 8
    assert plan["sessions"] == campaign.SESSIONS
    assert plan["adopt_sessions"] == []
    assert len(plan["cycles"]) == 2
    first, second = plan["cycles"]
    assert first["fixed_policies"] == second["fixed_policies"] == [fixed_policy()]
    assert first["dataset_sha256"] != second["dataset_sha256"]
    by_id = {j["id"]: j for j in plan["jobs"]}
    for job in plan["jobs"]:
        if job["cycle_index"] == 0:
            assert job["depends_on"] == []
        else:
            assert len(job["depends_on"]) == 1
            prior = by_id[job["depends_on"][0]]
            assert prior["cycle_index"] == 0
            assert prior["model_id"] == job["model_id"]
    assert "Notion_snapshot_page_id" not in plan["protocol"]
    lease = control.read(control.LEASE_FILE)
    assert lease["renewal_requires_explicit_action"] is True
    assert lease["authorization"] == "user_20261031_continue_until_Nov01_1700_Asia_Seoul"
    assert plan["max_cycles"] == 256


def test_existing_lease_is_not_renewed(isolated):
    control.atomic_json(control.LEASE_FILE, {"deadline": control.DEFAULT_DEADLINE.isoformat()})
    original = control.LEASE_FILE.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        campaign.prepare()
    assert control.LEASE_FILE.read_bytes() == original


@pytest.mark.parametrize("deadline", [
    NOW, NOW - timedelta(seconds=1), NOW + timedelta(hours=49),
    control.DEFAULT_DEADLINE + timedelta(seconds=1),
])
def test_out_of_scope_deadline_refused_before_writes(isolated, deadline):
    with pytest.raises(ValueError, match="deadline"):
        campaign.prepare(deadline)
    assert not control.LEASE_FILE.exists()


def test_four_slot_exception_only_applies_to_exact_allowlist(isolated):
    setup_inputs(isolated)
    campaign.prepare()
    plan = control.read(control.QUEUE)
    assert campaign.validate_plan(plan, isolated) is plan
    foreign = copy.deepcopy(plan)
    foreign["sessions"][-1] = "jfactor1031-foreign"
    with pytest.raises(ValueError, match="one to three"):
        campaign.validate_plan(foreign, isolated)
    other = copy.deepcopy(plan)
    other["session_prefix"] = "unrelated"
    with pytest.raises(ValueError, match="one to three"):
        campaign.validate_plan(other, isolated)
    adopted = copy.deepcopy(plan)
    adopted["adopt_sessions"] = [campaign.SESSIONS[0]]
    with pytest.raises(ValueError, match="Foreign_runtime_adoption"):
        campaign.validate_plan(adopted, isolated)


def test_configure_installs_four_slot_hooks_and_new_launch(isolated):
    control.atomic_json(control.LEASE_FILE, {"deadline": control.DEFAULT_DEADLINE.isoformat()})
    campaign.configure()
    assert campaign.queue_runtime.validate_plan is campaign.validate_plan
    assert control.validate_plan is campaign.validate_plan
    for module in (control.base, control.base.previous, control.base.transport):
        if hasattr(module, "validate_plan"):
            assert module.validate_plan is campaign.validate_plan
    assert control.base.previous.launch is campaign.launch
    assert control.CampaignSupervisor is campaign.CampaignSupervisor
    assert Path(control.base.previous.__file__).name == "run_factorial_mechanism_20261031.py"


def historical_audit():
    return {
        "verified": True, "FULL_verified": True, "native_proof_verified": True,
        "selected_policy": {"candidates": fixed_policy()["candidates"]},
        "model_id": fixed_policy()["model_id"], "model_revision": "frozen",
        "training_rule": fixed_policy()["training_rule"], "run_dir": "historical/c12",
        "archive_sha256": "a" * 64, "artifact_sha256": {"results.json": "b" * 64},
        "source_job_sha256": "c" * 64,
    }


def test_original_policy_requires_fresh_full_and_physical_native_audit(monkeypatch):
    audited = historical_audit()
    reporter = SimpleNamespace(audit_run=Mock(return_value=audited))
    monkeypatch.setattr(campaign.importlib, "import_module", lambda _: reporter)
    result = campaign.original_policy()
    assert result["candidates"] == fixed_policy()["candidates"]
    assert len(result["policy_id"]) == 20
    assert reporter.audit_run.call_count == 1
    for key in ("verified", "FULL_verified", "native_proof_verified"):
        bad = {**audited, key: False}
        reporter.audit_run.return_value = bad
        with pytest.raises(ValueError, match="fresh_FULL_verified"):
            campaign.original_policy()


@pytest.mark.parametrize("field,value", [
    ("kind", "sae_group"), ("layer", 33), ("region", "question_target"), ("alpha", 1.0),
])
def test_original_policy_refuses_changed_prespecified_intervention(monkeypatch, field, value):
    audited = historical_audit()
    audited["selected_policy"]["candidates"][0][field] = value
    reporter = SimpleNamespace(audit_run=Mock(return_value=audited))
    monkeypatch.setattr(campaign.importlib, "import_module", lambda _: reporter)
    with pytest.raises(ValueError, match="Prespecified_c12_policy_not_found"):
        campaign.original_policy()


def prefetched_harness(monkeypatch, *, passed=True):
    cycles = [{
        "index": index, "fixed_policies": [fixed_policy()],
        "state_path": f"cycles/{index}/state.json", "report_path": f"cycles/{index}/report.json",
    } for index in (0, 1)]
    obj = SimpleNamespace(
        plan={"cycles": cycles, "jobs": [
            {"id": "c0", "cycle_index": 0}, {"id": "c1", "cycle_index": 1},
        ]},
        state={"jobs": {"c0": {"status": "succeeded"}, "c1": {"status": "running"}}},
        save=Mock(return_value=True),
    )
    reporter = SimpleNamespace(
        summarize_cycle=Mock(return_value={
            "decision": "FIXED_POLICY_TESTED", "three_lines": ["one", "two", "three"],
        }),
        confirmation_gate=Mock(return_value=passed),
    )
    monkeypatch.setattr(campaign.importlib, "import_module", lambda _: reporter)
    monkeypatch.setattr(control, "atomic_json", Mock())
    parent = Mock(return_value="parent_called")
    inherited = next(cls for cls in campaign.CampaignSupervisor.__mro__[1:]
                     if "extend_curriculum" in cls.__dict__)
    monkeypatch.setattr(inherited, "extend_curriculum", parent)
    return obj, reporter, parent


def test_prefetched_completed_cycle_counts_once_without_waiting_for_peer_batch(monkeypatch):
    obj, reporter, parent = prefetched_harness(monkeypatch)
    # Call with an actual instance: the method intentionally uses zero-arg super().
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    assert campaign.CampaignSupervisor.extend_curriculum(instance) == "parent_called"
    assert instance.state["policy_confirmation_successes"] == {fixed_policy()["policy_id"]: 1}
    assert instance.state["prefetched_cycle_reviewed_0"]["fresh_batch_counted_once"]
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert reporter.summarize_cycle.call_count == 1
    assert reporter.confirmation_gate.call_count == 1
    assert parent.call_count == 2


def test_prefetched_failed_gate_is_reviewed_without_positive_count(monkeypatch):
    obj, _, _ = prefetched_harness(monkeypatch, passed=False)
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {}
    assert instance.state["prefetched_cycle_reviewed_0"]["fresh_batch_counted_once"]


def test_parent_reviewed_cycle_is_not_counted_again_after_next_cycle_append(monkeypatch):
    obj, reporter, parent = prefetched_harness(monkeypatch)
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    instance.plan["cycles"].append({
        "index": 2, "fixed_policies": [fixed_policy()],
        "state_path": "cycles/2/state.json", "report_path": "cycles/2/report.json",
    })
    instance.plan["jobs"].append({"id": "c2", "cycle_index": 2})
    instance.state["jobs"].update({
        "c1": {"status": "succeeded"}, "c2": {"status": "running"},
    })
    instance.state.update({
        "prefetched_cycle_reviewed_0": {"fresh_batch_counted_once": True},
        "cycle_decision_1": {"decision": "already_parent_reviewed"},
        "policy_confirmation_successes": {fixed_policy()["policy_id"]: 2},
    })
    campaign.CampaignSupervisor.extend_curriculum(instance)
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {fixed_policy()["policy_id"]: 2}
    assert "prefetched_cycle_reviewed_1" not in instance.state
    assert reporter.summarize_cycle.call_count == 0
    assert reporter.confirmation_gate.call_count == 0
    assert parent.call_count == 2


def test_initial_prefix_is_counted_but_parent_reviewed_peer_is_not(monkeypatch):
    obj, reporter, _ = prefetched_harness(monkeypatch)
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    instance.plan["cycles"].append({
        "index": 2, "fixed_policies": [fixed_policy()],
        "state_path": "cycles/2/state.json", "report_path": "cycles/2/report.json",
    })
    instance.plan["jobs"].append({"id": "c2", "cycle_index": 2})
    instance.state["jobs"].update({
        "c1": {"status": "succeeded"}, "c2": {"status": "running"},
    })
    instance.state.update({
        "cycle_decision_1": {"decision": "already_parent_reviewed"},
        "policy_confirmation_successes": {fixed_policy()["policy_id"]: 1},
    })
    campaign.CampaignSupervisor.extend_curriculum(instance)
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {fixed_policy()["policy_id"]: 2}
    assert "prefetched_cycle_reviewed_0" in instance.state
    assert "prefetched_cycle_reviewed_1" not in instance.state
    assert reporter.summarize_cycle.call_count == 1
    assert reporter.confirmation_gate.call_count == 1


def test_prefetched_false_save_rolls_back_and_retry_does_not_double_count(monkeypatch):
    obj, reporter, parent = prefetched_harness(monkeypatch)
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    instance.save = Mock(side_effect=[False, True])
    with pytest.raises(OSError, match="Prefetched_cycle_review_save_deferred"):
        campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state.get("policy_confirmation_successes", {}) == {}
    assert "prefetched_cycle_reviewed_0" not in instance.state
    assert parent.call_count == 0
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {fixed_policy()["policy_id"]: 1}
    assert reporter.confirmation_gate.call_count == 2


@pytest.mark.parametrize("error", [OSError("locked state"), RuntimeError("deferred state")])
def test_prefetched_raised_save_rolls_back_and_can_be_retried(monkeypatch, error):
    obj, _, parent = prefetched_harness(monkeypatch)
    instance = object.__new__(campaign.CampaignSupervisor)
    instance.__dict__.update(obj.__dict__)
    instance.state["policy_confirmation_successes"] = {"prior_policy": 2}
    instance.save = Mock(side_effect=[error, True])
    with pytest.raises(type(error), match=str(error)):
        campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {"prior_policy": 2}
    assert "prefetched_cycle_reviewed_0" not in instance.state
    assert parent.call_count == 0
    campaign.CampaignSupervisor.extend_curriculum(instance)
    assert instance.state["policy_confirmation_successes"] == {
        "prior_policy": 2, fixed_policy()["policy_id"]: 1,
    }
    assert parent.call_count == 1


def test_credential_refresh_covers_exact_four_names_in_two_bounded_pairs(isolated, monkeypatch):
    from scripts import refresh_colab_proxy_tokens

    control.atomic_json(control.LEASE_FILE, {"deadline": (NOW + timedelta(hours=1)).isoformat()})
    values = iter([NOW, NOW, NOW + timedelta(hours=2)])
    monkeypatch.setattr(campaign.queue_runtime, "utc_now", lambda: next(values))
    refresh = Mock()
    monkeypatch.setattr(refresh_colab_proxy_tokens, "refresh_once", refresh)
    monkeypatch.setattr(campaign.time, "sleep", Mock())
    assert campaign.credential_watch() == {"status": "deadline"}
    assert [call.args[0] for call in refresh.call_args_list] == [
        campaign.SESSIONS[:2], campaign.SESSIONS[2:],
    ]
    assert all(call.kwargs == {"apply": True} for call in refresh.call_args_list)


def resume_harness(isolated, monkeypatch):
    control.atomic_json(control.LEASE_FILE, {"deadline": (NOW + timedelta(hours=1)).isoformat()})
    control.atomic_json(control.QUEUE, {"deadline": (NOW + timedelta(hours=1)).isoformat()})
    control.atomic_json(control.SNAPSHOT, {"active_sessions": {}})
    control.atomic_json(control.NATIVE / "launch_pid.json", {"pids": {"watch": 2147483647}})
    control.atomic_json(control.NATIVE / "stop_requested.json", {"requested_at_utc": NOW.isoformat()})
    monkeypatch.setattr(campaign.sys, "platform", "linux")
    monkeypatch.setattr(campaign, "configure", Mock())
    monkeypatch.setattr(campaign, "validate_plan", lambda plan, _root: plan)
    monkeypatch.setattr(control, "worker_guard", Mock())
    monkeypatch.setattr(campaign.queue_runtime, "utc_now", lambda: NOW)
    monkeypatch.setattr(campaign, "owned_recovery_is_idle", lambda: (True, {}))

    def start():
        control.atomic_json(control.NATIVE / "launch_pid.json", {"pids": {"watch": 123}})
        return {"status": "detached_processes_started"}

    started = Mock(side_effect=start)
    monkeypatch.setattr(control.base.previous, "start", started)
    monkeypatch.setattr(campaign.subprocess, "Popen", Mock(return_value=SimpleNamespace(pid=124)))
    return started


def test_scoped_resume_preserves_lease_and_archives_stopped_receipts(isolated, monkeypatch):
    started = resume_harness(isolated, monkeypatch)
    lease_bytes = control.LEASE_FILE.read_bytes()
    result = campaign.resume_stopped_campaign()
    assert result["lease_renewed"] is False
    assert control.LEASE_FILE.read_bytes() == lease_bytes
    assert started.call_count == 1
    assert not (control.NATIVE / "stop_requested.json").exists()
    assert len(list(control.NATIVE.glob("launch_pid.before_resume_*.json"))) == 1
    assert len(list(control.NATIVE.glob("stop_requested.before_resume_*.json"))) == 1
    assert control.read(control.NATIVE / "launch_pid.json")["resumed_without_lease_extension"]


@pytest.mark.parametrize("guard", ["expired", "active", "busy", "missing_stop", "live_process"])
def test_scoped_resume_rejects_unsafe_restart(isolated, monkeypatch, guard):
    started = resume_harness(isolated, monkeypatch)
    if guard == "expired":
        control.atomic_json(control.LEASE_FILE, {"deadline": (NOW - timedelta(seconds=1)).isoformat()})
    elif guard == "active":
        control.atomic_json(control.SNAPSHOT, {"active_sessions": {"jfactor1031-d": "job"}})
    elif guard == "busy":
        monkeypatch.setattr(campaign, "owned_recovery_is_idle", lambda: (False, {}))
    elif guard == "missing_stop":
        (control.NATIVE / "stop_requested.json").unlink()
    elif guard == "live_process":
        original = Path.read_bytes

        def read_bytes(path):
            if str(path).replace("\\", "/") == "/proc/2147483647/cmdline":
                return b"python\0/path/run_factorial_mechanism_20261031.py\0--watch\0"
            return original(path)

        monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(ValueError):
        campaign.resume_stopped_campaign()
    assert started.call_count == 0
    assert len(list(control.NATIVE.glob("launch_pid.before_resume_*.json"))) == 0


def test_credential_watch_stop_does_not_refresh(isolated, monkeypatch):
    from scripts import refresh_colab_proxy_tokens

    control.atomic_json(control.LEASE_FILE, {"deadline": (NOW + timedelta(hours=1)).isoformat()})
    control.atomic_json(control.NATIVE / "stop_requested.json", {})
    monkeypatch.setattr(campaign.queue_runtime, "utc_now", lambda: NOW)
    refresh = Mock(side_effect=AssertionError("no refresh after stop"))
    monkeypatch.setattr(refresh_colab_proxy_tokens, "refresh_once", refresh)
    assert campaign.credential_watch() == {"status": "stopped"}
    assert refresh.call_count == 0


def test_watchdog_idle_scope_never_probes_foreign_session(isolated, monkeypatch):
    from experiments.runners import artifact_transport

    probe = Mock()
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", probe)
    control.atomic_json(control.SNAPSHOT, {"owned_sessions": ["foreign"]})
    assert campaign.owned_recovery_is_idle() == (False, {"scope": "foreign_owned_name_refused"})
    assert probe.call_count == 0
    control.atomic_json(control.SNAPSHOT, {"owned_sessions": campaign.SESSIONS})
    probe.return_value = {"health_code": "remote_idle"}
    assert campaign.owned_recovery_is_idle()[0] is True
    assert {call.args[0] for call in probe.call_args_list} == set(campaign.SESSIONS)


@pytest.mark.parametrize("code,expected", [
    ("remote_idle", True), ("local_session_missing", True), ("remote_kernel_missing", True),
    ("remote_busy", False), ("auth_failed", False), ("unknown", False),
])
def test_watchdog_only_restarts_when_exact_owned_state_is_safe(isolated, monkeypatch,
                                                            code, expected):
    from experiments.runners import artifact_transport

    control.atomic_json(control.SNAPSHOT, {"owned_sessions": [campaign.SESSIONS[0]]})
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", Mock(
        return_value={"health_code": code}
    ))
    assert campaign.owned_recovery_is_idle()[0] is expected
