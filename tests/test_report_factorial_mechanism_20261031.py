"""CPU evidence gates, weak replication nomination and immutable old protocols."""

from copy import deepcopy

import pytest

from scripts import report_factorial_mechanism_20261031 as report
from scripts import report_weekend_mechanism_20261024 as historical
from tests.test_report_weekend_mechanism_20261024 import sample_entry


def entry(count=3):
    row = sample_entry()
    row["phase_ledgers"]["behavior"] = row["phase_ledgers"]["behavior"][:count]
    ids = {r["case_id"] for r in row["phase_ledgers"]["behavior"]}
    row["phase_ledgers"]["interventions"] = [
        r for r in row["phase_ledgers"]["interventions"] if r["case_id"] in ids
    ]
    for r in row["phase_ledgers"]["behavior"] + row["phase_ledgers"]["interventions"]:
        r["factorial_cue_relation"] = "conflict"
    return row


def test_new_engine_cohort_source_is_private():
    assert historical.JOB == "lure_mechanism_search_v2_20261024"
    assert report.JOB == "lure_mechanism_factorial_v3_20261031"
    source = report.private._adapted_source._private_adapted_source
    assert "len(cases) == 324" in source
    assert '"DISC": 162' in source
    assert "prepare_factorial_mechanism_dataset_20261031" in source


@pytest.mark.parametrize("phase", sorted(report.PHASES))
def test_new_owned_run_names(phase):
    name = f"research_20261031_factorial_c00_{phase}_35ba3b"
    assert report.RUN_NAME.fullmatch(name).groups() == (phase, "35ba3b")
    assert report.RUN_NAME.fullmatch(name.replace("20261031_factorial", "20261024_weekend")) is None


def test_one_actual_trap_repair_is_replication_candidate_not_general_feature():
    row = entry(1)
    gate = report.gate_policy(row)
    assert gate["replication_candidate"]
    assert not gate["eligible"]
    assert gate["designated_lure_repairs"] == 1
    row["policy_gate"] = gate
    policies = report.select_frozen_policy({"runs": [row]})
    assert len(policies) == 1
    assert policies[0]["candidates"] == row["selected_policy"]["candidates"]


@pytest.mark.parametrize("fault", ["aligned", "OTHER", "format", "random_tie", "sham_tie"])
def test_nomination_excludes_nontrap_repairs_and_control_ties(fault):
    row = entry(1)
    if fault == "aligned":
        row["phase_ledgers"]["behavior"][0]["factorial_cue_relation"] = "aligned"
    elif fault == "OTHER":
        row["phase_ledgers"]["behavior"][0]["answer_label"] = "other"
    elif fault == "format":
        row["phase_ledgers"]["behavior"][0]["valid_complete_answer"] = False
    else:
        arm = "random_direction" if fault == "random_tie" else "random_SAE_feature"
        for edit in row["phase_ledgers"]["interventions"]:
            if edit["arm"] == arm:
                edit["repair"] = True
    gate = report.gate_policy(row)
    assert not gate["replication_candidate"]
    assert not gate["eligible"]


def test_final_gate_still_requires_cross_world_rule_and_answer_support():
    row = entry()
    assert report.gate_policy(row)["eligible"]
    row["phase_ledgers"]["behavior"][0]["factorial_cue_relation"] = "aligned"
    gate = report.gate_policy(row)
    assert gate["replication_candidate"]
    assert not gate["eligible"]


def test_confirmation_counts_weak_signal_for_same_exact_policy_only():
    policy = {"policy_id": "fixed", "model_id": "Qwen/Qwen3.5-9B"}
    row = entry(1)
    row.update(
        phase="mechanism_confirmation", fixed_policy=policy, policy_gate=report.gate_policy(row)
    )
    assert report.confirmation_gate({"runs": [row]}, policy)
    assert not report.confirmation_gate({"runs": [row]}, {**policy, "policy_id": "other"})


def test_feature_fit_inventory_must_exclude_aligned_and_confirmation_pairs():
    from experiments.jobs import lure_mechanism_factorial_v3_20261031 as worker
    from scripts import prepare_factorial_mechanism_dataset_20261031 as data

    cases = data.build_cycle(0)["cases"]
    baseline = {
        c["case_id"]: dict(
            c,
            valid_complete_answer=True,
            answer_label="lure" if c["condition"] == "trap" else "correct",
        )
        for c in cases
    }
    pairs = worker.behavior_pairs(cases, baseline, limit=81)
    pairs = [{**p, "trap_id": p["trap"], "clean_id": p["clean"]} for p in pairs]
    diagnostic = {"feature_fit_behavior_pairs": pairs, "feature_fit_pair_count": 54}
    assert (
        len(report.validate_feature_fit_pairs(diagnostic, cases, baseline, "mechanism_discovery"))
        == 54
    )
    changed = deepcopy(cases)
    next(c for c in changed if c["case_id"] == pairs[0]["trap_id"])["factorial_cue_relation"] = (
        "aligned"
    )
    with pytest.raises(ValueError, match="Every_feature_fit_pair"):
        report.validate_feature_fit_pairs(diagnostic, changed, baseline, "mechanism_discovery")


@pytest.mark.parametrize("phase", sorted(report.PHASES))
@pytest.mark.parametrize("planned_count", [81, 161, 162])
def test_real_native_inventory_auditor_accepts_full_162_not_legacy_half(
    monkeypatch, phase, planned_count
):
    """Exercise the actual complete cardinality auditor with 324 source rows.

    Model execution and physical policy sub-audits are separate test boundaries.
    This is a CPU inventory test, not an invented GPU/FULL verification receipt.
    """
    from experiments.jobs import lure_mechanism_factorial_v3_20261031 as worker
    from scripts import prepare_factorial_mechanism_dataset_20261031 as data

    cases = worker.prepare_cases(data.build_cycle(0))
    config = {
        "run": {"name": "CPU_inventory_fixture"},
        "model": {"id": "Qwen/Qwen3.5-9B"},
        "probe": {"phase": phase, "dataset_sha256": "b" * 64},
        "provenance": {"job_source_sha256": "a" * 64},
    }
    complete = dict(
        job=report.JOB,
        phase=phase,
        complete=True,
        stage="complete",
        status="completed_lure_features",
        failure=None,
    )
    confirm = [c["case_id"] for c in cases if c["split"] == "CONFIRM"]
    ledger = {
        **complete,
        "timings": {},
        "source_run_name": config["run"]["name"],
        "job_source_sha256": "a" * 64,
        "model_id": config["model"]["id"],
        "dataset_sha256": "b" * 64,
        "FINAL_TEST_opened": False,
        "behavior": cases,
        "interventions": [],
        "planned_inventory": {
            "baseline_case_ids": [c["case_id"] for c in cases],
            "confirmation_case_ids": confirm[:planned_count],
            "physical_intervention_keys": [],
            "unconditional_identity_keys": [],
        },
    }
    model = {"CPU_inventory_fixture": True}
    values = {
        "config_snapshot.json": config,
        "model_manifest.json": model,
        "case_metadata.json": cases,
        "results.json": ledger,
        "summary.json": complete,
        "progress.json": complete,
        "timings.json": {},
        "behavior.json": cases,
        "interventions.json": [],
        "identity_checks.json": {"checks": []},
        "stage_complete.json": {"job": report.JOB, "phase": phase, "complete": True},
    }
    native_rows, policy_audits = [], []
    engine = report.private.engine
    monkeypatch.setattr(engine.legacy, "verify_native", lambda *args: None)
    monkeypatch.setattr(
        engine.legacy.previous,
        "audit_native_row",
        lambda row, *args: native_rows.append(row["case_id"]),
    )
    monkeypatch.setattr(
        engine, "verify_sae_scope", lambda *args: policy_audits.append(len(args[1]))
    )
    if planned_count != 162:
        with pytest.raises(ValueError, match="All_162_factorial_CONFIRM_cases_required"):
            engine.verify_native_rows(values, cases, config, model)
        assert policy_audits == []
    else:
        behavior, edits, identities = engine.verify_native_rows(values, cases, config, model)
        assert len(behavior) == 324 and edits == identities == []
        assert policy_audits == [324]
    assert len(native_rows) == 324
