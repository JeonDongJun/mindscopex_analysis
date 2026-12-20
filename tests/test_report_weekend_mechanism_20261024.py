"""CPU-only reporting gates; diagnostics and final policies are never pooled."""

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from scripts import report_lure_features_20261018 as frozen
from scripts import report_weekend_mechanism_20261024 as report


def sample_entry(kind="sae_group"):
    baseline, edits = [], []
    candidate = {
        "candidate_id": "frozen",
        "kind": kind,
        "families": ["fit"],
        "layer": 20,
        "region": "last_prefill",
        "alpha": 0.5,
        "feature_ids": [42] if kind == "sae_group" else [],
        "selected": True,
    }
    primary, reverse = report.primary_arms(candidate)
    for index, gold in enumerate(("1", "2", "3")):
        row = {
            "case_id": f"case{index}",
            "pair_id": f"world{index}",
            "world_id": f"world{index}",
            "split": "CONFIRM",
            "condition": "trap",
            "semantic_lineage": "newA" if index < 2 else "newB",
            "new_rule_relative_to_this_fit_dataset": True,
            "correct_answer": gold,
            "answer_label": "lure",
            "answer": "9",
            "valid_complete_answer": True,
        }
        baseline.append(row)
        for arm, seed in [(primary, 0), (reverse, 0), ("random_SAE_feature", 0)] + [
            ("random_direction", s) for s in (19101, 19102, 19103)
        ]:
            edits.append(
                dict(
                    row,
                    candidate_id="frozen",
                    arm=arm,
                    random_direction_seed=seed,
                    actual_BF16_edit_l2=1.0,
                    status="available",
                    repair=arm == primary,
                    harm=False,
                )
            )
    return {
        "verified": True,
        "FULL_verified": True,
        "native_proof_verified": True,
        "model_id": "Qwen/Qwen3.5-9B",
        "model_revision": "revision",
        "training_rule": "inverse_relation_composition",
        "phase": "mechanism_discovery",
        "dataset_sha256": "a" * 64,
        "run_dir": "results/runs/owned",
        "archive_sha256": "b" * 64,
        "artifact_sha256": {"results.json": "c" * 64},
        "source_job_sha256": "d" * 64,
        "selected_policy": {"candidates": [candidate]},
        "fixed_policy": None,
        "phase_ledgers": {"behavior": baseline, "interventions": edits},
    }


@pytest.mark.parametrize("phase", sorted(report.PHASES))
@pytest.mark.parametrize("index", ["00", "99", "100", "255"])
def test_owned_regex_keeps_phase_and_model_groups(phase, index):
    name = f"research_20261024_weekend_c{index}_{phase}_9b"
    assert report.RUN_NAME.fullmatch(name).groups() == (phase, "9b")
    assert report.RUN_NAME.fullmatch(name.replace("20261024", "20261018")) is None


def test_frozen_auditor_is_isolated_and_both_native_adaptations_survive():
    assert report.engine is not frozen
    assert frozen.JOB == "lure_features_20261018"
    assert report.engine.JOB == report.JOB
    assert hashlib.sha256(report.FROZEN.read_bytes()).hexdigest() == report.FROZEN_SHA256
    source = report._adapted_native._private_adapted_source
    assert 'phase == "mechanism_discovery"' in source
    assert '"dense_suppression"' in source
    assert "scripts.prepare_weekend_mechanism_dataset_20261024" in (
        report._adapted_source.__code__.co_names
    )


@pytest.mark.parametrize("kind", ["sae_group", "dense_direction"])
def test_lure_gate_requires_cross_rule_and_matched_controls(kind):
    gate = report.gate_policy(sample_entry(kind))
    assert gate["eligible"]
    assert gate["designated_lure_repairs"] == gate["matched_net_gain"] == 3
    assert gate["designated_lure_repaired_worlds"] == 3
    assert len(gate["designated_lure_improved_new_rules"]) == 2
    assert gate["policy_kind"] == kind


@pytest.mark.parametrize(
    "problem",
    [
        "one_rule",
        "one_world",
        "one_gold",
        "not_new",
        "OTHER_only",
        "format",
        "no_control",
        "zero_edit",
        "RD_tie",
        "sham_tie",
    ],
)
def test_unsupported_generalization_never_stops_the_campaign(problem):
    entry = sample_entry()
    for row in entry["phase_ledgers"]["behavior"]:
        if problem == "OTHER_only":
            row["answer_label"] = "other"
        if problem == "format":
            row["valid_complete_answer"] = False
    for row in entry["phase_ledgers"]["interventions"]:
        if problem == "one_rule":
            row["semantic_lineage"] = "newA"
        elif problem == "one_world":
            row["world_id"] = "one"
        elif problem == "one_gold":
            row["correct_answer"] = "1"
        elif problem == "not_new":
            row["new_rule_relative_to_this_fit_dataset"] = False
        elif problem == "no_control" and row["arm"] == "random_SAE_feature":
            row["status"] = "unavailable"
        elif problem == "zero_edit":
            row["actual_BF16_edit_l2"] = 0.0
        elif problem == "RD_tie" and row["arm"] == "random_direction":
            row["repair"] = True
        elif problem == "sham_tie" and row["arm"] == "random_SAE_feature":
            row["repair"] = True
    gate = report.gate_policy(entry)
    assert not gate["eligible"]
    entry["policy_gate"] = gate
    assert report.select_frozen_policy({"runs": [entry]}) == []


@pytest.mark.parametrize("condition", ["ordinary", "counterfactual"])
def test_even_one_protected_case_harm_rejects_policy(condition):
    entry = sample_entry()
    base = dict(
        entry["phase_ledgers"]["behavior"][0],
        case_id="protected",
        condition=condition,
        answer_label="correct",
    )
    entry["phase_ledgers"]["behavior"].append(base)
    entry["phase_ledgers"]["interventions"].append(
        dict(
            base,
            candidate_id="frozen",
            arm="SAE_suppression",
            status="available",
            repair=False,
            harm=True,
            actual_BF16_edit_l2=1.0,
            random_direction_seed=0,
        )
    )
    assert not report.gate_policy(entry)["eligible"]


def test_frozen_policy_binds_training_rule_and_actual_source_receipts():
    entry = sample_entry()
    entry["policy_gate"] = report.gate_policy(entry)
    policy = report.select_frozen_policy({"runs": [entry]})[0]
    assert policy["training_rule"] == "inverse_relation_composition"
    assert policy["source_provenance"]["source_archive_sha256"] == "b" * 64
    assert policy == report.select_frozen_policy({"runs": [entry]})[0]
    entry.update(phase="mechanism_confirmation", fixed_policy=policy)
    assert report.confirmation_gate({"runs": [entry]}, policy)
    assert not report.confirmation_gate({"runs": [entry]}, dict(policy, policy_id="other"))
    entry["fixed_policy"] = None
    assert not report.confirmation_gate({"runs": [entry]}, policy)


def test_DISC_support_separates_lure_generic_and_failed_clean():
    rows = []
    for index, (label, clean_label) in enumerate(
        [("lure", "correct"), ("other", "correct"), ("lure", "other")]
    ):
        base = {
            "pair_id": str(index),
            "split": "DISC",
            "semantic_lineage": "reported",
            "correct_answer": str(index + 1),
            "valid_complete_answer": True,
        }
        rows += [
            dict(base, case_id=f"t{index}", condition="trap", answer_label=label),
            dict(base, case_id=f"c{index}", condition="clean", answer_label=clean_label),
        ]
    support = report.disc_behavior_support(rows)
    assert support["DISC_pairs"] == 3
    assert support["lure_wrong_clean_right"] == support["OTHER_wrong_clean_right"] == 1
    assert support["lure_wrong_clean_wrong"] == 1
    assert support["eligible_families"] == ["reported"]


def test_failed_or_unexecuted_results_have_three_lines_without_zero_performance():
    lines = report.three_lines({"runs": [], "decision": "PENDING"})
    assert len(lines) == 3
    assert "미확인" in lines[0] and "효과 0이라는 뜻은 아님" in lines[1]


def test_diagnostics_do_not_enter_the_final_policy_gate():
    entry = sample_entry()
    for row in entry["phase_ledgers"]["interventions"]:
        if row["arm"] == "SAE_suppression":
            row["arm"] = "diagnostic_paired_clean"
    gate = report.gate_policy(entry)
    assert not gate["eligible"] and gate["repairs"] == 0


def test_elapsed_and_display_always_use_KST():
    assert report.kst_time("2026-10-24T04:00:00+00:00") == "10/24 13:00:00 KST"
    assert (
        report.elapsed_seconds("2026-10-24T04:00:00Z", now=datetime(2026, 10, 24, 4, 1, tzinfo=UTC))
        == 60
    )
    assert report.elapsed_label(3661) == "1시간 1분"
    assert report.elapsed_seconds("invalid") is None


def test_dashboard_uses_completed_snapshots_without_reauditing(tmp_path, monkeypatch):
    saved = {"runs": [], "decision": "NEEDS_HARDER_DATA", "three_lines": ["첫째", "둘째", "셋째"]}
    cycle_paths = []
    for index in (0, 1):
        state = tmp_path / f"s{index}.json"
        state.write_text(json.dumps({"jobs": {}}), encoding="utf-8")
        snapshot = tmp_path / f"r{index}.json"
        snapshot.write_text(json.dumps(saved), encoding="utf-8")
        cycle_paths.append(
            {
                "index": index,
                "kind": "discovery",
                "state_path": str(state),
                "report_path": str(snapshot),
            }
        )
    campaign = tmp_path / "campaign_state.json"
    campaign.write_text(
        json.dumps(
            {"status": "running", "cycles": cycle_paths, "deadline": "2026-10-25T14:59:00Z"}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        report, "audit_run", lambda *a, **k: pytest.fail("must use immutable cache")
    )
    payload = report.campaign_report(campaign)
    assert [c["index"] for c in payload["cycles"]] == [1, 0]
    page = report.render_dashboard(payload)
    assert "2주기" in page and "1주기" in page and "content='60'" in page
    assert "10/25 23:59:00 KST" in page
    assert not payload["different_cycles_pooled"]
    assert len(payload["historical_context"]["three_lines"]) == 5


def test_empty_run_is_unavailable_not_a_performance_result(tmp_path):
    audited = report.audit_run(tmp_path / "missing")
    assert not audited["verified"] and not audited["FULL_verified"]
    assert "policy_gate" not in audited


def test_no_behavior_pair_diagnostics_are_explicitly_unmeasured():
    values = {
        "behavior.json": [],
        "diagnostic_patching.json": {"selected_behavior_pairs": [], "sites": [], "rows": []},
        "results.json": {"planned_inventory": {"diagnostic_intervention_keys": []}},
    }
    assert report.verify_diagnostics(values, [], {"probe": {"sae_layers": [17, 20, 23]}}, [])
    bad = deepcopy(values)
    bad["diagnostic_patching.json"]["selected_behavior_pairs"] = [
        {"pair_id": "fake", "trap_id": "t", "clean_id": "c"}
    ]
    with pytest.raises(ValueError, match="actual_lure_and_clean_correct"):
        report.verify_diagnostics(bad, [], {"probe": {"sae_layers": [17, 20, 23]}}, [])


def screening_fixture():
    candidate = {
        "candidate_id": "candidate",
        "kind": "sae_group",
        "layer": 20,
        "region": "last_prefill",
        "alpha": 0.5,
        "feature_ids": [42],
        "score": 0.2,
        "selected": True,
    }
    baseline, rows = {}, []
    for index in range(54):
        key = f"d{index}"
        condition = "trap" if index % 2 == 0 else "clean"
        baseline[key] = {"answer_label": "lure" if condition == "trap" else "correct"}
        rows.append(
            {
                "case_id": key,
                "candidate_id": "candidate",
                "condition": condition,
                "context": "DISC_screen" if index < 4 else "DISC_promoted",
                "repair": index == 0,
                "harm": False,
            }
        )
    receipts = []
    for stage, measured in [("SCREEN", rows[:4]), ("PROMOTED", rows)]:
        receipt = {
            **report.candidate_score(candidate, measured, baseline),
            "screen_stage": stage,
            "actual_case_ids": [r["case_id"] for r in measured],
            **{k: candidate[k] for k in ("kind", "layer", "region", "alpha", "feature_ids")},
            "contrast_score": 0.2,
        }
        receipts.append(receipt)
    candidate["DISC_selection"] = receipts[1]
    values = {
        "DISC_candidate_screening.json": receipts,
        "results.json": {
            "planned_inventory": {
                "screen_stages": {"SCREEN": ["candidate"], "PROMOTED": ["candidate"]}
            }
        },
    }
    return values, [candidate], rows, baseline, set(baseline), {"probe": {"full_screen_limit": 3}}


def test_two_stage_screen_recomputes_outcomes_and_never_double_counts_reused_rows():
    values, candidates, rows, baseline, disc, config = screening_fixture()
    report.verify_screening_receipts(values, candidates, rows, baseline, disc, config)
    assert len(rows) == 54
    assert values["DISC_candidate_screening.json"][0]["DISC_cases"] == 4
    assert values["DISC_candidate_screening.json"][1]["DISC_cases"] == 54


@pytest.mark.parametrize(
    "problem",
    ["forged_gain", "missing_case", "duplicate_score", "wrong_selected", "wrong_stage_inventory"],
)
def test_screening_rejects_unsupported_or_changed_causal_selection(problem):
    values, candidates, rows, baseline, disc, config = screening_fixture()
    if problem == "forged_gain":
        values["DISC_candidate_screening.json"][1]["DISC_net_gain"] += 1
    elif problem == "missing_case":
        rows.pop()
    elif problem == "duplicate_score":
        values["DISC_candidate_screening.json"].append(values["DISC_candidate_screening.json"][0])
    elif problem == "wrong_selected":
        candidates[0]["selected"] = False
    elif problem == "wrong_stage_inventory":
        values["results.json"]["planned_inventory"]["screen_stages"]["PROMOTED"] = []
    with pytest.raises(ValueError):
        report.verify_screening_receipts(values, candidates, rows, baseline, disc, config)


def test_scope_accepts_a_complete_unmeasured_no_pair_outcome():
    from scripts.prepare_weekend_mechanism_dataset_20261024 import build_cycle

    cohort = build_cycle(0)
    cases = cohort["cases"]
    training = cohort["training_rule"]
    policy = {
        "model_id": "Qwen/Qwen3.5-2B",
        "model_revision": "revision",
        "candidates": [],
        "training_rule": training,
        "source_provenance": {"confirmation_outputs_used_for_selection": False},
    }
    hashes = {
        name: "a" * 64
        for name in [
            "selected_policy.json",
            "candidate_metadata.json",
            "DISC_candidate_screening.json",
            "diagnostic_patching.json",
            "feature_pool.json",
        ]
    }
    inventory = {
        "DISC_screen_case_ids": [c["case_id"] for c in cases if c["split"] == "DISC"],
        "confirmation_case_ids": [
            c["case_id"] for c in cases if c.get("feature_evaluation") is True
        ],
        "diagnostic_intervention_keys": [],
        "candidate_screening_keys": [],
    }
    values = {
        "results.json": {
            "planned_inventory": inventory,
            "selected_policy": policy,
            "DISC_candidate_screening": [],
        },
        "candidate_metadata.json": [],
        "selected_policy.json": policy,
        "DISC_candidate_screening.json": [],
        "diagnostic_patching.json": {"selected_behavior_pairs": [], "sites": [], "rows": []},
        "native_proof.json": {"initial_weight_snapshot": {"head_shape": [100, 2048]}},
        "feature_pool.json": [],
        "_hashes": hashes,
        "behavior.json": [
            dict(c, answer_label="correct", valid_complete_answer=True) for c in cases
        ],
        "candidate_freeze.json": {
            "selected_policy_sha256": hashes["selected_policy.json"],
            "candidate_metadata_sha256": hashes["candidate_metadata.json"],
            "DISC_screening_sha256": hashes["DISC_candidate_screening.json"],
            "diagnostic_patching_sha256": hashes["diagnostic_patching.json"],
            "feature_pool_sha256": hashes["feature_pool.json"],
            "confirmation_outputs_used_for_selection": False,
            "frozen_before_confirmation_intervention_generation": True,
            "selected_candidate_count": 0,
            "training_rule": training,
        },
    }
    config = {
        "probe": {
            "phase": "mechanism_discovery",
            "capture_layers": [17, 20, 23],
            "sae_layers": [17, 20, 23],
        },
        "model": {"id": "Qwen/Qwen3.5-2B", "revision": "revision"},
    }
    report.verify_sae_scope(values, cases, config, [])


def diagnostic_fixture():
    trap = {
        "case_id": "t",
        "pair_id": "p",
        "split": "DISC",
        "condition": "trap",
        "semantic_lineage": "inverse_relation_composition",
        "correct_answer": "1",
        "valid_complete_answer": True,
        "answer_label": "lure",
        "prompt_token_ids": [1, 2],
    }
    clean = dict(
        trap, case_id="c", condition="clean", answer_label="correct", prompt_token_ids=[1, 3]
    )
    regions = ("last_prefill", "question_target", "decisive_premise")
    rows, sites = [], []
    for layer in (17, 20, 23):
        for region in regions:
            for arm in ("diagnostic_paired_clean", "diagnostic_random_direction"):
                row = dict(
                    trap,
                    layer=layer,
                    region=region,
                    arm=arm,
                    slot_id=f"{layer}/{region}/{arm}",
                    context="DISC_diagnostic",
                    diagnostic_only=True,
                    donor_case_id="c",
                    status="available",
                    actual_BF16_edit_l2=1.0,
                    repair=arm == "diagnostic_paired_clean",
                    harm=False,
                )
                rows.append(row)
            sites.append(
                {
                    "layer": layer,
                    "region": region,
                    "physical_donor_cases": 1,
                    "repairs": 1,
                    "net_gain": 1,
                    "random_direction_net": 0,
                    "other_gold_net": 0,
                    "control_adjusted_rank": 1,
                }
            )
    selected = sites[0]
    selected["localization_has_actual_repair"] = True
    diagnostic = {
        "selected_behavior_pairs": [{"pair_id": "p", "trap_id": "t", "clean_id": "c"}],
        "sites": sites,
        "rows": rows,
        "selected_site": selected,
    }
    values = {
        "behavior.json": [trap, clean],
        "diagnostic_patching.json": diagnostic,
        "region_token_positions.json": {cid: dict.fromkeys(regions, 1) for cid in ("t", "c")},
        "results.json": {
            "planned_inventory": {"diagnostic_intervention_keys": [r["slot_id"] for r in rows]}
        },
    }
    return values, {"probe": {"sae_layers": [17, 20, 23], "capture_layers": [17, 20, 23]}}, rows


def test_diagnostic_sites_and_donor_identity_are_independently_audited():
    values, config, rows = diagnostic_fixture()
    result = report.verify_diagnostics(values, [], config, rows)
    assert result["selected_site"]["layer"] == 17
    assert result["selected_site"]["region"] == "last_prefill"


def test_compact_diagnostics_do_not_turn_missing_other_gold_control_into_zero_effect():
    values, _, _ = diagnostic_fixture()
    compact = report.compact_diagnostics(values["diagnostic_patching.json"])
    assert compact["selected_site"]["random_direction_cases"] == 1
    assert compact["selected_site"]["other_gold_control_cases"] == 0
    assert compact["selected_site"]["missing_controls_are_unmeasured_not_zero_effect"]
    assert "rows" not in compact


@pytest.mark.parametrize(
    "problem",
    ["identical_prefix", "wrong_score", "wrong_site", "mismatched_norm", "missing_physical_slot"],
)
def test_diagnostic_causal_prefix_noise_or_forged_localization_fails(problem):
    values, config, rows = diagnostic_fixture()
    if problem == "identical_prefix":
        values["behavior.json"][1]["prompt_token_ids"] = [1, 2]
    elif problem == "wrong_score":
        values["diagnostic_patching.json"]["sites"][0]["repairs"] = 2
    elif problem == "wrong_site":
        values["diagnostic_patching.json"]["selected_site"] = values["diagnostic_patching.json"][
            "sites"
        ][-1]
    elif problem == "mismatched_norm":
        rows[1]["actual_BF16_edit_l2"] = 1.1
    elif problem == "missing_physical_slot":
        values["results.json"]["planned_inventory"]["diagnostic_intervention_keys"].pop()
    with pytest.raises(ValueError):
        report.verify_diagnostics(values, [], config, rows)
