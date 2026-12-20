"""Synthetic CPU preflight tests; no source science or GPU mutation."""

from copy import deepcopy

import pytest

from scripts.check_lure_transfer_readiness_20261017 import (
    derive_eligible_protocol,
    estimate_generation_workload,
)


def fixture():
    cases, pairs, behavior, reasoning = [], [], [], []
    for index, family in enumerate(("rule_A", "rule_B")):
        pair_id = "unit_" + family
        for condition in ("trap", "clean"):
            case = {
                "case_id": pair_id + "_" + condition, "pair_id": pair_id,
                "split": "DISC", "condition": condition, "primary_type": "role",
                "semantic_lineage": family, "question": family + " " + condition,
                "correct_answer": "7", "lure_answer": "10",
                "feature_selection_allowed": True,
            }
            cases.append(case)
            label = ("lure" if index == 0 else "other") if condition == "trap" else "correct"
            behavior.append({
                **case, "enable_thinking": False, "valid_complete_answer": True,
                "answer_label": label, "effective_generation_policy": {"do_sample": False},
            })
            if condition == "trap":
                reasoning.append({
                    **case, "enable_thinking": True, "valid_complete_answer": True,
                    "answer_label": "correct", "hit_max_tokens": False,
                    "thinking_protocol_ok": True,
                    "effective_generation_policy": {"do_sample": False},
                })
        pairs.append({
            "pair_id": pair_id, "trap": pair_id + "_trap", "clean": pair_id + "_clean",
            "family": family, "primary_type": "role",
            "error_stratum": "designated_lure" if index == 0 else "OTHER",
            "completed_ON_solvability_verified": True,
        })
    for condition, family in (("trap", "new_rule"), ("ordinary", "neutral_inventory")):
        case = {
            "case_id": "valid_" + condition, "pair_id": "valid_" + condition,
            "split": "VALID", "condition": condition, "primary_type": "role",
            "semantic_lineage": family, "question": "new " + condition,
            "correct_answer": "9", "lure_answer": "2", "feature_selection_allowed": False,
        }
        cases.append(case)
        behavior.append({
            **case, "enable_thinking": False, "valid_complete_answer": True,
            "answer_label": "correct", "effective_generation_policy": {"do_sample": False},
        })
    parent = {
        "complete": True, "stage": "complete", "FINAL_TEST_opened": False,
        "n_cases": len(cases), "dataset_sha256": "a" * 64,
        "job_source_sha256": "b" * 64, "source_run_name": "synthetic_source",
        "model_id": "Qwen/Qwen3.5-9B",
        "native_proof": {
            "whole_weight_continuity_passed": True, "head_dtype": "torch.bfloat16",
            "quantization_applied": False,
        },
        "behavior": behavior, "reasoning": reasoning, "eligible_pairs": pairs,
    }
    return parent, cases


def test_readiness_counts_lure_and_other_and_never_claims_J_guidance():
    parent, cases = fixture()
    before = deepcopy((parent, cases))
    result = derive_eligible_protocol(parent, cases)
    row = result["by_type"]["role"]
    assert result["ready_types"] == ["role"]
    assert row["train_families"] == ["rule_A", "rule_B"]
    assert row["designated_lure_pair_count"] == row["OTHER_pair_count"] == 1
    assert row["designated_lure_two_family_fit"] is False
    assert row["VALID_families"] == ["new_rule"]
    assert row["ordinary_count"] == 1
    assert row["candidate_phases"] == ["direction_transfer"]
    assert row["feature_scan_requires_nonempty_frozen_candidate_bank"] is True
    assert result["JLens_guided_steering"] is False
    assert result["external_FULL_native_audit_still_required"] is True
    assert (parent, cases) == before


def test_two_scenarios_of_one_mechanism_do_not_qualify():
    parent, cases = fixture()
    for group in (cases, parent["behavior"], parent["reasoning"]):
        for row in group:
            if row["semantic_lineage"] == "rule_B":
                row["semantic_lineage"] = "rule_A"
    parent["eligible_pairs"][1]["family"] = "rule_A"
    row = derive_eligible_protocol(parent, cases)["by_type"]["role"]
    assert row["fit_pair_count"] == 2 and row["train_family_count"] == 1
    assert row["candidate_phases"] == []


@pytest.mark.parametrize("change", ["truncated", "wrong", "missing", "false_flag"])
def test_ON_flag_cannot_replace_actual_completed_correct_reasoning(change):
    parent, cases = fixture()
    if change == "truncated":
        parent["reasoning"][0]["hit_max_tokens"] = True
    elif change == "wrong":
        parent["reasoning"][0]["answer_label"] = "other"
    elif change == "missing":
        parent["reasoning"] = parent["reasoning"][1:]
    else:
        parent["eligible_pairs"][0]["completed_ON_solvability_verified"] = False
    with pytest.raises(ValueError, match="completed_correct_ON"):
        derive_eligible_protocol(parent, cases)


def test_no_same_family_validation_leak():
    parent, cases = fixture()
    cases[-2]["semantic_lineage"] = "rule_A"
    parent["behavior"][-2]["semantic_lineage"] = "rule_A"
    with pytest.raises(ValueError, match="leak"):
        derive_eligible_protocol(parent, cases)


def test_valid_pair_cannot_fit():
    parent, cases = fixture()
    for group in (cases, parent["behavior"], parent["reasoning"]):
        for row in group:
            if row["pair_id"] == "unit_rule_A":
                row["split"] = "VALID"
    with pytest.raises(ValueError, match="ON_qualification"):
        derive_eligible_protocol(parent, cases)


@pytest.mark.parametrize("kind", ["unknown_case", "wrong_question", "wrong_type", "lure_label"])
def test_source_mapping_and_stratum_cross_checks(kind):
    parent, cases = fixture()
    if kind == "unknown_case":
        parent["eligible_pairs"][0]["trap"] = "does_not_exist"
    elif kind == "wrong_question":
        parent["behavior"][0]["question"] = "changed"
    elif kind == "wrong_type":
        parent["eligible_pairs"][0]["primary_type"] = "relation"
    else:
        parent["eligible_pairs"][1]["error_stratum"] = "designated_lure"
    with pytest.raises(ValueError):
        derive_eligible_protocol(parent, cases)


def test_ordinary_only_is_not_a_transfer_dataset():
    parent, cases = fixture()
    cases[-2]["condition"] = "ordinary"
    parent["behavior"][-2]["condition"] = "ordinary"
    result = derive_eligible_protocol(parent, cases)
    assert result["ready_types"] == []
    assert result["by_type"]["role"]["ordinary_count"] == 2


@pytest.mark.parametrize("kind", ["no_source", "no_native", "no_complete", "duplicate_id"])
def test_unverifiable_or_duplicate_metadata_rejected(kind):
    parent, cases = fixture()
    if kind == "no_source":
        parent.pop("job_source_sha256")
    elif kind == "no_native":
        parent["native_proof"]["quantization_applied"] = True
    elif kind == "no_complete":
        parent["complete"] = False
    else:
        cases.append(deepcopy(cases[0]))
    with pytest.raises(ValueError):
        derive_eligible_protocol(parent, cases)


def test_workload_is_192_edits_plus_48_identities_not_240_independent_repeats():
    counts = estimate_generation_workload()
    assert counts["fixed_candidate_calls"] == 48
    assert counts["random_direction_calls"] == 144
    assert counts["intervention_calls"] == 192
    assert counts["identity_calls"] == 48
    assert counts["total_planned_calls"] == 240
    assert counts["independent_greedy_repeat_count"] == 0
    assert estimate_generation_workload(recapture_calls=172)["total_planned_calls"] == 412
    with pytest.raises(ValueError):
        estimate_generation_workload(layers=True)
