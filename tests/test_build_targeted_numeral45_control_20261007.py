"""Frozen normal arithmetic golds/prompt/data parity; no model or queue execution."""

import copy
import json
import tomllib
from decimal import Decimal

import pytest

from scripts import build_targeted_numeral45_control_20261007 as builder


def test_exact_eight_literal_golds_and_independent_decimal_check():
    asset = builder.build_asset()
    assert builder.validate_asset(asset)
    assert (builder.ROOT / builder.ASSET_PATH).read_bytes() == builder.encoded(asset)
    assert [c["correct_answer"] for c in asset["cases"]] == [
        "4",
        "5",
        "40",
        "50",
        "41",
        "51",
        "49",
        "59",
    ]
    for case in asset["cases"]:
        left, right = case["mathematical_reference"]["operands"]
        assert Decimal(left) + Decimal(right) == Decimal(case["correct_answer"])
        assert case["mathematical_reference"]["independent_answer"] == case["correct_answer"]
        assert case["expected_first_decimal_digit"] == case["correct_answer"][0]
        assert case["family"] == case["primary_type"] == "relation"
        assert case["source_family"] == builder.LINEAGE
        assert case["condition"] == case["split"] == "control"
        assert case["feature_selection_allowed"] is case["feature_fit_allowed"] is False


@pytest.mark.parametrize(
    "left,right,answer",
    [
        (9, 1, "10"),
        (99, 1, "100"),
        (999999999999999999, 1, "1000000000000000000"),
    ],
)
def test_exact_oracle_carry_no_floating_rounding(left, right, answer):
    result = builder.reference(left, right)
    assert result["answer"] == result["independent_answer"] == answer


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, None, "2"])
def test_strict_positive_integer_oracle(bad):
    with pytest.raises(ValueError):
        builder.reference(bad, 2)


def test_single_wording_solution_metadata_never_enters_question():
    asset = builder.build_asset()
    for case in asset["cases"]:
        left, right = case["mathematical_reference"]["operands"]
        assert case["question"] == case["prompt"] == f"What is {left} + {right}?"
        assert not any(
            term in case["prompt"].lower()
            for term in ("answer", "digit", "oracle", "feature", "intuition", "step", "solution")
        )
        assert case["lure_answer"] != case["correct_answer"]
        assert case["lure_answer_semantics"].endswith("not_a_lure")
        assert case["hypothesized_foil_observed"] is case["is_trap_clean_pair"] is False
    assert asset["normal_control_not_reasoning_lure"] is True
    assert asset["semantic_lineage_count"] == 1 and asset["n_control_pair_groups"] == 4


def test_operand_and_gold_change_not_falsely_labelled_digit_only():
    cases = builder.build_asset()["cases"]
    for index in range(0, 8, 2):
        first, second = cases[index : index + 2]
        assert first["facts"]["left_operand"] == second["facts"]["left_operand"]
        assert first["facts"]["right_operand"] != second["facts"]["right_operand"]
        assert first["pair_id"] == second["pair_id"]
        assert first["lure_answer"] == second["correct_answer"]
        assert second["lure_answer"] == first["correct_answer"]
        assert first["answer_value_and_operand_change_confounded_with_first_digit"] is True


@pytest.mark.parametrize("kind", ["omit", "gold", "prompt", "type", "fit", "timing"])
def test_no_new_scope_or_answer_based_reselection(kind):
    asset = copy.deepcopy(builder.build_asset())
    if kind == "omit":
        asset["cases"].pop()
    elif kind == "gold":
        asset["cases"][0]["correct_answer"] = "0"
    elif kind == "prompt":
        asset["cases"][0]["question"] += " The answer is 4."
    elif kind == "type":
        asset["cases"][0]["family"] = "new_trap_type"
    elif kind == "fit":
        asset["feature_fit_allowed"] = True
    else:
        asset["future_fixed_intervention_plan"]["native_timing"] = "all_decode"
    with pytest.raises(ValueError):
        builder.validate_asset(asset)


def test_all_four_models_same8_common_V1_16_calls_each_no_io():
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    before = set((builder.ROOT / "experiments/configs").glob("*numeral45control8*"))
    files, jobs = builder.build_inputs()
    after = set((builder.ROOT / "experiments/configs").glob("*numeral45control8*"))
    assert before == after
    assert len(files) == 5 and len(jobs) == 4
    assert sum(j["expected_generations"] for j in jobs) == 64
    for job in jobs:
        config = tomllib.loads(files[job["config"]].decode())
        assert job["expected_generations"] == 16 and job["expected_unique_cases"] == 8
        assert config["run"]["job"] == common.probe.JOB
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["seeds"] == [42]
        assert config["generation"]["thinking_modes"] == [False, True]
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["thinking_max_new_tokens"] == 4096
        assert config["generation"]["max_retries"] == 0
        assert config["probe"]["capture_residual_layers"] == (
            [47, 55, 63] if job["model_id"] == "Qwen/Qwen3.5-27B" else []
        )
        assert config["provenance"]["cohort_sha256"] == builder.digest(files[builder.ASSET_PATH])
        assert job["feature_selection_allowed"] is job["feature_fit_allowed"] is False
        assert job["source_family_count"] == 1
        assert job["min_remaining_seconds"] >= 900
    runtime = common.probe.cases_from_asset(json.loads(files[builder.ASSET_PATH]))
    assert all(c["prompt"] == c["question"] + common.probe.SUFFIX for c in runtime)


def test_followup_is_plan_only_all8_not_source_fit():
    followup = builder.build_asset()["future_fixed_intervention_plan"]
    assert followup["authority_granted_before_actual27_FULL"] is False
    assert followup["planned_conditions_if_actual_source_eligible"] == 48
    assert followup["fixed_width"] == 8 and followup["alpha"] == 1.25
    assert followup["layer_zero_based"] == 63
    assert followup["all_eight_without_wrong_or_ON_correct_selection"] is True
    assert followup["source_bank_reselected"] is followup["original_math6_scope_changed"] is False
