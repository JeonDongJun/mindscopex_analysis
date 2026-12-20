import json
import re
import tomllib

import pytest

from scripts import build_targeted_coin_formal_constraints_20261007 as builder


def enumeration_minimum(total):
    # Exhaustive independent reference with n5 forced to 0; no shared DP algorithm.
    return min(
        n1 + n10 + n25 + n50
        for n1 in range(total + 1)
        for n10 in range(total // 10 + 1)
        for n25 in range(total // 25 + 1)
        for n50 in range(total // 50 + 1)
        if n1 + 10 * n10 + 25 * n25 + 50 * n50 == total
    )


@pytest.mark.parametrize("total, gold", [(30, 3), (55, 4)])
def test_exact_integer_optimum_without_forbidden_coin(total, gold):
    assert builder.minimum_coins(total, (1, 10, 25, 50)) == enumeration_minimum(total) == gold
    assert builder.minimum_coins(total, (1, 5, 10, 25, 50)) == 2


def test_frozen_same_maths_two_parameters_single_wording_no_solutions():
    asset = builder.build_asset()
    assert asset["n_cases"] == 2 and asset["semantic_lineage_count"] == 1
    assert (builder.ROOT / builder.ASSET).read_bytes() == builder.encoded(asset)
    bodies = []
    for case in asset["cases"]:
        total = case["formal_constraints"]["target_total"]
        question = case["question"]
        bodies.append(question.replace(str(total), "TARGET"))
        assert "n5 = 0" in question and "50*n50" in question
        assert "unlimited supply" in question and "nonnegative integers" in question
        assert "overpayment and change are not allowed" in question
        assert "n1 + n5 + n10 + n25 + n50" in question
        assert question == builder.formal_question(total) == case["prompt"]
        assert not re.search(r"\b(?:three|four|3|4)\b", question, flags=re.IGNORECASE)
        assert "Answer:" not in question and "10 + 10" not in question
        assert case["accepted_denominations"] == [1, 10, 25, 50]
        assert case["family"] == case["primary_type"] == "familiar"
        assert case["source_family"] == "coin_denomination_ban"
        assert case["condition"] == "formal_constraints"
        assert case["formal_constraints"]["inventory_limit"] is None
        assert case["feature_selection_allowed"] is False
    assert bodies[0] == bodies[1]


def test_all_sources_and_no_repaired_clean_or_final_validation_authority():
    asset = builder.build_asset()
    source = json.loads((builder.ROOT / builder.SOURCE).read_bytes())
    by_id = {c["case_id"]: c for c in source["cases"]}
    for case in asset["cases"]:
        for field in ("source_trap_case_id", "source_clean_case_id"):
            old = by_id[case[field]]
            assert old["factual_sentences"] == case["original_factual_sentences"]
            assert old["correct_answer"] == case["correct_answer"]
            assert old["question_target"] == case["question_target"]
        assert case["sentence_order_only_control"] is False
        assert case["representation_change_confounded"] is True
    for field in (
        "independent_final_test",
        "SAE_feature_fit_authorized",
        "repaired_clean_authority_created",
        "old_rows_or_gates_modified",
    ):
        assert asset[field] is False
    assert asset["not_poolable_with_original96"] is True
    assert asset["selection_used_prior_behavior"] is True
    assert asset["prospective_wording_count_per_parameter"] == 1


@pytest.mark.parametrize("tampered", [builder.SOURCE, builder.PRIOR_CLARIFICATION])
def test_either_frozen_math_source_mutation_rejected(tmp_path, tampered):
    for path in (builder.SOURCE, builder.PRIOR_CLARIFICATION):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((builder.ROOT / path).read_bytes() if path != tampered else b"{}")
    with pytest.raises(ValueError, match="Frozen_original"):
        builder.build_asset(root=tmp_path)


def test_common_four_models_exact_greedy_budget_no_generation_in_prepare():
    files, jobs = builder.build_inputs()
    files2, jobs2 = builder.build_inputs()
    assert files == files2 and jobs == jobs2 and len(jobs) == len(files) == 4
    assert {j["model_id"] for j in jobs} == {
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.5-35B-A3B",
    }
    assert sum(j["expected_generations"] for j in jobs) == 16
    for job in jobs:
        config = tomllib.loads(files[job["config"]].decode())
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["thinking_max_new_tokens"] == 4096
        assert config["probe"]["global_case_count"] == 2
        assert job["poolable_with_original96"] is False
        assert job["SAE_feature_fit_authorized"] is False
        assert job["original_inputs_replayed"] is False


def test_existing_definition_cannot_be_overwritten(tmp_path):
    target = tmp_path / "definition.json"
    builder.save_fixed(target, b"original")
    builder.save_fixed(target, b"original")
    with pytest.raises(ValueError, match="not_be_overwritten"):
        builder.save_fixed(target, b"modified")
    assert target.read_bytes() == b"original"
