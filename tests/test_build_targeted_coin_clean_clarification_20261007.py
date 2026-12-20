import pytest

from scripts import build_targeted_coin_clean_clarification_20261007 as builder


def test_independent_payment_reference_includes_large_accepted_coin():
    assert builder.minimum_coins(30, (1, 10, 25, 50)) == 3
    assert builder.minimum_coins(55, (1, 10, 25, 50)) == 4
    assert builder.minimum_coins(30, (1, 5, 10, 25, 50)) == 2
    assert builder.minimum_coins(55, (1, 5, 10, 25, 50)) == 2


def test_only_new_clean_inputs_and_no_answer_or_procedure_in_question():
    asset = builder.build_asset()
    assert asset["n_cases"] == 2 and asset["semantic_lineage_count"] == 1
    for case in asset["cases"]:
        assert case["condition"] == "clean"
        assert case["family"] == case["primary_type"] == "familiar"
        assert case["accepted_denominations"] == [1, 10, 25, 50]
        assert "5-cent coin cannot be used" in case["question"]
        assert "10 + 10" not in case["question"] and "Answer:" not in case["question"]
        assert case["question"].endswith(case["question_target"])
        assert case["new_clean_OFF_correctness_established"] is False


def test_behavior_selection_and_changed_control_kind_are_disclosed():
    asset = builder.build_asset()
    assert asset["selection_used_prior_27B_behavior"] is True
    assert asset["not_poolable_with_original96"] is True
    assert asset["original_traps_replayed"] is False
    assert asset["prospective_new_wording_count_per_parameter"] == 1
    assert all("not_order_only" in case["clean_manipulation"] for case in asset["cases"])


def test_original_asset_mutation_rejected(tmp_path):
    source = tmp_path / builder.SOURCE
    source.parent.mkdir(parents=True)
    source.write_bytes(b"{}")
    with pytest.raises(ValueError, match="source_changed"):
        builder.build_asset(root=tmp_path)


def test_common_four_model_policy_and_new_clean_only_inventory():
    import tomllib

    files, jobs = builder.build_inputs()
    assert len(files) == len(jobs) == 4
    assert {entry["model_id"] for entry in jobs} == {
        "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.5-35B-A3B",
    }
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode())
        assert config["probe"]["global_case_count"] == 2
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["thinking_max_new_tokens"] == 4096
        assert entry["expected_generations"] == 4
        assert entry["original_traps_replayed"] is False
        assert entry["poolable_with_original96"] is False
