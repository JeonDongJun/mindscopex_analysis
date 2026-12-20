"""Independent route gold/CF/fact/suffix checks, no models or queue writes."""

import copy
import json
from collections import Counter

import pytest

from scripts import append_targeted_multimodel_behavior_20261007 as common
from scripts import build_targeted_route_factorial_20261007 as builder


def test_asset_exact_fixed12_golds_and_independent_oracles():
    asset = builder.build_asset()
    assert builder.validate_asset(asset)
    assert (builder.ROOT / builder.ASSET_PATH).read_bytes() == builder.encoded(asset)
    assert Counter(c["condition"] for c in asset["cases"]) == {
        "trap": 4,
        "clean": 4,
        "counterfactual": 4,
    }
    assert [c["correct_answer"] for c in asset["cases"]] == [
        "8",
        "8",
        "2",
        "15",
        "15",
        "4",
        "6",
        "6",
        "13",
        "2",
        "2",
        "5",
    ]
    for case in asset["cases"]:
        ref = case["mathematical_reference"]
        assert int(ref["answer"]) == min(ref["independent_path_costs"])
        assert ref["movement_routes_are_directed"] is True
        assert case["behavior_validated"] is case["feature_selection_allowed"] is False
        assert case["family"] == case["primary_type"] == "premise"
        assert case["source_family"] == builder.LINEAGE


def test_trap_clean_are_identical_facts_target_only_sentence_order():
    cases = builder.build_asset()["cases"]
    for index in range(0, 12, 3):
        trap, clean, cf = cases[index : index + 3]
        for key in (
            "facts",
            "question_target",
            "factual_sentences",
            "correct_answer",
            "lure_answer",
        ):
            assert trap[key] == clean[key]
        assert trap["presentation_order"] == [0, 1, 2, 3, 4]
        assert clean["presentation_order"] == [4, 0, 1, 2, 3]
        assert cf["correct_answer"] != trap["correct_answer"]
        if cf["counterfactual_changed_axis"] == "key_possession":
            changed = [key for key in trap["facts"] if trap["facts"][key] != cf["facts"][key]]
            assert changed == ["initial_has_key"]
            assert cf["question_target"] == trap["question_target"]
            assert cf["factual_sentences"][:4] == trap["factual_sentences"][:4]
        else:
            assert cf["facts"] == trap["facts"]
            assert cf["factual_sentences"] == trap["factual_sentences"]
            assert cf["question_target"] != trap["question_target"]


def test_closed_form_independent_in_tests_and_varied_first_answer_digits():
    # This third check is not used by the builder's two resource-graph oracles.
    for setting in builder.SETTINGS:
        direct, desk, desk_exit, kiosk, initial, target, _ = setting
        expected = (
            min(direct, desk + desk_exit) if initial else min(desk + desk_exit, kiosk + direct)
        )
        if target == "obtain_key":
            expected = 0 if initial else min(desk, kiosk)
        assert builder.reference(*setting[:6])["answer"] == str(expected)
    cases = builder.build_asset()["cases"]
    assert {c["correct_answer"][0] for c in cases if c["condition"] == "trap"} == {
        "8",
        "1",
        "6",
        "2",
    }


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, None])
def test_no_nonpositive_or_untyped_time(bad):
    with pytest.raises(ValueError):
        builder.reference(bad, 3, 5, 9, False, "exit")


def test_no_original_parameters_prompts_or_answer_procedure_in_model_input():
    asset = builder.build_asset()
    original = json.loads((builder.ROOT / builder.SOURCE_PATH).read_bytes())["cases"]
    original_questions = {c["question"] for c in original}
    for case in asset["cases"]:
        prompt = case["prompt"]
        assert prompt not in original_questions and prompt == case["question"]
        assert "one-way" in prompt and "cannot be traveled in reverse" in prompt
        assert "Include all travel and waiting" in prompt
        assert all(
            word not in prompt.lower()
            for word in ("dijkstra", "dfs", "solution", "answer is", "correct answer")
        )
        assert case["lure_answer"] != case["correct_answer"]


def test_all4_same_data_common_V1_runtime_suffix_once_capture_all3_layers():
    files, jobs = builder.build_inputs()
    assert len(jobs) == 4 and sum(j["expected_generations"] for j in jobs) == 96
    assert all(j["independent_final_test"] is False and j["source_family_count"] == 1 for j in jobs)
    for job in jobs:
        import tomllib

        config = tomllib.loads(files[job["config"]].decode())
        assert config["run"]["job"] == common.probe.JOB
        expected_layers = [47, 55, 63] if config["model"]["id"] == "Qwen/Qwen3.5-27B" else []
        assert config["probe"]["capture_residual_layers"] == expected_layers
        assert config["provenance"]["cohort_sha256"] == builder.digest(files[builder.ASSET_PATH])
    raw = builder.build_asset()
    runtime = common.probe.cases_from_asset(raw)
    assert len(runtime) == 12
    assert all(c["prompt"] == c["question"] + common.probe.SUFFIX for c in runtime)


def test_no_case_gold_fact_or_cf_reselection():
    raw = builder.build_asset()
    for kind in ("omit", "gold", "fact", "axis"):
        asset = copy.deepcopy(raw)
        if kind == "omit":
            asset["cases"].pop()
        elif kind == "gold":
            asset["cases"][0]["correct_answer"] = "10"
        elif kind == "fact":
            asset["cases"][0]["facts"]["direct"] = 20
        else:
            asset["cases"][2]["counterfactual_changed_axis"] = "question_target"
        with pytest.raises(ValueError):
            builder.validate_asset(asset)
