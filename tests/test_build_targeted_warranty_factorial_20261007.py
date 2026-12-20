"""Literal facts, finite-item golds and a write-free four-model proposal."""

import copy
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter

import pytest

from scripts import build_targeted_warranty_factorial_20261007 as study


def fixture_root(tmp_path):
    paths = (study.SOURCE_PATH, study.ASSET_PATH, study.SCRIPT_PATH,
             "experiments/assets/targeted_qwen35_model_manifest_20261007.json",
             "experiments/jobs/targeted_multimodel_behavior.py",
             "scripts/append_targeted_multimodel_behavior_20261007.py")
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((study.ROOT / path).read_bytes())
    return tmp_path


def test_exact_original_reference_and_frozen_asset():
    assert study.digest((study.ROOT / study.SOURCE_PATH).read_bytes()) == study.SOURCE_SHA
    asset = study.build_asset()
    assert (study.ROOT / study.ASSET_PATH).read_bytes() == study.encoded(asset)
    assert study.validate_asset(asset)
    original = json.loads((study.ROOT / study.SOURCE_PATH).read_bytes())
    source_cases = [c for c in original["cases"] if c["pair_id"] == study.SOURCE_PAIR]
    assert asset["source_reference"]["source_cases"] == source_cases
    assert len(source_cases) == 3 and len(asset["cases"]) == 12
    assert {c["case_id"] for c in source_cases}.isdisjoint(c["case_id"] for c in asset["cases"])


def test_all_twelve_golds_independently_known_counts():
    asset = study.build_asset()
    assert [c["correct_answer"] for c in asset["cases"]] == [
        "7", "7", "7", "14", "14", "0", "10", "10", "4", "14", "14", "0"]
    for case in asset["cases"]:
        facts = case["facts"]
        ids = set(range(14))
        dropped = set(range(facts["buyer_dropped_faulty_items"]))
        manufacturer_overlap = set(range(2))
        assert manufacturer_overlap <= dropped <= ids
        covered = ids - dropped if facts["warranty_policy"] == "exclude_dropped" else ids
        target = covered if case["question_target"] == "covered" else ids - covered
        assert str(len(target)) == case["correct_answer"]
        assert len(case["mathematical_reference"]["items"]) == 14
        assert case["correct_answer"] != case["lure_answer"]
        assert case["hypothesized_foil_observed"] is False


def test_four_pairs_reorder_same_facts_target_gold_no_solution_added():
    asset = study.build_asset()
    for pair in asset["pairs"]:
        trap, clean, cf = [next(c for c in asset["cases"] if c["case_id"] == pair[key])
                           for key in ("trap_case_id", "clean_case_id",
                                       "target_changed_CF_case_id")]
        assert trap["facts"] == clean["facts"] == cf["facts"]
        assert trap["question_target"] == clean["question_target"] == "covered"
        assert cf["question_target"] == "not_covered"
        assert trap["correct_answer"] == clean["correct_answer"]
        trap_sentences = trap["question"].split(". ")
        clean_sentences = clean["question"].split(". ")
        assert len(trap_sentences) == len(clean_sentences) == 4
        assert clean_sentences == [trap_sentences[2], trap_sentences[1],
                                   trap_sentences[0], trap_sentences[3]]
        assert cf["question"] == trap["question"].replace(
            study.TARGET_COVERED, study.TARGET_NOT_COVERED)
        assert cf["contrast_changed_attributes"] == ["question_target"]
        assert cf["same_correct_answer_as_paired_trap"] == (
            cf["correct_answer"] == trap["correct_answer"])
        assert cf["same_facts_as_paired_trap"] is True
        assert cf["same_question_target_as_paired_trap"] is False
        for c in (trap, clean, cf):
            assert "=" not in c["question"]
            assert "Answer:" not in c["question"]
            assert "mathematical_reference" not in c["question"]
            assert "therefore" not in c["question"].lower()
            assert c["prompt"] == c["question"]


def test_same_gold_target_CF_retained_not_falsely_answer_changing():
    cf = study.build_asset()["cases"][2]
    assert cf["condition"] == "counterfactual"
    assert cf["correct_answer"] == "7" and cf["same_correct_answer_as_paired_trap"] is True
    assert cf["question_target"] == "not_covered"
    assert cf["contrast_changed_attributes"] == ["question_target"]


def test_one_posthoc_family_no_fit_no_verified_clean_or_lure():
    asset = study.build_asset()
    assert asset["semantic_lineage_count"] == 1 and len(asset["pairs"]) == 4
    assert Counter(c["condition"] for c in asset["cases"]) == {
        "trap": 4, "clean": 4, "counterfactual": 4}
    for case in asset["cases"]:
        assert case["family"] == case["primary_type"] == "premise"
        assert case["semantic_group"] == case["source_family"] == study.LINEAGE
        assert case["feature_selection_allowed"] is False
        assert case["current_behavior_validated"] is False
        assert case["independent_final_test"] is False
        assert case["evaluation_role"] == study.ROLE
    assert asset["new_feature_or_alpha_selection_allowed"] is False


@pytest.mark.parametrize("params", [
    (True, 7, 2, "exclude_dropped", "covered"),
    (14.0, 7, 2, "exclude_dropped", "covered"),
    (14, 7, 8, "exclude_dropped", "covered"),
    (14, 15, 2, "exclude_dropped", "covered"),
    (14, -1, 0, "exclude_dropped", "covered"),
    (14, 7, 2, "almost_all", "covered"),
    (14, 7, 2, "exclude_dropped", "manufacturing"),
])
def test_invalid_fact_inventory_or_rule_fails_closed(params):
    with pytest.raises(ValueError):
        study.reference(*params)


@pytest.mark.parametrize("change", [
    lambda a: a["cases"][0].update(correct_answer="14"),
    lambda a: a["cases"][1].update(question="The answer is seven."),
    lambda a: a["cases"][2].update(same_facts_as_paired_trap=False),
    lambda a: a["cases"][0]["facts"].update(manufacturing_faults_among_dropped=8),
    lambda a: a.update(feature_selection_allowed=True),
    lambda a: a.update(semantic_lineage_count=4),
    lambda a: a["cases"].reverse(),
])
def test_metadata_question_or_gold_drift_rejected(change):
    asset = copy.deepcopy(study.build_asset())
    change(asset)
    with pytest.raises(ValueError, match="Exact_twelve"):
        study.validate_asset(asset)


def test_pure_four_model_policy_matrix_and_native_capture(tmp_path):
    root = fixture_root(tmp_path)
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    files, jobs = study.build_inputs(root=root)
    assert len(files) == 5 and len(jobs) == 4
    assert sum(j["expected_generations"] for j in jobs) == 96
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode())
        gen = config["generation"]
        assert gen["do_sample"] is False and gen["num_beams"] == 1
        assert gen["seeds"] == [42] and gen["thinking_modes"] == [False, True]
        assert gen["non_thinking_max_new_tokens"] == 64
        assert gen["thinking_max_new_tokens"] == 4096 and gen["max_retries"] == 0
        assert config["probe"]["global_case_count"] == 12
        assert config["probe"]["chunk_case_count"] == 12
        assert config["probe"]["capture_residual_layers"] == (
            [47, 55, 63] if entry["model_id"] == "Qwen/Qwen3.5-27B" else [])
        assert entry["source_family_count"] == 1 and entry["feature_selection_allowed"] is False
        assert entry["expected_same_answer_pairs"] == entry["expected_target_changed_CF"] == 4
        assert entry["evaluation_role"] == study.ROLE and entry["study_question"] == study.LIMIT
        assert entry["behavior_asset_sha256"] == study.digest(files[study.ASSET_PATH])
        assert entry["builder_source_sha256"] == study.digest(
            (root / study.SCRIPT_PATH).read_bytes())
        assert entry["max_attempts"] == 1
        assert all(row["argv"][0].startswith("/home/") for row in entry["analysis"])
    assert before == {str(p.relative_to(root)): p.read_bytes()
                      for p in root.rglob("*") if p.is_file()}
    assert study.build_inputs(root=root) == (files, jobs)


def test_frozen_generic_prompt_only_once_without_math_metadata():
    from experiments.jobs import targeted_multimodel_behavior as runner

    cases = runner.cases_from_asset(study.build_asset())
    assert len(cases) == 12
    for c in cases:
        assert c["prompt"] == c["question"] + runner.SUFFIX
        assert c["prompt"].count(runner.SUFFIX) == 1
        assert "verification_method" not in c["prompt"] and "item_id" not in c["prompt"]
        assert c["family"] == c["primary_type"]


def test_source_asset_and_config_conflicts_cannot_overwrite(tmp_path):
    root = fixture_root(tmp_path)
    source = root / study.SOURCE_PATH
    original = source.read_bytes()
    source.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="reviewed_source"):
        study.build_inputs(root=root)
    source.write_bytes(original)
    frozen = root / study.ASSET_PATH
    original = frozen.read_bytes()
    frozen.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="frozen_asset"):
        study.build_inputs(root=root)
    frozen.write_bytes(original)
    files, jobs = study.build_inputs(root=root)
    path = root / jobs[0]["config"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(files[jobs[0]["config"]] + b"\n")
    with pytest.raises(ValueError, match="same_name_config"):
        study.build_inputs(root=root)


def test_hashseed_deterministic_literal_asset():
    code = ("from scripts.build_targeted_warranty_factorial_20261007 import *;"
            "print(digest(encoded(build_asset())))")
    hashes = [subprocess.check_output([sys.executable, "-B", "-c", code], cwd=study.ROOT,
                                     env={**os.environ, "PYTHONHASHSEED": seed}, text=True).strip()
              for seed in ("1", "19", "random")]
    assert len(set(hashes)) == 1
    assert hashes[0] == study.digest((study.ROOT / study.ASSET_PATH).read_bytes())
