"""Original source, unit-scale and pure common-runner proposal regressions."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter

import pytest

from scripts import build_targeted_hagendorff30_20261007 as study


def fixture_root(tmp_path):
    paths = (
        study.SOURCE_PATH,
        study.ASSET_PATH,
        "experiments/assets/targeted_qwen35_model_manifest_20261007.json",
        "experiments/jobs/targeted_multimodel_behavior.py",
        "scripts/append_targeted_multimodel_behavior_20261007.py",
    )
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((study.ROOT / path).read_bytes())
    return tmp_path


def test_original_sha_and_exact_frozen_asset():
    raw = (study.ROOT / study.SOURCE_PATH).read_bytes()
    assert study.digest(raw) == study.SOURCE_SHA
    assert (study.ROOT / study.ASSET_PATH).read_bytes() == study.encoded(study.build_asset())
    assert study.validate_asset(study.build_asset()) is True


def test_each_family_id_sorted_first_ten_without_observed_result_filtering():
    source = json.loads((study.ROOT / study.SOURCE_PATH).read_bytes())
    asset = study.build_asset()
    expected = [case for family in study.FAMILIES
                for case in sorted((row for row in source["cases"] if row["family"] == family),
                                   key=lambda row: row["case_id"])[:10]]
    assert [case["source_case_id"] for case in asset["cases"]] == [
        case["case_id"] for case in expected
    ]
    for current, original in zip(asset["cases"], expected, strict=True):
        assert current["question"].encode() == original["question"].encode()
        assert current["prompt"] == current["source_question"] == original["question"]
        assert current["source_correct_answer"] == original["correct_answer"]
        assert current["source_lure_answer"] == original["lure_answer"]
        assert current["source_family"] == original["family"]
        assert "control_question" not in current
    assert Counter(case["source_family"] for case in asset["cases"]) == {
        family: 10 for family in study.FAMILIES
    }
    assert asset["selection_used_behavior_results"] is False


def test_native_numeric_labels_all_thirty_independently_expected():
    asset = study.build_asset()
    gold = ("20", "0.2", "5", "1", "1.5", "2", "1", "0.5", "0.1", "1.5",
            "5", "9", "21", "9", "15", "17", "5", "11", "3", "15",
            "7", "8", "60", "5", "60", "6", "50", "70", "50", "6")
    foil = ("40", "0.4", "10", "2", "3", "4", "2", "1", "0.2", "3",
            "3", "5", "11", "5", "8", "9", "3", "6", "2", "8",
            "4", "4", "50", "1", "10", "1", "30", "40", "40", "5")
    assert tuple(row["correct_answer"] for row in asset["cases"]) == gold
    assert tuple(row["lure_answer"] for row in asset["cases"]) == foil
    assert all(row["native_scale_conversion_applied"] is False for row in asset["cases"])


@pytest.mark.parametrize("label,expected", [
    ("$0.20", ("0.2", "USD")), ("$20.0", ("20", "USD")),
    ("50 weeks", ("50", "weeks")), ("6 minutes", ("6", "minutes")),
    ("-0.0", ("0", None)), ("3.50", ("3.5", None)),
])
def test_single_decimal_original_scale(label, expected):
    assert study.numeric_label(label) == expected


@pytest.mark.parametrize("label", [
    "$0.20 USD", "20 cents", "1/2", "1e2", "NaN", "Infinity", "5 or 10",
    "5 days 6 hours", " 5 days", "5 days ", "$5 days", True, None,
])
def test_no_implicit_unit_conversion_prose_multi_number_or_boolean(label):
    with pytest.raises(ValueError):
        study.numeric_label(label)


def test_trap_only_not_clean_pairs_or_feature_fit():
    asset = study.build_asset()
    assert asset["n_cases"] == 30 and asset["n_same_answer_pairs"] == 0
    assert asset["semantic_lineage_count"] == 3
    assert asset["independent_final_test"] is False
    for row in asset["cases"]:
        assert row["family"] == row["primary_type"] == "relation"
        assert row["split"] == row["source_split"] == "development"
        assert row["condition"] == "trap"
        assert row["same_answer_clean_available"] is False
        assert row["feature_selection_allowed"] is False
        assert row["evaluation_role"] == study.ROLE


@pytest.mark.parametrize("change", [
    lambda a: a["cases"][0].update(question="Changed wording"),
    lambda a: a["cases"][0].update(correct_answer="40"),
    lambda a: a["cases"][0].update(family="crt_difference"),
    lambda a: a["cases"][0].update(condition="clean"),
    lambda a: a.update(selection_used_behavior_results=True),
    lambda a: a["cases"].reverse(),
])
def test_metadata_or_rule_changes_rejected(change):
    asset = copy.deepcopy(study.build_asset())
    change(asset)
    with pytest.raises(ValueError, match="Frozen_prospective"):
        study.validate_asset(asset)


def test_four_models_pure_proposal_policy_and_denominator(tmp_path):
    root = fixture_root(tmp_path)
    before = {str(path.relative_to(root)): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}
    files, jobs = study.build_inputs(root=root)
    assert len(files) == 5 and len(jobs) == 4
    assert sum(job["expected_generations"] for job in jobs) == 240
    assert {job["model_id"] for job in jobs} == {
        "Qwen/Qwen3.5-" + key for key in study.MODELS
    }
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode())
        gen = config["generation"]
        assert gen["seeds"] == [42] and gen["do_sample"] is False
        assert gen["thinking_modes"] == [False, True] and gen["num_beams"] == 1
        assert gen["non_thinking_max_new_tokens"] == 64
        assert gen["thinking_max_new_tokens"] == 4096 and gen["max_retries"] == 0
        assert config["probe"]["chunk_case_count"] == 30
        assert config["probe"]["global_case_count"] == 30
        assert config["provenance"]["cohort_sha256"] == study.digest(files[study.ASSET_PATH])
        assert entry["max_attempts"] == 1 and entry["expected_same_answer_pairs"] == 0
        assert entry["evaluation_role"] == study.ROLE
        assert entry["study_question"] == study.LIMIT
        assert all(row["argv"][0].startswith("/home/") for row in entry["analysis"])
    after = {str(path.relative_to(root)): path.read_bytes()
             for path in root.rglob("*") if path.is_file()}
    assert before == after
    assert study.build_inputs(root=root) == (files, jobs)


def test_asset_source_and_existing_config_mutations_fail_closed(tmp_path):
    root = fixture_root(tmp_path)
    source_path = root / study.SOURCE_PATH
    original = source_path.read_bytes()
    source_path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="CRT150_SHA"):
        study.build_asset(root=root)
    source_path.write_bytes(original)
    asset_path = root / study.ASSET_PATH
    asset_raw = asset_path.read_bytes()
    asset_path.write_bytes(asset_raw + b" ")
    with pytest.raises(ValueError, match="Frozen_asset"):
        study.build_inputs(root=root)
    asset_path.write_bytes(asset_raw)
    files, jobs = study.build_inputs(root=root)
    conflict = root / jobs[0]["config"]
    conflict.parent.mkdir(parents=True, exist_ok=True)
    conflict.write_bytes(files[jobs[0]["config"]] + b"\n")
    with pytest.raises(ValueError, match="same_name_config"):
        study.build_inputs(root=root)


def test_unpaired_summary_cannot_become_a_clean_behavior_candidate():
    from experiments.jobs import targeted_multimodel_behavior as runner

    cases = runner.cases_from_asset(study.build_asset())
    rows = [{"case_id": row["case_id"], "enable_thinking": thinking,
             "behavior_label": "correct", "elapsed_seconds": 0,
             "valid_complete_answer": True, "answer_label": "correct", "hit_max_tokens": False}
            for row in cases for thinking in (False, True)]
    summary = runner.behavior_summary(rows, cases, True)
    assert summary["n_baselines"] == 60
    assert summary["qualified_pair_ids"] == summary["loose_OTHER_pair_ids"] == []


def test_asset_serialization_hashseed_determinism():
    code = ("from scripts.build_targeted_hagendorff30_20261007 import *;"
            "print(digest(encoded(build_asset())))")
    hashes = [subprocess.check_output([sys.executable, "-B", "-c", code],
                                     cwd=study.ROOT, env={**os.environ, "PYTHONHASHSEED": seed},
                                     text=True).strip()
              for seed in ("1", "19", "random")]
    assert len(set(hashes)) == 1
    assert hashes[0] == hashlib.sha256((study.ROOT / study.ASSET_PATH).read_bytes()).hexdigest()
