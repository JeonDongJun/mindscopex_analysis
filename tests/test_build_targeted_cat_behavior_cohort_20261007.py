import hashlib
import json
from collections import Counter

from experiments.jobs import targeted_multimodel_behavior_v2 as behavior
from scripts import build_targeted_cat_behavior_cohort_20261007 as builder


def test_approved_cat18_prompts_gold_and_types_exact_without_intervention_protocol():
    raw = builder.asset_bytes()
    asset = json.loads(raw)
    source_raw = (builder.ROOT / builder.SOURCE_PATH).read_bytes()
    source = json.loads(source_raw)
    assert hashlib.sha256(source_raw).hexdigest() == builder.SOURCE_SHA
    assert len(asset["cases"]) == asset["n_cases"] == 18
    assert asset["source_intervention_protocol_reused"] is False
    assert asset["source_delta_or_feature_bank_loaded"] is False
    assert Counter(r["primary_type"] for r in asset["cases"]) == {
        "premise": 12,
        "numeric_control": 6,
    }
    assert "numeric_control_add_fifty" in {r["case_id"] for r in asset["cases"]}
    for case in asset["cases"]:
        old = source["cases"][case["original_source_case_index"]]
        for key in ("case_id", "condition", "prompt", "correct_answer", "lure_answer"):
            assert case[key] == old[key]
        assert case["question"] + case["case_runtime_suffix"] == old["prompt"]
        assert case["prompt"].count(case["case_runtime_suffix"]) == 1
    assert behavior.cases_from_asset(asset) == asset["cases"]


def test_pure_derivation_deterministic_and_original_bytes_unchanged():
    original = (builder.ROOT / builder.SOURCE_PATH).read_bytes()
    assert builder.asset_bytes() == builder.asset_bytes()
    assert (builder.ROOT / builder.SOURCE_PATH).read_bytes() == original
