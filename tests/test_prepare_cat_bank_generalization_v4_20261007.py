"""Dataset semantics, partitioning, and read-only proposal invariants."""

import json

import pytest
import torch

from experiments.jobs.sae_precision_bridge import CASE_IDS
from scripts import prepare_cat_bank_generalization_v4_20261007 as builder


def test_twelve_new_inputs_four_pairs_three_families_not_four_families():
    cases = builder.new_cases()
    assert len(cases) == len({c["case_id"] for c in cases}) == 12
    assert len({c["pair_id"] for c in cases}) == 4
    assert len({c["semantic_group"] for c in cases}) == 3
    assert all(c["known_development"] and not c["feature_selection_allowed"] for c in cases)


@pytest.mark.parametrize("pair", ["cat_p25", "cat_p75", "vase_p40", "file_p60"])
def test_trap_clean_same_facts_gold_question_only_order_changes(pair):
    cases = {c["condition"]: c for c in builder.new_cases() if c["pair_id"] == pair}
    trap, clean = cases["trap"], cases["clean"]
    assert trap["question"] == clean["question"]
    assert trap["correct_answer"] == clean["correct_answer"] == "0"
    assert trap["lure_answer"] == clean["lure_answer"]
    assert sorted(trap["fact_clauses"]) == sorted(clean["fact_clauses"])
    assert trap["fact_clauses"] != clean["fact_clauses"]
    assert "(it was already" in trap["prompt"]
    assert "(it was already" not in clean["prompt"]
    assert clean["prompt"].startswith(clean["fact_clauses"][0])
    assert "nothing can revive" not in trap["prompt"]
    assert "Answer: 0" not in clean["prompt"]


@pytest.mark.parametrize(
    "pair,answer", [("cat_p25", "75"), ("cat_p75", "25"), ("vase_p40", "60"), ("file_p60", "40")]
)
def test_premise_cf_nonzero_with_same_mechanism_and_no_hardcoded_zero(pair, answer):
    cases = {c["condition"]: c for c in builder.new_cases() if c["pair_id"] == pair}
    cf, trap = cases["changed_premise"], cases["trap"]
    assert cf["correct_answer"] == answer
    assert cf["lure_answer"] == "0"
    assert int(answer) == 100 - cf["adverse_event_probability_percent"]
    assert [cf["fact_clauses"][i] for i in (0, 1, 3)] == [
        trap["fact_clauses"][i] for i in (0, 1, 3)
    ]
    assert cf["question"] == trap["question"]


def toy_source():
    cases = [
        {
            "case_id": cid,
            "report_scope": "source_bridge",
            "condition": "numeric_control" if "fifty" in cid else "trap",
        }
        for cid in CASE_IDS
    ]
    anchors = {
        "states": {cid: torch.zeros(5120, dtype=torch.bfloat16) for cid in CASE_IDS},
        "unit_deltas": {cid: torch.zeros(5120) for cid in CASE_IDS},
        "directions": {f: torch.zeros(5120) for f in builder.science.FEATURES},
        "encoding_reference_case_ids": list(CASE_IDS) + [f"reference_{i}" for i in range(10)],
        "encoding_reference_states": {
            cid: torch.zeros(5120, dtype=torch.bfloat16)
            for cid in list(CASE_IDS) + [f"reference_{i}" for i in range(10)]
        },
        "archived_coefficients": {cid: {} for cid in CASE_IDS},
        "RD_directions": builder.science.frozen_random_directions(),
    }
    return (
        cases,
        anchors,
        {"head_dtype": "torch.bfloat16"},
        {"source_archive_sha256": builder.SOURCE_ARCHIVE},
    )


def test_partitions_bridge_first_new_families_separate_and_math_not_dup():
    bridge, _, _, _ = toy_source()
    arithmetic = [{"case_id": str(i), "report_scope": "arithmetic"} for i in range(5)]
    asset = {"cases": bridge + builder.new_cases() + arithmetic}
    assert len(builder.cases_for_part(asset, "smoke")) == 4
    for part in ("cat", "new_premise"):
        rows = builder.cases_for_part(asset, part)
        assert len(rows) == 15
        assert rows[:4] == bridge
        assert len({c["case_id"] for c in rows}) == 15
    with pytest.raises(ValueError, match="prespecified"):
        builder.cases_for_part(asset, "best_outcomes")


def test_build_inputs_read_only_three_jobs_smoke_dependency(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "frozen_source", lambda root: toy_source())
    for path in (builder.JOB_PATH, builder.SCRIPT_PATH):
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("frozen fixture\n", encoding="utf-8")
    before = {
        str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    }
    files, jobs = builder.build_inputs(tmp_path)
    after = {
        str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    }
    assert before == after
    assert len(files) == 5
    assert [j["expected_unique_inputs"] for j in jobs] == [4, 15, 15]
    assert [j["expected_condition_slots"] for j in jobs] == [72, 270, 270]
    assert jobs[0].get("depends_on", []) == []
    assert all(j["depends_on"] == [builder.science.PREFIX + "smoke"] for j in jobs[1:])
    asset = json.loads(files[builder.ASSET_PATH])
    assert asset["new_context_unique_inputs"] == 12
    assert asset["new_context_semantic_families"] == 3
    assert asset["new_noncat_semantic_families"] == 2
    assert asset["independent_generalization"] is False
    assert asset["canonical_encoder_accumulation_dtype"] == "torch.float64"
    assert asset["canonical_decoder_accumulation_dtype"] == "torch.float64"
    assert asset["new_algorithm_not_old_FP32_exact_reproduction"] is True


def test_manifest_uses_explicit_native_cpu_full_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "frozen_source", lambda root: toy_source())
    for path in (builder.JOB_PATH, builder.SCRIPT_PATH):
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("frozen fixture\n", encoding="utf-8")
    _, jobs = builder.build_inputs(tmp_path)
    assert all(j["analysis"][0]["argv"][0] == builder.NATIVE_PYTHON for j in jobs)
    assert all(j["analysis"][0]["timeout_seconds"] == 900 for j in jobs)
    assert all(j["feature_selection_allowed"] is False for j in jobs)

