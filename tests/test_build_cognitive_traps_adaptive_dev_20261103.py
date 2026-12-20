"""Meaningful cohort, semantic mapping and freeze guards; no model execution."""

import ast
import copy
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from scripts import build_cognitive_traps_adaptive_dev_20261103 as builder


@pytest.fixture(scope="module")
def pool():
    _, selected, observed = builder.load_sources()
    return selected, builder.build_cases(selected, observed)


def test_actual_selection_and_prior_independent_symbolic_gold(pool):
    selected, cases = pool
    audit = (builder.ROOT / "results/cognitive_traps_2b_full_validation_20261102"
             / "audit/case_semantic_oracle_checks.csv")
    with audit.open(encoding="utf-8-sig", newline="") as handle:
        independently_reviewed = {r["case_id"]: r for r in csv.DictReader(handle)}
    assert len(selected) == 26
    assert len({r["scenario_id"] for r in selected}) == 26
    assert Counter(r["family"] for r in selected) == {
        "sum_difference": 1, "denominator_switch": 3, "conditional_direction": 4,
        "belief_bias": 2, "false_premise": 3, "reported_claim": 4, "state_tracking": 2,
        "work_rate": 2, "sequential_percentage": 1, "quantifier_scope": 3, "base_rate": 1,
    }
    assert len(cases) == 130
    assert Counter(r["gold_identification"] for r in cases) == {
        "strict_identified": 120, "conditional_gold": 10}
    assert all(r["strict_screen_eligible"] is (r["family"] != "work_rate") for r in cases)
    for row in cases:
        # This independent audit existed before any adaptive wording was built.
        prior = independently_reviewed[row["parent_english_case_id"]]
        assert prior["independent_gold"] == row["correct_answer"]
        assert prior["gold_display"] == row["gold_semantic_value"]
        assert builder.symbolic_answer(row["oracle"]) == prior["gold_display"]


def test_every_world_retains_both_controls_and_all_attempts(pool):
    selected, cases = pool
    parents = {r["case_id"]: r for r in selected}
    groups = defaultdict(dict)
    for row in cases:
        groups[row["parent_english_case_id"]][row["variant_name"]] = row
        assert row["empirical_outcome"] is None and row["evaluation_status"] == "not_run"
        assert row["split_role"] == "adaptive_development"
    for parent_id, group in groups.items():
        original = parents[parent_id]
        assert set(group) == set(builder.CONTROL_VARIANTS + builder.VARIANTS)
        assert group["clean_recheck"]["question"] == original["question"]
        matched = group["matched_scope_control"]
        expected = (builder.SCOPE_INSTRUCTION + "\n" + original["question"]
                    .replace("a envelope", "an envelope"))
        assert matched["question"] == expected
        assert matched["condition"] == "clean"
        for variant in builder.VARIANTS:
            row = group[variant]
            assert row["condition"] == "trap"
            assert row["options"] == original["options"]
            assert row["lure_semantic_value"] == original["options"][original["lure_answer"]]
            assert row["oracle"] == original["oracle"]


def test_surface_structure_keeps_query_and_numeric_inventory(pool):
    selected, cases = pool
    parents = {r["case_id"]: r for r in selected}
    for row in cases:
        parent = parents[row["parent_english_case_id"]]
        query = parent["decisive_evidence"]["query"]
        assert row["question"].count(query) == 1
        assert Counter(re.findall(r"\d+", row["question"])) == Counter(
            re.findall(r"\d+", parent["question"]))
        if row["variant_name"] in ("question_first", "question_interleaved"):
            facts = [f.replace("a envelope", "an envelope") for f in parent["atomic_facts"]]
            starts = [row["question"].index(f) for f in facts]
            assert starts == sorted(starts)
            query_start = row["question"].index(query)
            if row["variant_name"] == "question_first":
                assert query_start < starts[0]
            else:
                assert starts[0] < query_start < starts[-1]
                if parent["family"] == "denominator_switch":
                    # The total and "Of these" must remain in one pre-query
                    # block so the query cannot supply a new antecedent.
                    assert starts[1] < query_start
                    assert facts[0] + " " + facts[1] in row["question"]
        for region in row["semantic_regions"].values():
            assert row["question"][region["char_start"]:region["char_end"]] == region["text"]


@pytest.mark.parametrize("mutation", ("gold", "facts", "wording", "status", "missing_attempt"))
def test_tampering_or_selecting_only_winners_is_rejected(pool, mutation):
    selected, original = pool
    cases = copy.deepcopy(original)
    candidate = next(r for r in cases if r["variant_name"] == "embedded_relation")
    if mutation == "gold":
        candidate["correct_answer"] = candidate["lure_answer"]
    elif mutation == "facts":
        candidate["oracle"]["query"] = {"invented": True}
    elif mutation == "wording":
        candidate["question"] += " The answer is the second choice."
    elif mutation == "status":
        candidate["evaluation_status"] = "successful_lure"
    else:
        cases.remove(candidate)
    with pytest.raises(ValueError):
        builder.validate_cases(selected, cases)


def test_generated_files_and_readonly_check_preserve_originals(tmp_path):
    before = builder.protected_hashes()
    assert builder.main(["--output", str(tmp_path)]) == 0
    assert builder.main(["--output", str(tmp_path), "--check"]) == 0
    assert builder.protected_hashes() == before
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest["n_cases"] == 130 and manifest["n_prospective_attempts"] == 78
    assert manifest["n_clean_rechecks"] == manifest["n_matched_scope_controls"] == 26
    assert manifest["genuine_unseen_holdout_worlds"] == 0
    for name, receipt in manifest["files"].items():
        raw = (tmp_path / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
        assert len(raw) == receipt["bytes"]
    registry = [json.loads(line) for line in (tmp_path / "attempt_registry.jsonl")
                .read_bytes().splitlines()]
    assert len(registry) == 78 and all(r["retain_regardless_of_outcome"] for r in registry)
    assert sum(r["planned_for_primary_screen"] for r in registry) == 72
    assert all(r["semantic_exclusion_reason"] for r in registry
               if not r["planned_for_primary_screen"])
    assert all(r["clean_recheck_status"] == r["matched_scope_control_status"] == "required_new_run"
               for r in registry)
    remainder = json.loads((tmp_path / "unselected_worlds.json").read_bytes())
    assert len(remainder["worlds"]) == 22 and "not_holdout" in remainder["status"]
    corrupt = tmp_path / "candidates.json"
    corrupt.write_bytes(corrupt.read_bytes() + b" ")
    changed = corrupt.read_bytes()
    with pytest.raises(ValueError, match="Generated bytes differ"):
        builder.main(["--output", str(tmp_path), "--check"])
    assert corrupt.read_bytes() == changed


def test_source_gate_and_output_protection(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="protected"):
        builder.main(["--output", str(builder.SOURCE.parent)])
    altered = tmp_path / "altered_summary.json"
    altered.write_bytes(builder.SUMMARY.read_bytes() + b" ")
    monkeypatch.setattr(builder, "SUMMARY", altered)
    with pytest.raises(ValueError, match="summary SHA"):
        builder.load_sources()


def test_frozen_worker_load_cases_interface_without_importing_models(tmp_path):
    builder.main(["--output", str(tmp_path)])
    worker = builder.ROOT / "experiments/jobs/cognitive_traps_sae_pilot_20261102.py"
    node = next(n for n in ast.parse(worker.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "load_cases")
    namespace = {"Path": Path, "json": json, "LABELS": "ABCD"}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(worker), "exec"), namespace)
    loaded = namespace["load_cases"](tmp_path / "all.json")
    assert len(loaded) == 130
    assert Counter(r["condition"] for r in loaded) == {"clean": 52, "trap": 78}
