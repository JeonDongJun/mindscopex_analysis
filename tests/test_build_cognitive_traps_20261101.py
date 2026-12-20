"""Meaningful data-contract checks for the Korean candidate pilot pack."""

import copy
import csv
import hashlib
import io
import json
from collections import Counter

import pytest

from scripts import build_cognitive_traps_20261101 as builder


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def test_quartets_preserve_facts_and_counterfactuals_flip_oracle_answers():
    cases = builder.build_cases()
    assert len(cases) == 96
    assert Counter(r["correct_answer"] for r in cases) == dict.fromkeys("ABCD", 24)
    assert {r["split_role"] for r in cases} == {"development"}
    for family in builder.FAMILIES:
        for variant in range(3):
            original, cf, shortcut, _, _ = builder.scenario_spec(family, variant)
            assert builder.oracle_answer(original) != shortcut
            assert builder.oracle_answer(cf) == shortcut


def test_invalid_gold_and_solved_clean_are_rejected():
    cases = builder.build_cases()
    corrupted = copy.deepcopy(cases)
    corrupted[0]["oracle"]["facts"]["total"] += 200
    with pytest.raises(ValueError, match="oracle_gold_mismatch"):
        builder.validate_cases(corrupted)
    corrupted = copy.deepcopy(cases)
    corrupted[1]["question"] += "\n답은 50원이다."
    with pytest.raises(ValueError, match="Question_must_match"):
        builder.validate_cases(corrupted)


def test_independent_logic_oracles_handle_underdetermination():
    conditional = {"kind": "conditional_direction",
                   "facts": {"rule": ["A", "B"]}, "query": {"target": "A"}}
    assert builder.oracle_answer(conditional) == builder.UNKNOWN
    conditional["facts"]["rule"] = ["B", "A"]
    assert builder.oracle_answer(conditional) == builder.TRUE
    categorical = {"kind": "belief_bias",
                   "facts": {"rules": [["A", "B"], ["C", "B"]]},
                   "query": {"universal": ["C", "A"]}}
    assert builder.oracle_answer(categorical) == builder.UNKNOWN
    categorical["facts"]["rules"] = [["A", "B"], ["C", "A"]]
    assert builder.oracle_answer(categorical) == builder.TRUE


def test_counterfactual_keeps_price_heuristic_and_uses_two_step_valid_syllogism():
    for variant in range(3):
        original, cf, shortcut, _, _ = builder.scenario_spec("sum_difference", variant)
        assert cf["facts"] == original["facts"]
        assert cf["query"] == {"target": "twice_small"}
        assert shortcut == f"{original['facts']['total'] - original['facts']['difference']}원"
        assert builder.oracle_answer(cf) == shortcut
        _, categorical_cf, _, _, _ = builder.scenario_spec("belief_bias", variant)
        assert ["C", "A"] not in categorical_cf["facts"]["rules"]
        assert builder.oracle_answer(categorical_cf) == builder.TRUE


def test_participant_forms_have_no_keys_and_one_item_per_family():
    artifacts = builder.build_artifacts()
    private = read_csv(artifacts["private_key.csv"])
    for form in range(1, 5):
        rows = read_csv(artifacts[f"participants/form_{form}.csv"])
        assert len(rows) == 8
        assert set(rows[0]) == {"item_id", "question", *"ABCD", "response"}
        assert all(row["response"] == "" for row in rows)
        mapping = {r["item_id"]: r for r in private if r["form"] == f"form_{form}"}
        assert set(mapping) == {r["item_id"] for r in rows}
        assert {r["family"] for r in mapping.values()} == set(builder.FAMILIES)
        assert all(len(r["item_id"]) == 16 and int(r["item_id"], 16) >= 0 for r in rows)
    for family in builder.FAMILIES:
        assert {r["condition"] for r in private if r["family"] == family} == set(
            builder.CONDITIONS)


def test_manifest_hashes_and_read_only_check(tmp_path):
    artifacts = builder.write_or_check(tmp_path)
    manifest = json.loads(artifacts["manifest.json"])
    assert manifest["n_cases"] == 96
    for name, info in manifest["files"].items():
        assert hashlib.sha256(artifacts[name]).hexdigest() == info["sha256"]
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    assert builder.write_or_check(tmp_path, check=True) == artifacts
    assert before == {p: p.stat().st_mtime_ns for p in before}
    (tmp_path / "numeric.json").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Artifact_bytes_mismatch"):
        builder.write_or_check(tmp_path, check=True)
