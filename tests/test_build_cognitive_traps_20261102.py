"""Preservation, independent oracle, and human assignment checks for v2."""

import copy
import csv
import hashlib
import io
import json
from collections import Counter

import pytest

from scripts import build_cognitive_traps_20261102 as builder


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def test_all_old_rows_are_preserved_exactly_and_new_counts_are_balanced():
    cases = builder.build_cases()
    by_id = {row["case_id"]: row for row in cases}
    assert len(cases) == 192
    assert len({row["scenario_id"] for row in cases}) == 48
    assert len({row["template_group_id"] for row in cases}) == 12
    assert Counter(row["correct_answer"] for row in cases) == dict.fromkeys("ABCD", 48)
    assert Counter(row["family"] for row in cases) == dict.fromkeys(builder.FAMILIES, 16)
    assert {row["split_role"] for row in cases} == {"development"}
    for old in builder.load_v1_cases():
        assert by_id[old["case_id"]] == old
    for condition in builder.CONDITIONS:
        assert len({row["question"] for row in cases if row["condition"] == condition}) == 48


def test_symbolic_oracles_and_paired_fact_contracts():
    cases = builder.build_cases()
    worlds = {}
    for row in cases:
        assert row["options"][row["correct_answer"]] == builder.oracle_answer(row["oracle"])
        assert row["options"][row["shortcut_answer"]] == builder.heuristic_answer(row["oracle"])
        worlds.setdefault(row["scenario_id"], {})[row["condition"]] = row
    for group in worlds.values():
        trap, clean, cf, cf_clean = (group[c] for c in builder.CONDITIONS)
        assert trap["oracle"] == clean["oracle"]
        assert cf["oracle"] == cf_clean["oracle"]
        assert trap["atomic_facts"] == clean["atomic_facts"]
        assert cf["atomic_facts"] == cf_clean["atomic_facts"]
        assert len(builder._edits(trap["oracle"], cf["oracle"])) == 1
        assert cf["correct_answer"] == trap["shortcut_answer"]
        assert cf["lure_answer"] == trap["correct_answer"]
        assert all(row["options"] == trap["options"] for row in group.values())


def test_builder_does_not_require_v1_asset_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(builder.base, "DEFAULT_OUTPUT", tmp_path / "absent_v1_assets")
    assert len(builder.build_cases()) == 192
    assert len(builder.build_artifacts()) == 23


def test_validation_rejects_modified_old_row_or_solved_clean_text():
    cases = builder.build_cases()
    corrupted = copy.deepcopy(cases)
    corrupted[0]["rationale"] += "modified"
    with pytest.raises(ValueError, match="v1_row_dictionaries"):
        builder.validate_cases(corrupted)
    corrupted = copy.deepcopy(cases)
    added_clean = next(row for row in corrupted if row["case_id"].startswith("ct1102_")
                       and row["condition"] == "clean")
    added_clean["question"] += "\n정답은 선택지 A이다."
    with pytest.raises(ValueError, match="Question_facts_and_query"):
        builder.validate_cases(corrupted)


def test_validation_rejects_gold_not_computed_from_facts():
    cases = builder.build_cases()
    corrupted = copy.deepcopy(cases)
    row = next(row for row in corrupted if row["case_id"].startswith("ct1102_sum_difference"))
    row["oracle"]["facts"]["total"] += 200
    with pytest.raises(ValueError, match="Independent_oracle_gold_mismatch"):
        builder.validate_cases(corrupted)


def test_all_sixteen_forms_cover_every_case_once_without_answer_leakage():
    artifacts = builder.build_artifacts()
    private = read_csv(artifacts["private_key.csv"])
    cases = builder.build_cases()
    assert Counter(row["case_id"] for row in private) == Counter(row["case_id"] for row in cases)
    assert len({row["item_id"] for row in private}) == 192
    for index in range(1, 17):
        rows = read_csv(artifacts[f"participants/form_{index}.csv"])
        assert len(rows) == 12
        assert set(rows[0]) == {"item_id", "question", *"ABCD", "response"}
        assert all(row["response"] == "" for row in rows)
        mapping = {row["item_id"]: row for row in private if row["form"] == f"form_{index}"}
        assert {row["item_id"] for row in rows} == set(mapping)
        assert {row["family"] for row in mapping.values()} == set(builder.FAMILIES)
        assert Counter(row["condition"] for row in mapping.values()) == dict.fromkeys(
            builder.CONDITIONS, 3)
        assert all(len(row["item_id"]) == 16 and int(row["item_id"], 16) >= 0 for row in rows)
    for family in builder.FAMILIES:
        rows = [row for row in private if row["family"] == family]
        assert len({(row["scenario_id"], row["condition"]) for row in rows}) == 16


def test_pack_sizes_hashes_and_exact_read_only_check(tmp_path):
    v1_before = {path: path.read_bytes() for path in builder.base.DEFAULT_OUTPUT.rglob("*")
                 if path.is_file()}
    artifacts = builder.write_or_check(tmp_path)
    manifest = json.loads(artifacts["manifest.json"])
    assert manifest["pack_case_counts"] == {
        "numeric": 80, "language": 64, "context": 32, "probability": 16}
    assert manifest["reused_v1_rows_unchanged"] == 96
    for name, info in manifest["files"].items():
        assert hashlib.sha256(artifacts[name]).hexdigest() == info["sha256"]
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()}
    assert builder.write_or_check(tmp_path, check=True) == artifacts
    assert before == {path: path.stat().st_mtime_ns for path in before}
    assert v1_before == {path: path.read_bytes() for path in v1_before}
    (tmp_path / "numeric.json").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Artifact_bytes_mismatch"):
        builder.write_or_check(tmp_path, check=True)
