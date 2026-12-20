"""English semantic links, readable stimuli, and frozen pilot selection checks."""

import copy
import csv
import hashlib
import io
import json
from collections import Counter

import pytest

from scripts import build_cognitive_traps_en_20261102 as builder


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def test_all_192_source_semantics_and_labels_survive_translation():
    original = {row["case_id"]: row for row in builder.source.build_cases()}
    cases = builder.build_cases()
    assert len(cases) == len(original) == 192
    assert Counter(row["correct_answer"] for row in cases) == dict.fromkeys("ABCD", 48)
    for row in cases:
        source = original[row["source_case_id"]]
        assert row["case_id"] == source["case_id"] + "__en"
        assert row["source_scenario_id"] == source["scenario_id"]
        for field in ("oracle", "correct_answer", "lure_answer", "shortcut_answer",
                      "shortcut_is_correct", "template_group_id", "split_role"):
            assert row[field] == source[field]
        assert all(text.isascii() for text in [row["question"], *row["options"].values(),
                                               *row["atomic_facts"], row["rationale"]])


def test_clean_changes_only_layout_and_spans_are_exact():
    groups = {}
    for row in builder.build_cases():
        groups.setdefault(row["scenario_id"], {})[row["condition"]] = row
        for region in row["semantic_regions"].values():
            assert row["question"][region["char_start"]:region["char_end"]] == region["text"]
    for group in groups.values():
        for prose, clean in ((group["trap"], group["clean"]),
                             (group["counterfactual"], group["counterfactual_clean"])):
            assert prose["oracle"] == clean["oracle"]
            assert prose["atomic_facts"] == clean["atomic_facts"]
            assert prose["options"] == clean["options"]
            assert prose["correct_answer"] == clean["correct_answer"]


def test_pilot_uses_fixed_outcome_blind_worlds_and_balances_gold_positions():
    cases = builder.build_cases()
    pilot = builder.select_pilot(cases)
    assert len(pilot) == 48
    assert Counter(row["family"] for row in pilot) == dict.fromkeys(builder.FAMILIES, 4)
    assert Counter(row["correct_answer"] for row in pilot) == dict.fromkeys("ABCD", 12)
    for family in builder.FAMILIES:
        rows = [row for row in pilot if row["family"] == family]
        worlds = sorted({row["source_scenario_id"] for row in cases if row["family"] == family})
        expected = worlds[builder.PILOT_EXTENSION_VARIANTS.get(family, 0)]
        assert {row["source_scenario_id"] for row in rows} == {expected}
        assert {row["condition"] for row in rows} == set(builder.CONDITIONS)
    assert builder.select_pilot(list(reversed(cases))) == pilot


def test_corrupted_translation_or_answer_mapping_is_rejected():
    cases = builder.build_cases()
    altered = copy.deepcopy(cases)
    altered[0]["question"] += " The answer is A."
    with pytest.raises(ValueError, match="English_stimulus"):
        builder.validate_cases(altered)
    altered = copy.deepcopy(cases)
    altered[0]["correct_answer"] = altered[0]["lure_answer"]
    with pytest.raises(ValueError):
        builder.validate_cases(altered)


def test_english_forms_have_twelve_items_blank_responses_and_no_research_keys():
    artifacts = builder.build_artifacts()
    key = read_csv(artifacts["private_key.csv"])
    assert len(key) == 192
    for form in range(1, 17):
        rows = read_csv(artifacts[f"participants/form_{form}.csv"])
        assert len(rows) == 12
        assert set(rows[0]) == {"item_id", "question", *"ABCD", "response"}
        assert all(row["response"] == "" for row in rows)
        assert all(value.isascii() for row in rows for value in row.values())
        selected = [row for row in key if row["form"] == f"form_{form}"]
        assert {row["family"] for row in selected} == set(builder.FAMILIES)


def test_build_and_check_preserve_every_korean_byte_and_manifest_hash(tmp_path):
    paths = [path for directory in (builder.source.DEFAULT_OUTPUT,
                                   builder.source.base.DEFAULT_OUTPUT)
             for path in directory.rglob("*") if path.is_file()]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    artifacts = builder.write_or_check(tmp_path)
    assert len(artifacts) == 25
    manifest = json.loads(artifacts["manifest.json"])
    for name, info in manifest["files"].items():
        assert hashlib.sha256(artifacts[name]).hexdigest() == info["sha256"]
    assert builder.write_or_check(tmp_path, check=True) == artifacts
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with pytest.raises(ValueError, match="cannot_write_inside_Korean_assets"):
        builder.write_or_check(builder.source.DEFAULT_OUTPUT)
