"""CPU-only pilot tests, including the exact existing chunk-parser functions."""

from __future__ import annotations

import ast
import copy
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

from scripts import prepare_trap_readability_pilot_20261031 as pilot


def parser_api():
    root = Path(__file__).resolve().parents[1]
    source = root / "experiments/jobs/targeted_multimodel_behavior_v2.py"
    parsed = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"cases_from_asset", "chunk_cases"}]
    assert len(functions) == 2
    literal = ast.parse((root / "scripts/build_greedy_type_screen_20261006.py").read_text())
    suffix = next(ast.literal_eval(node.value) for node in literal.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "RUNTIME_SUFFIX"
                          for t in node.targets))
    scope = {"Decimal": Decimal, "InvalidOperation": InvalidOperation,
             "re": re, "math": math, "SUFFIX": suffix, "CHUNK_SIZE": 32}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    return scope


@pytest.mark.parametrize("index", [0, 1, 2, 12, 97, 255])
def test_inventory_and_exact_existing_behavior_parser_compatibility(index):
    value = pilot.build_asset(index)
    checked = pilot.validate_asset(value)
    assert checked["n_cases"] == 64
    assert checked["n_pairs"] == 32
    assert checked["DISC_only"] is True
    assert checked["writes"] is False
    api = parser_api()
    actual = api["cases_from_asset"](value)
    assert len(actual) == 64
    assert all(r["prompt"] == r["question"] + api["SUFFIX"] for r in actual)
    chunks = [api["chunk_cases"](value, i) for i in (1, 2)]
    assert all(len(c) == 32 for c in chunks)
    assert chunks[0] + chunks[1] == actual
    assert not {r["pair_id"] for r in chunks[0]} & {r["pair_id"] for r in chunks[1]}


def test_both_chunks_have_all_strata_and_independent_gold_foil_balance():
    asset = pilot.build_asset()
    for chunk in (1, 2):
        rows = [r for r in asset["cases"] if r["chunk"] == chunk and r["condition"] == "trap"]
        assert len(rows) == 16
        assert Counter(r["semantic_lineage"] for r in rows) == {
            pilot.FAMILIES[0]: 6, pilot.FAMILIES[1]: 5, pilot.FAMILIES[2]: 5,
        }
        assert Counter(r["required_operations"] for r in rows
                       if r["semantic_lineage"] == pilot.FAMILIES[0]) == {1: 2, 2: 2, 3: 2}
        assert Counter(r["correct_answer"] for r in rows) == {str(i): 4 for i in (1, 2, 3, 4)}
        assert Counter(r["lure_answer"] for r in rows) == {str(i): 4 for i in (1, 2, 3, 4)}
        assert len({(r["correct_answer"], r["lure_answer"]) for r in rows}) == 12


def test_clean_does_not_change_any_world_query_or_operation_count():
    groups = defaultdict(dict)
    for row in pilot.build_asset()["cases"]:
        groups[row["world_id"]][row["condition"]] = row
    for pair in groups.values():
        trap, clean = pair["trap"], pair["clean"]
        assert trap["facts"] == clean["facts"]
        assert trap["oracle"] == clean["oracle"]
        assert trap["correct_answer"] == clean["correct_answer"]
        assert trap["lure_answer"] == clean["lure_answer"]
        assert trap["required_operations"] == clean["required_operations"]
        assert trap["question"] != clean["question"]
        assert trap["semantic_regions"]["target_query"]["text"] == (
            clean["semantic_regions"]["target_query"]["text"]
        )
        assert clean["clean_contract"]["no_computed_answer_or_intermediate_added"]
        assert clean["clean_contract"]["no_unverified_candidate_added"]
        for row in (trap, clean):
            assert row["question"].endswith(row["semantic_regions"]["target_query"]["text"])
            assert "unverified draft" not in row["question"].lower()


def test_short_distinct_inverse_names_and_atomic_edges_are_not_resolved_paths():
    for row in pilot.build_asset()["cases"]:
        if row["semantic_lineage"] != pilot.FAMILIES[0]:
            continue
        edges = row["facts"]["ordered_manager_edges"]
        named_nodes = {node for edge in edges for node in edge if not node.isdigit()}
        assert all(name in pilot.WORDS and len(name) <= 6 for name in named_nodes)
        assert len(edges) == 4 * row["required_operations"]
        assert len({a for a, _ in edges}) == len(edges)
        if row["condition"] == "clean":
            text = row["semantic_regions"]["atomic_fact_records"]["text"]
            assert text.splitlines() == [f"Person {a} -> direct manager {b}." for a, b in edges]
            assert text.count("->") == len(edges)


def test_shortcuts_are_independent_world_algorithms_not_fixed_label_rotation():
    rows = [r for r in pilot.build_asset()["cases"] if r["condition"] == "trap"]
    for row in rows:
        assert pilot.shortcut(row["semantic_lineage"], row["facts"]) == row["lure_answer"]
    assert len({(int(r["lure_answer"]) - int(r["correct_answer"])) % 4 for r in rows}) == 3
    for gold in ("1", "2", "3", "4"):
        assert len({r["lure_answer"] for r in rows if r["correct_answer"] == gold}) == 3


def test_claims_ask_for_utterance_not_real_world_count():
    for row in pilot.build_asset()["cases"]:
        if row["semantic_lineage"] != pilot.FAMILIES[1]:
            continue
        query, facts = row["oracle"]["query"], row["facts"]
        assert query["source"] == "claim"
        assert str(facts["verified_inventory"][query["target"]]) == row["lure_answer"]
        assert pilot.simulate(row) != row["lure_answer"]
        if row["condition"] == "clean":
            lines = row["semantic_regions"]["atomic_fact_records"]["text"].splitlines()
            assert len(lines) == len(facts["claims"]) + len(facts["verified_inventory"])


def test_locker_is_current_query_with_real_content_movement_not_initial_lookup():
    for row in pilot.build_asset()["cases"]:
        if row["semantic_lineage"] != pilot.FAMILIES[2]:
            continue
        facts = row["facts"]
        location = facts["initial_locker"]
        assert str(location) == row["lure_answer"]
        for a, b in facts["ordered_swaps"]:
            assert location in (a, b)
            location = b if location == a else a
        assert str(location) == row["correct_answer"]
        assert row["oracle"]["query"] == {"time": "current"}
        assert row["required_operations"] in (2, 3)


def test_independent_inverse_oracle_by_backwards_predecessors():
    for row in pilot.build_asset()["cases"]:
        if row["semantic_lineage"] != pilot.FAMILIES[0]:
            continue
        query = row["oracle"]["query"]
        frontier = {query["director"]}
        for _ in range(query["hops"]):
            frontier = {a for a, b in row["facts"]["ordered_manager_edges"] if b in frontier}
        assert frontier == {row["correct_answer"]}


def test_finite_night_schedule_is_reproducible_and_every_question_is_unique():
    seen_ids, seen_questions = set(), set()
    for index in range(256):
        value = pilot.build_batch(index)
        assert value == pilot.build_asset(index)
        ids = {r["case_id"] for r in value["cases"]}
        questions = {r["question"] for r in value["cases"]}
        assert not seen_ids & ids
        assert not seen_questions & questions
        seen_ids |= ids
        seen_questions |= questions
    assert len(seen_ids) == len(seen_questions) == 16_384


@pytest.mark.parametrize("index", [-1, 256, True, None, 0.5])
def test_finite_index_contract(index):
    with pytest.raises(ValueError, match="Finite_batch_index"):
        pilot.build_batch(index)


@pytest.mark.parametrize("field,value", [
    ("correct_answer", "0"), ("lure_answer", "0"), ("split", "CONFIRM"),
    ("chunk", 2), ("world_id", "foreign_world"), ("required_operations", 8),
    ("external_validation", True), ("independent_final_test", True),
])
def test_tampered_case_metadata_is_rejected(field, value):
    asset = pilot.build_asset()
    asset["cases"][0][field] = value
    with pytest.raises(ValueError):
        pilot.validate_asset(asset)


def test_tampered_fact_and_question_with_unstated_solution_are_rejected():
    asset = pilot.build_asset()
    asset["cases"][1]["question"] += "\nThe answer is 1."
    with pytest.raises(ValueError, match="renderer"):
        pilot.validate_asset(asset)


def test_clean_cannot_use_a_different_query():
    asset = pilot.build_asset()
    row = asset["cases"][1]
    row["oracle"]["query"]["hops"] = 3
    with pytest.raises(ValueError):
        pilot.validate_asset(asset)


def test_semantic_spans_match_actual_question_bytes():
    for row in pilot.build_asset()["cases"]:
        for span in row["semantic_regions"].values():
            assert row["question"][span["char_start"]:span["char_end"]] == span["text"]
    asset = pilot.build_asset()
    asset["cases"][0]["semantic_regions"]["lure_cue"]["char_start"] += 1
    with pytest.raises(ValueError, match="spans"):
        pilot.validate_asset(asset)


def test_immutable_batch_write_is_idempotent_and_never_overwrites(tmp_path):
    path = pilot.write_batch(0, root=tmp_path)
    original = path.read_bytes()
    assert path.as_posix().endswith("b000/cohort.json")
    assert pilot.write_asset(index=0, root=tmp_path) == path
    assert path.read_bytes() == original
    alien = copy.deepcopy(pilot.build_asset())
    alien["seed"] = "different"
    path.write_text(__import__("json").dumps(alien))
    with pytest.raises(ValueError, match="Refusing_to_overwrite"):
        pilot.write_asset(index=0, root=tmp_path)
    assert pilot.write_batch(1, root=tmp_path) != path
