"""CPU-only tests for every finite cycle and explicit operation oracles."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

import pytest

from scripts import prepare_feature_iteration_dataset as curriculum


@pytest.fixture(scope="module")
def cycles():
    return [curriculum.build_cycle(index) for index in range(12)]


def test_all_twelve_cycles_exact_balance_and_no_question_reuse(cycles):
    questions = []
    for index, cycle in enumerate(cycles):
        result = curriculum.validate_cycle(cycle)
        assert result["feature_evaluation_cases"] == 81
        assert cycle["cycle_index"] == index
        assert cycle["curriculum_novelty"]["event_or_hop_budget"] == 2 + index // 2
        rows = cycle["cases"]
        assert Counter(r["correct_answer"] for r in rows) == {str(i): 24 for i in range(1, 10)}
        assert Counter(r["correct_answer"] for r in rows if r["feature_evaluation"]) == {
            str(i): 9 for i in range(1, 10)
        }
        assert {r["semantic_lineage"] for r in rows if r["split"] == "DISC"}.isdisjoint(
            {r["semantic_lineage"] for r in rows if r["split"] == "CONFIRM"}
        )
        questions.extend(r["question"] for r in rows)
        if index:
            assert "not_new_families" in cycle["curriculum_novelty"]["family_status"]
    assert len(questions) == 12 * 216 == len(set(questions))


def test_all_world_pairs_have_same_facts_and_correct_query_truth(cycles):
    for cycle in cycles:
        groups = defaultdict(list)
        for row in cycle["cases"]:
            assert curriculum.simulate(row) == row["correct_answer"]
            groups[row["world_id"]].append(row)
            for region in row["semantic_regions"].values():
                assert row["question"][region["char_start"] : region["char_end"]] == region["text"]
        for rows in groups.values():
            if len(rows) == 1:
                assert rows[0]["condition"] == "ordinary"
            else:
                assert rows[0]["facts"] == rows[1]["facts"]
                assert (rows[0]["correct_answer"] == rows[1]["correct_answer"]) == (
                    rows[0]["split"] == "DISC"
                )


def test_clean_style_is_counterbalanced_not_one_universal_directive(cycles):
    for cycle in cycles:
        styles = Counter(
            row["clean_style"]
            for row in cycle["cases"]
            if row["split"] == "DISC" and row["condition"] == "clean"
        )
        assert set(styles) == {"question_first", "reference_clarification"}
        assert abs(styles["question_first"] - styles["reference_clarification"]) == 3


def test_confirmation_seed_bound_to_frozen_policy_and_not_model_outputs():
    with pytest.raises(ValueError, match="frozen"):
        curriculum.build_cycle(1, kind="confirmation")
    first = curriculum.build_cycle(1, kind="confirmation", policy_id="bank_sha_abc")
    assert first == curriculum.build_cycle(1, kind="confirmation", policy_id="bank_sha_abc")
    other = curriculum.build_cycle(1, kind="confirmation", policy_id="bank_sha_def")
    assert first["seed_sha256"] != other["seed_sha256"]
    assert {r["question"] for r in first["cases"]}.isdisjoint(
        {r["question"] for r in other["cases"]}
    )
    assert all(r["curriculum"]["bound_policy_id"] == "bank_sha_abc" for r in first["cases"])
    assert all(
        not r["feature_selection_allowed"] for r in first["cases"] if r["split"] == "CONFIRM"
    )


def test_small_independent_oracle_expectations():
    assert curriculum.simulate("field_scoped_last_write", {
        "initial_records": {"a": {"x": 1, "y": 2}, "b": {"x": 8}},
        "writes": [["a", "x", 3], ["b", "x", 9], ["a", "y", 4]],
    }, {"entity": "a", "field": "x"}) == "3"
    assert curriculum.simulate("role_resource_authorization", {
        "users": [1, 2], "memberships": [[1, "child"], [2, "other"]],
        "inherits": [["child", "parent"]], "grants": [["parent", "vault"], ["other", "studio"]],
    }, {"resource": "vault"}) == "1"
    assert curriculum.simulate("inverse_relation_composition", {
        "employees": [1, 2], "manager_of": {"1": "a", "a": "director", "2": "b", "b": "other"},
    }, {"hops": 2, "director": "director"}) == "1"
    assert curriculum.simulate("alias_identity_resolution", {
        "aliases": {"nick": "code", "code": "canonical"},
        "canonical_accounts": {"canonical": 7},
    }, {"alias": "nick"}) == "7"
    with pytest.raises(ValueError, match="cycle"):
        curriculum.simulate("alias_identity_resolution", {
            "aliases": {"a": "b", "b": "a"}, "canonical_accounts": {},
        }, {"alias": "a"})


@pytest.mark.parametrize("mutation", ["gold", "fit", "split", "seed", "span", "feature_subset"])
def test_validator_rejects_false_or_leaky_data(cycles, mutation):
    value = copy.deepcopy(cycles[0])
    row = next(r for r in value["cases"] if r["split"] == "CONFIRM")
    if mutation == "gold":
        row["correct_answer"] = "9" if row["correct_answer"] != "9" else "8"
    elif mutation == "fit":
        row["steering_direction_fit_allowed"] = True
    elif mutation == "split":
        row["split"] = "FINAL_TEST"
    elif mutation == "seed":
        value["seed_sha256"] = "wrong"
    elif mutation == "span":
        row["semantic_regions"]["decisive_premise"]["char_end"] -= 1
    else:
        row["feature_evaluation"] = False
    with pytest.raises(ValueError):
        curriculum.validate_cycle(value)


def test_atomic_immutable_writer_never_changes_existing_different_cycle(tmp_path):
    path = curriculum.write_cycle(0, root=tmp_path)
    assert path.relative_to(tmp_path).as_posix() == curriculum.ASSET_ROOT + "/c00/cohort.json"
    before = path.read_bytes()
    assert curriculum.write_cycle(0, root=tmp_path) == path
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="frozen_cycle"):
        curriculum.write_cycle(0, kind="confirmation", policy_id="different", root=tmp_path)
    assert path.read_bytes() == before
    for bad in (-1, 12, True):
        with pytest.raises(ValueError):
            curriculum.build_cycle(bad)
