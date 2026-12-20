"""Independent CPU checks for paired truth, balance and immutable dataset writes."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

import pytest

from scripts import prepare_lure_features_dataset_20261018 as dataset


def test_counts_balanced_labels_and_fixed_evaluation_subset():
    value = dataset.build_dataset()
    result = dataset.validate_dataset(value)
    assert result["n_cases"] == 216
    assert result["feature_evaluation_cases"] == 81
    rows = value["cases"]
    assert Counter(row["split"] for row in rows) == {"DISC": 54, "CONFIRM": 162}
    evaluated = [row for row in rows if row["feature_evaluation"]]
    assert Counter(row["correct_answer"] for row in evaluated) == {str(i): 9 for i in range(1, 10)}
    assert all(row["split"] == "CONFIRM" and row["world_index"] == 0 for row in evaluated)
    assert len({row["world_id"] for row in rows}) == 117


def test_paired_facts_clean_truth_and_counterfactual_truth():
    groups = defaultdict(list)
    for row in dataset.build_dataset()["cases"]:
        groups[row["world_id"]].append(row)
        assert dataset.simulate(row) == row["correct_answer"]
        assert row["correct_answer"] != row["lure_answer"]
    for group in groups.values():
        if len(group) == 1:
            assert group[0]["condition"] == "ordinary"
            continue
        first, second = group
        assert first["facts"] == second["facts"]
        assert first["pair_id"] == second["pair_id"]
        if first["split"] == "DISC":
            assert {row["condition"] for row in group} == {"trap", "clean"}
            assert first["correct_answer"] == second["correct_answer"]
            old = first["semantic_regions"]["target_query"]["text"]
            new = second["semantic_regions"]["target_query"]["text"]
            assert first["question"].replace(old, new) == second["question"]
        else:
            assert {row["condition"] for row in group} == {"trap", "counterfactual"}
            assert first["correct_answer"] != second["correct_answer"]
            assert first["correct_answer"] == second["lure_answer"]
            assert first["lure_answer"] == second["correct_answer"]


def test_independent_concrete_oracles_cover_edge_cases():
    for label in range(11, 20):
        race = dataset.disc_world("overtaken_runner_target", label)[0]
        assert len(race["facts"]["initial_order"]) == label
        assert race["facts"]["initial_order"][-2:] == ["Dana", "you"]
        assert int(dataset.simulate(race)) == label
        debt = dataset.disc_world("remaining_debt_target", label)[0]
        expected_debt = debt["facts"]["initial_debt"] - debt["facts"]["payment"]
        assert int(dataset.simulate(debt)) == expected_debt
    for label in range(1, 10):
        for world in (0, 1):
            for row in dataset.confirm_world("perspective_reversal", label, world):
                expected = row["facts"]["east_position"]
                if row["oracle"]["query"] == "west":
                    expected = row["facts"]["slot_count"] + 1 - expected
                assert dataset.simulate(row) == str(expected)
            current, old = dataset.confirm_world("ownership_handoff", label, world)
            assert dataset.simulate(current) == str(current["facts"]["handoffs"][-1][1])
            assert dataset.simulate(old) == str(current["facts"]["initial_owner"])


def test_all_semantic_regions_and_no_confirmation_fitting():
    value = dataset.build_dataset()
    for row in value["cases"]:
        assert set(row["semantic_regions"]) >= {"decisive_premise", "salient_cue", "target_query"}
        for region in row["semantic_regions"].values():
            assert row["question"][region["char_start"]:region["char_end"]] == region["text"]
        assert row["primary_type"] == "role"
        assert row["ambiguous"] is False
        assert row["external_validation"] is False
        assert row["independent_final_test"] is False
        if row["split"] == "CONFIRM":
            assert all(row[flag] is False for flag in dataset.FIT_FLAGS)
    disc_rules = {row["semantic_lineage"] for row in value["cases"] if row["split"] == "DISC"}
    assert set(dataset.NEW_RULES).isdisjoint(disc_rules)
    assert value["known_rule_confirmation"] == ["locker_swaps", "reported_claim_scope"]


@pytest.mark.parametrize("mutation", ["truth", "fit", "subset", "span", "split", "foil"])
def test_validator_rejects_corrupted_or_leaky_records(mutation):
    value = copy.deepcopy(dataset.build_dataset())
    row = next(row for row in value["cases"] if row["split"] == "CONFIRM")
    if mutation == "truth":
        row["correct_answer"] = "8" if row["correct_answer"] != "8" else "7"
    elif mutation == "fit":
        row["feature_selection_allowed"] = True
    elif mutation == "subset":
        row["feature_evaluation"] = False
    elif mutation == "span":
        row["semantic_regions"]["target_query"]["char_start"] += 1
    elif mutation == "split":
        row["split"] = "FINAL_TEST"
    elif mutation == "foil":
        row["lure_answer"] = row["correct_answer"]
    with pytest.raises(ValueError):
        dataset.validate_dataset(value)


def test_write_is_immutable_and_build_is_deterministic(tmp_path):
    assert dataset.build_dataset() == dataset.build_dataset()
    path = dataset.write_dataset(tmp_path)
    first = path.read_bytes()
    assert dataset.write_dataset(tmp_path) == path
    assert path.read_bytes() == first
    dataset.atomic_json(path, {"different": True})
    with pytest.raises(ValueError, match="frozen_feature"):
        dataset.write_dataset(tmp_path)
