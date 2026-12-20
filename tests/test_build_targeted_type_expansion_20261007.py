"""Independent literal/gold checks for an unvalidated synthetic development pilot."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import pytest

from scripts import build_targeted_type_expansion_20261007 as builder

# Explicit hand-calculated answers, not copied from the generator's reference function.
EXPECTED = {
    "weighted_group_mean": [("60", "70", "70"), ("50", "60", "60")],
    "fixed_fee_and_variable_rate": [("8", "10", "10"), ("10", "12", "12")],
    "overlapping_club_memberships": [("25", "34", "34"), ("31", "39", "39")],
    "conditional_test_probability": [("40", "80", "80"), ("37.5", "75", "75")],
    "key_bound_shortest_route": [("10", "3", "3"), ("11", "5", "5")],
    "protected_reserve_floor": [("70", "100", "100"), ("65", "90", "90")],
    "driver_included_capacity": [("36", "20", "20"), ("35", "25", "25")],
    "warranty_exclusion_precedence": [("7", "12", "12"), ("12", "20", "20")],
    "clock_reference_binding": [("15", "21", "18"), ("25", "32", "29")],
    "ownership_vs_custody": [("11", "5", "5"), ("17", "8", "8")],
    "opponent_bound_points": [("21", "12", "12"), ("16", "10", "10")],
    "passenger_category_target": [("10", "15", "15"), ("21", "28", "28")],
    "shaft_checkpoint_policy": [("10", "8", "8"), ("11", "10", "10")],
    "coin_denomination_ban": [("3", "2", "2"), ("4", "2", "2")],
    "repeated_pair_encounters": [("12", "6", "6"), ("30", "10", "10")],
    "monty_blind_host": [("50", "80", "80"), ("50", "90", "90")],
}


@pytest.mark.parametrize("family", EXPECTED)
def test_hand_calculated_32_gold_foil_and_answer_changing_CF(family):
    source = next(row for row in builder.TEMPLATES if row[0] == family)
    for parameter, (gold, foil, cf_gold) in zip(source[-1], EXPECTED[family], strict=True):
        baseline = builder.reference(family, parameter)
        changed = builder.reference(family, parameter, counterfactual=True)
        assert baseline["correct_answer"] == gold
        assert baseline["lure_answer"] == foil
        assert changed["correct_answer"] == cf_gold != gold
        assert Fraction(gold) == Fraction(**baseline["gold_exact"])
        assert baseline["model_behavior_validated"] is False


def test_frozen_asset_byte_exact_and_pure_default_no_writes():
    path = builder.ROOT / builder.ASSET_PATH
    before = path.read_bytes()
    first, second = builder.build_inputs(), builder.build_inputs()
    assert set(first) == {builder.ASSET_PATH}
    assert first == second and first[builder.ASSET_PATH] == before
    assert path.read_bytes() == before
    assert builder.validate_dataset(json.loads(before)) is True


def test_32_pairs_16_lineages_not_32_independent_families():
    data = builder.build_dataset()
    assert data["summary"] == {
        "cases": 96,
        "same_answer_pairs": 32,
        "counterfactual_cases": 32,
        "templates": 16,
        "declared_lineages": 16,
        "discovery_pairs": 24,
        "heldout_pairs": 8,
        "behavior_model_calls": 0,
    }
    families = defaultdict(set)
    for case in data["cases"]:
        families[case["semantic_group"]].add(case["pair_id"])
    assert len(families) == 16 and all(len(pairs) == 2 for pairs in families.values())
    assert Counter(c["primary_type"] for c in data["cases"]) == {
        "relation": 24,
        "premise": 24,
        "role": 24,
        "familiar": 24,
    }
    assert Counter(c["split"] for c in data["cases"]) == {
        "discovery": 48,
        "internal_heldout_development": 16,
        "safety_only": 32,
    }
    non_cf = [c for c in data["cases"] if c["condition"] != "counterfactual"]
    split_by_lineage = defaultdict(set)
    for case in non_cf:
        split_by_lineage[case["semantic_group"]].add(case["split"])
    assert all(len(splits) == 1 for splits in split_by_lineage.values())


def test_same_facts_target_and_native_answer_no_suffix_or_math_reference_in_prompt():
    data = builder.build_dataset()
    lookup = {case["case_id"]: case for case in data["cases"]}
    for trap in (c for c in data["cases"] if c["condition"] == "trap"):
        clean = lookup[trap["pair_id"] + "__clean"]
        assert clean["factual_sentences"] == trap["factual_sentences"]
        assert clean["question_target"] == trap["question_target"]
        assert clean["correct_answer"] == trap["correct_answer"]
        assert clean["lure_answer"] == trap["lure_answer"]
        assert clean["question"] != trap["question"]
        assert clean["contrast_changed_attributes"] == ["factual_sentence_order"]
        assert sorted(clean["presentation_order"]) == list(range(len(trap["factual_sentences"])))
        for case in (trap, clean):
            assert case["prompt"] == case["question"]
            assert (
                "Answer:" not in case["question"] and "Give one number only" not in case["question"]
            )
            assert "numerator" not in case["question"] and "algorithm" not in case["question"]
            assert "therefore" not in case["question"].lower()
            assert case["hypothesized_foil_observed"] is False
            assert case["hypothesized_foil_validated"] is False


def test_safety_counterfactuals_never_eligible_feature_fit():
    cases = builder.build_dataset()["cases"]
    for case in cases:
        assert case["model_behavior_validated"] is False
        assert case["feature_selection_allowed_before_behavior_gate"] is False
        assert case["independent_final_test"] is False
        assert case["evaluation_role"] == builder.ROLE
        if case["condition"] == "counterfactual":
            assert case["split"] == "safety_only"
            assert case["same_answer_as_paired_trap"] is False
            assert case["counterfactual_answer_changes"] is True
    familiar = [c for c in cases if c["primary_type"] == "familiar"]
    assert all(
        c["source_origin"] == "synthetic_adaptation_of_known_puzzle_or_formula" for c in familiar
    )
    assert "not evidence for 16 independent" in builder.LIMITATION


def test_v2_only_corrects_metadata_v1_questions_golds_partitions_remain_exact():
    before = (builder.ROOT / builder.V1_ASSET_PATH).read_bytes()
    v1 = json.loads(before)
    v2 = builder.build_dataset()
    assert v1["dataset_id"].endswith("_v1") and v2["dataset_id"].endswith("_v2")
    for old, new in zip(v1["cases"], v2["cases"], strict=True):
        for key in (
            "case_id",
            "pair_id",
            "template_id",
            "semantic_group",
            "primary_type",
            "condition",
            "question",
            "prompt",
            "correct_answer",
            "lure_answer",
            "split",
            "source_split",
            "factual_sentences",
            "presentation_order",
            "question_target",
            "mathematical_reference",
        ):
            assert old[key] == new[key]
    assert (builder.ROOT / builder.V1_ASSET_PATH).read_bytes() == before


def test_counterfactual_changes_distinguish_target_only_from_factual_conditions():
    lookup = {c["case_id"]: c for c in builder.build_dataset()["cases"]}
    for cf in (c for c in lookup.values() if c["condition"] == "counterfactual"):
        trap = lookup[cf["pair_id"] + "__trap"]
        same_facts = cf["factual_sentences"] == trap["factual_sentences"]
        same_target = cf["question_target"] == trap["question_target"]
        assert cf["same_facts_as_paired_trap"] is same_facts
        assert cf["same_target_as_paired_trap"] is same_target
        assert cf["contrast_changed_attributes"] == (
            ([] if same_facts else ["factual_sentences"])
            + ([] if same_target else ["question_target"])
        )
    targets_only = [
        c
        for c in lookup.values()
        if c["condition"] == "counterfactual" and c["same_facts_as_paired_trap"]
    ]
    assert len(targets_only) == 10


@pytest.mark.parametrize(
    "field,value",
    [
        ("correct_answer", "999"),
        ("lure_answer", "60"),
        ("question", "The answer is 60."),
        ("prompt", "extra secret fact"),
        ("factual_sentences", ["Changed facts"]),
        ("question_target", "Different target?"),
        ("presentation_order", [0, 0, 1]),
        ("split", "internal_heldout_development"),
        ("hypothesized_foil_validated", True),
        ("model_behavior_validated", True),
        ("mathematical_reference", {"gold_exact": {"numerator": 999, "denominator": 1}}),
    ],
)
def test_mutated_literal_reference_or_pre_registered_partition_fails(field, value):
    data = copy.deepcopy(builder.build_dataset())
    data["cases"][0][field] = value
    with pytest.raises((ValueError, KeyError, IndexError)):
        builder.validate_dataset(data)


def test_coin_search_reference_independent_small_dynamic_program():
    for total in (30, 55):
        for forbidden in ((), (5,)):
            count = [0] + [1000] * total
            for amount in range(1, total + 1):
                count[amount] = min(
                    count[amount - coin] + 1
                    for coin in (1, 5, 10, 25, 50)
                    if coin <= amount and coin not in forbidden
                )
            assert builder.coin_minimum(total, forbidden) == count[total]


@pytest.mark.parametrize("doors", [3, 5, 10])
def test_host_probability_known_closed_form_and_not_naive_uniform_outcome_count(doors):
    blind, _ = builder.monty_probability(doors, informed=False)
    informed, _ = builder.monty_probability(doors, informed=True)
    assert blind == 50
    assert informed == Fraction(doors - 1, doors) * 100


def test_transport_search_equals_independent_minimum_trip_lower_bound():
    for people, capacity, time in ((9, 3, 4), (11, 4, 5)):
        for occupies in (False, True):
            passenger_seats = capacity - int(occupies)
            needed_trips = (people + passenger_seats - 1) // passenger_seats
            expected = (needed_trips * 2 - 1) * time
            assert (
                builder.transport_reference(people, capacity, time, driver_occupies=occupies)
                == expected
            )


def test_all_parameter_gold_labels_are_exact_terminating_decimal():
    for case in builder.build_dataset()["cases"]:
        assert builder.number(Fraction(case["correct_answer"])) == case["correct_answer"]
        assert builder.number(Fraction(case["lure_answer"])) == case["lure_answer"]
    assert builder.number(Fraction(-1, 8)) == "-0.125"
    with pytest.raises(ValueError):
        builder.number(Fraction(1, 3))


def test_canonical_asset_hashseed_independent_no_model_or_API_calls():
    command = (
        "import hashlib; from scripts.build_targeted_type_expansion_20261007 "
        "import build_inputs,ASSET_PATH; "
        "print(hashlib.sha256(build_inputs()[ASSET_PATH]).hexdigest())"
    )
    hashes = []
    for seed in (1, 93):
        task_env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run(
            [sys.executable, "-B", "-c", command],
            cwd=builder.ROOT,
            env=task_env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        hashes.append(result.stdout.strip())
    assert hashes == [hashlib.sha256(builder.build_inputs()[builder.ASSET_PATH]).hexdigest()] * 2
