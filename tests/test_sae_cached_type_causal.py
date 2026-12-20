"""Pure CPU algebra, support and matrix tests. No model/GPU/API/queue access."""

from __future__ import annotations

import copy
from collections import Counter

import pytest
import torch

from experiments.jobs import sae_cached_type_causal as causal


def pair(index, group, *, split="discovery", label="hypothesized_foil"):
    cases = [
        {
            "case_id": f"{index}_{side}",
            "pair_id": str(index),
            "condition": side,
            "primary_type": "role",
            "semantic_group": group,
            "split": split,
            "correct_answer": "3",
            "pair_role": "candidate_primary",
        }
        for side in ("trap", "clean")
    ]
    rows = [
        {
            "case_id": case["case_id"],
            "enable_thinking": thinking,
            "seed": 42,
            "valid_complete_answer": True,
            "behavior_label": label if case["condition"] == "trap" and not thinking else "correct",
        }
        for case in cases
        for thinking in (False, True)
    ]
    return cases, rows


def input_pairs(groups, n=15):
    cases, rows, sparse = [], [], {}
    for index, group in enumerate(groups):
        a, b = pair(index, group)
        cases += a
        rows += b
        sparse[a[0]["case_id"]] = {f: 3.0 for f in range(n)}
        sparse[a[1]["case_id"]] = {f: 1.0 for f in range(n)}
    return cases, rows, sparse, torch.ones(max(n, 1))


def test_two_independent_groups_make_common_but_variants_do_not():
    data = input_pairs(["race", "listener"])
    banks = causal.select_banks(*data[:3], data[3], layer=23)["banks"]
    assert [b["actual_width"] for b in banks] == [6, 12]
    assert all(
        b["scope"] == "provisional_type_common" and b["minimum_group_support"] == 2 for b in banks
    )
    data = input_pairs(["race", "race", "race"])
    banks = causal.select_banks(*data[:3], data[3], layer=23)["banks"]
    assert all(
        b["scope"] == "family_exploratory" and b["minimum_group_support"] == 1 for b in banks
    )
    assert all(b["members"][0]["positive_group_support"] == 1 for b in banks)


@pytest.mark.parametrize(
    "n,expected", [(1, [1]), (3, [3]), (5, [5]), (6, [6]), (9, [6, 9]), (12, [6, 12])]
)
def test_small_banks_allowed_without_fake_width_and_deduplicated(n, expected):
    data = input_pairs(["race"], n=n)
    banks = causal.select_banks(*data[:3], data[3], layer=15)["banks"]
    assert [b["actual_width"] for b in banks] == expected
    if len(expected) == 1:
        assert banks[0]["requested_widths"] == [6, 12]
    assert banks[0]["ordered_feature_ids"] == list(range(min(n, 6)))


def test_no_eligible_pairs_does_not_force_any_bank():
    data = input_pairs(["race"])
    for row in data[1]:
        row["behavior_label"] = "correct"
    selected = causal.select_banks(*data[:3], data[3], layer=31)
    assert selected["banks"] == [] and len(selected["skipped"]) == 8


def test_heldout_safety_and_OTHER_do_not_leak_into_strict_ranking():
    cases, rows, sparse, norms = input_pairs(["race"])
    extra_cases, extra_rows = pair(9, "foreign", split="internal_heldout_development")
    cases += extra_cases
    rows += extra_rows
    sparse.update({"9_trap": {100: 1e9}, "9_clean": {}})
    result = causal.select_banks(cases, rows, sparse, norms, layer=27)
    assert result["banks"][0]["eligible_pair_ids"] == ["0"]
    for row in rows:
        if row["case_id"] == "0_trap" and not row["enable_thinking"]:
            row["behavior_label"] = "other"
    banks = causal.select_banks(cases, rows, sparse, norms, layer=27)["banks"]
    assert all(b["behavior_gate"] == "relaxed_OTHER" for b in banks)


def test_source_incomplete_or_clean_wrong_excluded_not_turned_into_lure():
    data = input_pairs(["race"])
    for row in data[1]:
        if row["case_id"] == "0_trap" and row["enable_thinking"]:
            row.update(valid_complete_answer=False, behavior_label="truncated")
    assert causal.select_banks(*data[:3], data[3], layer=23)["banks"] == []


def test_two_groups_require_positive_support_in_both_no_family_fill():
    data = input_pairs(["race", "listener"])
    data[2]["1_trap"] = {f: 0.0 for f in range(15)}
    assert causal.select_banks(*data[:3], data[3], layer=23)["banks"] == []


def test_equal_family_weights_not_number_of_repeated_variants():
    cases, rows, sparse, norms = input_pairs(["race", "race", "listener"], n=1)
    sparse["0_trap"] = {0: 5.0}
    sparse["1_trap"] = {0: 5.0}
    sparse["2_trap"] = {0: 1.5}
    member = causal.select_banks(cases, rows, sparse, norms, layer=23)["banks"][0]["members"][0]
    assert member["mean_group_contrast"] == 2.25
    assert member["group_contrasts"] == {"race": 4.0, "listener": 0.5}


def test_negative_TopK_is_preserved_but_not_selected_as_positive_activation():
    parsed = causal.sparse_values({"indices": [0, 1], "values": [-2.0, 3.0]}, width=2, top_k=2)
    assert parsed == {0: -2.0, 1: 3.0}
    data = input_pairs(["race"], n=2)
    data[2]["0_trap"] = parsed
    selected = causal.select_banks(*data[:3], data[3], layer=23)["banks"][0]
    assert selected["ordered_feature_ids"] == [1]


@pytest.mark.parametrize(
    "record",
    [
        {"indices": [True, 1], "values": [1.0, 2.0]},
        {"indices": [0, 0], "values": [1.0, 2.0]},
        {"indices": [0, 1], "values": [False, 2.0]},
        {"indices": [0, 1], "values": [1.0, float("nan")]},
        {"indices": [0, 2], "values": [1.0, 2.0]},
    ],
)
def test_signed_sparse_type_and_finiteness_guards(record):
    with pytest.raises(ValueError):
        causal.sparse_values(record, width=2, top_k=2)


def test_matrix_74cases_two_alphas_main_RD3_RA3_per_bank():
    cases = [
        {"case_id": str(i), "condition": "trap", "split": "discovery", "primary_type": "role"}
        for i in range(74)
    ]
    banks = [
        {"bank_id": "role_strict6", "source_type": "role", "behavior_gate": "strict_foil_observed"}
    ]
    matrix = causal.compile_matrix(cases, banks)
    assert len(matrix) == 1036
    assert Counter(row["arm"] for row in matrix) == {
        "feature_suppress": 148,
        "random_direction": 444,
        "random_active": 444,
    }
    assert {row["generation_seed"] for row in matrix} == {42}
    assert {row["control_seed"] for row in matrix} == {None, 9701, 9702, 9703}


def test_positive_only_edit_keeps_bias_and_fixed_original_error():
    own = torch.tensor([10.0, 20.0], dtype=torch.bfloat16)
    directions = {0: torch.tensor([1.0, 0.0]), 1: torch.tensor([0.0, 1.0])}
    replacement, audit = causal.positive_edit(own, {0: 2.0, 1: -3.0}, directions, [0, 1], 0.5)
    assert replacement.tolist() == [9.0, 20.0]
    assert (
        audit["active_feature_count"] == 1
        and audit["original_reconstruction_error_retained"] is True
    )
    # Fixed signed reconstruction has bias and a negative retained contribution.
    bias = torch.tensor([1.0, 1.0])
    original_rec = bias + 2 * directions[0] - 3 * directions[1]
    error = own.float() - original_rec
    edited_rec = original_rec - directions[0]
    assert torch.equal(replacement.float() - edited_rec, error)


def test_BF16_quantized_zero_edit_is_noop_not_a_generation():
    own = torch.tensor([100.0], dtype=torch.bfloat16)
    replacement, audit = causal.positive_edit(own, {0: 0.01}, {0: torch.ones(1)}, [0], 0.5)
    assert audit["requested_edit_l2"] > 0 and audit["actual_edit_l2"] == 0
    assert audit["actual_zero_edit"] is True and torch.equal(own, replacement)
    _, rd = causal.random_direction(own, replacement, seed=9701)
    _, ra = causal.random_active(own, {0: 0.01}, {0: torch.ones(1)}, [0], replacement, seed=9701)
    assert rd["status"] == ra["status"] == "noop" and rd["matched"] is False


def test_random_active_exact_count_and_actual_norm_match_bounded():
    own = torch.zeros(3, dtype=torch.bfloat16)
    directions = {
        0: torch.tensor([1.0, 0.0, 0.0]),
        1: torch.tensor([0.0, 1.0, 0.0]),
        2: torch.tensor([0.0, 0.0, 1.0]),
    }
    sparse = {0: 1.0, 1: 2.0, 2: 3.0}
    target, _ = causal.positive_edit(own, sparse, directions, [0], 1.0)
    replacement, audit = causal.random_active(own, sparse, directions, [0], target, seed=9701)
    assert audit["matched"] is True and audit["count_matched"] is True
    assert audit["active_feature_count"] == 1 and 0 not in audit["feature_ids"]
    assert causal.norm_matched(float(replacement.float().norm()), 1.0)
    _, unavailable = causal.random_active(
        own, {0: 1.0, 1: -2.0}, directions, [0], target, seed=9701
    )
    assert unavailable["status"] == "unavailable"


def test_random_direction_post_quantization_can_be_unavailable_not_falsely_matched():
    own = torch.tensor([1000.0, 1000.0, 1000.0], dtype=torch.bfloat16)
    target = own.clone()
    target[0] += 4
    replacement, audit = causal.random_direction(own, target, seed=9701)
    assert (replacement is None) == (not audit["matched"])
    assert audit["matched"] == causal.norm_matched(audit["actual_l2"], audit["target_l2"])


def test_arithmetic_six_exact_existing_literals_same_suffix_not_cognitive_lure():
    cases = causal.arithmetic_cases()
    assert len(cases) == 6 and [c["correct_answer"] for c in cases] == [
        "0",
        "50",
        "2",
        "3",
        "7",
        "12",
    ]
    assert all(c["prompt"] == c["question"] + " Give one number only.\nAnswer:" for c in cases)
    assert all(c["designated_foil_is_behaviorally_validated_lure"] is False for c in cases)


def test_inputs_not_mutated_by_selection_or_edits():
    data = input_pairs(["race"])
    before = copy.deepcopy(data[:3])
    causal.select_banks(*data[:3], data[3], layer=23)
    assert data[:3] == before
    own = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    copy_state = own.clone()
    causal.positive_edit(own, {0: 1.0}, {0: torch.ones(2)}, [0], 0.5)
    assert torch.equal(own, copy_state)


def test_scoring_invalid_harm_OTHER_rescue_noop_and_unavailable_are_separate():
    cases = [
        {
            "case_id": "a",
            "semantic_group": "one",
            "answer_label": "correct",
            "valid_complete_answer": True,
        },
        {
            "case_id": "b",
            "semantic_group": "two",
            "answer_label": "other",
            "valid_complete_answer": True,
        },
    ]
    base = {
        "bank_id": "bank",
        "fraction": 0.5,
        "arm": "feature_suppress",
        "target_type": "role",
        "condition": "trap",
        "split": "discovery",
    }
    ledger = [
        {
            **base,
            "case_id": "a",
            "status": "generated",
            "answer_label": "correct",
            "valid_complete_answer": False,
            "hit_max_tokens": True,
        },
        {
            **base,
            "case_id": "b",
            "status": "generated",
            "answer_label": "correct",
            "valid_complete_answer": True,
            "hit_max_tokens": False,
        },
    ]
    summary = causal.summarize(
        cases, [], ledger, layer=15, selection={"banks": [{}]}, complete=False
    )
    group = summary["groups"][0]
    assert group["OTHER_to_correct"] == 1 and group["designated_foil_to_correct"] == 0
    assert group["previously_correct_harmed_including_invalid"] == 1
    assert group["truncated"] == 1 and group["correct_gain"] == 0
    assert group["unique_semantic_groups"] == ["one", "two"]


def test_active_random_denominator_never_counts_three_draws_as_three_questions():
    baseline = {"case_id": "case", "answer_label": "lure", "valid_complete_answer": True}
    main = {
        "case_id": "case",
        "bank_id": "bank",
        "fraction": 1.0,
        "status": "generated",
        "arm": "feature_suppress",
        "answer_label": "correct",
        "valid_complete_answer": True,
    }
    controls = [
        {
            **main,
            "arm": "random_active",
            "control_seed": 9701,
            "answer_label": "lure",
            "control": {"matched": True},
        },
        {**main, "arm": "random_active", "control_seed": 9702, "control": {"matched": True}},
        {
            **main,
            "arm": "random_active",
            "control_seed": 9703,
            "status": "unavailable",
            "control": {"matched": False},
        },
    ]
    result = causal.paired_controls([baseline], [main, *controls])[1]
    assert result["active_matched_control_slots"] == 2
    assert result["active_unavailable_control_slots"] == 1
    assert result["matched_unique_case_ids"] == ["case"]
    assert result["main_designated_foil_rescue_matched_slots"] == 2
    assert result["control_designated_foil_rescue_matched_slots"] == 1
    assert result["random_draws_are_independent_questions"] is False
