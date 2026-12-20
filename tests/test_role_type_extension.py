import copy

import pytest

from mindscopex_analysis.feature_type_cohort import build_cohort
from mindscopex_analysis.lure_datasets import load_lure_dataset
from mindscopex_analysis.role_type_extension import (
    DATASET_ID,
    augment_cohort,
    derive_labels,
    extension_pairs,
)


def test_all_ten_candidates_match_independently_checked_answers():
    pairs, _ = extension_pairs()
    expected = {
        "recipient_tokens": ("7", "8"),
        "recipient_vouchers": ("10", "9"),
        "listener_tokens": ("6", "5"),
        "listener_stamps": ("8", "10"),
        "queue_cato": ("3", "1"),
        "queue_paz": ("5", "1"),
        "subset_notebooks": ("5", "14"),
        "subset_clinicians": ("9", "12"),
        "containers_marbles": ("6", "36"),
        "containers_batteries": ("4", "24"),
    }
    assert {p["source_pair_id"] for p in pairs} == set(expected)
    for pair in pairs:
        labels = expected[pair["source_pair_id"]]
        for condition in ("trap", "clean"):
            case = pair[condition]
            assert (case["correct_answer"], case["lure_answer"]) == labels
        assert pair["source_screening_status"] == "synthetic_development_behavior_unvalidated"


def test_variants_cannot_cross_the_family_split():
    pairs, _ = extension_pairs()
    splits = {}
    for pair in pairs:
        splits.setdefault(pair["semantic_group"], set()).add(pair["split"])
    assert len(splits) == 5
    assert all(len(values) == 1 for values in splits.values())
    assert sum(values == {"heldout"} for values in splits.values()) == 2
    assert sum(values == {"discovery"} for values in splits.values()) == 3
    assert extension_pairs() == extension_pairs()


def test_augmentation_preserves_existing_cohort_and_split():
    original = build_cohort()
    before = copy.deepcopy(original)
    updated = augment_cohort(original)
    assert original == before
    assert updated["pairs"][:len(original["pairs"])] == original["pairs"]
    assert updated["summary"]["pairs"] == 59
    assert updated["summary"]["cases"] == 118
    assert updated["summary"]["semantic_groups"] == 25
    role = [row for row in updated["summary"]["by_type_and_split"] if row["primary_type"] == "role"]
    assert {(row["split"], row["pairs"], row["semantic_groups"]) for row in role} == {
        ("discovery", 9, 4), ("heldout", 5, 3)
    }
    with pytest.raises(ValueError, match="already appended"):
        augment_cohort(updated)


def test_extension_remains_loadable_as_a_normalized_dataset():
    cases = load_lure_dataset(DATASET_ID)
    assert len(cases) == 20
    assert {case.condition for case in cases} == {"trap", "clean"}


@pytest.mark.parametrize(
    ("mechanism", "parameters"),
    [
        ("recipient_balance", {"donor": 2, "recipient": 3, "transfer": 4}),
        ("subset_vs_total", {"total": 10, "target_subset": 8, "removed_from_other_subset": 3}),
        ("container_vs_content", {"containers": 3, "items_per_container": 2,
                                  "removed_per_container": 2}),
        ("queue_tracked_person", {"initial_order": ["A", "B", "C"], "departing": "A",
                                 "moving_to_front": "B", "target": "B"}),
    ],
)
def test_impossible_situations_are_not_assigned_plausible_looking_labels(mechanism, parameters):
    with pytest.raises(ValueError):
        derive_labels(mechanism, parameters)
