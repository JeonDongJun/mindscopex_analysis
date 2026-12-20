from decimal import Decimal

import pytest

from mindscopex_analysis.feature_type_cohort import build_cohort, numeric_label


@pytest.mark.parametrize(
    ("source", "expected"),
    [("$0.50", "0.5"), ("$5.0", "5"), ("29 minutes", "29"),
     ("1 days", "1"), ("50%", "50"), ("-0.00", "0"), ("+001.500", "1.5")],
)
def test_source_units_are_normalized_without_float_rounding(source, expected):
    assert numeric_label(source) == expected


@pytest.mark.parametrize("source", ["5 or 10", "around 5", "nan", "1/2", "5 cats", "50 % extra"])
def test_source_label_normalization_does_not_extract_numbers_from_prose(source):
    with pytest.raises(ValueError):
        numeric_label(source)


def test_cohort_is_reproducible_and_holds_out_whole_shared_lineages():
    cohort = build_cohort()
    assert cohort == build_cohort()
    splits_by_group = {}
    ids = set()
    for pair in cohort["pairs"]:
        splits_by_group.setdefault(pair["semantic_group"], set()).add(pair["split"])
        for condition in ("trap", "clean"):
            case = pair[condition]
            assert case["case_id"] not in ids
            ids.add(case["case_id"])
            assert case["split"] == pair["split"]
            assert case["condition"] == condition
            assert case["prompt"] == case["question"] + "\nAnswer:"
            assert Decimal(case["correct_answer"]) != Decimal(case["lure_answer"])
        assert pair["trap"]["correct_answer"] == pair["clean"]["correct_answer"]
    assert all(len(splits) == 1 for splits in splits_by_group.values())
    assert cohort["summary"]["pairs"] >= 40
    assert cohort["summary"]["semantic_groups"] < cohort["summary"]["pairs"]
    assert all(row["semantic_groups"] >= 1 for row in cohort["summary"]["by_type_and_split"])


def test_repeated_price_template_and_known_cat_race_are_not_fresh_holdouts():
    pairs = build_cohort()["pairs"]
    differences = [p for p in pairs if p["semantic_id"].startswith("hagendorff_crt_difference_")]
    assert len(differences) == 9
    assert len({p["semantic_group"] for p in differences}) == 1
    known = [p for p in pairs if p["known_development"]]
    assert {p["semantic_group"] for p in known} == {"already_dead_cat", "passed_runner_rank"}
    assert {p["split"] for p in known} == {"discovery"}


def test_canonical_pairing_uses_focused_twin_not_original_changed_answer():
    cohort = build_cohort()
    canonical = [p for p in cohort["pairs"] if p["dataset"] == "canonical_traps_v1"]
    assert canonical
    assert all(p["trap"]["source_condition"] == "backgrounded" for p in canonical)
    assert all(p["clean"]["source_condition"] == "focused" for p in canonical)
    excluded = {"monty_forgot", "divide_in_half", "hole_dug_out", "letter_o", "feathers_pound_half"}
    assert not excluded & {
        p["semantic_id"] for p in cohort["pairs"]
    }
