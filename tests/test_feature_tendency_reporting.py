from __future__ import annotations

import copy

import pytest

from mindscopex_analysis import feature_tendency_reporting as stats


def encoding():
    return {"indices": list(range(50)), "values": [float(24 - fid) for fid in range(50)]}


def metadata(**extra):
    return {
        "case_id": "trap",
        "primary_type": "premise",
        "condition": "trap",
        "split": "discovery",
        "correct_answer": "7",
        "semantic_group": "transport",
        "source_OFF_answer_label": "other",
        "selection_fit_input": True,
        **extra,
    }


def test_absent_is_zero_sparse_coefficient_not_preactivation_or_retained_zero():
    positive, zero, negative, absent = stats.retained_selected(encoding(), [0, 24, 49, 77])
    assert positive["positive_retained"] is True
    assert positive["rank_in_retained_signed_TopK50"] == 1
    assert zero["zero_retained"] is True
    assert zero["signed_retained_activation"] == 0.0
    assert negative["negative_retained"] is True
    assert negative["signed_retained_activation"] == -25.0
    assert absent["retained"] is False
    assert absent["signed_retained_activation"] is None
    assert absent["rank_in_retained_signed_TopK50"] is None
    assert absent["sparse_coefficient"] == 0.0
    assert absent["zero_retained"] is False
    assert absent["preactivation_when_not_retained_known"] is False


@pytest.mark.parametrize("kind", ["49", "duplicate", "unordered", "nonfinite", "unstable_tie"])
def test_invalid_or_projection_like_non_topk_records_rejected(kind):
    record = encoding()
    if kind == "49":
        record["indices"].pop()
        record["values"].pop()
    elif kind == "duplicate":
        record["indices"][0] = 1
    elif kind == "unordered":
        record["values"][0] = -100.0
    elif kind == "nonfinite":
        record["values"][0] = float("nan")
    else:
        record["values"][0] = record["values"][1]
        record["indices"][0], record["indices"][1] = 1, 0
    with pytest.raises(ValueError):
        stats.retained_selected(record, [0])


def test_signed_positive_stats_preserve_input_denominator_and_split():
    retained = stats.retained_selected(encoding(), [0, 49, 77])
    feature_rows = [{**metadata(), **r} for r in retained]
    case_rows = [
        {
            **metadata(),
            "selected_positive_retained_count": 1,
            "selected_retained_count": 2,
            "selected_positive_coefficient_sum": 24.0,
        }
    ]
    features, bank = stats.summarize_selected(
        feature_rows, case_rows, layer=55, bank={"feature_ids": [0, 49, 77], "bank_id": "fixed"}
    )
    absent = next(r for r in features if r["feature_id"] == 77 and r["axis"] == "all")
    assert absent["n_unique_inputs"] == 1
    assert absent["positive_retained_inputs"] == 0
    assert absent["mean_positive_coefficient_when_positive"] is None
    negative = next(r for r in features if r["feature_id"] == 49 and r["axis"] == "all")
    assert negative["mean_sparse_signed_coefficient_all_inputs"] == -25.0
    assert any(r["axis"] == "split" and r["stratum"] == "discovery" for r in features)
    assert next(r for r in bank if r["axis"] == "all")["mean_selected_retained_count"] == 2


def test_top_contexts_label_fit_and_held_without_reselecting_feature_ids():
    selected = stats.retained_selected(encoding(), [0])[0]
    rows = [
        {**metadata(), **selected},
        {
            **metadata(
                case_id="held", split="internal_heldout_development", selection_fit_input=False
            ),
            **selected,
            "sparse_coefficient": 25.0,
        },
        {
            **metadata(
                case_id="cf",
                condition="counterfactual_1",
                split="safety_only",
                selection_fit_input=False,
            ),
            **selected,
            "sparse_coefficient": 23.0,
        },
    ]
    before = copy.deepcopy(rows)
    contexts = stats.contexts(rows, limit=1)
    assert {r["feature_id"] for r in contexts} == {0}
    assert all(r["case_id"] == "held" for r in contexts)
    assert all(r["feature_semantics_validated"] is False for r in contexts)
    assert all(r["semantic_annotation"] is None for r in contexts)
    assert rows == before


def test_normal_absent_is_not_invented_from_clean_and_types_do_not_pool():
    positive = stats.retained_selected(encoding(), [0])[0]
    absent = stats.retained_selected(encoding(), [77])[0]
    absent["feature_id"] = 0
    rows = [
        {**metadata(), **positive},
        {**metadata(case_id="clean", condition="clean", primary_type="relation"), **absent},
    ]
    result = stats.selectivity(
        rows, fitted_type="premise", feature_ids=[0], layer=47, bank_id="fixed"
    )
    assert result[0]["fitted_type_n"] == 1
    assert result[0]["other_types_n"] == 1
    assert result[0]["fitted_minus_other_positive_fraction"] == 1.0
    assert result[0]["general_arithmetic_control_inputs"] == 0
    assert result[0]["general_arithmetic_preservation_tested"] is False
    assert result[0]["clean_is_not_general_arithmetic_control"] is True
