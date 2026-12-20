"""Descriptive statistics of frozen IDs in genuine signed retained TopK records.

No encoder projection, feature selection, steering or semantic-label fitting.
Absent features have sparse coefficient zero, not an invented preactivation.
"""

from __future__ import annotations

import math
from collections import defaultdict


def retained_selected(record, feature_ids):
    indices, values = record.get("indices"), record.get("values")
    if (
        type(indices) is not list
        or type(values) is not list
        or len(indices) != 50
        or len(values) != 50
        or len(set(indices)) != 50
        or any(type(fid) is not int or fid < 0 for fid in indices)
        or any(type(value) not in (float, int) or not math.isfinite(value) for value in values)
        or len(feature_ids) != len(set(feature_ids))
        or any(type(fid) is not int or fid < 0 for fid in feature_ids)
    ):
        raise ValueError("Genuine_finite_signed_TopK50_and_fixed_unique_IDs_required")
    if any(values[i] < values[i + 1] for i in range(49)):
        raise ValueError("Descending_signed_TopK50_order_required")
    if any(values[i] == values[i + 1] and indices[i] > indices[i + 1] for i in range(49)):
        raise ValueError("Stable_tie_feature_ID_order_required")
    mapping = {fid: (rank + 1, value) for rank, (fid, value) in enumerate(zip(indices, values))}
    return [
        {
            "feature_id": fid,
            "retained": fid in mapping,
            "rank_in_retained_signed_TopK50": mapping[fid][0] if fid in mapping else None,
            "signed_retained_activation": mapping[fid][1] if fid in mapping else None,
            "sparse_coefficient": mapping[fid][1] if fid in mapping else 0.0,
            "positive_retained": fid in mapping and mapping[fid][1] > 0,
            "negative_retained": fid in mapping and mapping[fid][1] < 0,
            "zero_retained": fid in mapping and mapping[fid][1] == 0,
            "preactivation_when_not_retained_known": False,
        }
        for fid in feature_ids
    ]


def mean(values):
    return math.fsum(values) / len(values) if values else None


def strata(rows):
    """All/axis strata, keeping DISC/held/CF and answer values visible."""
    groups = defaultdict(list)
    axes = (
        "primary_type",
        "condition",
        "split",
        "correct_answer",
        "semantic_group",
        "source_OFF_answer_label",
        "selection_fit_input",
    )
    for row in rows:
        groups["all", "all"].append(row)
        for axis in axes:
            groups[axis, str(row[axis])].append(row)
        groups[
            "type_condition_split",
            "|".join(str(row[k]) for k in ("primary_type", "condition", "split")),
        ].append(row)
    return groups


def summarize_selected(feature_rows, case_rows, *, layer, bank):
    fields = []
    by_id = defaultdict(list)
    for row in feature_rows:
        by_id[row["feature_id"]].append(row)
    for fid in bank["feature_ids"]:
        for (axis, value), own in sorted(strata(by_id[fid]).items()):
            n = len(own)
            positive = [r["sparse_coefficient"] for r in own if r["positive_retained"]]
            fields.append(
                {
                    "layer_zero_based": layer,
                    "bank_id": bank["bank_id"],
                    "feature_id": fid,
                    "axis": axis,
                    "stratum": value,
                    "n_unique_inputs": n,
                    "retained_inputs": sum(r["retained"] for r in own),
                    "positive_retained_inputs": len(positive),
                    "negative_retained_inputs": sum(r["negative_retained"] for r in own),
                    "zero_retained_inputs": sum(r["zero_retained"] for r in own),
                    "positive_retained_fraction": len(positive) / n,
                    "mean_sparse_signed_coefficient_all_inputs": mean(
                        [r["sparse_coefficient"] for r in own]
                    ),
                    "mean_positive_coefficient_all_inputs": math.fsum(positive) / n,
                    "mean_positive_coefficient_when_positive": mean(positive),
                    "maximum_positive_coefficient": max(positive, default=0.0),
                    "posthoc_descriptive_not_independent_hypothesis_test": True,
                }
            )
    bank_fields = []
    for (axis, value), own in sorted(strata(case_rows).items()):
        bank_fields.append(
            {
                "layer_zero_based": layer,
                "bank_id": bank["bank_id"],
                "axis": axis,
                "stratum": value,
                "n_unique_inputs": len(own),
                "mean_selected_positive_retained_count": mean(
                    [r["selected_positive_retained_count"] for r in own]
                ),
                "mean_selected_retained_count": mean([r["selected_retained_count"] for r in own]),
                "mean_selected_positive_coefficient_sum": mean(
                    [r["selected_positive_coefficient_sum"] for r in own]
                ),
                "inputs_with_any_selected_positive": sum(
                    r["selected_positive_retained_count"] > 0 for r in own
                ),
                "posthoc_descriptive_not_causal_evidence": True,
            }
        )
    return fields, bank_fields


def contexts(feature_rows, *, limit=5):
    """Context ranking describes fixed features; never chooses new feature IDs."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Positive_context_limit_required")
    by_id = defaultdict(list)
    for row in feature_rows:
        if row["positive_retained"]:
            by_id[row["feature_id"]].append(row)
    result = []
    for fid, own in sorted(by_id.items()):
        ordered = sorted(own, key=lambda row: (-row["sparse_coefficient"], row["case_id"]))
        for scope, candidates in (
            ("all_including_selection_examples", ordered),
            (
                "outside_original_selection_pair",
                [r for r in ordered if not r["selection_fit_input"]],
            ),
        ):
            for rank, row in enumerate(candidates[:limit], 1):
                result.append(
                    {
                        **row,
                        "context_rank": rank,
                        "context_scope": scope,
                        "feature_id": fid,
                        "semantic_annotation": None,
                        "feature_semantics_validated": False,
                        "held_or_CF_context_not_used_to_reselect_features": True,
                    }
                )
    return result


def selectivity(feature_rows, *, fitted_type, feature_ids, layer, bank_id):
    rows = []
    for fid in feature_ids:
        own = [r for r in feature_rows if r["feature_id"] == fid]
        target = [r for r in own if r["primary_type"] == fitted_type]
        other = [r for r in own if r["primary_type"] != fitted_type]
        target_rate = sum(r["positive_retained"] for r in target) / len(target) if target else None
        other_rate = sum(r["positive_retained"] for r in other) / len(other) if other else None
        clean = [r for r in own if r["condition"] == "clean"]
        trap = [r for r in own if r["condition"] == "trap"]
        normal = [
            r
            for r in own
            if r["primary_type"] == "numeric_control" or r["condition"] == "numeric_control"
        ]
        rows.append(
            {
                "layer_zero_based": layer,
                "bank_id": bank_id,
                "feature_id": fid,
                "fitted_type": fitted_type,
                "fitted_type_n": len(target),
                "other_types_n": len(other),
                "fitted_type_positive_retained_fraction": target_rate,
                "other_types_positive_retained_fraction": other_rate,
                "fitted_minus_other_positive_fraction": target_rate - other_rate
                if target_rate is not None and other_rate is not None
                else None,
                "trap_positive_retained_fraction": sum(r["positive_retained"] for r in trap)
                / len(trap)
                if trap
                else None,
                "clean_positive_retained_fraction": sum(r["positive_retained"] for r in clean)
                / len(clean)
                if clean
                else None,
                "general_arithmetic_control_inputs": len(normal),
                "general_arithmetic_preservation_tested": False,
                "clean_is_not_general_arithmetic_control": True,
                "global_intuition_feature_claim": False,
            }
        )
    return rows
