from __future__ import annotations

import copy

import pytest

from scripts import analyze_targeted_feature_tendencies_20261007 as analysis


def frozen_bundle():
    return {
        "layer_zero_based": 47,
        "bundle_id": "own47",
        "fit_case_ids": ["fit"],
        "selection": {
            "banks": [
                {
                    "bank_id": "L47_premise_B_OTHER_n24",
                    "requested_widths": [24],
                    "feature_ids": list(range(24)),
                    "actual_width": 24,
                    "scope": "family_exploratory_candidate",
                    "all_eligible_families": 1,
                    "gate": "B_OTHER",
                    "layer_zero_based": 47,
                    "feature_IDs_copied_from_other_layer": False,
                    "primary_type": "premise",
                }
            ]
        },
    }


def test_fixed_bank_guard_does_not_rank_or_pad():
    bundle = frozen_bundle()
    before = copy.deepcopy(bundle)
    assert analysis.selected_bank(bundle)["feature_ids"] == list(range(24))
    assert bundle == before
    bundle["selection"]["banks"][0]["actual_width"] = 23
    with pytest.raises(ValueError, match="Frozen_24"):
        analysis.selected_bank(bundle)


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer_zero_based", 55),
        ("feature_IDs_copied_from_other_layer", True),
        ("gate", "A_designated_foil"),
        ("all_eligible_families", 2),
    ],
)
def test_no_namespace_regime_or_scope_mixing(field, value):
    bundle = frozen_bundle()
    bundle["selection"]["banks"][0][field] = value
    with pytest.raises(ValueError, match="Frozen_24"):
        analysis.selected_bank(bundle)


def test_describe_layer_uses_retained_sparse_values_not_selected_encoder_projection():
    bundle = frozen_bundle()
    cases = {
        cid: {
            "case_id": cid,
            "primary_type": "premise",
            "condition": "trap",
            "split": "discovery",
            "pair_id": "transport",
            "semantic_group": "transport",
            "correct_answer": "7",
            "lure_answer": "3",
            "prompt": "Original problem " + cid,
        }
        for cid in ("fit", "outside")
    }
    rows = {
        cid: {
            "answer": "10",
            "answer_label": "other",
            "raw_text": "10",
            "generated_token_ids": [10],
        }
        for cid in cases
    }
    encodings = {
        cid: {
            "indices": list(range(50)),
            "values": [float(49 - i) for i in range(50)],
            "h0_sha256": "h0_" + cid,
            "indices_sha256": "ids",
            "values_sha256": "vals",
        }
        for cid in cases
    }
    result = analysis.describe_layer(bundle, encodings, cases, rows)
    assert result["case_bank_rows"][0]["selected_positive_retained_count"] == 24
    assert result["normal_arithmetic_inputs"] == 0
    assert result["feature_semantics_validated"] is False
    contexts = result["top_context_examples"]
    assert any(r["selection_fit_input"] for r in contexts)
    assert all(
        not r["selection_fit_input"]
        for r in contexts
        if r["context_scope"] == "outside_original_selection_pair"
    )


def test_dedicated_paths_and_complete_only_export(tmp_path):
    with pytest.raises(ValueError, match="Dedicated_tendency"):
        analysis.checked_output(tmp_path / "unrelated", prefix=analysis.OUT, root=tmp_path)
    with pytest.raises(ValueError, match="Only_complete"):
        analysis.write_outputs(
            {"status": "fit_only_timing"}, analysis.RAW, analysis.OUT, root=tmp_path
        )


def test_bounded_threads_and_required_existing_checkpoints_are_checked_before_loading():
    with pytest.raises(ValueError, match="thread_count"):
        analysis.analyze("unused", {}, threads=64)
    with pytest.raises(ValueError, match="Three_explicit"):
        analysis.analyze("unused", {47: "file"}, threads=4)
