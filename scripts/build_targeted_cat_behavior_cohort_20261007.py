"""Derive approved cat12 + arithmetic6 behavior inputs, preserving prompt bytes."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_multimodel_behavior_v2 as behavior  # noqa: E402

SOURCE_PATH = "experiments/assets/greedy_20261007_cat_bank_generalization_cases_v2.json"
SOURCE_SHA = "f595c5d043978c56aa38317c3f1d14ee284801937e0a4626e1816ff181f2477c"
ASSET_PATH = "experiments/assets/targeted_cat_behavior_20261007_v2.json"


def asset_bytes(root=ROOT):
    raw = (Path(root) / SOURCE_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Approved_cat_case_source_SHA_changed")
    source = json.loads(raw)
    original = source["cases"]
    if len(original) != 21:
        raise ValueError("Exact_original_21_case_source_inventory_required")
    new = [
        case
        for case in original
        if case["report_scope"] in ("cat_variants", "new_premise_families")
    ]
    controls = [case for case in original if case["condition"] == "numeric_control"]
    if len(new) != 12 or len(controls) != 6:
        raise ValueError("Exactly_new12_and_all_numeric6_required")
    rows = []
    for case in new + controls:
        prompt = case["prompt"]
        control = case["condition"] == "numeric_control"
        suffix = "\nAnswer:" if control else behavior.SUFFIX
        if not prompt.endswith(suffix) or prompt.count(suffix) != 1:
            raise ValueError("Original_prompt_single_runtime_suffix_required")
        primary = case.get("primary_type", "numeric_control" if control else None)
        if primary != ("numeric_control" if control else "premise"):
            raise ValueError("Original_semantic_type_must_not_be_relabelled")
        row = {
            **case,
            "original_target_question": case.get("question"),
            "question": prompt[: -len(suffix)],
            "prompt": prompt,
            "case_runtime_suffix": suffix,
            "primary_type": primary,
            "template_id": case["semantic_group"],
            "pair_id": case.get("pair_id", case["case_id"]),
            "split": "safety_only" if control else "fixed_bank_transfer_development",
            "evaluation_role": "posthoc_development_cat_generalization_behavior_only",
            "original_source_case_index": original.index(case),
            "independent_final_test": False,
            "hypothesized_foil_validated": False,
        }
        assert row["question"] + suffix == prompt
        rows.append(row)
    assert Counter(r["condition"] for r in rows) == {
        "trap": 4,
        "clean": 4,
        "changed_premise": 4,
        "numeric_control": 6,
    }
    asset = {
        "schema_version": 1,
        "dataset_id": "targeted_cat_behavior_20261007_v2",
        "n_cases": 18,
        "n_same_answer_pairs": 4,
        "n_changed_premise_controls": 4,
        "n_numeric_controls": 6,
        "n_declared_context_families": 3,
        "behavior_validation_status": "not_run",
        "source_case_asset": SOURCE_PATH,
        "source_case_asset_sha256": SOURCE_SHA,
        "source_intervention_protocol_reused": False,
        "source_delta_or_feature_bank_loaded": False,
        "baseline_behavior_independent_of_CPU_encoder_calibration": True,
        "cases": rows,
        "interpretation_limit": (
            "Approved source case bodies only. This OFF/ON behavior protocol does not "
            "use the separate SAE intervention protocol, calibration vectors, banks or "
            "encoder arithmetic. Twelve newly written cases comprise four trap/clean/"
            "changed-premise triples, not twelve independent families. Six numeric controls "
            "include the source_bridge arithmetic50; only the three original cat source "
            "anchors are omitted. Parameter variants remain one already-dead-cat family."
        ),
    }
    normalized = behavior.cases_from_asset(asset)
    assert [r["prompt"] for r in normalized] == [r["prompt"] for r in new + controls]
    return (
        json.dumps(asset, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


if __name__ == "__main__":
    raw = asset_bytes()
    print(
        json.dumps(
            {
                "applied": False,
                "path": ASSET_PATH,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "unique_inputs": 18,
                "model_generations": 36,
                "all_four_model_generations": 144,
            }
        )
    )
