"""Pure prospective CRT-30 anchor proposal using the frozen common model runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SOURCE_PATH = "src/mindscopex_analysis/data/hagendorff_crt.json"
SOURCE_SHA = "3a9fd594ef7e8efccd3211553b1110dcb0ae0d2fed09111b25b96e2842b938c5"
ASSET_PATH = "experiments/assets/targeted_hagendorff_crt30_20261007_v1.json"
DATASET_KEY = "hagendorffcrt30anchor"
FAMILIES = ("crt_difference", "crt_growth", "crt_rate")
MODELS = ("2B", "9B", "27B", "35B-A3B")
ROLE = "development_external_source_behavior_anchor"
RULE = "Within each original source_family, sort original case_id and take first 10."
LIMIT = (
    "Existing published CRT source, prospectively ID-selected within three source families. "
    "Thirty trap-only questions, not thirty independent mechanisms, not same-answer pairs "
    "and not feature-fitting data. Same raw question across four models; native suffix is "
    "added once by the frozen runner. OFF64/ON4096 greedy, one seed and no retry. "
    "All invalid and truncated outputs remain in the denominator. Source units are stripped "
    "from labels without scale conversion; numeric-only scoring is narrower than semantic "
    "correctness. Existing source has been used before, so this is an external-source "
    "development anchor, not an unseen final benchmark. No shared trap feature or causal "
    "steering claim. The generic runner's inherited synthetic wording does not describe "
    "this asset's source origin; this frozen asset and study_question define its scope."
)
NUMBER = r"-?\d+(?:\.\d+)?"
LABEL = re.compile(rf"(?P<currency>\$)?(?P<number>{NUMBER})(?: (?P<unit>days?|hours?|"
                   r"seconds?|minutes?|years?|weeks?))?")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def numeric_label(label):
    """One Decimal in the original dollar/time scale; never convert units."""
    if not isinstance(label, str):
        raise ValueError("Original_single_numeric_label_required")
    matched = LABEL.fullmatch(label)
    if matched is None or (matched["currency"] and matched["unit"]):
        raise ValueError("Original_single_native_unit_numeric_label_required")
    value = Decimal(matched["number"])
    if not value.is_finite():
        raise ValueError("Finite_original_Decimal_required")
    numeric = "0" if value == 0 else format(value.normalize(), "f")
    unit = "USD" if matched["currency"] else matched["unit"]
    return numeric, unit


def build_asset(*, root=ROOT):
    raw = (Path(root) / SOURCE_PATH).read_bytes()
    if digest(raw) != SOURCE_SHA:
        raise ValueError("Frozen_original_CRT150_SHA_mismatch")
    source = json.loads(raw)
    rows = source.get("cases")
    if (source.get("dataset_id") != "hagendorff_crt" or not isinstance(rows, list)
            or len(rows) != 150 or Counter(r.get("family") for r in rows)
            != Counter({f: 50 for f in FAMILIES})
            or len({r.get("case_id") for r in rows}) != 150):
        raise ValueError("Original_150_unique_three_family_inventory_required")
    cases = []
    for family in FAMILIES:
        selected = sorted((r for r in rows if r["family"] == family),
                          key=lambda r: r["case_id"])[:10]
        for rank, original in enumerate(selected, 1):
            correct, unit = numeric_label(original["correct_answer"])
            foil, foil_unit = numeric_label(original["lure_answer"])
            if unit != foil_unit or Decimal(correct) == Decimal(foil):
                raise ValueError("Distinct_same_native_scale_correct_and_foil_required")
            question = original.get("question")
            if not isinstance(question, str) or not question or question != question.strip():
                raise ValueError("Exact_original_question_required")
            cases.append({
                "case_id": original["case_id"],
                "source_case_id": original["case_id"],
                "source_family": family,
                "source_selection_rank": rank,
                "pair_id": "unpaired_external_" + original["case_id"],
                "template_id": family,
                "semantic_group": family,
                "family": "relation",
                "primary_type": "relation",
                "condition": "trap",
                "split": "development",
                "source_split": "development",
                "evaluation_role": ROLE,
                "question": question,
                "prompt": question,
                "source_question": question,
                "correct_answer": correct,
                "lure_answer": foil,
                "source_correct_answer": original["correct_answer"],
                "source_lure_answer": original["lure_answer"],
                "native_answer_unit": unit,
                "native_scale_conversion_applied": False,
                "same_answer_clean_available": False,
                "pair_structure": "trap_only_unpaired",
                "feature_selection_allowed": False,
                "current_behavior_validated": False,
                "source_note": original.get("note"),
                "provenance": {"source_path": SOURCE_PATH, "source_sha256": SOURCE_SHA,
                               "source_dataset_id": source["dataset_id"]},
            })
    return {
        "dataset_id": "targeted_hagendorff_crt30_20261007_v1",
        "schema_version": 1,
        "evaluation_role": ROLE,
        "source_origin": "existing_published_CRT_source",
        "source_dataset_id": source["dataset_id"],
        "source_path": SOURCE_PATH,
        "source_sha256": SOURCE_SHA,
        "publication_provenance": source["source"],
        "selection_rule": RULE,
        "selection_used_behavior_results": False,
        "source_family_counts": {f: 10 for f in FAMILIES},
        "n_cases": 30,
        "n_same_answer_pairs": 0,
        "semantic_lineage_count": 3,
        "condition_counts": {"trap": 30},
        "original_controls_included": False,
        "control_exclusion_reason": (
            "Original controls change answers; growth controls do not consistently "
            "state the growth law. They are not same-answer clean twins."
        ),
        "feature_selection_allowed": False,
        "independent_final_test": False,
        "public_source_previously_used": True,
        "interpretation_limit": LIMIT,
        "cases": cases,
    }


def validate_asset(asset, *, root=ROOT):
    if encoded(asset) != encoded(build_asset(root=root)):
        raise ValueError("Frozen_prospective_asset_or_original_metadata_mismatch")
    return True


def build_inputs(*, root=ROOT):
    """Return one frozen asset and four config proposals; never write or queue."""
    root = Path(root)
    asset = build_asset(root=root)
    raw = encoded(asset)
    if not (root / ASSET_PATH).is_file() or (root / ASSET_PATH).read_bytes() != raw:
        raise ValueError("Frozen_asset_must_exist_exactly_before_common_builder")
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    files, jobs = common.build_inputs(ASSET_PATH, dataset_key=DATASET_KEY,
                                     model_keys=MODELS, root=root)
    if len(jobs) != 4 or any(j["expected_generations"] != 60 for j in jobs):
        raise ValueError("Four_models_one_30_question_OFF_ON_matrix_required")
    for entry in jobs:
        entry.update(study_question=LIMIT, evaluation_role=ROLE,
                     original_source_sha256=SOURCE_SHA, source_family_count=3,
                     expected_same_answer_pairs=0, feature_selection_allowed=False,
                     independent_final_test=False, selection_used_behavior_results=False)
    return {ASSET_PATH: raw, **files}, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-asset", action="store_true")
    args = parser.parse_args()
    if args.emit_asset:
        print(encoded(build_asset()).decode(), end="")
        return
    files, jobs = build_inputs()
    print(json.dumps({"applied": False, "new_jobs": jobs, "model_calls": 0,
                      "file_writes": 0, "cases": 30, "source_families": 3,
                      "actual_planned_generations": 240,
                      "proposed_files": {p: {"bytes": len(raw), "sha256": digest(raw)}
                                         for p, raw in files.items()}}, allow_nan=False))


if __name__ == "__main__":
    main()
