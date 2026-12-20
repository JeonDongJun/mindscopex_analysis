"""Eight fixed normal additions: first-decimal-digit4/5 posthoc safety controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
ASSET_PATH = "experiments/assets/targeted_numeral45_control_20261007_v1.json"
SCRIPT_PATH = "scripts/build_targeted_numeral45_control_20261007.py"
DATASET_KEY = "numeral45control8"
MODELS = ("2B", "9B", "27B", "35B-A3B")
ROLE = "posthoc_normal_addition_first_decimal_digit4_vs5_safety_diagnostic"
LINEAGE = "ordinary_integer_addition"
SETTINGS = ((2, 2, 3), (20, 20, 30), (18, 23, 33), (24, 25, 35))
EXPECTED_GOLDS = (("4", "5"), ("40", "50"), ("41", "51"), ("49", "59"))
LIMIT = (
    "Eight ordinary additions, four fixed operand settings at answer-first-decimal-digit4/5. "
    "Posthoc safety controls motivated by an existing warranty-source wrong4-to7 rescue "
    "and a later correct4-to6 harm; they are not traps, clean repairs, CRT pairs, four "
    "reasoning-lure types, independent mechanisms or an external benchmark. Changing "
    "the second operand changes both arithmetic value and answer first digit; no "
    "digit-only causal contrast is claimed. Answer first decimal digit is metadata, "
    "not a claimed actual token ID: native generated IDs must be checked later. "
    "All eight inputs use the same single wording, on all four models with native "
    "greedy OFF64/ON4096. Normal correctness is not assumed; wrong/invalid/truncated "
    "results remain. No answer, procedure, oracle, hypothesis or metadata is sent "
    "in the prompt. No feature, layer, strength or input fitting/selection authority "
    "is granted. A later fixed original L63K8 alpha1.25 safety test must use actual "
    "27B FULL OFF h0/head/native model continuity for all eight; no old math6 "
    "scope or original source is modified. No general intuition-feature claim."
)


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def reference(left, right):
    """Exact native integer sum plus independent digit/carry reconstruction."""
    if any(type(value) is not int or value <= 0 for value in (left, right)):
        raise ValueError("Strict_positive_integer_operands_required")
    answer = str(left + right)
    first, second = str(left), str(right)
    width = max(len(first), len(second))
    first, second = first.zfill(width), second.zfill(width)
    carry, digits = 0, []
    for a, b in zip(reversed(first), reversed(second), strict=True):
        carry, digit = divmod(int(a) + int(b) + carry, 10)
        digits.append(str(digit))
    if carry:
        digits.append(str(carry))
    independent = "".join(reversed(digits))
    if answer != independent:
        raise ValueError("Integer_sum_and_independent_digit_carry_oracle_disagree")
    return {
        "answer": answer,
        "algorithm": "exact_Python_integer_addition",
        "independent_algorithm": "decimal_column_addition_with_carry",
        "independent_answer": independent,
        "operands": [left, right],
        "gold_verified_not_model_behavior": True,
    }


def build_asset():
    cases, groups = [], []
    for index, ((left, four_right, five_right), expected) in enumerate(
        zip(SETTINGS, EXPECTED_GOLDS, strict=True), 1
    ):
        group = f"normal_addition_digit45_g{index:02}"
        ids = []
        for position, (right, digit) in enumerate(((four_right, "4"), (five_right, "5"))):
            oracle = reference(left, right)
            if oracle["answer"] != expected[position] or oracle["answer"][0] != digit:
                raise ValueError("Prespecified_eight_literal_additions_and_golds_required")
            question = f"What is {left} + {right}?"
            cid = group + "__digit" + digit
            ids.append(cid)
            cases.append(
                {
                    "case_id": cid,
                    "pair_id": group,
                    "template_id": "ordinary_addition_control",
                    "semantic_group": LINEAGE,
                    "semantic_lineage_group": LINEAGE,
                    "source_family": LINEAGE,
                    "family": "relation",
                    "primary_type": "relation",
                    "condition": "control",
                    "split": "control",
                    "source_split": "safety_only",
                    "source_origin": "posthoc_answer_numeral_safety_control",
                    "evaluation_role": ROLE,
                    "question": question,
                    "prompt": question,
                    "correct_answer": oracle["answer"],
                    "lure_answer": expected[1 - position],
                    "lure_answer_semantics": "schema_only_paired_numeric_alternative_not_a_lure",
                    "hypothesized_foil_observed": False,
                    "facts": {
                        "left_operand": left,
                        "right_operand": right,
                        "operation": "addition",
                    },
                    "question_target": "sum",
                    "control_pair_group": group,
                    "expected_first_decimal_digit": digit,
                    "actual_first_output_token_id": None,
                    "answer_first_digit_is_actual_token_ID_claimed": False,
                    "normal_control_not_reasoning_lure": True,
                    "is_trap_clean_pair": False,
                    "answer_value_and_operand_change_confounded_with_first_digit": True,
                    "mathematical_reference": oracle,
                    "behavior_validated": False,
                    "feature_selection_allowed": False,
                    "feature_fit_allowed": False,
                    "independent_final_test": False,
                }
            )
        groups.append(
            {
                "control_pair_group": group,
                "case_ids": ids,
                "same_left_operand": True,
                "different_right_operand": True,
                "is_trap_clean_pair": False,
                "feature_fit_allowed": False,
            }
        )
    return {
        "schema_version": 1,
        "dataset_id": "targeted_numeral45_control_20261007_v1",
        "cases": cases,
        "n_cases": 8,
        "control_groups": groups,
        "n_control_pair_groups": 4,
        "semantic_lineage_count": 1,
        "family": "relation",
        "primary_type": "relation",
        "evaluation_role": ROLE,
        "interpretation_limit": LIMIT,
        "condition_counts": {"control": 8},
        "expected_first_decimal_digit_counts": {"4": 4, "5": 4},
        "normal_control_not_reasoning_lure": True,
        "feature_selection_allowed": False,
        "feature_fit_allowed": False,
        "independent_final_test": False,
        "behavior_validated": False,
        "all_eight_without_outcome_selection": True,
        "model_prompt_contains_solution_or_metadata": False,
        "inherited_primary_type_is_schema_only_not_type_fit_authority": True,
        "future_fixed_intervention_plan": {
            "authority_granted_before_actual27_FULL": False,
            "layer_zero_based": 63,
            "fixed_width": 8,
            "alpha": 1.25,
            "native_timing": "first_prefill_last_prompt_token_only",
            "scope": "normal_arithmetic_numeral_safety_all8_not_DISC_or_HELD_fit",
            "planned_conditions_if_actual_source_eligible": 48,
            "arms": ["baseline", "identity", "fixed_K8", "RD_19101", "RD_19102", "RD_19103"],
            "all_eight_without_wrong_or_ON_correct_selection": True,
            "source_bank_reselected": False,
            "original_math6_scope_changed": False,
        },
    }


def validate_asset(asset):
    if encoded(asset) != encoded(build_asset()):
        raise ValueError(
            "Exact_all8_prespecified_normal_additions_golds_and_control_metadata_required"
        )
    return True


def build_inputs(*, root=ROOT):
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    root = Path(root)
    raw = encoded(build_asset())
    if not (root / ASSET_PATH).is_file() or (root / ASSET_PATH).read_bytes() != raw:
        raise ValueError("Reviewed_frozen_control8_asset_required_before_proposal")
    files, jobs = common.build_inputs(
        ASSET_PATH, dataset_key=DATASET_KEY, model_keys=MODELS, root=root
    )
    if len(jobs) != 4 or any(job["expected_generations"] != 16 for job in jobs):
        raise ValueError("Four_models_identical8_OFF64_ON4096_normal_control_matrix_required")
    for job in jobs:
        job.update(
            evaluation_role=ROLE,
            study_question=LIMIT,
            source_family_count=1,
            normal_control_not_reasoning_lure=True,
            feature_selection_allowed=False,
            feature_fit_allowed=False,
            behavior_asset_sha256=digest(raw),
            builder_source_sha256=digest((root / SCRIPT_PATH).read_bytes()),
            expected_control_groups=4,
            independent_final_test=False,
            min_remaining_seconds=900,
        )
    return {ASSET_PATH: raw, **files}, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-asset", action="store_true")
    args = parser.parse_args()
    if args.emit_asset:
        print(encoded(build_asset()).decode(), end="")
        return
    files, jobs = build_inputs()
    print(
        json.dumps(
            {
                "new_jobs": jobs,
                "planned_actual_generations": 64,
                "proposed_files": {
                    path: {"sha256": digest(raw), "bytes": len(raw)} for path, raw in files.items()
                },
                "GPU_calls": 0,
                "queue_writes": 0,
                "file_writes": 0,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
