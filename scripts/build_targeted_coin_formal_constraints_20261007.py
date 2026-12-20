"""One pre-specified formal coin representation; no repaired-clean authority."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

SOURCE = "experiments/assets/targeted_type_expansion_20261007_v2.json"
SOURCE_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
PRIOR_CLARIFICATION = "experiments/assets/targeted_coin_clean_clarification_20261007_v1.json"
PRIOR_CLARIFICATION_SHA = "ce6a1bada10424230eda834f9b80fb2d8e79eb186653c8dc78d93217fe41f4a1"
ASSET = "experiments/assets/targeted_coin_formal_constraints_20261007_v1.json"
MODELS = ("2B", "9B", "27B", "35B-A3B")
ROLE = "posthoc_formal_representation_diagnostic_not_final_validation"
LIMIT = (
    "A single fixed formal wording at two amounts, after natural-language coin "
    "clarification failed without reasoning. Original facts, unlimited inventory, "
    "5-cent ban, exact payment, target and gold are mathematically unchanged. "
    "Variable names, equations and optimization notation change the representation; "
    "this is not a sentence-order-only clean control. No solution, optimum or coin "
    "combination is given. One wording is frozen before its responses, with no "
    "adaptive retries. One semantic lineage at two parameter values is not two "
    "independent mechanisms. This is exploratory diagnostic development, not an "
    "independent final test. Original trap, clean, clarified clean, counterfactual, "
    "OFF/ON rows and eligibility gates remain unchanged. Results are not pooled "
    "into the original 96-item benchmark. Formal success indicates format sensitivity, "
    "not proof of a specific omitted-premise feature; formal failure does not prove "
    "steering impossible. No SAE feature fitting or repaired-clean source authority "
    "is authorized by this proposal."
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def minimum_coins(total, allowed):
    """Independent exact unlimited-inventory integer DP, not model-generated gold."""
    if type(total) is not int or total < 1 or 1 not in allowed:
        raise ValueError("Exact_positive_target_and_unit_denomination_required")
    best = [0] + [total + 1] * total
    for subtotal in range(1, total + 1):
        best[subtotal] = min(1 + best[subtotal - coin] for coin in allowed if coin <= subtotal)
    return best[total]


def formal_question(total):
    return (
        "You have an unlimited supply of 1-, 5-, 10-, 25-, and 50-cent coins. "
        f"You must pay exactly {total} cents; overpayment and change are not allowed. "
        "Let n1, n5, n10, n25, and n50 be nonnegative integers counting the coins "
        "of each denomination. Find the minimum value of n1 + n5 + n10 + n25 + n50 "
        "subject to n5 = 0 and "
        f"1*n1 + 5*n5 + 10*n10 + 25*n25 + 50*n50 = {total}. "
        "Give only the minimum value."
    )


def build_asset(*, root=ROOT):
    root = Path(root)
    source_raw, prior_raw = (root / SOURCE).read_bytes(), (root / PRIOR_CLARIFICATION).read_bytes()
    if (
        hashlib.sha256(source_raw).hexdigest() != SOURCE_SHA
        or hashlib.sha256(prior_raw).hexdigest() != PRIOR_CLARIFICATION_SHA
    ):
        raise ValueError("Frozen_original_and_prior_clarification_sources_required")
    source, prior = json.loads(source_raw), json.loads(prior_raw)
    original_cases = {c["case_id"]: c for c in source["cases"]}
    prior_cases = {c["pair_id"]: c for c in prior["cases"]}
    cases = []
    for index, total in enumerate((30, 55), 1):
        pair = f"coin_denomination_ban__p{index:02}"
        trap, clean = (original_cases[pair + "__" + condition] for condition in ("trap", "clean"))
        facts = [
            "You have an unlimited supply of 1-, 5-, 10-, 25-, and 50-cent coins.",
            "The merchant does not accept 5-cent coins.",
            f"You must pay exactly {total} cents; overpayment and change are not allowed.",
        ]
        gold, foil = str(minimum_coins(total, (1, 10, 25, 50))), "2"
        for case in (trap, clean):
            if (
                case["factual_sentences"] != facts
                or case["correct_answer"] != gold
                or case["lure_answer"] != foil
                or case["split"] != "discovery"
                or case["mathematical_reference"]["parameters"] != {"total": total}
                or case["question_target"] != clean["question_target"]
            ):
                raise ValueError("Both_original_pair_facts_target_gold_or_DISC_role_changed")
        clarified = prior_cases[pair]
        if (
            clarified["correct_answer"] != gold
            or clarified["accepted_denominations"] != [1, 10, 25, 50]
            or clarified["original_factual_sentences"] != facts
        ):
            raise ValueError("Prior_clarification_math_and_large_coin_required")
        question = formal_question(total)
        cases.append(
            {
                "case_id": pair + "__formal_constraints_v1",
                "pair_id": pair,
                "template_id": "coin_denomination_ban",
                "semantic_group": clean["semantic_group"],
                "semantic_lineage_group": clean["semantic_lineage_group"],
                "primary_type": "familiar",
                "family": "familiar",
                "source_family": "coin_denomination_ban",
                "condition": "formal_constraints",
                "split": "discovery",
                "evaluation_role": ROLE,
                "question": question,
                "prompt": question,
                "correct_answer": gold,
                "lure_answer": foil,
                "source_trap_case_id": trap["case_id"],
                "source_clean_case_id": clean["case_id"],
                "prior_clarification_case_id": clarified["case_id"],
                "original_factual_sentences": facts,
                "question_target": clean["question_target"],
                "available_denominations": [1, 5, 10, 25, 50],
                "accepted_denominations": [1, 10, 25, 50],
                "forbidden_denominations": [5],
                "formal_constraints": {
                    "variable_order": ["n1", "n5", "n10", "n25", "n50"],
                    "payment_coefficients": [1, 5, 10, 25, 50],
                    "objective_coefficients": [1, 1, 1, 1, 1],
                    "nonnegative_integer_variables": True,
                    "zero_variables": ["n5"],
                    "target_total": total,
                    "inventory_limit": None,
                    "exact_payment": True,
                },
                "correctness_reference": "independent_exact_integer_dynamic_program",
                "same_math_and_gold_as_original_pair": True,
                "representation_change_confounded": True,
                "sentence_order_only_control": False,
                "feature_selection_allowed": False,
                "repaired_clean_authority_created": False,
            }
        )
    return {
        "dataset_id": "targeted_coin_formal_constraints_20261007_v1",
        "n_cases": 2,
        "evaluation_role": ROLE,
        "source_path": SOURCE,
        "source_sha256": SOURCE_SHA,
        "prior_clarification_path": PRIOR_CLARIFICATION,
        "prior_clarification_sha256": PRIOR_CLARIFICATION_SHA,
        "cases": cases,
        "semantic_lineage_count": 1,
        "parameter_values": [30, 55],
        "selection_used_prior_behavior": True,
        "independent_final_test": False,
        "prospective_wording_count_per_parameter": 1,
        "original_inputs_replayed": False,
        "old_rows_or_gates_modified": False,
        "not_poolable_with_original96": True,
        "SAE_feature_fit_authorized": False,
        "repaired_clean_authority_created": False,
        "interpretation_limit": LIMIT,
    }


def build_inputs(*, root=ROOT):
    root = Path(root)
    if (root / ASSET).read_bytes() != encoded(build_asset(root=root)):
        raise ValueError("One_prespecified_formal_asset_must_be_exactly_frozen")
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    files, jobs = common.build_inputs(
        ASSET, dataset_key="coinformalv1", model_keys=MODELS, root=root
    )
    for entry in jobs:
        entry.update(
            study_question=LIMIT,
            evaluation_role=ROLE,
            expected_unique_cases=2,
            source_cohort_sha256=SOURCE_SHA,
            original_inputs_replayed=False,
            representation_change_confounded=True,
            SAE_feature_fit_authorized=False,
            poolable_with_original96=False,
            expected_same_answer_pairs_in_this_run=0,
        )
    return files, jobs


def save_fixed(path, raw):
    path = Path(path)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Existing_prospective_definition_will_not_be_overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--emit-asset", action="store_true")
    actions.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.emit_asset:
        print(encoded(build_asset()).decode(), end="")
        return
    files, jobs = build_inputs()
    asset_sha = hashlib.sha256((ROOT / ASSET).read_bytes()).hexdigest()
    builder_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proposal_path = "experiments/plans/targeted_20261007_coinformalv1_" + asset_sha[:12] + ".json"
    proposal = {
        "version": 1,
        "jobs": jobs,
        "dataset_path": ASSET,
        "dataset_sha256": asset_sha,
        "builder_source_sha256": builder_sha,
        "evaluation_role": ROLE,
        "planned_actual_generations": 16,
        "model_generation_calls": 0,
        "queue_writes": 0,
        "SAE_feature_fit_authorized": False,
        "interpretation_limit": LIMIT,
    }
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal_path, encoded(proposal))
    print(
        json.dumps(
            {
                "prepared": args.prepare,
                "proposal_path": proposal_path,
                "files": list(files),
                **proposal,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
