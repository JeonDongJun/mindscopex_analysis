"""Pure known-family warranty factorial; no writes, model calls or feature fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SOURCE_PATH = "experiments/assets/targeted_type_expansion_20261007_v2.json"
SOURCE_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
SOURCE_PAIR = "warranty_exclusion_precedence__p01"
ASSET_PATH = "experiments/assets/targeted_warranty_factorial_20261007_v1.json"
SCRIPT_PATH = "scripts/build_targeted_warranty_factorial_20261007.py"
DATASET_KEY = "warrantyfactorial12"
MODELS = ("2B", "9B", "27B", "35B-A3B")
ROLE = "known_family_posthoc_warranty_rule_target_number_diagnostic"
LINEAGE = "explicit_eligibility_exclusion"
SETTINGS = ((14, 7, 2), (14, 4, 2))
POLICIES = ("exclude_dropped", "include_every_faulty")
TARGET_COVERED = "How many of these faulty items are covered by the warranty?"
TARGET_NOT_COVERED = "How many of these faulty items are not covered by the warranty?"
LIMIT = (
    "One previously observed warranty-exclusion semantic lineage, posthoc development. "
    "Four same-fact, same-target, same-answer reordered pairs plus four changed-target "
    "safety questions. Reordered clean means a wording condition, not verified correct "
    "behavior. All twelve model behaviors are unvalidated. This is not twelve independent "
    "mechanisms, a new external benchmark or new feature-fitting data. Existing L63 K8 "
    "features/alpha1.25 may only be evaluated later as a separately frozen bank; this "
    "asset grants no causal authority. Preserve wrong, invalid and truncated outputs. "
    "Existing source questions, labels, banks and evaluation policies are unchanged."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf8")


def reference(n, dropped, manufacturing_overlap, policy, target):
    """Enumerate named items and independently check the exclusion-count formula."""
    if (any(type(v) is not int for v in (n, dropped, manufacturing_overlap))
            or not 0 <= manufacturing_overlap <= dropped <= n
            or policy not in POLICIES or target not in ("covered", "not_covered")):
        raise ValueError("Exact_warranty_item_inventory_policy_and_target_required")
    items = [{"item_id": i, "faulty": True, "buyer_dropped": i < dropped,
              "also_manufacturing_fault": i < manufacturing_overlap} for i in range(n)]
    covered = [item["item_id"] for item in items
               if policy == "include_every_faulty" or not item["buyer_dropped"]]
    excluded = [item["item_id"] for item in items if item["item_id"] not in covered]
    answer = len(covered if target == "covered" else excluded)
    expected_covered = n - dropped if policy == "exclude_dropped" else n
    formula = expected_covered if target == "covered" else n - expected_covered
    if answer != formula or len(covered) + len(excluded) != n:
        raise ValueError("Independent_enumeration_and_count_disagree")
    return {"items": items, "covered_item_ids": covered, "not_covered_item_ids": excluded,
            "target": target, "answer": str(answer),
            "verification_method": "finite_item_enumeration_and_separate_count_formula",
            "overlap_never_reinstates_an_excluded_item": policy == "exclude_dropped"}


def source_reference(root=ROOT):
    raw = (Path(root) / SOURCE_PATH).read_bytes()
    if digest(raw) != SOURCE_SHA:
        raise ValueError("Exact_previously_reviewed_source_asset_required")
    source = json.loads(raw)
    rows = [case for case in source["cases"] if case["pair_id"] == SOURCE_PAIR]
    expected = {"trap": "7", "clean": "7", "counterfactual": "12"}
    if (len(rows) != 3 or {c["condition"] for c in rows} != set(expected)
            or any(c["correct_answer"] != expected[c["condition"]]
                   or c["semantic_group"] != LINEAGE or c["primary_type"] != "premise"
                   for c in rows)):
        raise ValueError("Exact_original_warranty_pair_and_policy_CF_required")
    return {"source_path": SOURCE_PATH, "source_sha256": SOURCE_SHA,
            "source_pair_id": SOURCE_PAIR, "source_cases": rows,
            "source_new_generations_required": 0,
            "source_is_not_a_new_independent_family": True}


def build_asset(*, root=ROOT):
    origin = source_reference(root)
    cases, pairs = [], []
    for n, dropped, overlap in SETTINGS:
        for policy in POLICIES:
            pid = f"warranty_factorial_N{n}_D{dropped}_M{overlap}__{policy}"
            population = (f"A shop receives {n} faulty items; exactly {dropped} have "
                          "been dropped by their buyers.")
            overlap_sentence = (f"Of the dropped items, {overlap} also have "
                                "manufacturing faults.")
            rule = (
                "The warranty covers faulty items except any item dropped by its buyer, "
                "even if it also has a manufacturing fault."
                if policy == "exclude_dropped" else
                "The warranty covers every faulty item, including dropped items."
            )
            facts = {"total_faulty_items": n, "buyer_dropped_faulty_items": dropped,
                     "manufacturing_faults_among_dropped": overlap, "warranty_policy": policy}
            correct = reference(n, dropped, overlap, policy, "covered")["answer"]
            foil = str(n if policy == "exclude_dropped" else n - dropped)
            pair_ids = {}
            for condition, sentences in (
                ("trap", (population, overlap_sentence, rule)),
                ("clean", (rule, overlap_sentence, population)),
                ("counterfactual", (population, overlap_sentence, rule)),
            ):
                target = "not_covered" if condition == "counterfactual" else "covered"
                ref = reference(n, dropped, overlap, policy, target)
                question = " ".join((*sentences, TARGET_NOT_COVERED
                                     if target == "not_covered" else TARGET_COVERED))
                label = ref["answer"]
                theoretical_foil = correct if target == "not_covered" else foil
                if label == theoretical_foil:
                    # No observed error is invented: the predeclared target-confusion
                    # foil is the total inventory where the complementary counts tie.
                    theoretical_foil = str(n)
                if label == theoretical_foil:
                    raise ValueError("Distinct_theoretical_foil_required")
                cid = pid + "__" + condition
                pair_ids[condition] = cid
                cases.append({
                    "case_id": cid, "pair_id": pid, "template_id": "warranty_rule_target",
                    "semantic_group": LINEAGE, "source_family": LINEAGE,
                    "family": "premise", "primary_type": "premise",
                    "secondary_types": ["role"] if target == "not_covered" else [],
                    "condition": condition, "split": "safety_only"
                    if condition == "counterfactual" else "development",
                    "source_split": "posthoc_development", "evaluation_role": ROLE,
                    "question": question, "prompt": question, "correct_answer": label,
                    "lure_answer": theoretical_foil,
                    "hypothesized_foil_interpretation": "alternate_rule_or_question_target_count",
                    "hypothesized_foil_observed": False, "current_behavior_validated": False,
                    "facts": facts, "question_target": target,
                    "fact_sentence_order": ["population", "overlap", "rule"]
                    if condition != "clean" else ["rule", "overlap", "population"],
                    "same_facts_as_paired_trap": True,
                    "same_question_target_as_paired_trap": condition != "counterfactual",
                    "same_correct_answer_as_paired_trap": label == correct,
                    "contrast_changed_attributes": ["question_target"]
                    if condition == "counterfactual" else ["fact_sentence_order"]
                    if condition == "clean" else [],
                    "counterfactual_of": pid + "__trap"
                    if condition == "counterfactual" else None,
                    "feature_selection_allowed": False, "independent_final_test": False,
                    "mathematical_reference": ref,
                    "source_origin": "known_family_synthetic_posthoc_factorial",
                    "provenance": {k: origin[k] for k in
                                   ("source_path", "source_sha256", "source_pair_id")},
                })
            pairs.append({"pair_id": pid, "semantic_group": LINEAGE,
                          "trap_case_id": pair_ids["trap"], "clean_case_id": pair_ids["clean"],
                          "target_changed_CF_case_id": pair_ids["counterfactual"],
                          "feature_fit_allowed": False})
    return {"dataset_id": "targeted_warranty_factorial_20261007_v1", "schema_version": 1,
            "evaluation_role": ROLE, "interpretation_limit": LIMIT,
            "source_origin": "known_family_synthetic_posthoc_factorial",
            "source_reference": origin, "cases": cases, "pairs": pairs,
            "n_cases": 12, "n_same_answer_pairs": 4, "n_target_changed_CF": 4,
            "semantic_lineage_count": 1, "family": "premise", "primary_type": "premise",
            "settings": [{"N": n, "D": d, "M": m} for n, d, m in SETTINGS],
            "policies": list(POLICIES), "pair_condition_counts": {"trap": 4, "clean": 4},
            "condition_counts": {"trap": 4, "clean": 4, "counterfactual": 4},
            "feature_selection_allowed": False, "independent_final_test": False,
            "current_behavior_validated": False, "source_already_observed": True,
            "new_feature_or_alpha_selection_allowed": False,
            "model_prompt_contains_math_or_provenance": False,
            "inherited_runner_science_label_is_not_feature_fit_authority": True}


def validate_asset(asset, *, root=ROOT):
    expected = build_asset(root=root)
    if encoded(asset) != encoded(expected):
        raise ValueError("Exact_twelve_preregistered_conditions_and_golds_required")
    if Counter(c["condition"] for c in asset["cases"]) != Counter(asset["condition_counts"]):
        raise ValueError("All_twelve_conditions_required")
    return True


def build_inputs(*, root=ROOT):
    """Pure fixed four-model behavioral proposal; actual causal authority is separate."""
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    root = Path(root)
    asset = build_asset(root=root)
    raw = encoded(asset)
    if not (root / ASSET_PATH).is_file() or (root / ASSET_PATH).read_bytes() != raw:
        raise ValueError("Reviewed_frozen_asset_must_exist_exactly_before_proposal")
    files, jobs = common.build_inputs(ASSET_PATH, dataset_key=DATASET_KEY,
                                     model_keys=MODELS, root=root)
    if len(jobs) != 4 or any(j["expected_generations"] != 24 for j in jobs):
        raise ValueError("Four_models_one_twelve_question_OFF_ON_matrix_required")
    for job in jobs:
        job.update(study_question=LIMIT, evaluation_role=ROLE, source_family_count=1,
                   expected_same_answer_pairs=4, expected_target_changed_CF=4,
                   source_reference_asset_sha256=SOURCE_SHA, feature_selection_allowed=False,
                   behavior_asset_sha256=digest(raw),
                   builder_source_sha256=digest((root / SCRIPT_PATH).read_bytes()),
                   independent_final_test=False)
    return {ASSET_PATH: raw, **files}, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-asset", action="store_true")
    args = parser.parse_args()
    if args.emit_asset:
        print(encoded(build_asset()).decode(), end="")
        return
    files, jobs = build_inputs()
    print(json.dumps({"applied": False, "new_jobs": jobs, "file_writes": 0, "model_calls": 0,
                      "case_count": 12, "same_answer_pairs": 4, "semantic_lineages": 1,
                      "planned_actual_generations": 96,
                      "proposed_files": {p: {"bytes": len(v), "sha256": digest(v)}
                                         for p, v in files.items()}}, allow_nan=False))


if __name__ == "__main__":
    main()
