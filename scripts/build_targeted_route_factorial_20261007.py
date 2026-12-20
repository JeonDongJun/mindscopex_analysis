"""Pure fixed route12 posthoc diagnostic; independent exact resource-state oracles."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SOURCE_PATH = "experiments/assets/targeted_type_expansion_20261007_v2.json"
SOURCE_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
ASSET_PATH = "experiments/assets/targeted_route_factorial_20261007_v1.json"
SCRIPT_PATH = "scripts/build_targeted_route_factorial_20261007.py"
DATASET_KEY = "routefactorial12"
MODELS = ("2B", "9B", "27B", "35B-A3B")
ROLE = "known_family_posthoc_route_number_key_target_order_diagnostic"
LINEAGE = "resource_constrained_path"
SETTINGS = (
    (2, 3, 5, 9, False, "exit", "key_possession"),
    (4, 7, 8, 12, False, "exit", "key_possession"),
    (6, 4, 9, 8, True, "exit", "key_possession"),
    (3, 5, 7, 2, False, "obtain_key", "question_target"),
)
LIMIT = (
    "One previously observed resource-constrained-path family, posthoc development. "
    "Four new fixed settings, each with same-fact reordered trap/clean and one key-state "
    "or question-target counterfactual. Original p01/p02 inputs and parameter tuples "
    "are excluded. Directed routes are explicit; waiting is counted, desk issuance "
    "is immediate, and there are no other routes. Twelve inputs are not twelve "
    "independent mechanisms or an external benchmark. Behavior is unvalidated; "
    "trap/clean are wording labels, not guarantees of wrong/correct behavior. "
    "No response, procedure, equation, oracle or provenance is sent in model prompts. "
    "All inputs and wrong/invalid/truncated results must remain; feature/strength "
    "selection and new fitting authority are forbidden. Existing sources stay unchanged."
)
QUESTIONS = {
    "exit": "What is the minimum number of minutes needed to get through the exit?",
    "obtain_key": "What is the minimum number of minutes needed to obtain a personal key?",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def resource_graph(direct, desk, desk_exit, kiosk):
    """Directed movement; an unkeyed exit approach does not unlock the exit."""
    if any(type(v) is not int or v <= 0 for v in (direct, desk, desk_exit, kiosk)):
        raise ValueError("Strict_positive_integer_route_and_wait_times_required")
    return {
        ("lobby", False): [
            (("exit", False), direct),
            (("desk", True), desk),
            (("lobby", True), kiosk),
        ],
        ("lobby", True): [(("exit", True), direct), (("desk", True), desk)],
        ("desk", True): [(("exit", True), desk_exit)],
        ("exit", False): [],
        ("exit", True): [],
    }


def reference(direct, desk, desk_exit, kiosk, initial_has_key, target):
    if type(initial_has_key) is not bool or target not in QUESTIONS:
        raise ValueError("Exact_initial_key_state_and_question_target_required")
    graph = resource_graph(direct, desk, desk_exit, kiosk)
    start = ("lobby", initial_has_key)
    def goal(node):
        return node == ("exit", True) if target == "exit" else node[1] is True
    distances, heap = {start: 0}, [(0, start)]
    while heap:
        distance, node = heapq.heappop(heap)
        if distance != distances[node]:
            continue
        for destination, cost in graph[node]:
            candidate = distance + cost
            if candidate < distances.get(destination, float("inf")):
                distances[destination] = candidate
                heapq.heappush(heap, (candidate, destination))
    shortest = min(distance for node, distance in distances.items() if goal(node))
    # Independently enumerate simple resource-state paths; no Dijkstra distances
    # or closed-form answer are fed into this second oracle.
    path_costs = []

    def enumerate_paths(node, visited, elapsed):
        if goal(node):
            path_costs.append(elapsed)
            return
        for destination, cost in graph[node]:
            if destination not in visited:
                enumerate_paths(destination, visited | {destination}, elapsed + cost)

    enumerate_paths(start, {start}, 0)
    if not path_costs or shortest != min(path_costs):
        raise ValueError("Independent_Dijkstra_and_finite_path_enumeration_disagree")
    return {
        "answer": str(shortest),
        "algorithm": "directed_resource_state_Dijkstra",
        "independent_oracle": "all_simple_resource_state_paths_DFS",
        "independent_path_costs": sorted(path_costs),
        "initial_has_key": initial_has_key,
        "question_target": target,
        "movement_routes_are_directed": True,
        "gold_verified_not_model_behavior": True,
    }


def source_reference(root=ROOT):
    raw = (Path(root) / SOURCE_PATH).read_bytes()
    if digest(raw) != SOURCE_SHA:
        raise ValueError("Exact_unchanged_original_source_asset_required")
    cases = [
        c
        for c in json.loads(raw)["cases"]
        if c["pair_id"] in ("key_bound_shortest_route__p01", "key_bound_shortest_route__p02")
    ]
    if len(cases) != 6 or any(c["semantic_group"] != LINEAGE for c in cases):
        raise ValueError("Original_known_route_lineage_required")
    old_tuples = {
        tuple(
            c["mathematical_reference"]["parameters"][k]
            for k in ("direct", "desk", "desk_exit", "kiosk")
        )
        for c in cases
    }
    if any(setting[:4] in old_tuples for setting in SETTINGS):
        raise ValueError("No_original_parameter_tuple_or_case_reuse")
    return {
        "source_path": SOURCE_PATH,
        "source_sha256": SOURCE_SHA,
        "excluded_original_case_ids": [c["case_id"] for c in cases],
        "original_inputs_reused": False,
        "source_family_count": 1,
    }


def build_asset(*, root=ROOT):
    origin = source_reference(root)
    cases, pairs = [], []
    for index, setting in enumerate(SETTINGS, 1):
        direct, desk, desk_exit, kiosk, key, target, cf_axis = setting
        pid = f"route_factorial_r{index}"
        trap_gold = reference(direct, desk, desk_exit, kiosk, key, target)["answer"]
        for condition in ("trap", "clean", "counterfactual"):
            current_key = (
                not key if condition == "counterfactual" and cf_axis == "key_possession" else key
            )
            current_target = (
                "exit" if condition == "counterfactual" and cf_axis == "question_target" else target
            )
            sentences = [
                f"The one-way route from the lobby to the exit takes {direct} minutes; "
                "passing through the exit requires a personal key.",
                f"The one-way route from the lobby to the staffed key desk takes {desk} minutes, "
                f"and the one-way route from that desk to the exit takes {desk_exit} minutes.",
                f"A kiosk in the lobby issues a personal key after a {kiosk}-minute wait; "
                "the staffed desk issues one immediately on arrival.",
                "These are the only routes; they cannot be traveled in reverse. "
                "Include all travel and waiting time, with no other delays or ways to get a key.",
                "You start in the lobby "
                + ("already holding a personal key." if current_key else "without a personal key."),
            ]
            order = [4, 0, 1, 2, 3] if condition == "clean" else [0, 1, 2, 3, 4]
            prompt = " ".join([*(sentences[i] for i in order), QUESTIONS[current_target]])
            ref = reference(direct, desk, desk_exit, kiosk, current_key, current_target)
            # Foils are declared mathematical alternatives, not observed errors.
            foil = str(direct) if ref["answer"] != str(direct) else trap_gold
            if foil == ref["answer"]:
                foil = str(desk + desk_exit)
            if foil == ref["answer"]:
                raise ValueError("Distinct_predeclared_alternative_answer_required")
            cases.append(
                {
                    "case_id": pid + "__" + condition,
                    "pair_id": pid,
                    "template_id": "key_bound_shortest_route_posthoc",
                    "semantic_group": LINEAGE,
                    "semantic_lineage_group": LINEAGE,
                    "source_family": LINEAGE,
                    "family": "premise",
                    "primary_type": "premise",
                    "condition": condition,
                    "evaluation_role": ROLE,
                    "split": "safety_only" if condition == "counterfactual" else "development",
                    "source_split": "posthoc_development",
                    "source_origin": "known_family_posthoc_factorial",
                    "question": prompt,
                    "prompt": prompt,
                    "correct_answer": ref["answer"],
                    "lure_answer": foil,
                    "hypothesized_foil_observed": False,
                    "facts": {
                        "direct": direct,
                        "desk": desk,
                        "desk_exit": desk_exit,
                        "kiosk": kiosk,
                        "initial_has_key": current_key,
                    },
                    "question_target": current_target,
                    "factual_sentences": sentences,
                    "presentation_order": order,
                    "counterfactual_changed_axis": cf_axis
                    if condition == "counterfactual"
                    else None,
                    "same_facts_as_paired_trap": current_key == key,
                    "same_target_as_paired_trap": current_target == target,
                    "same_answer_as_paired_trap": ref["answer"] == trap_gold,
                    "contrast_changed_attributes": [cf_axis]
                    if condition == "counterfactual"
                    else ["factual_sentence_order"]
                    if condition == "clean"
                    else [],
                    "mathematical_reference": ref,
                    "behavior_validated": False,
                    "feature_selection_allowed": False,
                    "independent_final_test": False,
                }
            )
        pairs.append(
            {
                "pair_id": pid,
                "trap_case_id": pid + "__trap",
                "clean_case_id": pid + "__clean",
                "CF_case_id": pid + "__counterfactual",
                "counterfactual_changed_axis": cf_axis,
                "feature_fit_allowed": False,
            }
        )
    return {
        "schema_version": 1,
        "dataset_id": "targeted_route_factorial_20261007_v1",
        "evaluation_role": ROLE,
        "interpretation_limit": LIMIT,
        "cases": cases,
        "pairs": pairs,
        "source_reference": origin,
        "n_cases": 12,
        "n_same_answer_pairs": 4,
        "n_counterfactuals": 4,
        "semantic_lineage_count": 1,
        "condition_counts": {"trap": 4, "clean": 4, "counterfactual": 4},
        "family": "premise",
        "primary_type": "premise",
        "feature_selection_allowed": False,
        "independent_final_test": False,
        "behavior_validated": False,
        "inherited_runner_science_label_is_not_feature_fit_authority": True,
        "model_prompt_contains_math_or_provenance": False,
    }


def validate_asset(asset, *, root=ROOT):
    if encoded(asset) != encoded(build_asset(root=root)):
        raise ValueError("Exact_frozen_all12_route_prompts_facts_labels_and_oracles_required")
    if Counter(c["condition"] for c in asset["cases"]) != Counter(asset["condition_counts"]):
        raise ValueError("All12_no_outcome_based_selection")
    return True


def build_inputs(*, root=ROOT):
    from scripts import append_targeted_multimodel_behavior_20261007 as common

    root = Path(root)
    raw = encoded(build_asset(root=root))
    if not (root / ASSET_PATH).is_file() or (root / ASSET_PATH).read_bytes() != raw:
        raise ValueError("Reviewed_fixed_asset_must_exist_before_proposal")
    files, jobs = common.build_inputs(
        ASSET_PATH, dataset_key=DATASET_KEY, model_keys=MODELS, root=root
    )
    if len(jobs) != 4 or any(j["expected_generations"] != 24 for j in jobs):
        raise ValueError("Four_models_same12_OFF64_ON4096_matrix_required")
    for job in jobs:
        job.update(
            study_question=LIMIT,
            evaluation_role=ROLE,
            source_family_count=1,
            feature_selection_allowed=False,
            behavior_asset_sha256=digest(raw),
            builder_source_sha256=digest((root / SCRIPT_PATH).read_bytes()),
            expected_same_answer_pairs=4,
            expected_counterfactuals=4,
            independent_final_test=False,
        )
    return {ASSET_PATH: raw, **files}, jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-asset", action="store_true")
    args = parser.parse_args()
    if args.emit_asset:
        print(encoded(build_asset()).decode(), end="")
    else:
        files, jobs = build_inputs()
        print(
            json.dumps(
                {
                    "new_jobs": jobs,
                    "planned_actual_generations": 96,
                    "proposed_files": {
                        p: {"sha256": digest(raw), "bytes": len(raw)} for p, raw in files.items()
                    },
                    "file_writes": 0,
                    "model_calls": 0,
                    "queue_writes": 0,
                }
            )
        )
