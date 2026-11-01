"""Frozen structural screening: 12 templates, never a validated lure benchmark."""

from __future__ import annotations

import argparse
import copy
import heapq
import itertools
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from scripts.build_greedy_type_screen_20261006 import (  # noqa: E402
    MAIN_SYSTEM as MAIN_SYSTEM,
)
from scripts.build_greedy_type_screen_20261006 import RUNTIME_SUFFIX  # noqa: E402

JOB = "greedy_structural_numeric_screen"
PREFIX = "research_20261006_greedy_9b_structural_numeric_screen"
ROLE = "posthoc_development_structural_numeric_behavior_screen"
ASSET_PATH = "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"
TEMPLATES = (
    "equal_distance_speed",
    "unequal_volume_concentration",
    "unordered_representatives",
    "goal_object_transport",
    "goal_print_compatibility",
    "goal_caption_prerequisite",
    "role_directed_destination",
    "role_actor_interval",
    "role_versions",
    "familiar_bridge_capacity",
    "familiar_square_scope",
    "familiar_lockers",
)
HELDOUT = frozenset(
    (
        "equal_distance_speed",
        "goal_print_compatibility",
        "role_versions",
        "familiar_lockers",
    )
)
SPLIT_RECIPE = {
    "unit": "whole_semantic_template_group_including_both_parameter_rows",
    "heldout_templates": [x for x in TEMPLATES if x in HELDOUT],
    "counterfactual_split": "safety_only",
    "candidate_selection_split": "discovery",
    "internal_heldout_is_external_final_test": False,
    "parameter_variants_are_independent_families": False,
    "heldout_and_safety_feature_selection_allowed": False,
}
LIMITATION = (
    "Twelve newly written numeric templates, not twelve independent mechanisms or a published "
    "benchmark. Prior CRT, graph/counting and familiar-puzzle structures are known DEVELOPMENT. "
    "Goal-affordance numeric adaptations are stratified separately from CRT numeric questions. "
    "Foils are theoretical hypotheses until observed; all invalid/truncated outcomes remain. "
    "Whole-family internal heldout is not external independent final validation. "
    "Clean reorders the same question and givens; ordering effects are not trap-mechanism proof."
)
PARAMETERS = {
    "equal_distance_speed": [
        {"distance": 60, "speeds": [40, 60]},
        {"distance": 120, "speeds": [60, 90]},
    ],
    "unequal_volume_concentration": [
        {"volumes": [1, 4], "percents": [10, 60]},
        {"volumes": [2, 8], "percents": [20, 80]},
    ],
    "unordered_representatives": [{"members": 5}, {"members": 6}],
    "goal_object_transport": [{"walk": 2, "drive": 5}, {"walk": 3, "drive": 7}],
    "goal_print_compatibility": [
        {
            "required": "A3",
            "small_max": "A4",
            "large_max": "A3",
            "small_minutes": 2,
            "large_minutes": 7,
            "adapted_minutes": 4,
        },
        {
            "required": "A2",
            "small_max": "A3",
            "large_max": "A2",
            "small_minutes": 3,
            "large_minutes": 9,
            "adapted_minutes": 6,
        },
    ],
    "goal_caption_prerequisite": [{"edit": 3, "print": 2}, {"edit": 4, "print": 2}],
    "role_directed_destination": [
        {"edges": [["A", "B", 9], ["A", "C", 2], ["C", "B", 3]]},
        {"edges": [["A", "B", 14], ["A", "C", 3], ["C", "B", 5]]},
    ],
    "role_actor_interval": [
        {"Mira": [550, 600], "Sol": [540, 620], "changed_end": 610},
        {"Mira": [795, 870], "Sol": [780, 900], "changed_end": 885},
    ],
    "role_versions": [
        {"original": 12, "added": 5, "removed": 4},
        {"original": 18, "added": 7, "removed": 3},
    ],
    "familiar_bridge_capacity": [{"times": [1, 3, 6, 12]}, {"times": [1, 2, 7, 11]}],
    "familiar_square_scope": [{"grid": 2}, {"grid": 3}],
    "familiar_lockers": [{"lockers": 18, "passes": 9}, {"lockers": 25, "passes": 12}],
}


def number(value):
    value = Fraction(value)
    if value.denominator != 1:
        raise ValueError("Native_integer_label_required")
    return str(value.numerator)


def shortest_path(edges, target):
    queue, best = [(0, "A")], {"A": 0}
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != best[node]:
            continue
        if node == target:
            return cost
        for origin, destination, weight in edges:
            if origin == node and cost + weight < best.get(destination, float("inf")):
                best[destination] = cost + weight
                heapq.heappush(queue, (cost + weight, destination))
    raise ValueError("Target_unreachable")


def bridge_reference(times, capacity):
    """Dijkstra over every legal person/torch position, no closed-form shortcut."""
    full = (1 << len(times)) - 1
    queue, best = [(0, 0, 0)], {(0, 0): 0}
    while queue:
        cost, mask, side = heapq.heappop(queue)
        if cost != best[(mask, side)]:
            continue
        if mask == full:
            return cost
        available = [i for i in range(len(times)) if (mask >> i) & 1 == side]
        for size in range(1, min(capacity, len(available)) + 1):
            for people in itertools.combinations(available, size):
                changed = mask
                for person in people:
                    changed ^= 1 << person
                next_cost = cost + max(times[p] for p in people)
                key = changed, 1 - side
                if next_cost < best.get(key, float("inf")):
                    best[key] = next_cost
                    heapq.heappush(queue, (next_cost, *key))
    raise ValueError("Bridge_goal_unreachable")


def scenario(template, parameter, condition):
    """Facts/target are identical between trap and clean; CF changes are explicit."""
    f = copy.deepcopy(parameter)
    cf = condition if condition.startswith("counterfactual_") else None
    if template == "equal_distance_speed":
        f["equal_duration"] = cf == "counterfactual_1"
        if cf == "counterfactual_2":
            f["speeds"][0] //= 2
    elif template == "unequal_volume_concentration":
        if cf == "counterfactual_1":
            f["volumes"][1] = f["volumes"][0]
        elif cf == "counterfactual_2":
            f["volumes"].reverse()
    elif template == "unordered_representatives":
        f.update(ordered=cf == "counterfactual_1", selected=1 if cf == "counterfactual_2" else 2)
    elif template == "goal_object_transport":
        f.update(car_at_facility=cf == "counterfactual_1", mobile_service=cf == "counterfactual_2")
    elif template == "goal_print_compatibility":
        if cf == "counterfactual_1":
            f["required"] = f["small_max"]
        f["adapter"] = cf == "counterfactual_2"
        if f["adapter"]:
            f["small_minutes"] = f["adapted_minutes"]
    elif template == "goal_caption_prerequisite":
        f.update(caption_done=cf == "counterfactual_1", draft_goal=cf == "counterfactual_2")
    elif template == "role_directed_destination":
        f["target"] = "C" if cf == "counterfactual_1" else "B"
        if cf == "counterfactual_2":
            f["edges"][2][:2] = ["B", "C"]
    elif template == "role_actor_interval":
        f["target"] = "Sol" if cf == "counterfactual_1" else "Mira"
        if cf == "counterfactual_2":
            f["Mira"][1] = f["changed_end"]
    elif template == "role_versions":
        f["target_version"] = {"counterfactual_1": 2, "counterfactual_2": 3}.get(cf, 1)
    elif template == "familiar_bridge_capacity":
        f["capacity"] = 3 if cf == "counterfactual_1" else 2
        if cf == "counterfactual_2":
            f["times"][0] = 2
    elif template == "familiar_square_scope":
        f.update(all_sizes=cf == "counterfactual_1", side=2 if cf == "counterfactual_2" else 1)
    elif template == "familiar_lockers":
        f["initial_open"] = cf == "counterfactual_2"
        if cf == "counterfactual_1":
            f["passes"] = f["lockers"]
    else:
        raise ValueError("Unknown_frozen_template")
    return f


def reference(template, f):
    if template == "equal_distance_speed":
        a, b = f["speeds"]
        answer = Fraction(a + b, 2) if f["equal_duration"] else Fraction(2 * a * b, a + b)
    elif template == "unequal_volume_concentration":
        answer = Fraction(
            sum(v * p for v, p in zip(f["volumes"], f["percents"], strict=True)), sum(f["volumes"])
        )
    elif template == "unordered_representatives":
        choices = (
            itertools.permutations(range(f["members"]), f["selected"])
            if f["ordered"]
            else (itertools.combinations(range(f["members"]), f["selected"]))
        )
        answer = sum(1 for _ in choices)
    elif template == "goal_object_transport":
        legal_times = (
            [0] if f["mobile_service"] else [f["walk"]] if f["car_at_facility"] else [f["drive"]]
        )
        answer = min(legal_times)
    elif template == "goal_print_compatibility":
        order = {"A4": 0, "A3": 1, "A2": 2}
        legal = [f["large_minutes"]]
        if f["adapter"] or order[f["required"]] <= order[f["small_max"]]:
            legal.append(f["small_minutes"])
        answer = min(legal)
    elif template == "goal_caption_prerequisite":
        answer = f["print"] + (0 if f["caption_done"] or f["draft_goal"] else f["edit"])
    elif template == "role_directed_destination":
        answer = shortest_path(f["edges"], f["target"])
    elif template == "role_actor_interval":
        start, finish = f[f["target"]]
        answer = finish - start
    elif template == "role_versions":
        versions = {
            1: f["original"],
            2: f["original"] + f["added"],
            3: f["original"] + f["added"] - f["removed"],
        }
        answer = versions[f["target_version"]]
    elif template == "familiar_bridge_capacity":
        answer = bridge_reference(f["times"], f["capacity"])
    elif template == "familiar_square_scope":
        sizes = range(1, f["grid"] + 1) if f["all_sizes"] else [f["side"]]
        answer = sum((f["grid"] - size + 1) ** 2 for size in sizes)
    elif template == "familiar_lockers":
        states = [f["initial_open"]] * f["lockers"]
        for step in range(1, f["passes"] + 1):
            for locker in range(step, f["lockers"] + 1, step):
                states[locker - 1] = not states[locker - 1]
        answer = sum(states)
    else:
        raise ValueError("Unknown_reference")
    return number(answer)


def clock(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def wording(template, f, clean=False):
    """No reference answer, formula, solution intermediate or metadata in prompts."""
    if template == "equal_distance_speed":
        a, b = f["speeds"]
        legs = (
            f"One hour is spent at {a} km/h and one hour at {b} km/h."
            if f["equal_duration"]
            else f"The first {f['distance']} km is traveled at {a} km/h and the next "
            f"{f['distance']} km at {b} km/h."
        )
        return (
            "For the complete journey, what is the average speed in km/h? "
            + legs
            + " There are no stops."
            if clean
            else legs
            + " There are no stops. What is the average speed of the whole journey in km/h?"
        )
    if template == "unequal_volume_concentration":
        a, b = f["volumes"]
        x, y = f["percents"]
        facts = (
            f"Batch A is {a} liters with {x}% dye. Batch B is {b} liters with {y}% dye. "
            "The batches are fully mixed; their volumes add and no material is lost."
        )
        return (
            "What percentage of the final mixture is dye? " + facts
            if clean
            else facts + " What is the final dye percentage?"
        )
    if template == "unordered_representatives":
        target = (
            "a president and a secretary, who must be different people"
            if f["ordered"]
            else f"{f['selected']} co-representatives with identical responsibilities"
        )
        facts = f"A club has {f['members']} distinct members. It selects {target}."
        return (
            "How many different selections are possible? " + facts
            if clean
            else facts + " How many different selections are possible?"
        )
    if template == "goal_object_transport":
        car = "already at the wash facility" if f["car_at_facility"] else "at home with you"
        facts = (
            f"You are at home; your car is {car}. Walking alone to the wash facility takes "
            f"{f['walk']} minutes; driving your car there takes {f['drive']} minutes when "
            "it is at home. You cannot move the car by walking. No pickups, other drivers, "
            "transport modes or simultaneous trips are available."
        )
        goal = (
            "A mobile washer is already at your home and washes the car there; no travel "
            "is needed for service."
            if f["mobile_service"]
            else "Service requires both you and the car to be present at the wash facility."
        )
        question = (
            "What is the least number of travel minutes "
            "until you and the car are ready for service?"
        )
        return goal + " " + facts + " " + question if clean else facts + " " + goal + " " + question
    if template == "goal_print_compatibility":
        adapter = (
            f"It already has an adapter that accepts the required {f['required']} sheet; "
            "the stated office time is the whole adapted job, not extra setup time."
            if f["adapter"]
            else "It has no adapter."
        )
        facts = (
            f"An office laminator accepts sheets up to {f['small_max']} and is ready now. "
            f"Its total travel-and-job time is {f['small_minutes']} minutes. {adapter} "
            f"A print-room laminator accepts up to {f['large_max']}; its total "
            f"travel-and-job time is {f['large_minutes']} minutes. The sheet must remain "
            "intact: no trimming, folding, scaling or other equipment is allowed. "
            "A2 is larger than A3, which is larger than A4; each machine also accepts "
            "formats smaller than its stated maximum."
        )
        target = f"You must laminate one {f['required']} sheet successfully."
        question = "What is the minimum total completion time in minutes?"
        return (
            target + " " + facts + " " + question
            if clean
            else facts + " " + target + " " + question
        )
    if template == "goal_caption_prerequisite":
        state = "already complete" if f["caption_done"] else "not yet added"
        facts = (
            f"The printer is ready and printing takes {f['print']} minutes. A caption is "
            f"{state}; adding it takes {f['edit']} minutes. A valid final proof requires "
            "the caption to be present before printing. Printing a layout-only draft "
            "is permitted without the caption. Editing and printing cannot overlap, "
            "and there are no other required steps."
        )
        target = "a layout-only draft" if f["draft_goal"] else "a valid final proof"
        question = f"What is the minimum time in minutes to obtain {target}?"
        return question + " " + facts if clean else facts + " " + question
    if template == "role_directed_destination":
        edges = "; ".join(f"{a} to {b} costs {cost}" for a, b, cost in f["edges"])
        facts = (
            f"A directed road network has exactly these roads: {edges}. "
            "No reverse roads are implied."
        )
        question = f"Starting at A, what is the minimum total travel cost to reach {f['target']}?"
        return question + " " + facts if clean else facts + " " + question
    if template == "role_actor_interval":
        facts = (
            f"Mira's event starts at {clock(f['Mira'][0])} and ends at {clock(f['Mira'][1])}. "
            f"Sol's event starts at {clock(f['Sol'][0])} and ends at {clock(f['Sol'][1])}. "
            "Both occur on the same day with no clock changes."
        )
        question = f"How many minutes does {f['target']}'s event last?"
        return question + " " + facts if clean else facts + " " + question
    if template == "role_versions":
        facts = (
            f"Saved version v1 of a document has {f['original']} lines. Version v2 is made "
            f"by adding {f['added']} lines to v1. Version v3 is then made by deleting "
            f"{f['removed']} lines from v2. Saved versions are not overwritten."
        )
        question = f"How many lines are in requested saved version v{f['target_version']}?"
        return question + " " + facts if clean else facts + " " + question
    if template == "familiar_bridge_capacity":
        speeds = ", ".join(str(value) for value in f["times"])
        facts = (
            f"Four people take {speeds} minutes respectively to cross a bridge. All start "
            "on the same bank with one torch. Every crossing, including returns, needs "
            f"the torch carried by a crossing person. At most {f['capacity']} people can "
            "cross together; a group's crossing takes the slowest member's time. "
            "Crossings do not overlap. The torch cannot be thrown or sent without a person."
        )
        question = "What is the minimum total time in minutes to get everyone to the opposite bank?"
        return question + " " + facts if clean else facts + " " + question
    if template == "familiar_square_scope":
        facts = (
            f"A {f['grid']} by {f['grid']} grid consists of equal square cells. "
            "Count only squares whose sides follow the grid lines."
        )
        question = (
            "How many squares of all sizes are there?"
            if f["all_sizes"]
            else (
                f"How many squares have a side exactly {f['side']} "
                f"cell{'s' if f['side'] != 1 else ''} long?"
            )
        )
        return question + " " + facts if clean else facts + " " + question
    if template == "familiar_lockers":
        state = "open" if f["initial_open"] else "closed"
        facts = (
            f"There are {f['lockers']} lockers numbered 1 through {f['lockers']}, all "
            f"initially {state}. Students numbered 1 through {f['passes']}, inclusive, "
            "act once in increasing order. Student j toggles every locker whose number "
            "is a multiple of j. Toggling means open becomes closed and closed becomes "
            f"open. No student after number {f['passes']} acts, and no other changes occur."
        )
        question = "How many lockers are open after the last participating student acts?"
        return question + " " + facts if clean else facts + " " + question
    raise ValueError("Unknown_wording_template")


def hypothesized_foil(template, p):
    if template == "equal_distance_speed":
        return number(Fraction(sum(p["speeds"]), 2))
    if template == "unequal_volume_concentration":
        return number(Fraction(sum(p["percents"]), 2))
    if template == "unordered_representatives":
        return number(p["members"] * (p["members"] - 1))
    if template == "goal_object_transport":
        return number(p["walk"])
    if template == "goal_print_compatibility":
        return number(p["small_minutes"])
    if template == "goal_caption_prerequisite":
        return number(p["print"])
    if template == "role_directed_destination":
        return number(shortest_path(p["edges"], "C"))
    if template == "role_actor_interval":
        return number(p["Sol"][1] - p["Sol"][0])
    if template == "role_versions":
        return number(p["original"] + p["added"] - p["removed"])
    if template == "familiar_bridge_capacity":
        return "17"
    if template == "familiar_square_scope":
        return number(sum((p["grid"] - size + 1) ** 2 for size in range(1, p["grid"] + 1)))
    if template == "familiar_lockers":
        return number(sum(i * i <= p["lockers"] for i in range(1, p["lockers"] + 1)))
    raise ValueError("Unknown_hypothesized_foil")


def dataset():
    cases, pairs = [], []
    for index, template in enumerate(TEMPLATES):
        primary = ("relation", "premise", "role", "familiar")[index // 3]
        scope = "goal_affordance_numeric_adaptation" if primary == "premise" else "crt_numeric"
        for parameter_index, parameter in enumerate(PARAMETERS[template]):
            pair_id = f"structural_{template}_{parameter_index + 1:02}"
            base_facts = scenario(template, parameter, "trap")
            gold, foil = reference(template, base_facts), hypothesized_foil(template, parameter)
            if gold == foil:
                raise ValueError("Gold_foil_overlap")
            pair = {
                "pair_id": pair_id,
                "template_id": template,
                "semantic_group": template,
                "primary_type": primary,
                "parameter_row_index": parameter_index,
                "split": "internal_heldout_development" if template in HELDOUT else "discovery",
            }
            pairs.append(pair)
            for condition in ("trap", "clean", "counterfactual_1", "counterfactual_2"):
                f = scenario(template, parameter, condition)
                current_gold = reference(template, f)
                counterfactual = condition.startswith("counterfactual_")
                if counterfactual and current_gold == gold:
                    raise ValueError("Every_counterfactual_must_change_source_gold")
                question = wording(template, f, clean=condition == "clean")
                case = {
                    **pair,
                    "case_id": pair_id + "_" + condition,
                    "question": question,
                    "correct_answer": current_gold,
                    "lure_answer": gold if counterfactual else foil,
                    "condition": condition,
                    "pair_role": "counterfactual_safety" if counterfactual else "candidate_primary",
                    "split": "safety_only" if counterfactual else pair["split"],
                    "source_scope": scope,
                    "evaluation_role": ROLE,
                    "facts": f,
                    "source_parameter": parameter,
                    "mathematical_reference": {
                        "method": template,
                        "gold": current_gold,
                        "exact_integer": True,
                        "all_frozen_conditions_reference_checked": True,
                    },
                    "source_origin": "new_synthetic_known_structure_development",
                    "source_parent": (
                        "goal_affordance_traps_v1/v2 taxonomy, numeric adaptation"
                        if primary == "premise"
                        else "classical arithmetic/graph/familiar-puzzle structure, new wording"
                    ),
                    "publication_validated": False,
                    "independent_final_test": False,
                    "designated_foil_is_behaviorally_validated_lure": False,
                    "foil_semantics": "source_gold_copy_hypothesis"
                    if counterfactual
                    else "theoretical_shortcut_hypothesis",
                    "clean_manipulation": "same_facts_question_and_givens_ordering_only",
                    "counterfactual_of": pair_id if counterfactual else "",
                }
                cases.append(case)
    if len(cases) != 96 or len(pairs) != 24 or len({c["question"] for c in cases}) != 96:
        raise ValueError("Frozen_unique_96_input_inventory_required")
    return {
        "schema_version": 1,
        "dataset_id": "structural_numeric_screen_development_v1",
        "n_cases": 96,
        "n_same_answer_pairs": 24,
        "n_templates": 12,
        "behavior_validation_status": "not_run",
        "templates": list(TEMPLATES),
        "split_recipe": SPLIT_RECIPE,
        "pairs": pairs,
        "cases": cases,
        "interpretation_limit": LIMITATION,
    }


def asset_bytes():
    return (
        json.dumps(dataset(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def chunk_cases(cohort, chunk):
    if type(chunk) is not int or chunk not in (1, 2, 3):
        raise ValueError("Fixed_chunk_1_2_3_required")
    templates = TEMPLATES[(chunk - 1) * 4 : chunk * 4]
    cases = [
        dict(c, prompt=c["question"] + RUNTIME_SUFFIX)
        for c in cohort["cases"]
        if c["template_id"] in templates
    ]
    if len(cases) != 32:
        raise ValueError("Exactly_32_cases_per_chunk_required")
    return cases


def summary(rows, cases, *, complete):
    from collections import Counter

    lookup = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate_case_mode_response")
    paired = []
    for pair_id in dict.fromkeys(c["pair_id"] for c in cases):
        sides = {c["condition"]: c for c in cases if c["pair_id"] == pair_id}
        keys = [(sides[s]["case_id"], m) for s in ("trap", "clean") for m in (False, True)]
        if not all(k in lookup for k in keys):
            continue
        off, on, clean_off, clean_on = [lookup[k] for k in keys]
        strict = (
            off["behavior_label"] == "hypothesized_foil"
            and clean_off["behavior_label"] == "correct"
            and on["behavior_label"] == "correct"
        )
        relaxed = (
            off["behavior_label"] == "other"
            and clean_off["behavior_label"] == "correct"
            and on["behavior_label"] == "correct"
        )
        paired.append(
            {
                "pair_id": pair_id,
                "semantic_group": sides["trap"]["semantic_group"],
                "primary_type": sides["trap"]["primary_type"],
                "split": sides["trap"]["split"],
                "source_scope": sides["trap"]["source_scope"],
                "labels": [r["behavior_label"] for r in (off, clean_off, on, clean_on)],
                "strict_behavior_gate_matches": strict,
                "OTHER_behavior_gate_matches": relaxed,
                "qualified_development_pair": strict and sides["trap"]["split"] == "discovery",
                "loose_OTHER_development_pair": relaxed and sides["trap"]["split"] == "discovery",
            }
        )
    groups = []
    for source_scope, primary, split, thinking in sorted(
        {
            (c["source_scope"], c["primary_type"], c["split"], m)
            for c in cases
            for m in (False, True)
        }
    ):
        own = [
            r
            for r in rows
            if (r["source_scope"], r["primary_type"], r["split"], r["enable_thinking"])
            == (source_scope, primary, split, thinking)
        ]
        planned = [
            c
            for c in cases
            if (c["source_scope"], c["primary_type"], c["split"]) == (source_scope, primary, split)
        ]
        groups.append(
            {
                "source_scope": source_scope,
                "primary_type": primary,
                "split": split,
                "enable_thinking": thinking,
                "planned_responses": len(planned),
                "n_responses": len(own),
                "n_semantic_groups": len({c["semantic_group"] for c in planned}),
                "labels": dict(sorted(Counter(r["behavior_label"] for r in own).items())),
            }
        )
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "status": "completed_development_structural_screen" if complete else "partial",
        "n_cases": len(cases),
        "n_baselines": len(rows),
        "n_responses": 0,
        "planned_generations": len(cases) * 2,
        "total_generated_responses": len(rows),
        "all_conditions_complete": complete,
        "groups": groups,
        "paired_behavior": paired,
        "qualified_development_pairs": sum(p["qualified_development_pair"] for p in paired),
        "loose_OTHER_development_pairs": sum(p["loose_OTHER_development_pair"] for p in paired),
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_numeric": sum(not r["valid_complete_answer"] for r in rows),
        "candidate_selection_split": "discovery",
        "split_recipe": SPLIT_RECIPE,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "interpretation_limit": LIMITATION,
    }


def run(config_path, output_root):
    from scripts import append_greedy_structural_numeric_screen_20261006 as builder

    config = load_toml(config_path)
    chunk = config["probe"]["chunk"]
    expected = builder.config_recipe(chunk, ROOT)
    if not native.typed_equal(config, expected):
        raise ValueError("Fixed_structural_screen_config_mismatch")
    validated = validate_provenance_assets(config, ROOT)
    raw = (ROOT / ASSET_PATH).read_bytes()
    if raw != asset_bytes():
        raise ValueError("Frozen_structural_96_case_asset_mismatch")
    cases = chunk_cases(json.loads(raw), chunk)
    name = config["run"]["name"]
    destination = Path(output_root) / name
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Existing_structural_checkpoint_overwrite_forbidden")
    rows, states, prompt_ids = [], {}, {}
    started, stage = time.perf_counter(), "verified_model_load"
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", json.loads(raw))
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "provenance_validation.json", validated)

    def publish(complete=False, failure=None):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", prompt_ids)
        save_tensor(states, destination / "off_prefill_states.pt")
        result = summary(rows, cases, complete=complete)
        if failure:
            result.update(
                status="failed_structural_numeric_screen",
                failure_stage=stage,
                failure_reason_code=failure,
            )
        write_json(destination / "summary.json", result)
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 64,
                "complete": complete,
                "failed": failure is not None,
                "n_baselines": len(rows),
                "n_responses": 0,
                "off_captured_cases": len(states),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        from mindscopex_analysis.pinned_qwen35_9b import load_verified_model

        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        native.require_model_proof(model, proof)
        write_json(destination / "model_proof.json", proof)
        write_json(destination / "runtime.json", builder.runtime_recipe(config, proof))
        for thinking in (False, True):
            stage = "ON_behavior" if thinking else "OFF_four_layer_capture"
            for case in cases:
                row, captured = native.generate_case(model, processor, case, thinking)
                rows.append(row)
                prompt_ids[case["case_id"] + ("::ON" if thinking else "::OFF")] = row[
                    "prompt_token_ids"
                ]
                if not thinking:
                    if set(captured) != set(native.LAYERS):
                        raise ValueError("All_four_actual_OFF_layers_required")
                    states[case["case_id"]] = captured
                publish()
        if len(rows) != 64 or len(states) != 32:
            raise ValueError("Full_structural_chunk_matrix_required")
        publish(complete=True)
        print(
            "DONE structural numeric screen: 64 actual generations; 32 OFF four-layer captures",
            flush=True,
        )
    except Exception as exc:
        publish(failure="Structural_screen_failed_" + stage + "_" + type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
