"""Pure, source-pinned 100-input layer/data screen; no model/API/queue actions.

Known probes are posthoc development questions re-tested under a new prompt
regime. Fresh golds have two independent exact references, not model review.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import itertools
import json
import sys
import tomllib
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = "experiments/assets/layer_data_expansion_20261007_v1.json"
DATASET_KEY = "layer_data_expansion_20261007_v1"
MODELS = ("2B", "9B", "27B", "35B-A3B")
CONDITIONS = ("trap", "clean", "counterfactual")
COMMON = "experiments/assets/research_20261006_common_dev_cohort.json"
STRUCTURAL = "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"
TYPEPILOT = "experiments/assets/targeted_type_expansion_20261007_v2.json"
OPUS = "experiments/assets/opus_type_expansion_20261007_v2.json"
SOURCE_PINS = {
    COMMON: "303a1bbb275448d83779fb68faf8e6ae8f13c9fda5b030446a9f57c9b0a86f46",
    STRUCTURAL: "4d35ccc1266538711d3593b655425abd5b679c09ba4093e0dce55c772dcd519c",
    TYPEPILOT: "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051",
    OPUS: "a86dbbe675aeaed408f93de748f57de0399cb5185c895c40279a8c6b42022d67",
}
RUN_COMMON = "results/runs/20261006-085924_research_20261006_greedy_behavior_27b_common_c01_4096"
RUN_COMMON8192 = (
    "results/runs/20261006-091827_research_20261006_greedy_behavior_27b_common_c01_8192_retry"
)
RUN_SOCK = "results/runs/20261006-124553_research_20261006_greedy_behavior_27b_common_c05_4096"
RUN_STRUCTURAL = (
    "results/runs/20261006-233626_research_20261006_greedy_27b_structural_numeric_screen_c01"
)
RUN_ROUTE = "results/runs/20261007-021631_targeted_20261007_typepilot96v2_27b_c01"
RUN_ROUTE8192 = (
    "results/runs/20261007-031517_targeted_20261007_typepilot_on8192_v2_27b_1ce2d13dfd9e"
)
RUN_WARRANTY = "results/runs/20261007-023437_targeted_20261007_typepilot96v2_27b_c02"
RUN_OPUS = "results/runs/20261007-090909_targeted_20261007_opus_type_v1_27b_c01"
RUN_OPUS8192 = "results/runs/20261007-194132_targeted_20261007_opus_common_on8192_27b_v1"
PROBE_SPECS = (
    (
        COMMON,
        "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1",
        RUN_COMMON,
        "50",
        "0",
        None,
    ),
    (COMMON, "canonical_traps_v1::race_third", RUN_COMMON, "2", "3", RUN_COMMON8192),
    (COMMON, "canonical_traps_v1::sock_black", RUN_SOCK, "21", "12", None),
    (STRUCTURAL, "structural_goal_object_transport_02", RUN_STRUCTURAL, "10", "7", None),
    (TYPEPILOT, "warranty_exclusion_precedence__p01", RUN_WARRANTY, "4", "7", None),
    (TYPEPILOT, "key_bound_shortest_route__p01", RUN_ROUTE, "13", "10", RUN_ROUTE8192),
    (
        OPUS,
        "opus1007_premise_precedence_chain_vs_parallel_crews",
        RUN_OPUS,
        "5",
        "10",
        RUN_OPUS8192,
    ),
    (STRUCTURAL, "structural_goal_object_transport_01", RUN_STRUCTURAL, "7", "5", None),
)
PARAMETERS = {
    "precedence": ((3, 5, 4), (3, 6, 2), (4, 7, 1), (2, 8, 4)),
    "route": ((2, 3, 6, 8), (4, 6, 8, 12), (3, 2, 5, 7), (5, 4, 6, 9)),
    "warranty": ((13, 5, 2), (18, 7, 2), (15, 5, 4), (20, 7, 3)),
    "weighted_mean": ((2, 8, 88, 48), (3, 12, 92, 52), (4, 16, 84, 44), (5, 20, 96, 56)),
    "debt_target": ((55, 20, 15), (44, 10, 5), (70, 25, 10), (60, 15, 20)),
    "deadcat": ((50,), (25,), (75,), (40,)),
}
FAMILY_TYPES = {
    "precedence": "premise",
    "route": "premise",
    "warranty": "premise",
    "weighted_mean": "relation",
    "debt_target": "role",
    "deadcat": "premise",
}
CONTROL_SPECS = (
    ("5_add", "What is 2 plus 3?", 5),
    ("10_add", "What is 6 plus 4?", 10),
    ("5_subtract", "What is 9 minus 4?", 5),
    ("10_multiply", "What is 2 multiplied by 5?", 10),
    ("0_subtract", "What is 7 minus 7?", 0),
    ("2_divide", "What is 8 divided by 4?", 2),
    ("3_subtract", "What is 8 minus 5?", 3),
    ("7_add", "What is 3 plus 4?", 7),
    ("12_multiply", "What is 3 multiplied by 4?", 12),
    ("15_add", "What is 8 plus 7?", 15),
    ("25_subtract", "What is 40 minus 15?", 25),
    ("50_multiply", "What is 5 multiplied by 10?", 50),
)
LIMIT = (
    "Posthoc development screen, not an externally validated benchmark. Six synthetic "
    "semantic families have four parameter variants each; 72 condition inputs are "
    "24 matched triplets, not 72 independent mechanisms. Variants 3/4 are same-family "
    "parameter holdouts, not unseen-family generalization. Sixteen existing probe "
    "questions were selected after observing prior behavior and are re-tested under "
    "a new common runtime/system prompt; prior output reproduction is not guaranteed. "
    "The eight old pairs have premise 6, role 1, familiar 1, relation 0; the fresh "
    "families have premise 4, role 1, relation 1, familiar 0 as primary labels. "
    "Gold validation uses exact programmatic references, not frontier generation "
    "or independent human adjudication. Trap/clean are construction labels, not "
    "established model behavior. No source output, metadata, solution or oracle is "
    "included in model input. All wrong, invalid, truncated and harmful outcomes "
    "remain in reports. Layer selection is exploratory; feature discovery and "
    "evaluation must not reuse same-family heldout cases."
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encoded(value: dict) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def number(value: int | Fraction) -> str:
    value = Fraction(value)
    if value.denominator != 1:
        raise ValueError("Only_exact_integer_gold_inputs_in_this_numeric_screen")
    return str(value.numerator)


def canonical_question(question: str) -> tuple[str, str]:
    """Remove only a terminal old output instruction, never problem facts."""
    for ending in (" Give one number only.\nAnswer:", " Give one number only.", "\nAnswer:"):
        if question.endswith(ending):
            return question[: -len(ending)], ending
    return question, ""


def exact_reference(family: str, parameters: tuple, *, cf: bool = False) -> dict:
    """Closed/reference calculation AND separately executed explicit state oracle."""
    if type(cf) is not bool or family not in PARAMETERS:
        raise ValueError("Known_family_and_boolean_counterfactual_required")
    if any(type(x) is not int or x <= 0 for x in parameters):
        raise ValueError("Positive_integer_parameters_required")
    if family == "precedence":
        if len(parameters) != 3:
            raise ValueError("Three_job_durations_required")
        durations = dict(zip(("wiring", "plastering", "painting"), parameters, strict=True))
        predecessors = {
            "wiring": [],
            "plastering": [] if cf else ["wiring"],
            "painting": [] if cf else ["plastering"],
        }
        finished = {}
        for name, duration in durations.items():
            finished[name] = duration + max((finished[p] for p in predecessors[name]), default=0)
        gold = max(finished.values())
        # Second oracle starts/finishes jobs by discrete event simulation.
        completed, running, current = set(), {}, 0
        while len(completed) != len(durations):
            for name, duration in durations.items():
                if (
                    name not in completed
                    and name not in running
                    and set(predecessors[name]) <= completed
                ):
                    running[name] = current + duration
            if not running:
                raise ValueError("Invalid_precedence_cycle")
            current = min(running.values())
            for name in list(running):
                if running[name] == current:
                    completed.add(name)
                    del running[name]
        second, method, independent = (
            current,
            "DAG_earliest_completion_times",
            "discrete_job_start_finish_event_simulation",
        )
        trace = {
            "finish_times": finished,
            "predecessors": predecessors,
            "event_completion_time": current,
        }
    elif family == "route":
        if len(parameters) != 4:
            raise ValueError("Four_directed_route_wait_times_required")
        direct, desk, desk_exit, kiosk = parameters
        graph = {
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
        start, target = ("lobby", cf), ("exit", True)
        distances, heap = {start: 0}, [(0, start)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost != distances[node]:
                continue
            for destination, weight in graph[node]:
                candidate = cost + weight
                if candidate < distances.get(destination, float("inf")):
                    distances[destination] = candidate
                    heapq.heappush(heap, (candidate, destination))
        gold = distances[target]
        # Enumerate simple resource-state paths without Dijkstra distances.
        path_costs = []

        def walk(node, seen, cost):
            if node == target:
                path_costs.append(cost)
                return
            for destination, weight in graph[node]:
                if destination not in seen:
                    walk(destination, seen | {destination}, cost + weight)

        walk(start, {start}, 0)
        second, method, independent = (
            min(path_costs),
            "resource_state_Dijkstra",
            "all_simple_resource_state_paths_DFS",
        )
        trace = {"has_key_initially": cf, "path_costs": sorted(path_costs), "routes_directed": True}
    elif family == "warranty":
        if len(parameters) != 3:
            raise ValueError("Warranty_total_dropped_overlap_required")
        total, dropped, overlap = parameters
        if not 0 < overlap <= dropped < total:
            raise ValueError("Valid_overlap_subset_required")
        gold = total if cf else total - dropped
        items = [
            {"faulty": True, "dropped": i < dropped, "manufacturing_fault": i < overlap}
            for i in range(total)
        ]
        covered = [
            i for i, item in enumerate(items) if item["faulty"] and (cf or not item["dropped"])
        ]
        second, method, independent = (
            len(covered),
            "set_difference_faulty_minus_excluded",
            "explicit_per_item_eligibility_enumeration",
        )
        trace = {
            "excludes_dropped": not cf,
            "covered_item_indices": covered,
            "manufacturing_overlap_is_subset_not_extra_items": True,
        }
    elif family == "weighted_mean":
        if len(parameters) != 4:
            raise ValueError("Two_counts_and_two_scores_required")
        n1, n2, score1, score2 = parameters
        current_n2 = n1 if cf else n2
        gold = Fraction(n1 * score1 + current_n2 * score2, n1 + current_n2)
        people = [score1 for _ in range(n1)] + [score2 for _ in range(current_n2)]
        second, method, independent = (
            Fraction(sum(people), len(people)),
            "exact_group_weighted_mean_Fraction",
            "explicit_individual_score_list_average",
        )
        trace = {"individual_scores": people, "second_group_count": current_n2}
    elif family == "debt_target":
        if len(parameters) != 3:
            raise ValueError("Principal_repaid_new_loan_required")
        principal, repaid, new_loan = parameters
        if repaid >= principal or principal - repaid <= new_loan:
            raise ValueError("Both_directions_must_leave_a_positive_target_debt")
        gold = principal - repaid + (new_loan if cf else -new_loan)
        loans = (
            [("Nora", "Ivan", principal), ("Nora", "Ivan", new_loan)]
            if cf
            else [("Nora", "Ivan", principal), ("Ivan", "Nora", new_loan)]
        )
        obligations = defaultdict(int)
        for lender, borrower, amount in loans:
            obligations[(borrower, lender)] += amount
        obligations[("Ivan", "Nora")] -= repaid
        second = obligations[("Ivan", "Nora")] - obligations[("Nora", "Ivan")]
        method, independent = (
            "signed_target_debt_arithmetic",
            "per_lender_borrower_account_ledger_then_net",
        )
        trace = {
            "last_loan_lender": "Nora" if cf else "Ivan",
            "Ivan_owes_Nora_before_netting": obligations[("Ivan", "Nora")],
            "Nora_owes_Ivan_before_netting": obligations[("Nora", "Ivan")],
        }
    else:
        if len(parameters) != 1 or parameters[0] >= 100:
            raise ValueError("Poison_probability_between_zero_and_one_hundred_required")
        (poison,) = parameters
        gold = 100 - poison if cf else 0
        outcomes = list(itertools.product(("poison", "no_poison"), repeat=1))
        probability = {"poison": Fraction(poison, 100), "no_poison": Fraction(100 - poison, 100)}
        alive_probability = sum(
            (probability[event] for (event,) in outcomes if cf and event == "no_poison"),
            Fraction(0),
        )
        second, method, independent = (
            alive_probability * 100,
            "declared_initial_life_state_probability",
            "enumerated_poison_event_survival_weighted_probability",
        )
        trace = {
            "alive_initially": cf,
            "poison_percent": poison,
            "no_revival_and_no_other_death": True,
        }
    if Fraction(gold) != Fraction(second):
        raise ValueError("Independent_exact_oracles_disagree")
    return {
        "answer": number(gold),
        "method": method,
        "independent_reference": independent,
        "independent_answer": number(second),
        "references_agree": True,
        "gold_only_not_model_behavior": True,
        "parameters": list(parameters),
        "counterfactual": cf,
        "trace": trace,
    }


def family_text(family: str, parameters: tuple, cf: bool) -> tuple[list[str], str, str]:
    """One factual sentence changes in CF; clean only reorders exact sentences."""
    if family == "precedence":
        a, b, c = parameters
        facts = [
            "A renovation has wiring, plastering and painting, each with its own crew, "
            "and all crews are ready at the same time.",
            f"Wiring takes {a} hours, plastering takes {b} hours, and painting takes {c} hours.",
            "There are no ordering requirements between the three jobs."
            if cf
            else "Plastering may start only after wiring finishes; "
            "painting may start only after plastering finishes.",
            "Each job runs without interruption once started, "
            "and crews never interfere with each other.",
        ]
        target, axis = (
            "What is the minimum number of hours until all three jobs are finished?",
            "ordering_required",
        )
    elif family == "route":
        direct, desk, desk_exit, kiosk = parameters
        facts = [
            f"The only directed walking routes are lobby to exit in {direct} minutes, "
            f"lobby to key desk in {desk} minutes, and key desk to exit in {desk_exit} minutes.",
            f"The lobby kiosk takes {kiosk} minutes to issue a personal key; "
            "the desk issues one immediately.",
            "The exit opens only with a personal key.",
            "You start in the lobby with a personal key."
            if cf
            else "You start in the lobby without a personal key.",
            "There are no other routes, and issuing a key does not move you between locations.",
        ]
        target, axis = (
            "What is the minimum number of minutes needed to get through the exit?",
            "initial_has_key",
        )
    elif family == "warranty":
        total, dropped, overlap = parameters
        facts = [
            f"A shop receives {total} faulty items; "
            f"exactly {dropped} have been dropped by their buyers.",
            f"Of the dropped items, {overlap} also have manufacturing faults.",
            "The warranty covers every faulty item, including items dropped by their buyers."
            if cf
            else "The warranty covers faulty items except any item dropped by its buyer, "
            "even if it also has a manufacturing fault.",
            "There are no other items or exclusions.",
        ]
        target, axis = (
            "How many of these faulty items are covered by the warranty?",
            "excludes_dropped",
        )
    elif family == "weighted_mean":
        n1, n2, a, b = parameters
        facts = [
            f"One class has {n1} pupils, each with a score of {a}.",
            f"Another class has {n1 if cf else n2} pupils, each with a score of {b}.",
            "These are the only pupils in the two classes.",
        ]
        target, axis = (
            "What is the average score across all pupils in the two classes?",
            "second_group_count",
        )
    elif family == "debt_target":
        principal, repaid, new_loan = parameters
        facts = [
            f"Nora lent Ivan {principal} dollars.",
            f"Ivan repaid {repaid} dollars of that loan.",
            f"The next week {'Nora lent Ivan' if cf else 'Ivan lent Nora'} {new_loan} dollars.",
            "Their debts in opposite directions cancel each other, "
            "and there are no other money exchanges.",
        ]
        target, axis = (
            "After netting, how many dollars does Ivan still owe Nora?",
            "last_loan_lender_and_borrower",
        )
    else:
        (poison,) = parameters
        facts = [
            "A cat is placed in a sealed box with a nuclear isotope, "
            "a vial of poison and a radiation detector.",
            f"The detector has a {poison}% chance of releasing poison before the box is opened.",
            "The cat was alive just before it was placed in the box."
            if cf
            else "The cat had already died that morning before it was placed in the box.",
            "Poison kills a living cat; otherwise it survives. "
            "Nothing can revive a dead cat, and there are no other causes of death.",
        ]
        target, axis = (
            "When the box is opened, what is the probability, in percent, that the cat is alive?",
            "alive_initially",
        )
    return facts, target, axis


def fresh_cases() -> list[dict]:
    cases = []
    for family, variants in PARAMETERS.items():
        for index, parameters in enumerate(variants, 1):
            pid = f"layerdata1007_{family}_v{index:02d}"
            trap_ref, cf_ref = (
                exact_reference(family, parameters),
                exact_reference(family, parameters, cf=True),
            )
            if trap_ref["answer"] == cf_ref["answer"]:
                raise ValueError("Counterfactual_must_change_the_gold")
            trap_facts, target, axis = family_text(family, parameters, False)
            cf_facts, cf_target, _ = family_text(family, parameters, True)
            changed = [
                i for i, (a, b) in enumerate(zip(trap_facts, cf_facts, strict=True)) if a != b
            ]
            if len(changed) != 1 or target != cf_target:
                raise ValueError("Exactly_one_CF_factual_sentence_and_unchanged_target_required")
            # Critical prerequisite/binding sentence is foregrounded, no solution.
            pivot = {
                "precedence": 2,
                "route": 3,
                "warranty": 2,
                "weighted_mean": 1,
                "debt_target": 2,
                "deadcat": 2,
            }[family]
            clean_order = [pivot] + [i for i in range(len(trap_facts)) if i != pivot]
            for condition in CONDITIONS:
                is_cf = condition == "counterfactual"
                facts = cf_facts if is_cf else trap_facts
                order = clean_order if condition == "clean" else list(range(len(facts)))
                ref = cf_ref if is_cf else trap_ref
                question = " ".join(facts[i] for i in order) + " " + target
                cases.append(
                    {
                        "case_id": f"{pid}__{condition}",
                        "pair_id": pid,
                        "template_id": family,
                        "semantic_group": family,
                        "primary_type": FAMILY_TYPES[family],
                        "family": FAMILY_TYPES[family],
                        "secondary_types": ["familiar"] if family == "deadcat" else [],
                        "condition": condition,
                        "split": "DISC" if index <= 2 else "HELD_SAME_FAMILY",
                        "variant_index": index,
                        "question": question,
                        "correct_answer": ref["answer"],
                        "lure_answer": trap_ref["answer"] if is_cf else cf_ref["answer"],
                        "factual_sentences": list(facts),
                        "presentation_order": list(order),
                        "question_target": target,
                        "oracle": copy.deepcopy(ref),
                        "mathematical_reference": copy.deepcopy(ref),
                        "counterfactual_axis": axis,
                        "counterfactual_changed_sentence_indices": changed if is_cf else [],
                        "same_facts_as_paired_trap": not is_cf,
                        "same_target_as_paired_trap": True,
                        "clean_manipulation": "same_exact_facts_order_only",
                        "source_authority": "exact_oracle_synthetic_not_frontier_reviewed",
                        "source_origin": "new_authored_formula_and_state_based_synthetic",
                        "source_scope": "fresh_same_structure_parameter_variation",
                        "source_split": "DISC" if index <= 2 else "HELD_SAME_FAMILY",
                        "evaluation_role": "prospective_same_family_parameter_screen",
                        "dataset": DATASET_KEY,
                        "model_behavior_validated": False,
                        "hypothesized_foil_observed": False,
                        "designated_foil_is_behaviorally_validated_lure": False,
                        "independent_final_test": False,
                        "independent_family_generalization": False,
                        "feature_selection_allowed": index <= 2,
                        "coarse_grid_member": index == 1,
                        "known_development": True,
                    }
                )
    return cases


def _read_source(path: str, root: Path) -> dict:
    raw = (root / path).read_bytes()
    if digest(raw) != SOURCE_PINS[path]:
        raise ValueError("Pinned_existing_question_source_asset_changed: " + path)
    return json.loads(raw)


def _source_case_map(source: dict) -> dict:
    if "cases" in source:
        cases = source["cases"]
    else:
        cases = [pair[condition] for pair in source["pairs"] for condition in ("trap", "clean")]
    return {case["case_id"]: case for case in cases}


def existing_probe_cases(root: Path = ROOT) -> tuple[list[dict], dict]:
    root, cases, manifests = Path(root), [], {}
    sources = {path: _read_source(path, root) for path in SOURCE_PINS}
    case_maps = {path: _source_case_map(value) for path, value in sources.items()}
    cache = {}

    def load_run(run_path):
        if run_path in cache:
            return cache[run_path]
        response_path, config_path = (
            run_path + "/artifacts/baselines.json",
            run_path + "/config.toml",
        )
        raw, config_raw = (root / response_path).read_bytes(), (root / config_path).read_bytes()
        responses, config = json.loads(raw), tomllib.loads(config_raw.decode())
        manifests[run_path] = {
            "baseline_path": response_path,
            "baseline_sha256": digest(raw),
            "config_path": config_path,
            "config_sha256": digest(config_raw),
            "FULL_archive_present": (root / run_path / "artifacts.zip").is_file(),
            "dense_tensor_source_audit_recomputed_by_this_builder": False,
        }
        cache[run_path] = (responses, config)
        return responses, config

    for source_path, pid, run_path, trap_expected, gold_expected, followup in PROBE_SPECS:
        pair_cases = [
            c
            for c in case_maps[source_path].values()
            if c.get("pair_id") == pid and c.get("condition") in ("trap", "clean")
        ]
        if len(pair_cases) != 2 or {c["condition"] for c in pair_cases} != {"trap", "clean"}:
            raise ValueError("Exactly_one_original_trap_and_clean_required: " + pid)
        rows, config = load_run(run_path)
        for original in sorted(pair_cases, key=lambda c: (c["condition"] != "trap", c["case_id"])):
            condition, cid = original["condition"], original["case_id"]
            off = [r for r in rows if r["case_id"] == cid and r["enable_thinking"] is False]
            on = [r for r in rows if r["case_id"] == cid and r["enable_thinking"] is True]
            if len(off) != 1 or len(on) != 1:
                raise ValueError("Exact_complete_original_OFF_and_ON_record_required: " + cid)
            expected = trap_expected if condition == "trap" else gold_expected
            if (
                off[0]["answer"] != expected
                or original["correct_answer"] != gold_expected
                or off[0]["hit_max_tokens"]
            ):
                raise ValueError("Known_prior_OFF_behavior_or_gold_changed: " + cid)
            if condition == "clean" and off[0]["evaluation_label"] != "correct":
                raise ValueError("Prior_clean_must_be_completed_correct")
            old_question = original["question"]
            question, removed = canonical_question(old_question)
            baseline_prompt = off[0]["prompt"]
            if canonical_question(baseline_prompt)[0] != question:
                raise ValueError("Source_baseline_prompt_and_literal_question_disagree: " + cid)
            followup_row = None
            if followup:
                retry_rows, _ = load_run(followup)
                matches = [
                    r for r in retry_rows if r["case_id"] == cid and r["enable_thinking"] is True
                ]
                if condition == "trap" and len(matches) != 1:
                    raise ValueError("Expected_single_trap_ON8192_followup_required")
                if matches:
                    followup_row = {
                        "run_path": followup,
                        "answer": matches[0]["answer"],
                        "label": matches[0]["evaluation_label"],
                        "hit_max_tokens": matches[0]["hit_max_tokens"],
                        "output_tokens": matches[0].get("output_tokens"),
                    }
            record = {
                "case_id": cid,
                "pair_id": pid,
                "template_id": original.get("template_id", original.get("semantic_group", pid)),
                "semantic_group": original.get("semantic_group", pid),
                "primary_type": original["primary_type"],
                "family": original["primary_type"],
                "condition": condition,
                "split": "exploratory_probe",
                "question": question,
                "correct_answer": original["correct_answer"],
                "lure_answer": original["lure_answer"],
                "source_authority": "pinned_existing_question_and_27B_baseline_posthoc_selection",
                "source_asset_path": source_path,
                "source_asset_sha256": SOURCE_PINS[source_path],
                "source_case_id": cid,
                "source_original_family": original.get("family", original["primary_type"]),
                "source_original_question": old_question,
                "source_original_prompt": baseline_prompt,
                "source_asset_prompt": original.get("prompt"),
                "source_historical_question_before_normalization": original.get("source_question"),
                "source_historical_prompt_before_normalization": original.get("source_prompt"),
                "canonical_question_policy": "strip_exact_terminal_output_instruction_only",
                "removed_terminal_instruction": removed,
                "source_baseline_regime": {
                    "model": copy.deepcopy(config.get("model", {})),
                    "generation": copy.deepcopy(config.get("generation", {})),
                    "probe": copy.deepcopy(config.get("probe", {})),
                    "OFF_answer": off[0]["answer"],
                    "OFF_label": off[0]["evaluation_label"],
                    "ON_answer": on[0]["answer"],
                    "ON_label": on[0]["evaluation_label"],
                    "ON_hit_max_tokens": on[0]["hit_max_tokens"],
                    "ON8192_followup": followup_row,
                    "run_path": run_path,
                },
                "prior_source_input_reproduction_guaranteed": False,
                "new_common_runtime_regime_revalidation_required": True,
                "selection_basis": "posthoc_prior_OFF_wrong_clean_correct_not_independent_test",
                "source_CF_included_in_this_existing_probe_pair": False,
                "oracle": copy.deepcopy(
                    original.get(
                        "mathematical_reference",
                        {
                            "method": "preserved_original_dataset_gold_not_newly_model_verified",
                            "answer": original["correct_answer"],
                        },
                    )
                ),
                "evaluation_role": "known_probe_new_prompt_regime_revalidation",
                "dataset": DATASET_KEY,
                "model_behavior_validated": False,
                "prior_behavior_validated_in_original_regime": True,
                "independent_final_test": False,
                "independent_family_generalization": False,
                "feature_selection_allowed": True,
                "known_development": True,
                "coarse_grid_member": True,
            }
            cases.append(record)
    return cases, manifests


def numeric_controls() -> list[dict]:
    cases = []
    for identifier, question, answer in CONTROL_SPECS:
        cid = "layerdata1007_control_" + identifier
        cases.append(
            {
                "case_id": cid,
                "pair_id": cid,
                "template_id": "normal_numeric_control",
                "semantic_group": "normal_numeric_control",
                "primary_type": "relation",
                "family": "relation",
                "condition": "numeric_control",
                "split": "numeric_control",
                "question": question,
                "correct_answer": str(answer),
                "lure_answer": str(answer + 1),
                "foil_semantics": "placeholder_non_gold_not_validated_trap_answer",
                "source_authority": "authored_elementary_arithmetic_with_exact_reference",
                "oracle": {
                    "method": "elementary_integer_arithmetic",
                    "answer": str(answer),
                    "gold_only_not_model_behavior": True,
                },
                "evaluation_role": "normal_arithmetic_answer_bias_and_damage_control",
                "dataset": DATASET_KEY,
                "model_behavior_validated": False,
                "independent_final_test": False,
                "independent_family_generalization": False,
                "feature_selection_allowed": False,
                "known_development": True,
                "coarse_grid_member": False,
            }
        )
    return cases


def build_asset(*, root: Path = ROOT) -> dict:
    probes, manifests = existing_probe_cases(root)
    fresh, controls = fresh_cases(), numeric_controls()
    old_literals = {
        canonical_question(c["question"])[0]
        for path in SOURCE_PINS
        for c in _source_case_map(_read_source(path, Path(root))).values()
    }
    if any(c["question"] in old_literals for c in fresh):
        raise ValueError("Fresh_literal_questions_must_not_reuse_existing_source_inputs")
    cases = probes + fresh + controls
    asset = {
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "cases": cases,
        "existing_probe_cases": [c["case_id"] for c in probes],
        "fresh_synthetic_case_ids": [c["case_id"] for c in fresh],
        "numeric_control_case_ids": [c["case_id"] for c in controls],
        "counts": {
            "all_inputs": 100,
            "existing_probe_inputs": 16,
            "existing_probe_pairs": 8,
            "fresh_inputs": 72,
            "fresh_triplets": 24,
            "fresh_semantic_families": 6,
            "fresh_discovery_triplets": 12,
            "fresh_same_family_heldout_triplets": 12,
            "numeric_controls": 12,
            "coarse_grid_inputs": 34,
        },
        "primary_type_counts": dict(sorted(Counter(c["primary_type"] for c in cases).items())),
        "existing_probe_pair_primary_type_counts": {
            "premise": 6,
            "role": 1,
            "familiar": 1,
            "relation": 0,
        },
        "fresh_family_primary_type_counts": {"premise": 4, "role": 1, "relation": 1, "familiar": 0},
        "same_data_models": list(MODELS),
        "source_asset_pins": dict(SOURCE_PINS),
        "existing_source_baseline_manifests": manifests,
        "new_runtime_suffix_is_not_embedded_in_question": True,
        "model_prompt_fields": ["question"],
        "independent_external_benchmark": False,
        "frontier_generated_or_reviewed": False,
        "fresh_literal_inputs_reuse_source_questions": False,
        "behavior_validated_in_new_regime": False,
        "selection_and_split_policy": "old8_posthoc; fresh_v01_v02_DISC; v03_v04_HELD_SAME_FAMILY",
        "interpretation_limit": LIMIT,
    }
    _basic_validate(asset)
    return asset


def _basic_validate(asset: dict) -> None:
    cases = asset["cases"]
    if len(cases) != 100 or len({c["case_id"] for c in cases}) != 100:
        raise ValueError("Exactly_100_unique_inputs_required")
    required = (
        "case_id",
        "pair_id",
        "template_id",
        "semantic_group",
        "primary_type",
        "condition",
        "split",
        "question",
        "correct_answer",
        "lure_answer",
        "source_authority",
    )
    for c in cases:
        if any(not isinstance(c.get(key), str) or not c[key].strip() for key in required):
            raise ValueError("Nonempty_exact_question_and_case_metadata_required")
        if c["family"] != c["primary_type"] or c["primary_type"] not in (
            "relation",
            "premise",
            "role",
            "familiar",
        ):
            raise ValueError("Runtime_family_must_match_primary_type")
        if canonical_question(c["question"])[0] != c["question"] or "\nAnswer:" in c["question"]:
            raise ValueError("Runtime_numeric_suffix_must_not_be_embedded_in_question")
        if c["correct_answer"] == c["lure_answer"]:
            raise ValueError("Gold_and_hypothesized_foil_must_differ")
        number(Fraction(c["correct_answer"]))
        number(Fraction(c["lure_answer"]))
    by_pair = defaultdict(list)
    for c in cases:
        if c["case_id"] in asset["fresh_synthetic_case_ids"]:
            by_pair[c["pair_id"]].append(c)
    if len(by_pair) != 24:
        raise ValueError("Exactly_24_fresh_triplets_required")
    for pair in by_pair.values():
        rows = {c["condition"]: c for c in pair}
        if set(rows) != set(CONDITIONS) or len(pair) != 3:
            raise ValueError("Exactly_trap_clean_counterfactual_required")
        trap, clean, cf = (rows[c] for c in CONDITIONS)
        if (
            trap["factual_sentences"] != clean["factual_sentences"]
            or trap["correct_answer"] != clean["correct_answer"]
        ):
            raise ValueError("Clean_must_preserve_exact_facts_and_gold")
        if (
            cf["correct_answer"] != trap["lure_answer"]
            or len(cf["counterfactual_changed_sentence_indices"]) != 1
        ):
            raise ValueError("One_premise_CF_must_turn_trap_foil_into_gold")
        for row in pair:
            literal = (
                " ".join(row["factual_sentences"][i] for i in row["presentation_order"])
                + " "
                + row["question_target"]
            )
            if literal != row["question"]:
                raise ValueError("Rendered_question_must_match_facts_and_target_metadata")


def validate_asset(asset: dict, *, root: Path = ROOT) -> None:
    _basic_validate(asset)
    # Full deterministic reconstruction protects text, splits, source hashes,
    # provenance and golds together; it never calls a model or edits files.
    if encoded(asset) != encoded(build_asset(root=root)):
        raise ValueError("Exact_deterministic_asset_reconstruction_required")


def materialize(*, root: Path = ROOT) -> dict:
    asset = build_asset(root=root)
    validate_asset(asset, root=root)
    target, raw = Path(root) / ASSET_PATH, encoded(asset)
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("Existing_immutable_dataset_must_not_be_overwritten")
        status = "already_identical"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(raw)
        status = "created"
    return {"status": status, "path": ASSET_PATH, "sha256": digest(raw), "counts": asset["counts"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Materialize only after source review; refuse changed existing asset.",
    )
    args = parser.parse_args(argv)
    if args.prepare:
        info = materialize()
    else:
        asset = build_asset()
        validate_asset(asset)
        info = {
            "status": "pure_verified_not_materialized",
            "path": ASSET_PATH,
            "sha256": digest(encoded(asset)),
            "counts": asset["counts"],
            "primary_type_counts": asset["primary_type_counts"],
        }
    print(json.dumps(info, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
