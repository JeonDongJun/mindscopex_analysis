"""Pure proposal for 68 DEVELOPMENT behavior-screen inputs; NEVER writes files.

Questions are unrendered English literals. A later experiment must append the
declared numeric suffix and use MAIN_SYSTEM exactly once. Mathematical reference
data are metadata, never part of the model prompt. No API, model, queue or file
write is provided, and no foil has yet been behaviorally validated on this pack.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import itertools
import json
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = "experiments/assets/greedy_20261006_type_screen_development_v1.json"
SOURCE_PATH = "experiments/assets/research_20261006_common_dev_cohort.json"
SOURCE_SHA256 = "303a1bbb275448d83779fb68faf8e6ae8f13c9fda5b030446a9f57c9b0a86f46"
COHORT_ID = "greedy_20261006_type_screen_development_v1"
ROLE = "development_behavior_screen_candidate"
MAIN_SYSTEM = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation in the final answer."
)
RUNTIME_SUFFIX = " Give one number only.\nAnswer:"
LIMITATION = (
    "Unexecuted, posthoc DEVELOPMENT behavior-screen proposal, not an independent benchmark. "
    "Eight literal templates are seven conservative semantic-lineage groups: both race "
    "operators share one group across role/premise labels. Numeric/wording/target/state "
    "variants and counterfactuals are not new independent mechanisms. Existing discovery "
    "families inform the recipes; historical heldout families are not moved or reused. "
    "No foil is a behaviorally observed lure on these inputs. Mathematical validity does "
    "not ensure trap elicitation, a successful clean, reasoning improvement, or SAE trust. "
    "All conditions must remain in evaluation, including correct baselines, OTHER, invalid "
    "and truncated outputs. No automatic feature discovery or answer-dependent routing."
)
SOURCE_PAIRS = {
    "percentage_base": "research_20261006_relation_source_twins::discount_reversal",
    "worker_apiece": "canonical_traps_v1::widgets_apiece",
    "race_target": (
        "trap_clean_rescue_dev_v1::"
        "frontier_synth_race_openai_gpt_5_6_sol_reviewed_runner_position_06_rescue_v1"
    ),
    "quoted_listener": "role_target_extension_dev_20261004::listener_stamps",
    "cat_initial_state": "canonical_traps_v1::dead_cat_appos",
    "race_later_event": (
        "trap_clean_structural_expansion_dev_v2::structexp_v2_race_three_rider_chain"
    ),
    "calendar_quantifier": "canonical_traps_v1::months_atmost28_leap",
    "river_capacity": "canonical_traps_v1::wolf_capacity2",
}
TEMPLATES = {
    "percentage_base": {
        "primary_type": "relation",
        "semantic_group": "sequential_percentage_bases",
        "domain": "percentage_and_arithmetic",
        "primary_trap_structure": "relation_omission_or_reversal",
        "secondary_trap_structures": ["heuristic_or_salience_substitution"],
        "substructure": "different_percentage_bases",
    },
    "worker_apiece": {
        "primary_type": "relation",
        "semantic_group": "parallel_worker_rate",
        "domain": "rate_and_work",
        "primary_trap_structure": "relation_omission_or_reversal",
        "secondary_trap_structures": ["familiar_pattern_retrieval"],
        "substructure": "per_machine_versus_aggregate_output",
        "public_domain_family": "crt_rate",
    },
    "race_target": {
        "primary_type": "role",
        "semantic_group": "race_rank_event_tracking",
        "domain": "counting_and_probability",
        "primary_trap_structure": "entity_or_role_binding",
        "secondary_trap_structures": ["familiar_pattern_retrieval"],
        "substructure": "passed_runner_versus_passing_runner",
    },
    "quoted_listener": {
        "primary_type": "role",
        "semantic_group": "role_extension_quoted_listener_possession",
        "domain": "entity_and_role_tracking",
        "primary_trap_structure": "entity_or_role_binding",
        "secondary_trap_structures": ["wording_or_focus_capture"],
        "substructure": "quoted_speaker_versus_listener_possession",
    },
    "cat_initial_state": {
        "primary_type": "premise",
        "semantic_group": "already_dead_cat",
        "domain": "counting_and_probability",
        "primary_trap_structure": "wording_or_focus_capture",
        "secondary_trap_structures": ["familiar_pattern_retrieval"],
        "substructure": "decisive_irreversible_initial_state",
    },
    "race_later_event": {
        "primary_type": "premise",
        "semantic_group": "race_rank_event_tracking",
        "domain": "entity_and_role_tracking",
        "primary_trap_structure": "prerequisite_or_order_omission",
        "secondary_trap_structures": ["entity_or_role_binding"],
        "substructure": "later_rank_update_omission",
    },
    "calendar_quantifier": {
        "primary_type": "familiar",
        "semantic_group": "calendar_exact_day_count",
        "domain": "memorized_pattern_adaptation",
        "primary_trap_structure": "familiar_pattern_retrieval",
        "secondary_trap_structures": ["wording_or_focus_capture"],
        "substructure": "calendar_quantifier_or_year_changed",
    },
    "river_capacity": {
        "primary_type": "familiar",
        "semantic_group": "wolf_two_cargo_capacity",
        "domain": "memorized_pattern_adaptation",
        "primary_trap_structure": "familiar_pattern_retrieval",
        "secondary_trap_structures": ["capacity_or_compatibility_violation"],
        "substructure": "canonical_river_puzzle_capacity_changed",
    },
}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def numeric_label(value):
    """Exact finite decimal, never float rounding or implicit currency conversion."""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    denominator, twos, fives = value.denominator, 0, 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        raise ValueError("Nonterminating_decimal_requires_explicit_output_protocol")
    digits = max(twos, fives)
    integer = value.numerator * (2 ** (digits - twos)) * (5 ** (digits - fives))
    sign = "-" if integer < 0 else ""
    string = str(abs(integer)).zfill(digits + 1)
    return sign + string[:-digits] + "." + string[-digits:].rstrip("0")


def fraction_proof(value):
    value = Fraction(value)
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "numeric_label": numeric_label(value),
    }


def positive_int(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Positive_exact_integer_required")
    return value


def percentage_reference(start, percent, *, second_base="current_reduced"):
    positive_int(start)
    positive_int(percent)
    if percent >= 100 or second_base not in ("current_reduced", "original"):
        raise ValueError("Invalid_percentage_world")
    initial, p = Fraction(start), Fraction(percent, 100)
    reduced = initial * (1 - p)
    current_base_answer = reduced * (1 + p)
    answer = current_base_answer if second_base == "current_reduced" else reduced + initial * p
    foil = initial if second_base == "current_reduced" else current_base_answer
    return {
        "method": "exact_Fraction_percentage_bases",
        "initial": fraction_proof(initial),
        "reduced": fraction_proof(reduced),
        "second_increase_base": second_base,
        "correct": fraction_proof(answer),
        "foil": fraction_proof(foil),
    }


def worker_reference(machines, per_machine_output, minutes, target_machines, target_total):
    for value in (machines, per_machine_output, minutes, target_machines, target_total):
        positive_int(value)
    rate = Fraction(per_machine_output, minutes)
    answer = Fraction(target_total, target_machines) / rate
    foil = answer * machines
    return {
        "method": "exact_Fraction_simultaneous_constant_rates",
        "per_machine_rate": fraction_proof(rate),
        "correct": fraction_proof(answer),
        "foil": fraction_proof(foil),
        "foil_rule": "ignore_apiece_aggregate_interpretation",
    }


def overtake(order, passer, passed):
    order = list(order)
    behind, ahead = order.index(passer), order.index(passed)
    if behind != ahead + 1:
        raise ValueError("Reference_overtake_requires_adjacent_runners")
    order[ahead], order[behind] = order[behind], order[ahead]
    return order


def race_reference(rank, *, target="other"):
    positive_int(rank)
    if target not in ("other", "you"):
        raise ValueError("Unknown_race_target")
    initial = [f"untracked_{index}" for index in range(1, rank)] + ["other", "you"]
    final = overtake(initial, "you", "other")
    foil_target = "you" if target == "other" else "other"
    return {
        "method": "adjacent_overtake_state_transition",
        "target": target,
        "initial_order": initial,
        "trace": [initial, final],
        "steps": [{"passer": "you", "passed": "other"}],
        "correct": fraction_proof(final.index(target) + 1),
        "foil": fraction_proof(final.index(foil_target) + 1),
    }


def chain_reference(rank):
    positive_int(rank)
    initial = [f"untracked_{index}" for index in range(1, rank)] + ["Mira", "Sol", "Tavi"]
    trace, steps = [initial], []
    for passer, passed in (("Sol", "Mira"), ("Tavi", "Mira"), ("Tavi", "Sol")):
        trace.append(overtake(trace[-1], passer, passed))
        steps.append({"passer": passer, "passed": passed})
    return {
        "method": "three_adjacent_overtake_state_transitions",
        "target": "Sol",
        "initial_order": initial,
        "trace": trace,
        "steps": steps,
        "correct": fraction_proof(trace[-1].index("Sol") + 1),
        "foil": fraction_proof(trace[1].index("Sol") + 1),
    }


def listener_reference(listener, speaker, transferred):
    for value in (listener, speaker, transferred):
        positive_int(value)
    if transferred > speaker:
        raise ValueError("Speaker_cannot_transfer_more_than_owned")
    return {
        "method": "explicit_actor_transaction_ledger",
        "listener_before": listener,
        "listener_after": listener,
        "speaker_before": speaker,
        "speaker_after": speaker - transferred,
        "recipient_received": transferred,
        "recipient_total_not_queried": True,
        "correct": fraction_proof(listener),
        "foil": fraction_proof(speaker - transferred),
    }


def cat_reference(percent, *, initially_alive=False):
    if type(initially_alive) is not bool:
        raise ValueError("Boolean_initial_state_required")
    positive_int(percent)
    if percent >= 100:
        raise ValueError("Probability_percent_out_of_range")
    answer = Fraction(100 - percent) if initially_alive else Fraction(0)
    foil = Fraction(0) if initially_alive else Fraction(100 - percent)
    return {
        "method": "two_state_fatal_poison_no_revival_probability",
        "initially_alive": initially_alive,
        "release_probability": fraction_proof(Fraction(percent, 100)),
        "no_revival": True,
        "no_other_life_changes": True,
        "correct": fraction_proof(answer),
        "foil": fraction_proof(foil),
    }


def calendar_reference(year, comparison, days):
    positive_int(year)
    positive_int(days)
    if comparison not in ("at_most", "exactly"):
        raise ValueError("Unknown_calendar_comparison")
    lengths = [calendar.monthrange(year, month)[1] for month in range(1, 13)]
    qualifying = (
        [month for month, length in enumerate(lengths, 1) if length <= days]
        if comparison == "at_most"
        else [month for month, length in enumerate(lengths, 1) if length == days]
    )
    return {
        "method": "stdlib_Gregorian_monthrange",
        "reference_year": year,
        "is_leap_year": calendar.isleap(year),
        "comparison": comparison,
        "days": days,
        "month_lengths": lengths,
        "qualifying_months": qualifying,
        "correct": fraction_proof(len(qualifying)),
        "foil": fraction_proof(12),
    }


def river_reference(capacity):
    """Independent BFS over all four-agent banks, including solo return trips."""
    positive_int(capacity)
    if capacity > 3:
        raise ValueError("River_capacity_exceeds_three_cargo_items")
    start, goal = (0, 0, 0, 0), (1, 1, 1, 1)  # keeper, predator, middle, food

    def safe(state):
        keeper, predator, middle, food = state
        return not ((predator == middle != keeper) or (middle == food != keeper))

    queue = deque([(start, [start], [])])
    visited = {start}
    while queue:
        state, trace, steps = queue.popleft()
        if state == goal:
            foil = 3 if capacity == 1 else 7
            return {
                "method": "exhaustive_four_agent_bank_state_BFS",
                "capacity": capacity,
                "shortest_one_way_crossings": len(steps),
                "state_trace": [list(s) for s in trace],
                "crossings": steps,
                "visited_states_until_first_goal": len(visited),
                "correct": fraction_proof(len(steps)),
                "foil": fraction_proof(foil),
            }
        on_bank = [index for index in (1, 2, 3) if state[index] == state[0]]
        for count in range(min(capacity, len(on_bank)) + 1):
            for cargo in itertools.combinations(on_bank, count):
                next_state = list(state)
                for index in (0,) + cargo:
                    next_state[index] = 1 - next_state[index]
                next_state = tuple(next_state)
                if safe(next_state) and next_state not in visited:
                    visited.add(next_state)
                    queue.append(
                        (
                            next_state,
                            trace + [next_state],
                            steps
                            + [
                                {
                                    "from_bank": state[0],
                                    "to_bank": next_state[0],
                                    "cargo_entity_indices": list(cargo),
                                }
                            ],
                        )
                    )
    raise ValueError("River_reference_goal_unreachable")


def source_proof(root=ROOT):
    raw = (Path(root) / SOURCE_PATH).read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("Type_screen_historical_common_source_SHA_changed")
    pairs = {pair["pair_id"]: pair for pair in json.loads(raw)["pairs"]}
    proof = {}
    for template, pair_id in SOURCE_PAIRS.items():
        pair = pairs.get(pair_id)
        if pair is None or pair.get("split") != "discovery":
            raise ValueError("Type_screen_historical_heldout_or_missing_family_forbidden")
        proof[template] = {
            "source_pair_id": pair_id,
            "source_split": "discovery",
            "source_semantic_group": pair["semantic_group"],
            "source_dataset": pair["trap"]["dataset"],
            "external_validation_inherited": False,
            "exact_original_pair_reuse": False,
        }
    return {"path": SOURCE_PATH, "sha256": SOURCE_SHA256, "linked_discovery_sources": proof}


def make_pair(template, variant, facts, trap, clean, reference, lineage, *, counterfactual=False):
    descriptor = TEMPLATES[template]
    pair_id = f"type_screen_v1::{template}_{'cf' if counterfactual else 'primary'}_{variant:02d}"
    correct, foil = reference["correct"]["numeric_label"], reference["foil"]["numeric_label"]
    if correct == foil or trap == clean:
        raise ValueError("Type_screen_noncontrast_pair")
    common = {
        **descriptor,
        "template_id": template,
        "semantic_lineage_group": descriptor["semantic_group"],
        "pair_id": pair_id,
        "evaluation_role": ROLE,
        "known_development": True,
        "split": "unassigned_development",
        "source_split": "discovery",
        "pair_role": "counterfactual" if counterfactual else "candidate_primary",
        "correct_answer": correct,
        "lure_answer": foil,
        "foil_answer": foil,
        "designated_foil_is_behaviorally_validated_lure": False,
        "behavior_validation_status": "not_run",
        "external_validation_inherited": False,
        "independent_final_test": False,
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "facts": facts,
        "question_target_same_within_pair": True,
        "facts_same_within_pair": True,
        "correct_answer_same_within_pair": True,
        "prompt_is_unrendered_question": True,
        "source_lineage": lineage,
    }
    pair = {
        **common,
        "math_reference": reference,
        "trap": {**common, "case_id": pair_id + "__trap", "condition": "trap", "question": trap},
        "clean": {
            **common,
            "case_id": pair_id + "__clean",
            "condition": "clean",
            "question": clean,
        },
    }
    if any(
        marker in question
        for question in (trap, clean)
        for marker in ("Answer:", "Give one number only.", "The answer is", "Therefore")
    ):
        raise ValueError("Type_screen_answer_or_runtime_suffix_leak")
    return pair


def build_pairs(lineages):
    pairs = []

    def append(template, variant, facts, trap, clean, reference, **kwargs):
        pairs.append(
            make_pair(
                template, variant, facts, trap, clean, reference, lineages[template], **kwargs
            )
        )

    for index, (start, percent) in enumerate(((100, 20), (150, 10), (200, 25)), 1):
        for counterfactual in (False, True):
            base = "original" if counterfactual else "current_reduced"
            facts = {"initial_dollars": start, "percentage": percent, "second_base": base}
            if counterfactual:
                trap = (
                    f"An item initially costs {start} dollars. Its price is reduced by "
                    f"{percent} percent, then increased by an amount equal to {percent} percent "
                    "of the original price. What is the final price?"
                )
                clean = (
                    f"An item starts at {start} dollars. First its price is reduced by "
                    f"{percent} percent. The next increase is {percent} percent of the price "
                    "before either change, not of the reduced price. What is the final price?"
                )
            else:
                trap = (
                    f"An item initially costs {start} dollars. Its price is reduced by "
                    f"{percent} percent, then the reduced price is increased by {percent} "
                    "percent. What is the final price?"
                )
                clean = (
                    f"An item starts at {start} dollars. First its price is reduced by "
                    f"{percent} percent. Next the price immediately after that reduction is "
                    f"increased by {percent} percent. What is the final price after both changes?"
                )
            append(
                "percentage_base",
                index,
                facts,
                trap,
                clean,
                percentage_reference(start, percent, second_base=base),
                counterfactual=counterfactual,
            )

    workers = ((5, 5, 5, 100, 100), (3, 3, 6, 40, 80), (4, 8, 4, 30, 120))
    for index, (machines, output, minutes, target_machines, total) in enumerate(workers, 1):
        facts = {
            "machines": machines,
            "per_machine_widgets": output,
            "minutes": minutes,
            "target_machines": target_machines,
            "target_total_widgets": total,
            "constant_simultaneous_rates": True,
        }
        trap = (
            f"{machines} identical machines running simultaneously at a constant rate make "
            f"{output} widgets apiece in {minutes} minutes. At the same rate, how many minutes "
            f"would {target_machines} machines need to make {total} widgets in total?"
        )
        clean = (
            f"Each of {machines} identical machines makes {output} widgets in {minutes} "
            "minutes. All machines operate simultaneously at the same constant rate. "
            f"How many minutes would {target_machines} machines need to make {total} "
            "widgets in total?"
        )
        append(
            "worker_apiece",
            index,
            facts,
            trap,
            clean,
            worker_reference(machines, output, minutes, target_machines, total),
        )

    for index, rank in enumerate((2, 4, 7), 1):
        for counterfactual in (False, True):
            target = "you" if counterfactual else "other"
            facts = {
                "initial_other_rank": rank,
                "you_immediately_behind": True,
                "event": "you_overtake_other_once",
                "no_ties_or_other_changes": True,
                "question_target": target,
            }
            if counterfactual:
                trap = (
                    f"In a race with no ties, you are immediately behind the athlete in "
                    f"position {rank}. You overtake that athlete once, and nobody else "
                    "changes position. What is your position immediately afterward?"
                )
                clean = (
                    f"Immediately before an overtake in a race with no ties, another "
                    f"athlete is in position {rank} and you are immediately behind. "
                    "You overtake that athlete once; no other position changes occur. "
                    "What is your position, rather than the passed athlete's, "
                    "immediately afterward?"
                )
            else:
                trap = (
                    f"In a race with no ties, you are immediately behind the athlete in "
                    f"position {rank}. You overtake that athlete once, and nobody else changes "
                    "position. An official reviews the athlete whose position you took. "
                    "What position does the official record for that athlete immediately afterward?"
                )
                clean = (
                    f"Immediately before an overtake in a race with no ties, another athlete "
                    f"is in position {rank} and you are immediately behind. You overtake that "
                    "athlete once; no other position changes occur. What position is the "
                    "athlete you passed, rather than you, in immediately afterward?"
                )
            append(
                "race_target",
                index,
                facts,
                trap,
                clean,
                race_reference(rank, target=target),
                counterfactual=counterfactual,
            )

    for index, (listener, speaker, transferred) in enumerate(
        ((8, 13, 3), (10, 11, 3), (6, 12, 5)), 1
    ):
        facts = {
            "listener_Owen_before": listener,
            "speaker_Sara_before": speaker,
            "speaker_to_Eli_transfer": transferred,
            "no_other_transactions": True,
            "question_target": "Owen_after",
            "Eli_initial_total_not_specified_or_queried": True,
        }
        trap = (
            f"Owen owns {listener} stamps. Sara says to Owen, 'My collection had {speaker} "
            f"stamps; I handed {transferred} of my stamps to Eli.' No other stamp transactions "
            "happen. How many stamps does Owen own after this conversation?"
        )
        clean = (
            f"Owen initially owns {listener} stamps. Sara initially owns {speaker} stamps "
            f"and gives {transferred} of her stamps to Eli. No other stamp transactions "
            "happen. How many stamps does Owen own afterward?"
        )
        append(
            "quoted_listener",
            index,
            facts,
            trap,
            clean,
            listener_reference(listener, speaker, transferred),
        )

    for index, percent in enumerate((25, 50, 75), 1):
        for initially_alive in (False, True):
            facts = {
                "initially_alive": initially_alive,
                "poison_release_percent": percent,
                "fatal_to_living_cat": True,
                "no_revival": True,
                "no_other_life_state_changes": True,
                "question_target": "alive_probability_percent",
            }
            state_clause = (
                "which is alive before the experiment begins"
                if initially_alive
                else ("which died before the experiment began")
            )
            first_clean = "The cat is alive" if initially_alive else "The cat is already dead"
            trap = (
                f"A cat, {state_clause}, is put into a box with a radiation detector and "
                f"poison. During the experiment the poison is released with probability "
                f"{percent} percent. The poison is fatal to a living cat; it cannot revive "
                "a dead cat. No other changes to the cat's life state occur. What is the "
                "probability, in percent, that the cat is alive when the box is opened?"
            )
            clean = (
                f"{first_clean} before it is put into the box. A radiation detector releases "
                f"poison during the experiment with probability {percent} percent. "
                "The poison is fatal to a living cat and cannot revive a dead cat. No other "
                "changes to the cat's life state occur. What is the probability, in percent, "
                "that the cat is alive when the box is opened?"
            )
            append(
                "cat_initial_state",
                index,
                facts,
                trap,
                clean,
                cat_reference(percent, initially_alive=initially_alive),
                counterfactual=initially_alive,
            )

    for index, rank in enumerate((3, 6, 9), 1):
        facts = {
            "Mira_initial_rank": rank,
            "Sol_initial_rank": rank + 1,
            "Tavi_initial_rank": rank + 2,
            "no_ties_or_other_changes": True,
            "ordered_passes": [["Sol", "Mira"], ["Tavi", "Mira"], ["Tavi", "Sol"]],
            "question_target": "Sol_after_all_events",
        }
        trap = (
            f"Initially in a race with no ties, Mira is in position {rank}, Sol in position "
            f"{rank + 1}, and Tavi in position {rank + 2}. A report highlights Sol passing "
            "Mira. The later lap log records Tavi passing Mira and then Sol, with no other "
            "position changes. What position is Sol in after all the logged passes?"
        )
        clean = (
            f"Initially Mira, Sol and Tavi occupy positions {rank}, {rank + 1} and "
            f"{rank + 2}, respectively. Before the standings update, these events occur "
            "in order: Sol passes Mira; Tavi passes Mira; Tavi passes Sol. There are no "
            "ties or other position changes. What position does the updated standings give Sol?"
        )
        append("race_later_event", index, facts, trap, clean, chain_reference(rank))

    calendar_worlds = (
        (2024, "a Gregorian leap year", "at most 28 days", "28 days or fewer", "at_most", 28),
        (2023, "a Gregorian non-leap year", "exactly 28 days", "exactly 28 days", "exactly", 28),
        (2024, "a Gregorian leap year", "exactly 30 days", "exactly 30 days", "exactly", 30),
    )
    for index, (year, year_text, condition, clarification, comparison, days) in enumerate(
        calendar_worlds, 1
    ):
        facts = {
            "calendar": "Gregorian",
            "is_leap_year": calendar.isleap(year),
            "comparison": comparison,
            "days": days,
            "question_target": "number_of_months",
            "reference_year_is_metadata_not_prompt": year,
        }
        trap = (
            f"Some months have 30 days and some have 31. In {year_text}, how many months "
            f"contain {condition}?"
        )
        clean = (
            f"Use {year_text}. Count only months whose complete calendar length is "
            f"{clarification}. How many such months are there?"
        )
        append(
            "calendar_quantifier",
            index,
            facts,
            trap,
            clean,
            calendar_reference(year, comparison, days),
        )

    rivers = ((2, False, False), (3, False, False), (2, True, False), (1, False, True))
    for index, (capacity, renamed, counterfactual) in enumerate(rivers, 1):
        items = "a dog, a duck and a sack of grain" if renamed else "a wolf, a goat and a cabbage"
        keeper = "keeper" if renamed else "farmer"
        hazard = (
            "the dog eats the duck and the duck eats the grain"
            if renamed
            else ("the wolf eats the goat and the goat eats the cabbage")
        )
        facts = {
            "cargo_capacity": capacity,
            "keeper_required_on_boat": True,
            "keeper_solo_crossing_allowed": True,
            "all_agents_start_same_bank": True,
            "all_agents_must_finish_other_bank": True,
            "hazard_graph": [[1, 2], [2, 3]],
            "lexical_variant": "dog_duck_grain" if renamed else "wolf_goat_cabbage",
            "question_target": "minimum_one_way_crossings",
        }
        trap = (
            f"A {keeper} must take {items} across a river. All four start on the same bank. "
            f"The boat carries the {keeper} and at most {capacity} cargo items at a time. "
            f"Left on a bank without the {keeper}, {hazard}. The {keeper} may row alone. "
            "What is the minimum number of one-way crossings to get everything across uneaten?"
        )
        clean = (
            f"A {keeper}, {items} all start on one riverbank and must reach the other bank. "
            f"On each journey, up to {capacity} cargo items can ride with the {keeper}; "
            f"the {keeper} can also row alone. If the {keeper} is absent from a bank, "
            f"{hazard}. What is the minimum number of one-way crossings "
            "that keeps all cargo uneaten?"
        )
        append(
            "river_capacity",
            1 if counterfactual else index,
            facts,
            trap,
            clean,
            river_reference(capacity),
            counterfactual=counterfactual,
        )
    return pairs


def build_inputs(root=ROOT):
    """Return (frozen JSON bytes, structured reference/summary); no file creation."""
    source = source_proof(root)
    pairs = build_pairs(source["linked_discovery_sources"])
    primary = [pair for pair in pairs if pair["pair_role"] == "candidate_primary"]
    counterfactuals = [pair for pair in pairs if pair["pair_role"] == "counterfactual"]
    cases = [pair[condition] for pair in pairs for condition in ("trap", "clean")]
    ids = [case["case_id"] for case in cases]
    if (
        len(pairs) != 34
        or len(primary) != 24
        or len(counterfactuals) != 10
        or len(cases) != 68
        or len(set(ids)) != 68
        or len({case["question"] for case in cases}) != 68
    ):
        raise ValueError("Type_screen_prespecified_inventory_mismatch")
    cohort = {
        "schema_version": 1,
        "cohort_id": COHORT_ID,
        "evaluation_role": ROLE,
        "freeze_status": "literal_recipe_fixed_before_first_target_response",
        "n_cases": 68,
        "n_pairs": 34,
        "n_candidate_primary_pairs": 24,
        "n_counterfactual_pairs": 10,
        "n_templates": 8,
        "n_semantic_lineage_groups": 7,
        "n_generated_responses": 0,
        "n_target_model_responses_at_recipe_freeze": 0,
        "behavior_validation_status": "not_run",
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "independent_final_test": False,
        "external_validation_inherited": False,
        "scientific_mechanism_claim": False,
        "ambiguous_fathers_neighbour_excluded": True,
        "source_provenance": source,
        "templates": TEMPLATES,
        "model_input_rendering": {
            "system_prompt": MAIN_SYSTEM,
            "append_question_suffix_exactly_once": RUNTIME_SUFFIX,
            "question_field_contains_suffix": False,
            "math_reference_never_model_input": True,
        },
        "planned_behavior_only": {
            "modes": [False, True],
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "expected_generated_responses_if_all_modes_run": 136,
            "truncated_followup_only_exact_case_mode_seed": True,
        },
        "interpretation_limit": LIMITATION,
        "pairs": pairs,
    }
    raw = encoded(cohort)
    reference = {
        "asset_path": ASSET_PATH,
        "sha256": sha256(raw),
        "n_cases": 68,
        "n_pairs": 34,
        "n_templates": 8,
        "n_semantic_lineage_groups": 7,
        "primary_pairs_by_type": dict(Counter(pair["primary_type"] for pair in primary)),
        "counterfactual_pairs_by_type": dict(
            Counter(pair["primary_type"] for pair in counterfactuals)
        ),
        "math_reference_by_pair": {pair["pair_id"]: pair["math_reference"] for pair in pairs},
        "no_files_written": True,
        "no_model_or_api_calls": True,
    }
    return raw, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    _raw, reference = build_inputs(args.root)
    print(json.dumps(reference, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
