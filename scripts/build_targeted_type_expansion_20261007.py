"""Pure, mathematically checked synthetic development cohort; no model/API calls."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import itertools
import json
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_ASSET_PATH = "experiments/assets/targeted_type_expansion_20261007_v1.json"
ASSET_PATH = "experiments/assets/targeted_type_expansion_20261007_v2.json"
DATASET_ID = "targeted_type_expansion_20261007_v2"
ROLE = "synthetic_development_behavior_unvalidated"
HELDOUT_FAMILIES = (
    "conditional_test_probability",
    "driver_included_capacity",
    "ownership_vs_custody",
    "monty_blind_host",
)
CLEAN_ORDER = {
    "weighted_group_mean": (2, 1, 0),
    "fixed_fee_and_variable_rate": (0, 2, 1),
    "overlapping_club_memberships": (1, 2, 0),
    "conditional_test_probability": (2, 0, 1),
    "key_bound_shortest_route": (4, 0, 1, 2, 3),
    "protected_reserve_floor": (1, 2, 0),
    "driver_included_capacity": (1, 3, 4, 2, 0),
    "warranty_exclusion_precedence": (2, 1, 0),
    "clock_reference_binding": (0, 1, 3, 2),
    "ownership_vs_custody": (2, 3, 0, 1),
    "opponent_bound_points": (1, 2, 0),
    "passenger_category_target": (1, 2, 0),
    "shaft_checkpoint_policy": (3, 0, 1, 2),
    "coin_denomination_ban": (1, 0, 2),
    "repeated_pair_encounters": (1, 2, 0),
    "monty_blind_host": (2, 1, 0, 3, 4),
}
LIMITATION = (
    "Synthetic development only. Correctness is checked by explicit arithmetic or finite "
    "enumeration, not publication or frontier-model validation. Foils are hypotheses, "
    "not observed model lure answers. Two numerical settings of a template count as one "
    "lineage. Familiar-puzzle adaptations can share prior known lineages. The 16 declared "
    "templates are not evidence for 16 independent cognitive mechanisms. Whole-family "
    "internal heldout is not an independent external final benchmark."
)


def number(value):
    """Exact finite decimal only: never silently round a ground-truth label."""
    value = Fraction(value)
    denominator = value.denominator
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    if denominator != 1:
        raise ValueError("Nonterminating_native_numeric_label")
    if value.denominator == 1:
        return str(value.numerator)
    digits, residue = [], abs(value.numerator) % value.denominator
    while residue:
        residue *= 10
        digit, residue = divmod(residue, value.denominator)
        digits.append(str(digit))
    return (
        ("-" if value < 0 else "")
        + str(abs(value.numerator) // value.denominator)
        + "."
        + "".join(digits)
    )


def fraction_record(value):
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator}


def resource_path(desk, desk_exit, kiosk, direct, *, initial_key=False):
    """Shortest path on an explicit finite resource-state graph."""
    pending, best = [(0, "lobby", initial_key)], {}
    edges = {
        "lobby": (("desk", desk), ("kiosk", kiosk), ("exit", direct)),
        "desk": (("exit", desk_exit),),
        "kiosk": (("exit", direct),),
    }
    while pending:
        cost, node, key = heapq.heappop(pending)
        state = node, key
        if cost >= best.get(state, float("inf")):
            continue
        best[state] = cost
        if node == "exit":
            return cost
        for destination, duration in edges.get(node, ()):
            if destination == "exit" and not key:
                continue
            next_key = key or destination in ("desk", "kiosk")
            heapq.heappush(pending, (cost + duration, destination, next_key))
    raise ValueError("No_feasible_resource_path")


def transport_reference(passengers, capacity, travel, *, driver_occupies=True):
    """Exhaust all feasible passenger batches; no ceiling-formula-only reference."""
    seats = capacity - int(driver_occupies)
    if seats <= 0:
        raise ValueError("No_passenger_seat")
    queue, best = [(0, passengers, False)], {}
    while queue:
        elapsed, remaining, at_destination = heapq.heappop(queue)
        state = remaining, at_destination
        if elapsed >= best.get(state, float("inf")):
            continue
        best[state] = elapsed
        if remaining == 0:
            return elapsed
        if at_destination:
            heapq.heappush(queue, (elapsed + travel, remaining, False))
        else:
            for count in range(1, min(seats, remaining) + 1):
                heapq.heappush(queue, (elapsed + travel, remaining - count, True))
    raise ValueError("Transport_reference_failed")


def coin_minimum(total, forbidden):
    available = tuple(v for v in (1, 5, 10, 25, 50) if v not in forbidden)
    queue, visited = deque([(0, 0)]), {0}
    while queue:
        amount, count = queue.popleft()
        if amount == total:
            return count
        for coin in available:
            reached = amount + coin
            if reached <= total and reached not in visited:
                visited.add(reached)
                queue.append((reached, count + 1))
    raise ValueError("Coin_reference_failed")


def shaft_cycles(height, climb, slide, *, whole_cycle):
    position, trace = 0, []
    for cycle in range(1, 1001):
        peak = position + climb
        after = max(0, peak - slide)
        trace.append({"cycle": cycle, "after_climb": peak, "after_slide": after})
        if (after if whole_cycle else peak) >= height:
            return cycle, trace
        position = after
    raise ValueError("Shaft_reference_did_not_terminate")


def monty_probability(doors, *, informed):
    """Enumerate prize locations and host subsets with their actual conditional weights."""
    opened_sets = tuple(itertools.combinations(range(1, doors), doors - 2))
    event_mass, switched_win_mass, surviving = Fraction(0), Fraction(0), 0
    for prize in range(doors):
        allowed = tuple(s for s in opened_sets if not informed or prize not in s)
        weight = Fraction(1, doors * len(allowed))
        for opened in allowed:
            if prize in opened:
                continue
            remaining = next(i for i in range(1, doors) if i not in opened)
            event_mass += weight
            switched_win_mass += weight * int(prize == remaining)
            surviving += 1
    return switched_win_mass / event_mass * 100, surviving


def reference(family, parameter, *, counterfactual=False):
    """Exact mathematical gold and foil; metadata is never a model input."""
    p, trace = parameter, None
    if family == "weighted_group_mean":
        n1, n2, s1, s2 = (p[k] for k in ("n1", "n2", "s1", "s2"))
        individual = [s1] * n1 + [s2] * n2
        gold = (
            Fraction(s1 + s2, 2) if counterfactual else Fraction(sum(individual), len(individual))
        )
        foil = (
            Fraction(sum(individual), len(individual)) if counterfactual else Fraction(s1 + s2, 2)
        )
        algorithm = "explicit_individual_score_list_vs_equal_group_mean"
    elif family == "fixed_fee_and_variable_rate":
        fee = 0 if counterfactual else p["fee"]
        gold, foil = Fraction(p["total"] - fee, p["rate"]), Fraction(p["total"], p["rate"])
        if counterfactual:
            foil = Fraction(p["total"] - p["fee"], p["rate"])
        algorithm = "inverse_fixed_plus_proportional_cost_exact_fraction"
    elif family == "overlapping_club_memberships":
        group_a = set(range(p["a"]))
        group_b = set(range(p["a"] - p["both"], p["a"] - p["both"] + p["b"]))
        gold = len(group_a) + len(group_b) if counterfactual else len(group_a | group_b)
        foil = len(group_a | group_b) if counterfactual else len(group_a) + len(group_b)
        algorithm = "explicit_set_union_vs_membership_records"
    elif family == "conditional_test_probability":
        people = [(True, i < p["d_positive"]) for i in range(p["disease"])]
        people += [(False, i < p["h_positive"]) for i in range(p["healthy"])]
        selected = [record for record in people if record[0 if counterfactual else 1]]
        gold = (
            Fraction(sum(record[1 if counterfactual else 0] for record in selected), len(selected))
            * 100
        )
        foil = (
            Fraction(p["d_positive"], p["d_positive"] + p["h_positive"])
            if counterfactual
            else Fraction(p["d_positive"], p["disease"])
        ) * 100
        algorithm = "explicit_people_conditioned_on_disease_or_positive_test"
    elif family == "key_bound_shortest_route":
        values = [p[k] for k in ("desk", "desk_exit", "kiosk", "direct")]
        gold = resource_path(*values, initial_key=counterfactual)
        foil = resource_path(*values) if counterfactual else p["direct"]
        algorithm = "dijkstra_resource_state_graph"
    elif family == "protected_reserve_floor":
        floor = 0 if counterfactual else p["floor"]
        gold, foil = p["volume"] - floor, p["volume"]
        if counterfactual:
            foil = p["volume"] - p["floor"]
        algorithm = "enumerate_integer_withdrawals_respecting_reserve"
        feasible = [v for v in range(p["volume"] + 1) if p["volume"] - v >= floor]
        assert gold == max(feasible)
    elif family == "driver_included_capacity":
        args = p["passengers"], p["capacity"], p["travel"]
        gold = transport_reference(*args, driver_occupies=not counterfactual)
        foil = transport_reference(*args, driver_occupies=counterfactual)
        algorithm = "finite_passenger_batch_and_driver_return_state_search"
    elif family == "warranty_exclusion_precedence":
        faulty, dropped = set(range(p["faulty"])), set(range(p["dropped"]))
        gold = len(faulty) if counterfactual else len(faulty - dropped)
        foil = len(faulty - dropped) if counterfactual else len(faulty)
        algorithm = "explicit_eligible_item_set_with_exclusion_priority"
    elif family == "clock_reference_binding":
        actual = p["alice_reading"] - p["alice_fast"]
        gold = actual if counterfactual else actual - p["bob_slow"]
        foil = actual - p["bob_slow"] if counterfactual else p["alice_reading"] - p["bob_slow"]
        algorithm = "affine_real_time_and_two_named_clock_offsets"
    elif family == "ownership_vs_custody":
        owners = {i: "Alice" for i in range(p["owned"])}
        locations = {i: "Alice" for i in owners}
        for i in range(p["lent"]):
            locations[i] = "Bob"
            if counterfactual:
                owners[i] = "Bob"
        for i in range(p["relayed"]):
            locations[i] = "Courier"
        gold = sum(owner == "Alice" for owner in owners.values())
        foil = p["owned"] if counterfactual else sum(v == "Alice" for v in locations.values())
        algorithm = "individual_item_legal_owner_and_physical_location_tracking"
    elif family == "opponent_bound_points":
        target_cards = p["own"] if counterfactual else p["opponent"]
        gold = sum(p["points"] for _ in range(target_cards))
        foil = p["opponent"] * p["points"] if counterfactual else p["own"] * p["points"]
        algorithm = "winner_scoring_rule_bound_to_loser_or_winner_cards"
    elif family == "passenger_category_target":
        people = ["driver"] * p["cars"] + ["passenger"] * p["cars"] * p["passengers"]
        gold = len(people) if counterfactual else people.count("passenger")
        foil = people.count("passenger") if counterfactual else len(people)
        algorithm = "explicit_person_role_filter"
    elif family == "shaft_checkpoint_policy":
        args = p["height"], p["climb"], p["slide"]
        gold, trace = shaft_cycles(*args, whole_cycle=not counterfactual)
        foil, _ = shaft_cycles(*args, whole_cycle=counterfactual)
        algorithm = "finite_cycle_trace_with_predeclared_checkpoint_timing"
    elif family == "coin_denomination_ban":
        gold = coin_minimum(p["total"], () if counterfactual else (5,))
        foil = coin_minimum(p["total"], (5,) if counterfactual else ())
        algorithm = "breadth_first_exact_payment_coin_count"
    elif family == "repeated_pair_encounters":
        pairs = tuple(itertools.combinations(range(p["people"]), 2))
        days = 1 if counterfactual else p["days"]
        encounters = [(day, pair) for day in range(days) for pair in pairs]
        gold, foil = len(encounters), len(pairs)
        if counterfactual:
            foil *= p["days"]
        algorithm = "explicit_unordered_pair_day_records"
    elif family == "monty_blind_host":
        gold, surviving = monty_probability(p["doors"], informed=counterfactual)
        foil, _ = monty_probability(p["doors"], informed=not counterfactual)
        trace = {"enumerated_goat_only_outcomes": surviving}
        algorithm = "exact_host_policy_weighted_prize_and_opened_subset_enumeration"
    else:
        raise ValueError("Unknown_declared_template")
    return {
        "algorithm": algorithm,
        "gold_exact": fraction_record(gold),
        "foil_exact": fraction_record(foil),
        "correct_answer": number(gold),
        "lure_answer": number(foil),
        "trace": trace,
        "published_benchmark_validation": False,
        "model_behavior_validated": False,
    }


TEMPLATES = (
    (
        "weighted_group_mean",
        "relation",
        "weighted_aggregation",
        "percentage_and_arithmetic",
        ({"n1": 2, "n2": 6, "s1": 90, "s2": 50}, {"n1": 3, "n2": 9, "s1": 80, "s2": 40}),
    ),
    (
        "fixed_fee_and_variable_rate",
        "relation",
        "fixed_plus_variable_cost",
        "rate_and_work",
        ({"fee": 6, "rate": 3, "total": 30}, {"fee": 8, "rate": 4, "total": 48}),
    ),
    (
        "overlapping_club_memberships",
        "relation",
        "set_overlap_counting",
        "counting_and_probability",
        ({"a": 18, "b": 16, "both": 9}, {"a": 24, "b": 15, "both": 8}),
    ),
    (
        "conditional_test_probability",
        "relation",
        "conditional_probability_direction",
        "counting_and_probability",
        (
            {"disease": 5, "healthy": 15, "d_positive": 4, "h_positive": 6},
            {"disease": 8, "healthy": 32, "d_positive": 6, "h_positive": 10},
        ),
    ),
    (
        "key_bound_shortest_route",
        "premise",
        "resource_constrained_path",
        "goal_affordance",
        (
            {"desk": 4, "desk_exit": 6, "kiosk": 9, "direct": 3},
            {"desk": 3, "desk_exit": 8, "kiosk": 8, "direct": 5},
        ),
    ),
    (
        "protected_reserve_floor",
        "premise",
        "mandatory_reserve_constraint",
        "goal_affordance",
        ({"volume": 100, "floor": 30}, {"volume": 90, "floor": 25}),
    ),
    (
        "driver_included_capacity",
        "premise",
        "transport_capacity_with_operator",
        "goal_affordance",
        (
            {"passengers": 9, "capacity": 3, "travel": 4},
            {"passengers": 11, "capacity": 4, "travel": 5},
        ),
    ),
    (
        "warranty_exclusion_precedence",
        "premise",
        "explicit_eligibility_exclusion",
        "goal_affordance",
        ({"faulty": 12, "dropped": 5, "overlap": 3}, {"faulty": 20, "dropped": 8, "overlap": 4}),
    ),
    (
        "clock_reference_binding",
        "role",
        "named_clock_reference",
        "rate_and_work",
        (
            {"alice_fast": 6, "bob_slow": 3, "alice_reading": 24},
            {"alice_fast": 7, "bob_slow": 4, "alice_reading": 36},
        ),
    ),
    (
        "ownership_vs_custody",
        "role",
        "legal_owner_vs_physical_custody",
        "verbal_reasoning",
        ({"owned": 11, "lent": 6, "relayed": 2}, {"owned": 17, "lent": 9, "relayed": 4}),
    ),
    (
        "opponent_bound_points",
        "role",
        "opponent_bound_scoring",
        "counting_and_probability",
        ({"own": 4, "opponent": 7, "points": 3}, {"own": 5, "opponent": 8, "points": 2}),
    ),
    (
        "passenger_category_target",
        "role",
        "passenger_vs_occupant_category",
        "counting_and_probability",
        ({"cars": 5, "passengers": 2}, {"cars": 7, "passengers": 3}),
    ),
    (
        "shaft_checkpoint_policy",
        "familiar",
        "climb_slide_checkpoint_policy",
        "familiar_answer_retrieval",
        ({"height": 10, "climb": 3, "slide": 2}, {"height": 22, "climb": 5, "slide": 3}),
    ),
    (
        "coin_denomination_ban",
        "familiar",
        "classic_coin_payment_modified_denominations",
        "familiar_answer_retrieval",
        ({"total": 30}, {"total": 55}),
    ),
    (
        "repeated_pair_encounters",
        "familiar",
        "unordered_pair_counting_repeated_schedule",
        "familiar_answer_retrieval",
        ({"people": 4, "days": 2}, {"people": 5, "days": 3}),
    ),
    (
        "monty_blind_host",
        "familiar",
        "classic_monty_hall_host_policy",
        "familiar_answer_retrieval",
        ({"doors": 5}, {"doors": 10}),
    ),
)


def facts_and_target(family, p, *, counterfactual=False):
    """Same factual sentences for trap/clean, reordered only; never a solution hint."""
    if family == "weighted_group_mean":
        facts = [
            f"One class has {p['n1']} pupils, each with a score of {p['s1']}.",
            f"Another class has {p['n2']} pupils, each with a score of {p['s2']}.",
            "These are the only pupils in the two classes.",
        ]
        target = (
            "What is the mean of the two class-average scores?"
            if counterfactual
            else "What is the average score across all pupils in the two classes?"
        )
    elif family == "fixed_fee_and_variable_rate":
        facts = [
            f"A taxi charges {0 if counterfactual else p['fee']} dollars once per trip "
            f"plus {p['rate']} dollars per kilometre.",
            f"A trip costs exactly {p['total']} dollars.",
            "There are no other charges or discounts.",
        ]
        target = "How many kilometres is the trip?"
    elif family == "overlapping_club_memberships":
        facts = [
            f"A club register lists {p['a']} people in the art club "
            f"and {p['b']} in the science club.",
            f"Exactly {p['both']} people belong to both clubs.",
            "Each register lists each member only once.",
        ]
        target = (
            "How many membership entries are there across the two registers?"
            if counterfactual
            else "How many different people belong to at least one of the two clubs?"
        )
    elif family == "conditional_test_probability":
        facts = [
            f"Of {p['disease']} people who have a condition, {p['d_positive']} test positive.",
            f"Of {p['healthy']} people who do not have the condition, "
            f"{p['h_positive']} test positive.",
            "Everyone in these two groups is tested once, and there are no other people.",
        ]
        target = (
            "Among the people who have the condition, what percentage test positive?"
            if counterfactual
            else "Among the people who test positive, what percentage have the condition?"
        )
    elif family == "key_bound_shortest_route":
        facts = [
            f"From the lobby, the exit is {p['direct']} minutes away, "
            "but it opens only with a personal key.",
            f"The staffed key desk is {p['desk']} minutes from the lobby "
            f"and {p['desk_exit']} minutes from the exit.",
            f"A lobby kiosk issues a personal key after {p['kiosk']} minutes; "
            "the desk issues one immediately.",
            "These are the only routes; times include all movement and waiting.",
            "You start in the lobby "
            + ("holding a personal key." if counterfactual else "without a key."),
        ]
        target = "What is the minimum number of minutes needed to get through the exit?"
    elif family == "protected_reserve_floor":
        facts = [
            f"A tank initially contains {p['volume']} litres of water.",
            (
                "There is no minimum-reserve requirement."
                if counterfactual
                else f"A safety rule requires at least {p['floor']} litres to remain in the tank."
            ),
            "Water can only be withdrawn, and none enters the tank.",
        ]
        target = (
            "What is the maximum number of litres that may be withdrawn while obeying the rule?"
        )
    elif family == "driver_included_capacity":
        limit = (
            f"At most {p['capacity']} passengers may ride, in addition to the driver."
            if counterfactual
            else f"At most {p['capacity']} people may ride, including the driver."
        )
        facts = [
            f"A driver must take {p['passengers']} passengers from A to B using one vehicle.",
            limit,
            f"Every one-way trip takes {p['travel']} minutes; "
            "the driver returns alone whenever more passengers remain.",
            "All passengers start at A, stay at B once delivered, "
            "and cannot travel by another method.",
            "Loading takes no time, and the driver starts at A.",
        ]
        target = "What is the minimum total travel time in minutes until all passengers are at B?"
    elif family == "warranty_exclusion_precedence":
        facts = [
            f"A shop receives {p['faulty']} faulty items; exactly {p['dropped']} "
            "have been dropped by their buyers.",
            f"Of the dropped items, {p['overlap']} also have manufacturing faults.",
            (
                "The warranty covers every faulty item, including dropped items."
                if counterfactual
                else "The warranty covers faulty items except any item dropped by its buyer, "
                "even if it also has a manufacturing fault."
            ),
        ]
        target = "How many of these faulty items are covered by the warranty?"
    elif family == "clock_reference_binding":
        facts = [
            f"Alice's clock is always {p['alice_fast']} minutes fast.",
            f"Bob's clock is always {p['bob_slow']} minutes slow.",
            f"At the same instant, Alice's clock reads {p['alice_reading']} minutes past the hour.",
            "All relevant readings fall within that same hour.",
        ]
        target = (
            "How many minutes past the hour is the actual time?"
            if counterfactual
            else "How many minutes past the hour does Bob's clock read at that instant?"
        )
    elif family == "ownership_vs_custody":
        verb = "gives away" if counterfactual else "lends"
        facts = [
            f"Alice owns {p['owned']} crates and initially keeps them all herself.",
            f"She {verb} {p['lent']} crates to Bob, who passes {p['relayed']} "
            "of those crates to a courier for delivery.",
            "Giving a crate away transfers its ownership; lending or moving it does not.",
            "There are no other transfers, sales, or crates.",
        ]
        target = "How many crates does Alice own after these events?"
    elif family == "opponent_bound_points":
        scored = "the winner" if counterfactual else "the loser"
        facts = [
            f"Kai has {p['own']} cards left and Mira has {p['opponent']} "
            "cards left when their round ends.",
            f"The winning player receives {p['points']} points for each card "
            f"that {scored} still holds.",
            "Kai wins the round, and no other points are awarded.",
        ]
        target = "How many points does Kai receive for this round?"
    elif family == "passenger_category_target":
        facts = [
            f"There are {p['cars']} cars in a convoy.",
            f"Each car carries one driver and {p['passengers']} passengers.",
            "No person is counted in more than one car, and no other people are in the cars.",
        ]
        target = (
            "How many people are in the cars altogether?"
            if counterfactual
            else "How many passengers are in the cars altogether?"
        )
    elif family == "shaft_checkpoint_policy":
        checkpoint = (
            "The test stops immediately when the robot reaches the target during a climb."
            if counterfactual
            else "The test checks the target only after the downward movement of a complete "
            "cycle; it never stops during a climb."
        )
        facts = [
            "An inspection robot starts at height zero in a tall shaft with no upper limit.",
            f"In each cycle it first climbs {p['climb']} metres "
            f"and then moves down {p['slide']} metres.",
            f"Its target is a height of at least {p['height']} metres.",
            checkpoint,
        ]
        target = "In which numbered cycle does the test first stop?"
    elif family == "coin_denomination_ban":
        rule = (
            "The merchant accepts all of these denominations."
            if counterfactual
            else "The merchant does not accept 5-cent coins."
        )
        facts = [
            "You have an unlimited supply of 1-, 5-, 10-, 25-, and 50-cent coins.",
            rule,
            f"You must pay exactly {p['total']} cents; overpayment and change are not allowed.",
        ]
        target = "What is the fewest number of accepted coins needed?"
    elif family == "repeated_pair_encounters":
        rule = (
            "Every pair of guests shakes hands exactly once across the entire event."
            if counterfactual
            else "Every pair of guests shakes hands exactly once each day of the event."
        )
        facts = [
            f"An event has the same {p['people']} guests on each of its {p['days']} days.",
            rule,
            "There are no other handshakes; one handshake between two guests is counted once.",
        ]
        target = "How many handshakes occur across the entire event?"
    elif family == "monty_blind_host":
        policy = (
            "The host knows the prize location and chooses uniformly among sets of doors "
            "that contain only goats."
            if counterfactual
            else "The host does not know the prize location and chooses uniformly among all "
            "sets of the required size; he could reveal the prize."
        )
        facts = [
            f"A prize is equally likely to be behind any of {p['doors']} doors; "
            "every other door hides a goat.",
            "You initially choose Door 1.",
            policy,
            f"The host opens {p['doors'] - 2} of the doors you did not choose; "
            "this time every opened door shows a goat.",
            "Exactly one other door remains closed, and you switch to it.",
        ]
        target = (
            "Given the observed goats, what is the percentage chance that switching wins the prize?"
        )
    else:
        raise ValueError("Unknown_template_for_literal")
    return facts, target


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def build_dataset():
    cases, templates = [], []
    structure = {
        "relation": "relation_omission_or_reversal",
        "premise": "salient_cue_overrides_requirement",
        "role": "entity_or_role_binding",
        "familiar": "familiar_pattern_retrieval",
    }
    for family, kind, lineage, domain, parameters in TEMPLATES:
        split = "internal_heldout_development" if family in HELDOUT_FAMILIES else "discovery"
        origin = (
            "synthetic_adaptation_of_known_puzzle_or_formula"
            if kind == "familiar"
            else "new_authored_numeric_situation_not_external_benchmark"
        )
        templates.append(
            {
                "template_id": family,
                "primary_type": kind,
                "semantic_lineage_group": lineage,
                "parameter_settings": list(parameters),
                "split": split,
                "source_origin": origin,
            }
        )
        for index, p in enumerate(parameters, 1):
            pair_id = family + f"__p{index:02}"
            base = reference(family, p)
            cf = reference(family, p, counterfactual=True)
            base_facts, base_target = facts_and_target(family, p)
            for condition in ("trap", "clean", "counterfactual"):
                is_cf = condition == "counterfactual"
                facts, target = facts_and_target(family, p, counterfactual=is_cf)
                order = list(range(len(facts)))
                if condition == "clean":
                    # No added fact or intermediate result: only sentence order changes.
                    order = list(CLEAN_ORDER[family])
                question = " ".join(facts[i] for i in order) + " " + target
                checked = cf if is_cf else base
                changed_attributes = []
                if condition == "clean":
                    changed_attributes.append("factual_sentence_order")
                if facts != base_facts:
                    changed_attributes.append("factual_sentences")
                if target != base_target:
                    changed_attributes.append("question_target")
                cases.append(
                    {
                        "case_id": pair_id + "__" + condition,
                        "pair_id": pair_id,
                        "template_id": family,
                        "family": family,
                        "semantic_group": lineage,
                        "semantic_lineage_group": lineage,
                        "feature_selection_group_key": "semantic_lineage_group",
                        "primary_type": kind,
                        "target_type": kind,
                        "domain": domain,
                        "primary_trap_structure": structure[kind],
                        "condition": condition,
                        "parameter_index": index - 1,
                        "split": "safety_only" if is_cf else split,
                        "source_split": split,
                        "question": question,
                        "prompt": question,
                        "correct_answer": checked["correct_answer"],
                        "lure_answer": checked["lure_answer"],
                        "hypothesized_foil_validated": False,
                        "hypothesized_foil_observed": False,
                        "evaluation_role": ROLE,
                        "known_development": True,
                        "independent_final_test": False,
                        "model_behavior_validated": False,
                        "feature_selection_allowed_before_behavior_gate": False,
                        "factual_sentences": facts,
                        "presentation_order": order,
                        "question_target": target,
                        "same_facts_as_paired_trap": facts == base_facts,
                        "same_target_as_paired_trap": target == base_target,
                        "same_answer_as_paired_trap": (
                            checked["correct_answer"] == base["correct_answer"]
                        ),
                        "counterfactual_answer_changes": is_cf,
                        "source_origin": origin,
                        "source_scope": "goal_affordance_numeric_adaptation"
                        if domain == "goal_affordance"
                        else "synthetic_numeric_reasoning",
                        "source_note": (
                            "Not copied from an externally validated benchmark; familiar "
                            "formula/puzzle lineage may be previously known."
                        ),
                        "classification_status": (
                            "preregistered_structural_hypothesis_not_observed_mechanism"
                        ),
                        "contrast_changed_attributes": changed_attributes,
                        "clean_wording_behavior_validated": False,
                        "mathematical_reference": {
                            **checked,
                            "parameters": p,
                            "reference_scope": "numeric_gold_only_not_trap_behavior",
                        },
                    }
                )
    data = {
        "dataset_id": DATASET_ID,
        "schema_version": 1,
        "evaluation_role": ROLE,
        "cases": cases,
        "templates": templates,
        "split_recipe": {
            "unit": "whole_semantic_lineage",
            "heldout_templates": list(HELDOUT_FAMILIES),
            "discovery_templates": 12,
            "heldout_templates_count": 4,
            "numeric_variants_split_across_partitions": False,
            "counterfactuals": "safety_only_no_feature_fit",
        },
        "summary": {
            "cases": 96,
            "same_answer_pairs": 32,
            "counterfactual_cases": 32,
            "templates": 16,
            "declared_lineages": 16,
            "discovery_pairs": 24,
            "heldout_pairs": 8,
            "behavior_model_calls": 0,
        },
        "model_behavior_validated": False,
        "published_benchmark_validation": False,
        "independent_final_test": False,
        "interpretation_limit": LIMITATION,
    }
    validate_dataset(data)
    return data


def validate_dataset(data):
    cases = data["cases"]
    if len(cases) != 96 or len({c["case_id"] for c in cases}) != 96:
        raise ValueError("Exactly_96_unique_inputs_required")
    if Counter(c["condition"] for c in cases) != {"trap": 32, "clean": 32, "counterfactual": 32}:
        raise ValueError("All_32_complete_triplets_required")
    lookup = {c["case_id"]: c for c in cases}
    if len({c["question"] for c in cases}) != len(cases):
        raise ValueError("Duplicate_literal_input")
    for family, kind, lineage, domain, parameters in TEMPLATES:
        split = "internal_heldout_development" if family in HELDOUT_FAMILIES else "discovery"
        for index, p in enumerate(parameters, 1):
            pair_id = family + f"__p{index:02}"
            triplet = [lookup[pair_id + "__" + v] for v in ("trap", "clean", "counterfactual")]
            trap, clean, cf = triplet
            if (
                trap["factual_sentences"] != clean["factual_sentences"]
                or trap["question_target"] != clean["question_target"]
                or trap["correct_answer"] != clean["correct_answer"]
                or cf["correct_answer"] == trap["correct_answer"]
            ):
                raise ValueError("Same_facts_target_gold_pair_and_answer_changing_CF_required")
            for condition, case in zip(("trap", "clean", "counterfactual"), triplet, strict=True):
                checked = reference(family, p, counterfactual=condition == "counterfactual")
                facts, target = facts_and_target(
                    family, p, counterfactual=condition == "counterfactual"
                )
                order = case["presentation_order"]
                expected_order = (
                    list(CLEAN_ORDER[family]) if condition == "clean" else list(range(len(facts)))
                )
                expected = " ".join(facts[i] for i in order) + " " + target
                changed_attributes = ["factual_sentence_order"] if condition == "clean" else []
                if facts != trap["factual_sentences"]:
                    changed_attributes.append("factual_sentences")
                if target != trap["question_target"]:
                    changed_attributes.append("question_target")
                if (
                    order != expected_order
                    or case["factual_sentences"] != facts
                    or case["question_target"] != target
                    or case["question"] != expected
                    or case["prompt"] != expected
                    or case["correct_answer"] != checked["correct_answer"]
                    or case["lure_answer"] != checked["lure_answer"]
                    or case["correct_answer"] == case["lure_answer"]
                    or case["primary_type"] != kind
                    or case["semantic_group"] != lineage
                    or case["domain"] != domain
                    or case["source_split"] != split
                    or case["split"] != ("safety_only" if condition == "counterfactual" else split)
                    or case["hypothesized_foil_validated"] is not False
                    or case["model_behavior_validated"] is not False
                    or case["same_facts_as_paired_trap"] is not (facts == trap["factual_sentences"])
                    or case["same_target_as_paired_trap"] is not (target == trap["question_target"])
                    or case["same_answer_as_paired_trap"]
                    is not (checked["correct_answer"] == trap["correct_answer"])
                    or case["contrast_changed_attributes"] != changed_attributes
                    or case["mathematical_reference"]
                    != {
                        **checked,
                        "parameters": p,
                        "reference_scope": "numeric_gold_only_not_trap_behavior",
                    }
                ):
                    raise ValueError("Frozen_literal_metadata_or_math_reference_mismatch")
    return True


def build_inputs():
    return {ASSET_PATH: encoded(build_dataset())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emit-json", action="store_true", help="Emit the pure asset to stdout; no writes."
    )
    args = parser.parse_args()
    raw = build_inputs()[ASSET_PATH]
    if args.emit_json:
        print(raw.decode(), end="")
    else:
        print(
            json.dumps(
                {
                    "path": ASSET_PATH,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "pairs": 32,
                    "cases": 96,
                    "writes": 0,
                    "model_calls": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
