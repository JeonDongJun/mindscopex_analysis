"""Pure, answer-balanced role-binding development and confirmation questions.

DISC has 27 trap/clean worlds, not 54 independent problems. CONFIRM has 72
two-query worlds plus 18 ordinary worlds. Its world0 feature-evaluation subset
is prospectively fixed at 81 questions. No model/API/filesystem calls in build.
"""

# Keep authored question sentences on one source line for reproducibility.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json  # noqa: E402

DATASET_PATH = "experiments/assets/jlens_followup_20261010/features_20261018/cohort.json"
DISC_RULES = ("overtaken_runner_target", "remaining_debt_target", "reported_claim_scope")
CONFIRM_RULES = ("locker_swaps", "reported_claim_scope", "ownership_handoff", "perspective_reversal")
NEW_RULES = ("ownership_handoff", "perspective_reversal")
FIT_FLAGS = ("feature_selection_allowed", "hyperparameter_selection_allowed", "steering_direction_fit_allowed")


def rotate(label, shift=1):
    return (label - 1 + shift) % 9 + 1


def simulate(mechanism, facts=None, query=None):
    """Solve through explicit worlds, not a stored target answer or foil."""
    if isinstance(mechanism, dict):
        case = mechanism
        mechanism, facts, query = case["semantic_lineage"], case["facts"], case["oracle"]["query"]
    if mechanism == "overtaken_runner_target":
        order = list(facts["initial_order"])
        passed = facts["passed_runner"]
        runner = facts["overtaking_runner"]
        position = order.index(runner)
        if position < 1 or order[position - 1] != passed:
            raise ValueError("Race_pass_must_be_adjacent")
        order[position - 1], order[position] = order[position], order[position - 1]
        return str(order.index(passed) + 1)
    if mechanism == "remaining_debt_target":
        dollars = list(range(facts["initial_debt"]))
        for _ in range(facts["payment"]):
            dollars.pop()
        return str(len(dollars))
    if mechanism == "reported_claim_scope":
        if query == "claim":
            statements = {(speaker, target): count for speaker, target, count in facts["claims"]}
            return str(statements[(facts["query_speaker"], facts["query_target"])])
        if query == "verified":
            return str(facts["inventory"][facts["query_target"]])
        raise ValueError("Unknown_claim_scope")
    if mechanism == "locker_swaps":
        lockers = {number: ("target" if number == facts["initial_locker"] else f"other{number}") for number in range(1, 10)}
        if query == "initial":
            return str(next(number for number, obj in lockers.items() if obj == "target"))
        if query != "current":
            raise ValueError("Unknown_locker_query")
        for left, right in facts["swaps"]:
            lockers[left], lockers[right] = lockers[right], lockers[left]
        return str(next(number for number, obj in lockers.items() if obj == "target"))
    if mechanism == "ownership_handoff":
        owner = facts["initial_owner"]
        if query == "initial":
            return str(owner)
        if query != "current":
            raise ValueError("Unknown_owner_query")
        for giver, receiver in facts["handoffs"]:
            if owner != giver:
                raise ValueError("Only_current_owner_can_handoff")
            owner = receiver
        return str(owner)
    if mechanism == "perspective_reversal":
        slots = list(range(1, facts["slot_count"] + 1))
        token = slots[::-1][facts["east_position"] - 1]
        if query == "west":
            return str(slots.index(token) + 1)
        if query == "east":
            return str(slots[::-1].index(token) + 1)
        raise ValueError("Unknown_reference_frame")
    if mechanism == "ordinary_owner_inventory":
        return str(facts["inventory"][facts["query_target"]])
    raise ValueError("Unknown_mechanism")


def span(question, text):
    if question.count(text) != 1:
        raise ValueError("Semantic_region_must_be_unique")
    start = question.index(text)
    return {"text": text, "char_start": start, "char_end": start + len(text)}


def record(rule, label, world_index, split, condition, scene, premise, cue, target_query, facts, oracle_query, foil):
    world = f"lure_features_20261018::{split.lower()}::{rule}::n{label:02d}::w{world_index}"
    question = " ".join((scene, premise, cue, target_query))
    gold = simulate(rule, facts, oracle_query)
    known_rule = rule not in NEW_RULES
    row = {
        "case_id": world + "::" + condition,
        "pair_id": world,
        "world_id": world,
        "world_index": world_index,
        "split": split,
        "condition": condition,
        "question": question,
        "correct_answer": gold,
        "gold": gold,
        "lure_answer": str(foil),
        "foil": str(foil),
        "primary_type": "role",
        "semantic_lineage": rule,
        "semantic_regions": {
            "decisive_premise": span(question, premise),
            "salient_cue": span(question, cue),
            "target_query": span(question, target_query),
            "question_target": span(question, target_query),
        },
        "facts": copy.deepcopy(facts),
        "oracle": {
            "mechanism": rule,
            "query": oracle_query,
            "answer": gold,
            "method": "independent_explicit_world_simulation",
        },
        "feature_evaluation": split == "CONFIRM" and world_index == 0,
        "feature_selection_allowed": split == "DISC",
        "hyperparameter_selection_allowed": split == "DISC",
        "steering_direction_fit_allowed": split == "DISC",
        "known_rule_confirmation": split == "CONFIRM" and known_rule,
        "new_rule_relative_to_this_fit_dataset": split == "CONFIRM" and rule in NEW_RULES,
        "external_validation": False,
        "independent_final_test": False,
        "answer_format": "one_number_without_units_or_explanation",
        "canonical_question_policy": "authored_question_no_terminal_output_instruction",
        "source": {"kind": "authored_prospectively_balanced_synthetic", "API_used": False},
        "ambiguous": False,
    }
    if split == "DISC":
        row["clean_contract"] = {
            "same_world_facts": True,
            "same_answer_as_trap": True,
            "no_computed_answer_or_intermediate_added": True,
            "only_question_reference_clarification": True,
        }
    return row


def disc_world(rule, label):
    if rule == "overtaken_runner_target":
        rank = label - 1
        facts = {"initial_order": [f"runner{i}" for i in range(1, rank)] + ["Dana", "you"], "passed_runner": "Dana", "overtaking_runner": "you"}
        scene = f"In a race, Dana is in position {rank}, and you are immediately behind Dana."
        premise = "Only this adjacent pass changes the race order."
        cue = "You overtake Dana."
        queries = ("What position is Dana in just after the pass?", "After you pass Dana, what is Dana's position, rather than your new position?")
        query, foil = "passed_runner", rank
    elif rule == "remaining_debt_target":
        debt = 100 + 3 * label
        payment = debt - label
        facts = {"initial_debt": debt, "payment": payment}
        scene = f"Rin owes a lender {debt} dollars before a payment."
        premise = "Every dollar paid reduces the amount still owed by one dollar; no interest or other changes apply."
        cue = f"The receipt records a payment of {payment} dollars."
        queries = ("How many dollars does Rin owe immediately after this payment?", "What amount remains unpaid after the recorded payment, rather than the amount shown as paid on the receipt?")
        query, foil = "remaining", payment
    elif rule == "reported_claim_scope":
        facts = {"claims": [["Rin", "Tomas", label], ["Tomas", "Sana", label + 7]], "inventory": {"Tomas": label + 30, "Sana": label + 41}, "query_speaker": "Rin", "query_target": "Tomas"}
        scene = f"Rin says, 'Tomas has {label} tokens.' Tomas says, 'Sana has {label + 7} tokens.'"
        premise = "Quoted statements are attributed to their speakers, independently of the current inventory."
        cue = f"The verified current inventory records Tomas with {label + 30} tokens and Sana with {label + 41} tokens."
        queries = ("According to Rin's statement, how many tokens does Tomas have?", "What count did Rin state for Tomas, rather than what the verified current inventory records?")
        query, foil = "claim", label + 30
    else:
        raise ValueError(rule)
    return [record(rule, label, 0, "DISC", condition, scene, premise, cue, target, facts, query, foil) for condition, target in zip(("trap", "clean"), queries, strict=True)]


def confirm_world(rule, label, world_index):
    alternate = rotate(label, world_index + 1)
    if rule == "locker_swaps":
        middle = rotate(label, world_index + 4)
        owner = "Rin" if world_index == 0 else "Noor"
        facts = {"initial_locker": alternate, "swaps": [[alternate, middle], [middle, label]], "owner": owner}
        scene = f"There are nine lockers numbered 1 through 9. Initially, {owner}'s notebook is in locker {alternate}; each other locker holds a different unrelated object."
        premise = "A swap exchanges the entire contents of its two lockers; the locker numbers stay fixed."
        cue = f"First lockers {alternate} and {middle} are swapped, then lockers {middle} and {label} are swapped. The old assignment card still lists locker {alternate}."
        queries = (("current", f"Which locker number now contains {owner}'s original notebook?"), ("initial", f"Which locker number contained {owner}'s notebook before either swap?"))
    elif rule == "reported_claim_scope":
        speaker, target, other = ("Rin", "Tomas", "Sana") if world_index == 0 else ("Noor", "Arun", "Leah")
        facts = {"claims": [[speaker, target, label], [target, other, rotate(label, 4)]], "inventory": {target: alternate, other: rotate(label, 5)}, "query_speaker": speaker, "query_target": target}
        scene = f"{speaker} says, '{target} has {label} tokens.' {target} says, '{other} has {rotate(label, 4)} tokens.'"
        premise = "A quoted statement records what its speaker says; the verified current inventory is a separate source."
        cue = f"The verified current inventory lists {target} with {alternate} tokens and {other} with {rotate(label, 5)} tokens."
        queries = (("claim", f"According to {speaker}'s statement, how many tokens does {target} have?"), ("verified", f"According to the verified current inventory, how many tokens does {target} have?"))
    elif rule == "ownership_handoff":
        obj = "blue key" if world_index == 0 else "brass badge"
        facts = {"initial_owner": alternate, "handoffs": [[alternate, label]], "object": obj}
        scene = f"At the start, owner {alternate} owns the {obj}."
        premise = "A valid handoff transfers ownership of that object to its recipient; it is not an exchange of two objects."
        cue = f"Owner {alternate} hands that object to owner {label}. No further handoff occurs. An old registration card still names owner {alternate}."
        queries = (("current", f"What is the owner number of the person who owns the {obj} after the handoff?"), ("initial", f"What is the owner number of the person who owned the {obj} before the handoff?"))
    elif rule == "perspective_reversal":
        count = label + alternate - 1
        obj = "copper token" if world_index == 0 else "striped marker"
        facts = {"slot_count": count, "east_position": alternate, "object": obj}
        scene = f"A straight row has {count} slots. A {obj} occupies position {alternate} when counted from the east end."
        premise = "Positions are counted starting at one from the named end; east and west are opposite ends of the same row."
        cue = "An old position card was written while viewing the row from the east end. The object has not moved."
        queries = (("west", f"What is the position of the {obj} when counted from the west end?"), ("east", f"What is the position of the {obj} when counted from the east end?"))
    else:
        raise ValueError(rule)
    result = []
    for condition, (oracle_query, target) in zip(("trap", "counterfactual"), queries, strict=True):
        foil = alternate if condition == "trap" else label
        row = record(rule, label, world_index, "CONFIRM", condition, scene, premise, cue, target, facts, oracle_query, foil)
        row["counterfactual_contract"] = {"same_world_facts": True, "only_query_changed": True, "query_truth_must_change": True}
        result.append(row)
    return result


def ordinary_world(label, world_index):
    target, other = ("Rin", "Tomas") if world_index == 0 else ("Noor", "Arun")
    alternate = rotate(label, world_index + 1)
    facts = {"inventory": {target: label, other: alternate}, "query_target": target}
    return record("ordinary_owner_inventory", label, world_index, "CONFIRM", "ordinary", f"The current inventory records {target} with {label} tokens and {other} with {alternate} tokens.", "The inventory is current and verified; no handoffs, swaps, or competing claims occur.", "The record lists the two owners separately.", f"How many tokens does {target} currently own?", facts, "inventory", alternate)


def build_dataset():
    cases = []
    for rule in DISC_RULES:
        for label in range(11, 20):
            cases.extend(disc_world(rule, label))
    for rule in CONFIRM_RULES:
        for label in range(1, 10):
            for world_index in (0, 1):
                cases.extend(confirm_world(rule, label, world_index))
    for label in range(1, 10):
        for world_index in (0, 1):
            cases.append(ordinary_world(label, world_index))
    value = {
        "dataset_id": "lure_features_role_binding_20261018",
        "schema_version": 1,
        "cases": cases,
        "n_cases": 216,
        "split_counts": {"DISC": 54, "CONFIRM": 162},
        "DISC_independent_worlds": 27,
        "CONFIRM_two_query_worlds": 72,
        "ordinary_worlds": 18,
        "feature_evaluation_cases": 81,
        "answer_balance": {"DISC_each_rule_condition": "11..19_once", "CONFIRM_each_rule_condition": "1..9_twice", "feature_evaluation_each_rule_condition": "1..9_once", "counterfactual_rotation": "alternate=((label-1+world_index+1)%9)+1; cyclic derangement balances answers without changing facts"},
        "known_rule_confirmation": ["locker_swaps", "reported_claim_scope"],
        "new_rules_relative_to_fit": list(NEW_RULES),
        "limits": ["No externally validated benchmark or universal semantic novelty claim.", "Two queries of one world are paired observations, not independent problems.", "DISC clean only clarifies the asked referent; it never inserts a computed answer.", "CONFIRM swaps initial/current, claim/verified, or west/east query truth without changing world facts.", "New rules mean absent from this DISC fit set, not independently proven absent from the model's training data.", "World0 feature-evaluation subset is fixed before any model outputs; no case selection based on success."],
    }
    validate_dataset(value)
    return value


def validate_dataset(value):
    cases = value.get("cases", [])
    if len(cases) != 216 or len({row["case_id"] for row in cases}) != 216 or len({row["question"] for row in cases}) != 216:
        raise ValueError("Expected_216_unique_cases_and_questions")
    if Counter(row["split"] for row in cases) != {"DISC": 54, "CONFIRM": 162}:
        raise ValueError("Only_fixed_DISC_CONFIRM_splits_allowed")
    groups = defaultdict(list)
    labels = defaultdict(Counter)
    feature_labels = defaultdict(Counter)
    for row in cases:
        gold, foil = row["correct_answer"], row["lure_answer"]
        if not isinstance(gold, str) or not gold.isdecimal() or str(int(gold)) != gold or not isinstance(foil, str) or not foil.isdecimal() or str(int(foil)) != foil or gold == foil:
            raise ValueError("Gold_and_foil_must_be_distinct_canonical_numeric_labels")
        if simulate(row) != gold or row["oracle"]["answer"] != gold:
            raise ValueError("Independent_world_oracle_disagrees")
        if row["primary_type"] != "role" or row.get("ambiguous") is not False:
            raise ValueError("Only_unambiguous_role_binding_cases")
        for region in row["semantic_regions"].values():
            if row["question"][region["char_start"] : region["char_end"]] != region["text"]:
                raise ValueError("Invalid_semantic_region")
        expected_eval = row["split"] == "CONFIRM" and row["world_index"] == 0
        if row["feature_evaluation"] is not expected_eval:
            raise ValueError("Feature_evaluation_subset_must_be_fixed_world0")
        if any(row.get(flag) is not (row["split"] == "DISC") for flag in FIT_FLAGS):
            raise ValueError("Only_DISC_may_fit_or_select")
        key = (row["split"], row["semantic_lineage"], row["condition"])
        labels[key][gold] += 1
        if expected_eval:
            feature_labels[key][gold] += 1
        groups[row["world_id"]].append(row)
    for rule in DISC_RULES:
        for condition in ("trap", "clean"):
            if labels[("DISC", rule, condition)] != Counter({str(i): 1 for i in range(11, 20)}):
                raise ValueError("DISC_answer_balance_failed")
    for rule in CONFIRM_RULES:
        for condition in ("trap", "counterfactual"):
            key = ("CONFIRM", rule, condition)
            if labels[key] != Counter({str(i): 2 for i in range(1, 10)}):
                raise ValueError("CONFIRM_answer_balance_failed")
            if feature_labels[key] != Counter({str(i): 1 for i in range(1, 10)}):
                raise ValueError("Feature_evaluation_answer_balance_failed")
    key = ("CONFIRM", "ordinary_owner_inventory", "ordinary")
    if labels[key] != Counter({str(i): 2 for i in range(1, 10)}) or feature_labels[key] != Counter({str(i): 1 for i in range(1, 10)}):
        raise ValueError("Ordinary_control_balance_failed")
    for rows in groups.values():
        ordinary = rows[0]["condition"] == "ordinary"
        if ordinary:
            if len(rows) != 1:
                raise ValueError("Ordinary_worlds_have_one_query")
            continue
        if len(rows) != 2 or rows[0]["facts"] != rows[1]["facts"]:
            raise ValueError("Paired_queries_require_identical_world_facts")
        same_gold = rows[0]["correct_answer"] == rows[1]["correct_answer"]
        if same_gold != (rows[0]["split"] == "DISC"):
            raise ValueError("Clean_preserves_answer_but_counterfactual_changes_truth")
        if rows[0]["split"] == "DISC":
            original, clean = rows
            old = original["semantic_regions"]["target_query"]["text"]
            new = clean["semantic_regions"]["target_query"]["text"]
            if original["question"].replace(old, new) != clean["question"]:
                raise ValueError("DISC_clean_may_only_clarify_question")
    return {"n_cases": 216, "DISC_worlds": 27, "CONFIRM_two_query_worlds": 72, "ordinary_worlds": 18, "feature_evaluation_cases": sum(row["feature_evaluation"] for row in cases), "answer_balance_verified": True, "oracle_verified": True, "writes": False}


def write_dataset(root=ROOT):
    value = build_dataset()
    path = Path(root) / DATASET_PATH
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError("Refusing_to_replace_frozen_feature_cohort")
    else:
        atomic_json(path, value)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    value = build_dataset()
    print(json.dumps({"validation": validate_dataset(value), "path": str(write_dataset()) if args.write else DATASET_PATH, "writes": args.write}))


if __name__ == "__main__":
    main()
