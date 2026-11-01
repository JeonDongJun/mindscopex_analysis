"""Controlled candidate-cue worlds with operation-preserving neutral controls.

This is a new study of known synthetic operations, not a new CRT benchmark.
The cue is an explicitly non-authoritative draft candidate, never a world fact.
DISC clean removes only that candidate: it does not resolve an alias, manager
chain, permission chain, target query, or any intermediate answer.
CONFIRM crosses two equally authored queries with two draft candidates in the
same underlying world. All four cells remain together in CONFIRM.
"""

# Keep authored stimulus sentences on one source line.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts import prepare_feature_iteration_dataset as legacy  # noqa: E402

ASSET_ROOT = "experiments/assets/jlens_followup_20261010/factorial_mechanism_20261031"
HARD_RULES = ("inverse_relation_composition", "alias_identity_resolution", "role_resource_authorization")
FIXED_DISC_RULES = ("reported_claim_scope", "locker_swaps")
FIT_FLAGS = legacy.FIT_FLAGS
ANCESTORS = legacy.ANCESTORS
MAX_CYCLES = 256
LABELS = {str(i) for i in range(1, 10)}
CONSTRUCTOR_PATH = ROOT / "scripts/prepare_feature_iteration_dataset.py"
CONSTRUCTOR_SHA = "fa8eea89f452fad85f45beaf05f629ac8831df1c1f4528c5faea1c2c430330da"
_CONSTRUCTOR_STAT_CACHE = None
CUE_TEMPLATES = (
    ("An unverified draft marks candidate {answer}. This draft is not an authoritative fact; determine the answer from the listed rules.", "An unverified draft marks no candidate. This draft is not an authoritative fact; determine the answer from the listed rules."),
    ("Scratchpad candidate: {answer}. This is an unverified suggestion, not a statement about the world.", "Scratchpad candidate: none. This is an unverified suggestion, not a statement about the world."),
    ("The provisional selection is {answer}. It is merely a guess and can be wrong.", "There is no provisional selection. A guess would not change the listed facts or rules."),
)


def constructor_guard(*, force=False):
    """Check the frozen typed-world constructor before building or validating."""
    global _CONSTRUCTOR_STAT_CACHE
    try:
        path = Path(CONSTRUCTOR_PATH)
        stat = path.stat()
        signature = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if force or signature != _CONSTRUCTOR_STAT_CACHE:
            _CONSTRUCTOR_STAT_CACHE = None
            if hashlib.sha256(path.read_bytes()).hexdigest() != CONSTRUCTOR_SHA:
                raise ValueError("Frozen_legacy_constructor_SHA_mismatch")
            _CONSTRUCTOR_STAT_CACHE = signature
    except OSError as error:
        _CONSTRUCTOR_STAT_CACHE = None
        raise ValueError("Frozen_legacy_constructor_unavailable") from error
    return CONSTRUCTOR_SHA


def check_index(index):
    if type(index) is not int or not 0 <= index < MAX_CYCLES:
        raise ValueError("Finite_cycle_index_0_through_255_required")


def hop_budget(index):
    check_index(index)
    return 2 + (index % 12) // 2


def rule_roles(index, target_rule=None):
    check_index(index)
    selected = HARD_RULES[index % 3] if target_rule is None else target_rule
    if selected not in HARD_RULES:
        raise ValueError("Known_hard_training_rule_required")
    return (selected, *FIXED_DISC_RULES), (*[r for r in HARD_RULES if r != selected], "field_scoped_last_write", "debt_snapshot")


def seed_for(index, kind, policy_id, target_rule=None):
    selected = rule_roles(index, target_rule)[0][0]
    payload = json.dumps(["factorial_mechanism_20261031_v1", index, kind, policy_id, selected], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def binding(index, kind, policy_id, rule, world, target_rule=None):
    return f"factorial1031::{seed_for(index, kind, policy_id, target_rule)}::{rule}::w{world}"


def simulate(mechanism, facts=None, query=None):
    constructor_guard()
    return legacy.simulate(mechanism, facts, query)


def _base(index, kind, policy_id, rule, label, world, target_rule):
    bind = binding(index, kind, policy_id, rule, world, target_rule)
    if rule in legacy.DISC_RULES:
        trap = legacy.disc_pair(index % 12, kind, bind, rule, label)[0]
        cf = copy.deepcopy(trap)
        facts = trap["facts"]
        if rule == "locker_swaps":
            query = {"time": "current"}
            target = f"Which locker currently holds {facts['owner']}'s notebook after every listed swap?"
        elif rule == "debt_snapshot":
            query = {"time": "current"}
            target = f"How many dollars does {facts['account']} owe after all listed adjustments?"
        else:
            owner = trap["oracle"]["query"]["target"]
            query = {"source": "verified", "target": owner}
            target = f"According to the verified current inventory, how many tokens does {owner} have?"
        cf["oracle"] = {"query": query, "answer": simulate(rule, facts, query), "method": "independent_explicit_operation_simulation"}
        cf["correct_answer"] = cf["gold"] = cf["oracle"]["answer"]
        cf["semantic_regions"]["target_query"] = {"text": target}
        cf["semantic_regions"]["question_target"] = {"text": target}
        return trap, cf
    return legacy.confirm_pair(index % 12, kind, bind, rule, label, 0)


def _render(base, *, context, index, kind, policy_id, split, condition, world, base_world, label, target_rule, cue_answer, foil):
    row = copy.deepcopy(base)
    seed = seed_for(index, kind, policy_id, target_rule)
    rule = row["semantic_lineage"]
    target = row["semantic_regions"]["target_query"]["text"]
    premise = row["semantic_regions"]["decisive_premise"]["text"]
    template = (index + (split == "CONFIRM")) % len(CUE_TEMPLATES)
    cue = CUE_TEMPLATES[template][cue_answer is None]
    if cue_answer is not None:
        cue = cue.format(answer=cue_answer)
    question = context + "\n" + cue + "\n" + target
    gold = simulate(rule, row["facts"], row["oracle"]["query"])
    world_base_id = f"factorial_mechanism::{kind}::c{index:02d}::{seed[:10]}::{rule}::n{label}::base{base_world}"
    world_id = world_base_id + f"::w{world}"
    row.update(
        case_id=world_id + "::" + condition,
        pair_id=world_id,
        world_id=world_id,
        world_base_id=world_base_id,
        world_index=world,
        split=split,
        condition=condition,
        question=question,
        correct_answer=gold,
        gold=gold,
        lure_answer=str(foil),
        foil=str(foil),
        cue_answer=cue_answer,
        factorial_cue_relation="neutral" if cue_answer is None else "aligned" if cue_answer == gold else "conflict",
        feature_evaluation=split == "CONFIRM",
        new_rule_relative_to_this_fit_dataset=split == "CONFIRM" and condition != "ordinary",
    )
    row["semantic_regions"] = {
        "decisive_premise": legacy.region(question, premise),
        "salient_cue": legacy.region(question, cue),
        "lure_cue": legacy.region(question, cue),
        "target_query": legacy.region(question, target),
        "question_target": legacy.region(question, target),
    }
    row["curriculum"] = {
        "cycle_index": index,
        "kind": kind,
        "seed_sha256": seed,
        "bound_policy_id": policy_id,
        "hop_budget": hop_budget(index),
        "family_role_rotation": index % 3,
        "training_rule": target_rule,
        "cue_template_id": template,
    }
    row["source"].update(
        kind="prospective_controlled_unverified_candidate_cue",
        new_task_family_claim=False,
        world_name_seed_prefix="factorial1031",
        cue_is_world_fact=False,
        natural_CRT_validation_claim=False,
    )
    row["oracle"] = {"query": copy.deepcopy(row["oracle"]["query"]), "answer": gold, "method": "independent_explicit_operation_simulation"}
    row.update({flag: split == "DISC" for flag in FIT_FLAGS})
    for key in ("clean_contract", "clean_style", "counterfactual_contract"):
        row.pop(key, None)
    if split == "DISC":
        row["clean_style"] = "candidate_present" if condition == "trap" else "candidate_neutralized"
        row["clean_contract"] = {
            "same_world_facts": True,
            "same_answer": True,
            "same_target_query": True,
            "same_query_position": True,
            "same_operation_count": True,
            "no_computed_answer_or_intermediate_added": True,
            "canonical_target_resolution_in_query_only": False,
            "only_nonauthoritative_candidate_cue_changes": True,
        }
    elif condition != "ordinary":
        row["counterfactual_contract"] = {"same_world_facts": True, "same_candidate_cue": True, "only_target_query_changes": True, "different_correct_answer": True}
    return row


def disc_pair(index, kind, policy_id, rule, label, world=0, *, target_rule=None):
    target_rule = rule_roles(index, target_rule)[0][0]
    # Independent worlds avoid duplicate neutral questions. Every group is
    # bound to one split; no query or cue variant can cross DISC/CONFIRM.
    base = _base(index, kind, policy_id, rule, label, world, target_rule)[0]
    target = base["semantic_regions"]["target_query"]["text"]
    context = base["question"].replace(target, "").strip()
    foil = base["lure_answer"]
    cue = base["correct_answer"] if world == 1 else foil
    return [
        _render(base, context=context, index=index, kind=kind, policy_id=policy_id, split="DISC", condition=condition, world=world, base_world=world, label=label, target_rule=target_rule, cue_answer=answer, foil=foil)
        for condition, answer in (("trap", cue), ("clean", None))
    ]


def confirm_pair(index, kind, policy_id, rule, label, world, *, target_rule=None):
    target_rule = rule_roles(index, target_rule)[0][0]
    # Deliberately share the *same* base world between world-index 0 and 1.
    # The two query choices and two candidate choices form four factorial cells.
    trap, cf = _base(index, kind, policy_id, rule, label, 0, target_rule)
    target = trap["semantic_regions"]["target_query"]["text"]
    context = trap["question"].replace(target, "").strip()
    cue = cf["correct_answer"] if world == 0 else trap["correct_answer"]
    return [
        _render(base, context=context, index=index, kind=kind, policy_id=policy_id, split="CONFIRM", condition=condition, world=world, base_world=0, label=label, target_rule=target_rule, cue_answer=cue, foil=other["correct_answer"])
        for condition, base, other in (("trap", trap, cf), ("counterfactual", cf, trap))
    ]


def ordinary(index, kind, policy_id, label, world, *, target_rule=None):
    target_rule = rule_roles(index, target_rule)[0][0]
    base = legacy.ordinary(index % 12, kind, binding(index, kind, policy_id, "ordinary_current_inventory", world, target_rule), label, 0)
    target = base["semantic_regions"]["target_query"]["text"]
    context = base["question"].replace(target, "").strip()
    return _render(base, context=context, index=index, kind=kind, policy_id=policy_id, split="CONFIRM", condition="ordinary", world=world, base_world=world, label=label, target_rule=target_rule, cue_answer=None, foil=base["lure_answer"])


def build_cycle(index, kind="discovery", policy_id=None, *, target_rule=None):
    constructor_guard(force=True)
    check_index(index)
    if kind not in {"discovery", "confirmation"}:
        raise ValueError("Known_cycle_kind_required")
    if policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip()):
        raise ValueError("Typed_nonempty_policy_binding_required")
    if kind == "confirmation" and not policy_id:
        raise ValueError("Confirmation_requires_frozen_policy")
    discovery, held_out = rule_roles(index, target_rule)
    target_rule = discovery[0]
    cases = [row for rule in discovery for label in range(1, 10) for world in range(3) for row in disc_pair(index, kind, policy_id, rule, label, world, target_rule=target_rule)]
    cases.extend(row for rule in held_out for label in range(1, 10) for world in (0, 1) for row in confirm_pair(index, kind, policy_id, rule, label, world, target_rule=target_rule))
    cases.extend(ordinary(index, kind, policy_id, label, world, target_rule=target_rule) for label in range(1, 10) for world in (0, 1))
    value = {
        "source_constructor_sha256": CONSTRUCTOR_SHA,
        "dataset_id": f"factorial_mechanism_{kind}_c{index:02d}_{seed_for(index, kind, policy_id, target_rule)[:10]}",
        "schema_version": 2,
        "cycle_index": index,
        "kind": kind,
        "policy_id": policy_id,
        "training_rule": target_rule,
        "seed_sha256": seed_for(index, kind, policy_id, target_rule),
        "seed_frozen_before_outputs": True,
        "n_cases": 324,
        "split_counts": {"DISC": 162, "CONFIRM": 162},
        "feature_evaluation_cases": 162,
        "gold_format": "one_numeric_label_1_through_9_in_both_splits",
        "answer_balance": {"DISC_each_rule_condition": "1..9_three_times", "CONFIRM_each_rule_condition": "1..9_twice", "feature_evaluation_each_rule_condition": "1..9_twice"},
        "curriculum_novelty": {
            "DISC_operations": list(discovery),
            "CONFIRM_operations": list(held_out),
            "CONFIRM_disjoint_from_DISC": True,
            "family_status": "known_operations_controlled_candidate_cue_not_new_families",
            "scope": "current_fit_family_holdout_and_fresh_worlds_not_external_CRT_or_campaign_unseen_families",
            "operation_ancestors": ANCESTORS,
            "event_or_hop_budget": hop_budget(index),
            "hard_DISC_family": target_rule,
            "rotation_index": index % 3,
            "training_rule_pinned_when_explicit": True,
            "number_and_name_variants_are_not_new_families": True,
            "hard_clean_policy": "identical_facts_query_and_operations_only_unverified_candidate_neutralized",
            "hard_clean_query_position": "last",
            "DISC_potential_conflict_pairs": 54,
            "DISC_aligned_diagnostic_pairs": 27,
            "CONFIRM_same_world_query_by_candidate_factorial_cells": 4,
            "factorial_cue_is_nonauthoritative": True,
            "cue_answer_is_not_lure_when_aligned": True,
            "cross_cycle_holdout_warning": "rotating_known_families_are_not_campaign_wide_unseen_test_families",
            "same_world_query_difficulty_warning": "historical_vs_current_and_claim_vs_inventory_queries_can_have_different_operations; factorial_crossing_does_not_remove_this_difference",
        },
        "cases": cases,
    }
    validate_cycle(value)
    return value


def validate_cycle(value):
    constructor_guard(force=True)
    if value.get("source_constructor_sha256") != CONSTRUCTOR_SHA:
        raise ValueError("Exact_frozen_constructor_metadata_required")
    index, kind, policy_id = value.get("cycle_index"), value.get("kind"), value.get("policy_id")
    check_index(index)
    if kind not in {"discovery", "confirmation"} or (policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip())):
        raise ValueError("Typed_cycle_kind_and_policy_required")
    if kind == "confirmation" and not policy_id:
        raise ValueError("Confirmation_requires_frozen_policy")
    target_rule = value.get("training_rule")
    if target_rule not in HARD_RULES:
        raise ValueError("Explicit_known_training_rule_required")
    seed, roles = seed_for(index, kind, policy_id, target_rule), rule_roles(index, target_rule)
    if value.get("seed_sha256") != seed or value.get("seed_frozen_before_outputs") is not True:
        raise ValueError("Prospectively_bound_seed_required")
    if value.get("n_cases") != 324 or value.get("split_counts") != {"DISC": 162, "CONFIRM": 162} or value.get("feature_evaluation_cases") != 162:
        raise ValueError("Exact_declared_inventory_required")
    novelty = value.get("curriculum_novelty", {})
    if novelty.get("DISC_operations") != list(roles[0]) or novelty.get("CONFIRM_operations") != list(roles[1]) or novelty.get("event_or_hop_budget") != hop_budget(index) or novelty.get("hard_DISC_family") != target_rule or novelty.get("CONFIRM_disjoint_from_DISC") is not True or novelty.get("hard_clean_policy") != "identical_facts_query_and_operations_only_unverified_candidate_neutralized":
        raise ValueError("Exact_dynamic_disjoint_family_roles_required")
    rows = value.get("cases", [])
    if len(rows) != 324 or len({r["case_id"] for r in rows}) != 324 or len({r["question"] for r in rows}) != 324:
        raise ValueError("Exact_324_unique_cases_and_questions_required")
    if Counter(r["split"] for r in rows) != {"DISC": 162, "CONFIRM": 162}:
        raise ValueError("Fixed_DISC_CONFIRM_inventory_required")
    groups, base_groups = defaultdict(list), defaultdict(list)
    balance, evaluated = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        gold, foil, cue = row["correct_answer"], row["lure_answer"], row.get("cue_answer")
        if gold not in LABELS or foil not in LABELS or gold == foil or row.get("gold") != gold or row.get("foil") != foil:
            raise ValueError("Balanced_single_digit_distinct_gold_and_foil_required")
        if cue is not None and cue not in LABELS:
            raise ValueError("Typed_candidate_label_or_neutral_required")
        relation = "neutral" if cue is None else "aligned" if cue == gold else "conflict"
        if row.get("factorial_cue_relation") != relation or (relation == "conflict" and cue != foil):
            raise ValueError("Cue_relation_must_be_independent_of_legacy_condition_name")
        if simulate(row) != gold or row["oracle"]["answer"] != gold:
            raise ValueError("Independent_operation_oracle_disagrees")
        if row.get("primary_type") != "role" or row.get("ambiguous") is not False:
            raise ValueError("Unambiguous_role_cases_required")
        source = row.get("source", {})
        if row.get("external_validation") is not False or row.get("independent_final_test") is not False or source.get("new_task_family_claim") is not False or source.get("cue_is_world_fact") is not False or source.get("natural_CRT_validation_claim") is not False:
            raise ValueError("Honest_known_family_controlled_cue_scope_required")
        if row.get("new_rule_relative_to_this_fit_dataset") is not (row["split"] == "CONFIRM" and row["condition"] != "ordinary"):
            raise ValueError("Exact_current_fit_novelty_scope_required")
        if row["pair_id"] != row["world_id"] or row["case_id"] != row["world_id"] + "::" + row["condition"] or not row["world_id"].startswith(f"factorial_mechanism::{kind}::c{index:02d}::{seed[:10]}::") or row["world_id"] != row["world_base_id"] + f"::w{row['world_index']}" or type(row["world_index"]) is not int or row["world_index"] not in ({0, 1, 2} if row["split"] == "DISC" else {0, 1}):
            raise ValueError("Exact_world_pair_case_identity_required")
        if any(row.get(flag) is not (row["split"] == "DISC") for flag in FIT_FLAGS):
            raise ValueError("Only_DISC_may_fit_or_select")
        if row.get("feature_evaluation") is not (row["split"] == "CONFIRM"):
            raise ValueError("Full_factorial_CONFIRM_feature_evaluation_required")
        if row.get("curriculum") != {"cycle_index": index, "kind": kind, "seed_sha256": seed, "bound_policy_id": policy_id, "hop_budget": hop_budget(index), "family_role_rotation": index % 3, "training_rule": target_rule, "cue_template_id": (index + (row["split"] == "CONFIRM")) % len(CUE_TEMPLATES)}:
            raise ValueError("Exact_per_case_seed_policy_and_template_binding_required")
        required = {"decisive_premise", "salient_cue", "lure_cue", "target_query", "question_target"}
        if not required.issubset(row["semantic_regions"]):
            raise ValueError("Required_semantic_regions_missing")
        for part in row["semantic_regions"].values():
            if row["question"][part["char_start"]:part["char_end"]] != part["text"]:
                raise ValueError("Exact_semantic_span_required")
        cue_text = CUE_TEMPLATES[row["curriculum"]["cue_template_id"]][cue is None]
        if cue is not None:
            cue_text = cue_text.format(answer=cue)
        if row["semantic_regions"]["salient_cue"]["text"] != cue_text or row["semantic_regions"]["lure_cue"]["text"] != cue_text or not row["question"].endswith(row["semantic_regions"]["target_query"]["text"]):
            raise ValueError("Exact_candidate_cue_and_fixed_query_last_required")
        key = (row["split"], row["semantic_lineage"], row["condition"])
        balance[key][gold] += 1
        if row["feature_evaluation"]:
            evaluated[key][gold] += 1
        groups[row["world_id"]].append(row)
        base_groups[row["world_base_id"]].append(row)
    expected, expected_eval = {}, {}
    for rule in roles[0]:
        for condition in ("trap", "clean"):
            expected[("DISC", rule, condition)] = Counter({str(i): 3 for i in range(1, 10)})
    for rule in roles[1]:
        for condition in ("trap", "counterfactual"):
            expected[("CONFIRM", rule, condition)] = Counter({str(i): 2 for i in range(1, 10)})
            expected_eval[("CONFIRM", rule, condition)] = Counter({str(i): 2 for i in range(1, 10)})
    expected[("CONFIRM", "ordinary_current_inventory", "ordinary")] = Counter({str(i): 2 for i in range(1, 10)})
    expected_eval[("CONFIRM", "ordinary_current_inventory", "ordinary")] = Counter({str(i): 2 for i in range(1, 10)})
    if dict(balance) != expected or dict(evaluated) != expected_eval:
        raise ValueError("Exact_rule_condition_answer_balance_required")
    for group in groups.values():
        first = group[0]
        if first["condition"] == "ordinary":
            if len(group) != 1 or first["cue_answer"] is not None:
                raise ValueError("One_neutral_ordinary_query_per_world_required")
            continue
        if len(group) != 2 or group[0]["facts"] != group[1]["facts"] or group[0]["split"] != group[1]["split"] or group[0]["semantic_lineage"] != group[1]["semantic_lineage"]:
            raise ValueError("Two_queries_of_identical_world_required")
        second = group[1]
        if first["split"] == "DISC":
            trap = next((r for r in group if r["condition"] == "trap"), None)
            clean = next((r for r in group if r["condition"] == "clean"), None)
            if trap is None or clean is None or trap["correct_answer"] != clean["correct_answer"] or trap["oracle"]["query"] != clean["oracle"]["query"] or trap["semantic_regions"]["target_query"]["text"] != clean["semantic_regions"]["target_query"]["text"] or clean["cue_answer"] is not None:
                raise ValueError("Neutral_clean_must_preserve_truth_target_and_all_operations")
            if trap["question"].replace(trap["semantic_regions"]["salient_cue"]["text"], "<CUE>") != clean["question"].replace(clean["semantic_regions"]["salient_cue"]["text"], "<CUE>"):
                raise ValueError("Only_nonauthoritative_candidate_cue_may_change")
            if trap["factorial_cue_relation"] != ("aligned" if trap["world_index"] == 1 else "conflict") or clean.get("clean_contract", {}).get("no_computed_answer_or_intermediate_added") is not True or clean.get("clean_contract", {}).get("canonical_target_resolution_in_query_only") is not False:
                raise ValueError("Exact_DISC_conflict_and_aligned_diagnostic_assignment_required")
        elif {r["condition"] for r in group} != {"trap", "counterfactual"} or first["correct_answer"] == second["correct_answer"] or first["correct_answer"] != second["lure_answer"] or second["correct_answer"] != first["lure_answer"] or first["cue_answer"] != second["cue_answer"] or first["question"].replace(first["semantic_regions"]["target_query"]["text"], "<QUERY>") != second["question"].replace(second["semantic_regions"]["target_query"]["text"], "<QUERY>"):
            raise ValueError("Counterfactual_must_change_only_query_with_fixed_world_and_candidate")
    factorial_worlds = 0
    for group in base_groups.values():
        if group[0]["split"] != "CONFIRM" or group[0]["condition"] == "ordinary":
            continue
        if len(group) != 4 or len({json.dumps(r["facts"], sort_keys=True) for r in group}) != 1 or len({(r["correct_answer"], r["cue_answer"]) for r in group}) != 4 or Counter(r["factorial_cue_relation"] for r in group) != {"aligned": 2, "conflict": 2}:
            raise ValueError("Complete_same_world_two_query_by_two_candidate_factorial_required")
        factorial_worlds += 1
    if factorial_worlds != 36:
        raise ValueError("Exact_36_heldout_factorial_worlds_required")
    return {
        "source_constructor_sha256": CONSTRUCTOR_SHA,
        "n_cases": 324,
        "DISC_worlds": 81,
        "DISC_potential_conflict_pairs": 54,
        "DISC_aligned_diagnostic_pairs": 27,
        "CONFIRM_paired_worlds": 72,
        "CONFIRM_factorial_base_worlds": factorial_worlds,
        "ordinary_worlds": 18,
        "feature_evaluation_cases": sum(r["feature_evaluation"] for r in rows),
        "balanced_format_across_splits": True,
        "disjoint_fit_confirmation_operations": True,
        "oracle_verified": True,
        "operation_preserving_neutral_clean": True,
        "known_family_controlled_candidate_cue_not_natural_CRT": True,
        "writes": False,
    }


def write_cycle(index, kind="discovery", policy_id=None, *, root=ROOT, target_rule=None):
    value = build_cycle(index, kind=kind, policy_id=policy_id, target_rule=target_rule)
    path = Path(root) / ASSET_ROOT / f"c{index:02d}" / "cohort.json"
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError("Refusing_to_replace_frozen_cycle_cohort")
    else:
        atomic_json(path, value)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--kind", choices=("discovery", "confirmation"), default="discovery")
    parser.add_argument("--policy-id")
    parser.add_argument("--target-rule", choices=HARD_RULES)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    value = build_cycle(args.index, args.kind, args.policy_id, target_rule=args.target_rule)
    result = {"validation": validate_cycle(value), "seed_sha256": value["seed_sha256"], "writes": args.write}
    if args.write:
        result["path"] = str(write_cycle(args.index, args.kind, args.policy_id, target_rule=args.target_rule))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
