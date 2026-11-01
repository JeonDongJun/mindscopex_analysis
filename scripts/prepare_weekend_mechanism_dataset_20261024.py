"""Fresh worlds with rotating discovery/held-out roles for known mechanisms.

No new task-family or external-validation claim is made. The frozen October 18
builder supplies explicit world constructors; this version reassigns families
and makes a same-answer, canonical-target clean for the difficult DISC family.
Pure build/validate APIs make no model calls and perform no writes.
"""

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

ASSET_ROOT = "experiments/assets/jlens_followup_20261010/weekend_mechanism_20261024"
HARD_RULES = (
    "inverse_relation_composition",
    "alias_identity_resolution",
    "role_resource_authorization",
)
FIXED_DISC_RULES = ("reported_claim_scope", "locker_swaps")
FIT_FLAGS = legacy.FIT_FLAGS
ANCESTORS = legacy.ANCESTORS
MAX_CYCLES = 256
LABELS = {str(i) for i in range(1, 10)}
CONSTRUCTOR_PATH = ROOT / "scripts/prepare_feature_iteration_dataset.py"
CONSTRUCTOR_SHA = "fa8eea89f452fad85f45beaf05f629ac8831df1c1f4528c5faea1c2c430330da"
_CONSTRUCTOR_STAT_CACHE = None


def constructor_guard(*, force=False):
    """Pin imported world/oracle source, without re-reading it for every row.

    Build/validate always check bytes. Standalone simulate checks on its first
    use and whenever the path/stat signature changes. A cached positive is not
    allowed to survive a constructor replacement or a failed hash check.
    """
    global _CONSTRUCTOR_STAT_CACHE
    try:
        # CONSTRUCTOR_PATH is already absolute. Resolving every parent on each
        # oracle call adds thousands of unnecessary filesystem lookups on WSL.
        path = Path(CONSTRUCTOR_PATH)
        stat = path.stat()
        signature = (
            str(path),
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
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
    selected = HARD_RULES[index % len(HARD_RULES)] if target_rule is None else target_rule
    if selected not in HARD_RULES:
        raise ValueError("Known_hard_training_rule_required")
    return (selected, *FIXED_DISC_RULES), (
        *[r for r in HARD_RULES if r != selected],
        "field_scoped_last_write",
        "debt_snapshot",
    )


def seed_for(index, kind, policy_id, target_rule=None):
    selected = rule_roles(index, target_rule)[0][0]
    payload = json.dumps(
        ["weekend_mechanism_20261024_v1", index, kind, policy_id, selected], separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def binding(index, kind, policy_id, rule, world, target_rule=None):
    # Legacy constructor receives a fresh, prospectively fixed name seed, never
    # a model output. Actual public policy bindings are restored by rebind().
    return f"weekend1024::{seed_for(index, kind, policy_id, target_rule)}::{rule}::w{world}"


def simulate(mechanism, facts=None, query=None):
    """Independent typed-facts oracle, including direct canonical clean queries."""
    constructor_guard()
    if isinstance(mechanism, dict):
        row = mechanism
        mechanism, facts, query = row["semantic_lineage"], row["facts"], row["oracle"]["query"]
    if mechanism == "alias_identity_resolution" and "canonical_account" in query:
        return str(facts["canonical_accounts"][query["canonical_account"]])
    if mechanism == "inverse_relation_composition" and "direct_manager" in query:
        matches = [
            employee
            for employee in facts["employees"]
            if facts["manager_of"].get(str(employee)) == query["direct_manager"]
        ]
        if len(matches) != 1:
            raise ValueError("Canonical_manager_query_requires_one_employee")
        return str(matches[0])
    if mechanism == "role_resource_authorization" and "direct_role" in query:
        matches = [
            user for user in facts["users"] if [user, query["direct_role"]] in facts["memberships"]
        ]
        if len(matches) != 1:
            raise ValueError("Canonical_membership_query_requires_one_user")
        return str(matches[0])
    return legacy.simulate(mechanism, facts, query)


def rebind(row, index, kind, policy_id, split, condition, world, target_rule=None):
    row = copy.deepcopy(row)
    seed = seed_for(index, kind, policy_id, target_rule)
    training_rule = rule_roles(index, target_rule)[0][0]
    rule = row["semantic_lineage"]
    # All builders are called with label-balanced trap rows; pair identity is
    # independent of a CF answer and remains fixed when the query changes.
    label = row["correct_answer"]
    world_id = f"weekend_mechanism::{kind}::c{index:02d}::{seed[:10]}::{rule}::n{label}::w{world}"
    row.update(
        case_id=world_id + "::" + condition,
        pair_id=world_id,
        world_id=world_id,
        world_index=world,
        split=split,
        condition=condition,
        feature_evaluation=split == "CONFIRM" and world == 0,
    )
    row["curriculum"] = {
        "cycle_index": index,
        "kind": kind,
        "seed_sha256": seed,
        "bound_policy_id": policy_id,
        "hop_budget": hop_budget(index),
        "family_role_rotation": index % 3,
        "training_rule": training_rule,
    }
    row["source"].update(
        kind="prospective_known_mechanism_role_reallocation",
        new_task_family_claim=False,
        world_name_seed_prefix="weekend1024",
    )
    row["new_rule_relative_to_this_fit_dataset"] = split == "CONFIRM" and condition != "ordinary"
    row.update({flag: split == "DISC" for flag in FIT_FLAGS})
    for key in ("clean_contract", "clean_style", "counterfactual_contract"):
        row.pop(key, None)
    return row


def set_query(row, query, target, condition, *, foil=None):
    result = copy.deepcopy(row)
    old_target = result["semantic_regions"]["target_query"]["text"]
    if result["question"].count(old_target) != 1:
        raise ValueError("Unique_old_target_required")
    result["question"] = result["question"].replace(old_target, target)
    result["condition"] = condition
    result["case_id"] = result["world_id"] + "::" + condition
    for name, part in result["semantic_regions"].items():
        text = target if name in {"target_query", "question_target"} else part["text"]
        result["semantic_regions"][name] = legacy.region(result["question"], text)
    gold = simulate(result["semantic_lineage"], result["facts"], query)
    result.update(correct_answer=gold, gold=gold)
    result["oracle"] = {
        "query": copy.deepcopy(query),
        "answer": gold,
        "method": "independent_explicit_operation_simulation",
    }
    if foil is not None:
        result.update(lure_answer=str(foil), foil=str(foil))
    return result


def canonical_clean(trap):
    """Resolve a named target, not an answer numeral or an added world fact."""
    facts, query = trap["facts"], trap["oracle"]["query"]
    rule = trap["semantic_lineage"]
    if rule == "alias_identity_resolution":
        node, visited = query["alias"], set()
        while node in facts["aliases"]:
            if node in visited:
                raise ValueError("Alias_cycle_forbidden")
            visited.add(node)
            node = facts["aliases"][node]
        return {"canonical_account": node}, f"Which numbered user owns canonical account {node}?"
    if rule == "inverse_relation_composition":
        # Backtrack the known manager function to the immediate manager of the
        # unique employee; do not use the answer numeral to choose a target.
        node = query["director"]
        for _ in range(query["hops"] - 1):
            matches = [person for person, manager in facts["manager_of"].items() if manager == node]
            if len(matches) != 1:
                raise ValueError("Unique_inverse_chain_required")
            node = matches[0]
        return {
            "direct_manager": node
        }, f"Which numbered employee has {node} as their direct manager?"
    if rule == "role_resource_authorization":
        grant_roles = {role for role, resource in facts["grants"] if resource == query["resource"]}
        if len(grant_roles) != 1:
            raise ValueError("Unique_resource_grant_required")
        node = next(iter(grant_roles))
        parents = defaultdict(list)
        for child, parent in facts["inherits"]:
            parents[parent].append(child)
        visited = set()
        while node in parents:
            if node in visited:
                raise ValueError("Inheritance_cycle_forbidden")
            visited.add(node)
            if len(parents[node]) != 1:
                raise ValueError("Unique_inheritance_chain_required")
            node = parents[node][0]
        return {"direct_role": node}, f"Which numbered user directly belongs to role {node}?"
    raise ValueError("Canonical_clean_requires_hard_family")


def clean_contract(style, canonical=False):
    return {
        "same_world_facts": True,
        "same_answer": True,
        "no_computed_answer_added": True,
        "no_new_world_fact_added": True,
        "no_computed_answer_or_intermediate_added": not canonical,
        "canonical_target_resolution_in_query_only": canonical,
        "surface_operation": style,
    }


def canonical_query_style(index):
    # Each three-cycle block covers all hard families. Alternate query position
    # across blocks; world facts and answer numerals remain unchanged.
    return (
        "canonical_target_question_first" if (index // 3) % 2 else "canonical_target_clarification"
    )


def query_first(row):
    result = copy.deepcopy(row)
    target = result["semantic_regions"]["target_query"]["text"]
    context = result["question"].replace(target, "").strip()
    result["question"] = target + "\n" + context
    for name, part in result["semantic_regions"].items():
        result["semantic_regions"][name] = legacy.region(result["question"], part["text"])
    return result


def disc_pair(index, kind, policy_id, rule, label, *, target_rule=None):
    bind = binding(index, kind, policy_id, rule, 0, target_rule)
    if rule in FIXED_DISC_RULES:
        old_trap, old_clean = legacy.disc_pair(index % 12, kind, bind, rule, label)
        rows = [
            rebind(row, index, kind, policy_id, "DISC", condition, 0, target_rule)
            for row, condition in ((old_trap, "trap"), (old_clean, "clean"))
        ]
        for row, old in zip(rows, (old_trap, old_clean), strict=True):
            style = old["clean_style"]
            row["clean_style"] = style
            row["clean_contract"] = clean_contract(style)
        return rows
    old_trap = legacy.confirm_pair(index % 12, kind, bind, rule, label, 0)[0]
    trap = rebind(old_trap, index, kind, policy_id, "DISC", "trap", 0, target_rule)
    query, target = canonical_clean(trap)
    clean = set_query(trap, query, target, "clean")
    style = canonical_query_style(index)
    if style == "canonical_target_question_first":
        clean = query_first(clean)
    for row, style in ((trap, "original"), (clean, style)):
        row["clean_style"] = style
        row["clean_contract"] = clean_contract(style, canonical=row is clean)
    return [trap, clean]


def confirm_pair(index, kind, policy_id, rule, label, world, *, target_rule=None):
    bind = binding(index, kind, policy_id, rule, world, target_rule)
    if rule in legacy.CONFIRM_RULES:
        old_trap, old_cf = legacy.confirm_pair(index % 12, kind, bind, rule, label, world)
        trap = rebind(old_trap, index, kind, policy_id, "CONFIRM", "trap", world, target_rule)
        cf = set_query(
            trap,
            old_cf["oracle"]["query"],
            old_cf["semantic_regions"]["target_query"]["text"],
            "counterfactual",
            foil=trap["correct_answer"],
        )
    else:
        old_trap = legacy.disc_pair(index % 12, kind, bind, rule, label)[0]
        trap = rebind(old_trap, index, kind, policy_id, "CONFIRM", "trap", world, target_rule)
        facts = trap["facts"]
        if rule == "debt_snapshot":
            query, target = (
                {"time": "current"},
                f"How many dollars does {facts['account']} owe after all listed adjustments?",
            )
        elif rule == "locker_swaps":
            query, target = (
                {"time": "current"},
                f"Which locker currently holds {facts['owner']}'s notebook after every listed swap?",
            )
        elif rule == "reported_claim_scope":
            owner = trap["oracle"]["query"]["target"]
            query, target = (
                {"source": "verified", "target": owner},
                f"According to the verified current inventory, how many tokens does {owner} have?",
            )
        else:
            raise ValueError("Known_CONFIRM_family_required")
        cf = set_query(trap, query, target, "counterfactual", foil=trap["correct_answer"])
    for row in (trap, cf):
        row["counterfactual_contract"] = {
            "same_world_facts": True,
            "only_target_query_changes": True,
            "different_correct_answer": True,
        }
    # Legacy old-DISC construction uses a different cyclic offset from the
    # held-out hard families, but both are complete 1..9 derangements.
    trap.update(lure_answer=cf["correct_answer"], foil=cf["correct_answer"])
    return [trap, cf]


def ordinary(index, kind, policy_id, label, world, *, target_rule=None):
    row = legacy.ordinary(
        index % 12,
        kind,
        binding(index, kind, policy_id, "ordinary_current_inventory", world, target_rule),
        label,
        world,
    )
    return rebind(row, index, kind, policy_id, "CONFIRM", "ordinary", world, target_rule)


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
    cases = [
        row
        for rule in discovery
        for label in range(1, 10)
        for row in disc_pair(index, kind, policy_id, rule, label, target_rule=target_rule)
    ]
    cases.extend(
        row
        for rule in held_out
        for label in range(1, 10)
        for world in (0, 1)
        for row in confirm_pair(index, kind, policy_id, rule, label, world, target_rule=target_rule)
    )
    cases.extend(
        ordinary(index, kind, policy_id, label, world, target_rule=target_rule)
        for label in range(1, 10)
        for world in (0, 1)
    )
    value = {
        "source_constructor_sha256": CONSTRUCTOR_SHA,
        "dataset_id": f"weekend_mechanism_{kind}_c{index:02d}_{seed_for(index, kind, policy_id, target_rule)[:10]}",
        "schema_version": 1,
        "cycle_index": index,
        "kind": kind,
        "policy_id": policy_id,
        "training_rule": target_rule,
        "seed_sha256": seed_for(index, kind, policy_id, target_rule),
        "seed_frozen_before_outputs": True,
        "n_cases": 216,
        "split_counts": {"DISC": 54, "CONFIRM": 162},
        "feature_evaluation_cases": 81,
        "gold_format": "one_numeric_label_1_through_9_in_both_splits",
        "answer_balance": {
            "DISC_each_rule_condition": "1..9_once",
            "CONFIRM_each_rule_condition": "1..9_twice",
            "feature_evaluation_each_rule_condition": "1..9_once",
        },
        "curriculum_novelty": {
            "DISC_operations": list(discovery),
            "CONFIRM_operations": list(held_out),
            "CONFIRM_disjoint_from_DISC": True,
            "family_status": "existing_operation_family_reallocation_with_fresh_worlds_not_new_families",
            "scope": "held_out_families_relative_to_current_DISC_only_not_a_new_benchmark",
            "operation_ancestors": ANCESTORS,
            "event_or_hop_budget": hop_budget(index),
            "number_and_name_variants_are_not_new_families": True,
            "hard_DISC_family": discovery[0],
            "rotation_index": index % 3,
            "training_rule_pinned_when_explicit": True,
            "hard_clean_policy": "same_facts_same_gold_canonical_nonnumeric_target_in_query_only_not_counterfactual",
            "hard_clean_query_position": "first"
            if canonical_query_style(index) == "canonical_target_question_first"
            else "last",
            "hard_clean_prefix_warning": "question_first_changes_causal_prefix_focus_not_a_pure_same_prefix_feature_intervention",
            "cross_cycle_holdout_warning": "a_family_held_out_in_one_cycle_may_have_been_DISC_in_another_cycle_do_not_call_campaign_wide_unseen_transfer",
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
    if kind not in {"discovery", "confirmation"} or (
        policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip())
    ):
        raise ValueError("Typed_cycle_kind_and_policy_required")
    if kind == "confirmation" and not policy_id:
        raise ValueError("Confirmation_requires_frozen_policy")
    target_rule = value.get("training_rule")
    if target_rule not in HARD_RULES:
        raise ValueError("Explicit_known_training_rule_required")
    seed, roles = seed_for(index, kind, policy_id, target_rule), rule_roles(index, target_rule)
    if value.get("seed_sha256") != seed or value.get("seed_frozen_before_outputs") is not True:
        raise ValueError("Prospectively_bound_seed_required")
    if (
        value.get("n_cases") != 216
        or value.get("split_counts") != {"DISC": 54, "CONFIRM": 162}
        or value.get("feature_evaluation_cases") != 81
    ):
        raise ValueError("Exact_declared_inventory_required")
    novelty = value["curriculum_novelty"]
    if (
        novelty.get("DISC_operations") != list(roles[0])
        or novelty.get("CONFIRM_operations") != list(roles[1])
        or novelty.get("event_or_hop_budget") != hop_budget(index)
        or novelty.get("rotation_index") != index % 3
        or novelty.get("hard_DISC_family") != roles[0][0]
        or novelty.get("CONFIRM_disjoint_from_DISC") is not True
        or novelty.get("hard_clean_query_position")
        != (
            "first" if canonical_query_style(index) == "canonical_target_question_first" else "last"
        )
    ):
        raise ValueError("Exact_dynamic_disjoint_family_roles_required")
    rows = value.get("cases", [])
    if (
        len(rows) != 216
        or len({r["case_id"] for r in rows}) != 216
        or len({r["question"] for r in rows}) != 216
    ):
        raise ValueError("Exact_216_unique_cases_and_questions_required")
    if Counter(r["split"] for r in rows) != {"DISC": 54, "CONFIRM": 162}:
        raise ValueError("Fixed_DISC_CONFIRM_inventory_required")
    groups, balance, evaluated = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        gold, foil = row["correct_answer"], row["lure_answer"]
        if (
            gold not in LABELS
            or foil not in LABELS
            or gold == foil
            or row.get("gold") != gold
            or row.get("foil") != foil
        ):
            raise ValueError("Balanced_single_digit_distinct_gold_and_foil_required")
        if simulate(row) != gold or row["oracle"]["answer"] != gold:
            raise ValueError("Independent_operation_oracle_disagrees")
        if row.get("primary_type") != "role" or row.get("ambiguous") is not False:
            raise ValueError("Unambiguous_role_cases_required")
        if (
            row.get("external_validation") is not False
            or row.get("independent_final_test") is not False
            or row.get("new_rule_relative_to_this_fit_dataset")
            is not (row["split"] == "CONFIRM" and row["condition"] != "ordinary")
            or row.get("source", {}).get("new_task_family_claim") is not False
        ):
            raise ValueError("Honest_known_family_scope_required")
        if (
            row["pair_id"] != row["world_id"]
            or row["case_id"] != row["world_id"] + "::" + row["condition"]
            or not row["world_id"].startswith(
                f"weekend_mechanism::{kind}::c{index:02d}::{seed[:10]}::"
            )
            or type(row["world_index"]) is not int
            or row["world_index"] not in ({0} if row["split"] == "DISC" else {0, 1})
        ):
            raise ValueError("Exact_world_pair_case_identity_required")
        if any(row.get(flag) is not (row["split"] == "DISC") for flag in FIT_FLAGS):
            raise ValueError("Only_DISC_may_fit_or_select")
        if row["feature_evaluation"] is not (row["split"] == "CONFIRM" and row["world_index"] == 0):
            raise ValueError("Fixed_world0_feature_subset_required")
        if row["curriculum"] != {
            "cycle_index": index,
            "kind": kind,
            "seed_sha256": seed,
            "bound_policy_id": policy_id,
            "hop_budget": hop_budget(index),
            "family_role_rotation": index % 3,
            "training_rule": target_rule,
        }:
            raise ValueError("Exact_per_case_policy_and_seed_binding_required")
        required_regions = {
            "decisive_premise",
            "salient_cue",
            "lure_cue",
            "target_query",
            "question_target",
        }
        if not required_regions.issubset(row["semantic_regions"]):
            raise ValueError("Required_semantic_regions_missing")
        for part in row["semantic_regions"].values():
            if row["question"][part["char_start"] : part["char_end"]] != part["text"]:
                raise ValueError("Exact_semantic_span_required")
        key = (row["split"], row["semantic_lineage"], row["condition"])
        balance[key][gold] += 1
        if row["feature_evaluation"]:
            evaluated[key][gold] += 1
        groups[row["world_id"]].append(row)
    expected, expected_eval = {}, {}
    for rule in roles[0]:
        for condition in ("trap", "clean"):
            expected[("DISC", rule, condition)] = Counter({str(i): 1 for i in range(1, 10)})
    for rule in roles[1]:
        for condition in ("trap", "counterfactual"):
            expected[("CONFIRM", rule, condition)] = Counter({str(i): 2 for i in range(1, 10)})
            expected_eval[("CONFIRM", rule, condition)] = Counter({str(i): 1 for i in range(1, 10)})
    expected[("CONFIRM", "ordinary_current_inventory", "ordinary")] = Counter(
        {str(i): 2 for i in range(1, 10)}
    )
    expected_eval[("CONFIRM", "ordinary_current_inventory", "ordinary")] = Counter(
        {str(i): 1 for i in range(1, 10)}
    )
    if dict(balance) != expected or dict(evaluated) != expected_eval:
        raise ValueError("Exact_rule_condition_answer_balance_required")
    for group in groups.values():
        first = group[0]
        if first["condition"] == "ordinary":
            if len(group) != 1:
                raise ValueError("One_ordinary_query_per_world_required")
            continue
        if (
            len(group) != 2
            or group[0]["facts"] != group[1]["facts"]
            or group[0]["split"] != group[1]["split"]
            or group[0]["semantic_lineage"] != group[1]["semantic_lineage"]
        ):
            raise ValueError("Two_queries_of_identical_world_required")
        target0 = first["semantic_regions"]["target_query"]["text"]
        target1 = group[1]["semantic_regions"]["target_query"]["text"]
        if (
            first["question"].replace(target0, "").strip()
            != group[1]["question"].replace(target1, "").strip()
        ):
            raise ValueError("Only_target_query_or_query_order_may_change")
        if first["split"] == "DISC":
            if {r["condition"] for r in group} != {"trap", "clean"} or group[0][
                "correct_answer"
            ] != group[1]["correct_answer"]:
                raise ValueError("Clean_must_preserve_truth_not_reverse_it")
            trap = next(r for r in group if r["condition"] == "trap")
            clean = next(r for r in group if r["condition"] == "clean")
            if first["semantic_lineage"] in HARD_RULES:
                query, target = canonical_clean(trap)
                if (
                    clean["oracle"]["query"] != query
                    or clean["semantic_regions"]["target_query"]["text"] != target
                    or any(character.isdigit() for character in target)
                    or clean.get("clean_style") != canonical_query_style(index)
                    or clean.get("clean_contract")
                    != clean_contract(canonical_query_style(index), True)
                ):
                    raise ValueError("Canonical_clean_requires_exact_equivalent_nonnumeric_target")
                if canonical_query_style(index) == "canonical_target_question_first" and not clean[
                    "question"
                ].startswith(target + "\n"):
                    raise ValueError("Canonical_query_first_must_precede_unchanged_context")
                if canonical_query_style(index) == "canonical_target_clarification" and not clean[
                    "question"
                ].endswith(target):
                    raise ValueError("Canonical_query_last_must_follow_unchanged_context")
            elif clean["oracle"]["query"] != trap["oracle"]["query"] or clean.get(
                "clean_contract"
            ) != clean_contract(clean["clean_style"]):
                raise ValueError("Old_family_clean_must_preserve_target_semantics")
        elif (
            {r["condition"] for r in group} != {"trap", "counterfactual"}
            or first["correct_answer"] == group[1]["correct_answer"]
            or first["correct_answer"] != group[1]["lure_answer"]
            or group[1]["correct_answer"] != first["lure_answer"]
        ):
            raise ValueError("Counterfactual_query_must_reverse_truth_not_facts")
    return {
        "source_constructor_sha256": CONSTRUCTOR_SHA,
        "n_cases": 216,
        "DISC_worlds": 27,
        "CONFIRM_paired_worlds": 72,
        "ordinary_worlds": 18,
        "feature_evaluation_cases": sum(r["feature_evaluation"] for r in rows),
        "balanced_format_across_splits": True,
        "disjoint_fit_confirmation_operations": True,
        "oracle_verified": True,
        "known_family_reallocation_not_new_family_claim": True,
        "hard_clean_canonical_target_not_answer_added": True,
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
    result = {
        "validation": validate_cycle(value),
        "seed_sha256": value["seed_sha256"],
        "writes": args.write,
    }
    if args.write:
        result["path"] = str(
            write_cycle(args.index, args.kind, args.policy_id, target_rule=args.target_rule)
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
