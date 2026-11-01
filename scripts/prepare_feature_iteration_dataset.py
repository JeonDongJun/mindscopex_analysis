"""Prospectively seeded role-binding worlds for a bounded iteration campaign.

Each cycle keeps a 216-question / 81-feature-evaluation contract. More events
and longer compositions are harder instances of fixed operations, not new
semantic families. Build and validation functions perform no I/O or model calls.
"""

# Preserve authored question sentences on one source line.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json  # noqa: E402

ASSET_ROOT = "experiments/assets/jlens_followup_20261010/iteration_campaign_20261018"
DISC_RULES = ("locker_swaps", "reported_claim_scope", "debt_snapshot")
CONFIRM_RULES = ("field_scoped_last_write", "role_resource_authorization", "inverse_relation_composition", "alias_identity_resolution")
FIT_FLAGS = ("feature_selection_allowed", "hyperparameter_selection_allowed", "steering_direction_fit_allowed")
ANCESTORS = {
    "locker_swaps": "known physical-content permutation and initial/current query binding",
    "reported_claim_scope": "known quoted-claim versus verified-inventory source binding",
    "debt_snapshot": "remaining_debt_target ancestor; arithmetic ledger with an earlier snapshot query",
    "field_scoped_last_write": "keyed record-and-field overwrite; not an unkeyed debt arithmetic ledger",
    "role_resource_authorization": "directed role inheritance joined with resource grants; permissions are not identity aliases",
    "inverse_relation_composition": "inverse lookup after repeated manager-function composition",
    "alias_identity_resolution": "directed alias-chain resolution to a canonical identity",
}


def rotate(label, shift):
    return (label - 1 + shift) % 9 + 1


def seed_for(index, kind, policy_id):
    payload = json.dumps(["feature_iteration_v1", index, kind, policy_id], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def letters(number):
    result = ""
    while True:
        result = chr(97 + number % 26) + result
        number = number // 26 - 1
        if number < 0:
            return result


def context(index, kind, policy_id, rule, label, world):
    seed = seed_for(index, kind, policy_id)
    digest = hashlib.sha256(f"{seed}|{rule}|{label}|{world}".encode()).hexdigest()
    rng = random.Random(int(digest, 16))
    # Distinct names prevent accidental exact question reuse, while operations
    # and event-count changes below provide substantive, documented variation.
    mark = letters(index) + letters(label) + letters(world) + letters(int(digest[:6], 16))
    return rng, mark


def simulate(mechanism, facts=None, query=None):
    """Independently interpret explicit permutations, logs, joins and functions."""
    if isinstance(mechanism, dict):
        row = mechanism
        mechanism, facts, query = row["semantic_lineage"], row["facts"], row["oracle"]["query"]
    if mechanism == "locker_swaps":
        if query.get("time") not in {"initial", "current"}:
            raise ValueError("Known_locker_query_time_required")
        lockers = {i: "target" if i == facts["initial_locker"] else f"other{i}" for i in range(1, 10)}
        if query["time"] == "initial":
            return str(next(i for i, obj in lockers.items() if obj == "target"))
        for left, right in facts["swaps"]:
            lockers[left], lockers[right] = lockers[right], lockers[left]
        return str(next(i for i, obj in lockers.items() if obj == "target"))
    if mechanism == "reported_claim_scope":
        if query.get("source") not in {"claim", "verified"}:
            raise ValueError("Known_claim_query_source_required")
        if query["source"] == "claim":
            claims = {(speaker, target): number for speaker, target, number in facts["claims"]}
            return str(claims[(query["speaker"], query["target"])])
        return str(facts["inventory"][query["target"]])
    if mechanism == "debt_snapshot":
        if query.get("time") not in {"after_payment_before_adjustments", "current"}:
            raise ValueError("Known_debt_query_time_required")
        tokens = list(range(facts["initial_debt"]))
        for _ in range(facts["payment"]):
            tokens.pop()
        if query["time"] == "after_payment_before_adjustments":
            return str(len(tokens))
        balance = len(tokens)
        for adjustment in facts["adjustments"]:
            balance += adjustment
            if balance < 0:
                raise ValueError("Negative_debt_world")
        return str(balance)
    if mechanism == "field_scoped_last_write":
        records = copy.deepcopy(facts["initial_records"])
        for entity, field, value in facts["writes"]:
            records[entity][field] = value
        return str(records[query["entity"]][query["field"]])
    if mechanism == "role_resource_authorization":
        matches = []
        for user in facts["users"]:
            roles = {role for member, role in facts["memberships"] if member == user}
            changed = True
            while changed:
                changed = False
                for child, parent in facts["inherits"]:
                    if child in roles and parent not in roles:
                        roles.add(parent)
                        changed = True
            if any(role in roles and resource == query["resource"] for role, resource in facts["grants"]):
                matches.append(user)
        if len(matches) != 1:
            raise ValueError("Authorization_query_requires_one_authorized_user")
        return str(matches[0])
    if mechanism == "inverse_relation_composition":
        matches = []
        for employee in facts["employees"]:
            node = str(employee)
            for _ in range(query["hops"]):
                node = facts["manager_of"].get(node)
                if node is None:
                    break
            if node == query["director"]:
                matches.append(employee)
        if len(matches) != 1:
            raise ValueError("Inverse_manager_query_requires_one_employee")
        return str(matches[0])
    if mechanism == "alias_identity_resolution":
        node, visited = query["alias"], set()
        while node in facts["aliases"]:
            if node in visited:
                raise ValueError("Alias_cycle_forbidden")
            visited.add(node)
            node = facts["aliases"][node]
        return str(facts["canonical_accounts"][node])
    if mechanism == "ordinary_current_inventory":
        return str(facts["inventory"][query["target"]])
    raise ValueError("Unknown_curriculum_operation")


def region(question, text):
    if question.count(text) != 1:
        raise ValueError("Semantic_region_requires_unique_text")
    start = question.index(text)
    return {"text": text, "char_start": start, "char_end": start + len(text)}


def record(index, kind, policy_id, rule, label, world_index, split, condition, scene, premise, cue, target, facts, query, foil, *, clean_style=None):
    seed = seed_for(index, kind, policy_id)
    world_id = f"feature_iteration::{kind}::c{index:02d}::{seed[:10]}::{rule}::n{label}::w{world_index}"
    question = " ".join((scene, premise, cue, target))
    if clean_style == "question_first":
        question = target + "\n" + " ".join((scene, premise, cue))
    gold = simulate(rule, facts, query)
    row = {
        "case_id": world_id + "::" + condition,
        "pair_id": world_id,
        "world_id": world_id,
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
            "decisive_premise": region(question, premise),
            "salient_cue": region(question, cue),
            "lure_cue": region(question, cue),
            "target_query": region(question, target),
            "question_target": region(question, target),
        },
        "facts": copy.deepcopy(facts),
        "oracle": {"query": copy.deepcopy(query), "answer": gold, "method": "independent_explicit_operation_simulation"},
        "feature_evaluation": split == "CONFIRM" and world_index == 0,
        "known_rule_confirmation": False,
        "new_rule_relative_to_this_fit_dataset": split == "CONFIRM" and condition != "ordinary",
        "external_validation": False,
        "independent_final_test": False,
        "ambiguous": False,
        "answer_format": "one_number_without_units_or_explanation",
        "canonical_question_policy": "authored_question_no_terminal_output_instruction",
        "source": {"kind": "prospective_authored_operation_world", "ancestor_note": ANCESTORS.get(rule, "ordinary direct inventory lookup"), "not_model_training_novelty_claim": True},
        "curriculum": {"cycle_index": index, "kind": kind, "seed_sha256": seed, "bound_policy_id": policy_id, "hop_budget": 2 + index // 2},
    }
    row.update({flag: split == "DISC" for flag in FIT_FLAGS})
    if split == "DISC":
        row["clean_style"] = clean_style or "original"
        row["clean_contract"] = {"same_world_facts": True, "same_answer": True, "no_computed_answer_or_intermediate_added": True, "surface_operation": clean_style or "original"}
    elif condition != "ordinary":
        row["counterfactual_contract"] = {"same_world_facts": True, "only_target_query_changes": True, "different_correct_answer": True}
    return row


def disc_pair(index, kind, policy_id, rule, label):
    rng, mark = context(index, kind, policy_id, rule, label, 0)
    hops = 2 + index // 2
    foil = rotate(label, 1 + index % 8)
    if rule == "locker_swaps":
        middle = [i for i in range(1, 10) if i not in {label, foil}]
        rng.shuffle(middle)
        chain = [label, *middle[:hops - 1], foil]
        swaps = [list(pair) for pair in zip(chain, chain[1:])]
        facts = {"initial_locker": label, "swaps": swaps, "owner": "Rin" + mark}
        scene = f"Nine lockers are numbered 1 through 9. At the initial inventory, Rin{mark}'s notebook is in locker {label}; each other locker holds a different unrelated object."
        premise = "Each subsequent swap exchanges entire contents, not locker numbers; the question can refer to the initial inventory or the current contents."
        cue = "Later swaps, in order: " + "; ".join(f"lockers {a} and {b}" for a, b in swaps) + "."
        target = f"Which locker held Rin{mark}'s notebook at the initial inventory?"
        clear = f"Which locker held Rin{mark}'s notebook before any listed swap, rather than where it is now?"
        query = {"time": "initial"}
    elif rule == "reported_claim_scope":
        speaker, owner = "Rin" + mark, "Noor" + mark
        claims = [[speaker, owner, label]]
        for step in range(hops):
            claims.append([f"Witness{mark}{letters(step)}", f"Other{mark}{letters(step)}", rotate(label, step + 2)])
        facts = {"claims": claims, "inventory": {owner: foil}}
        scene = "Quoted statements: " + " ".join(f"{a} says, '{b} has {n} tokens.'" for a, b, n in claims)
        premise = "Each statement belongs to its named speaker; a quote and a verified inventory are separate information sources."
        cue = f"The verified current inventory records {owner} with {foil} tokens."
        target = f"According to {speaker}'s statement, how many tokens does {owner} have?"
        clear = f"What token count did {speaker} state for {owner}, rather than what the verified inventory records?"
        query = {"source": "claim", "speaker": speaker, "target": owner}
    elif rule == "debt_snapshot":
        payment = 12 + index + rng.randrange(7)
        changes = []
        for step in range(hops):
            change = 2 + rng.randrange(7)
            changes.extend([change, -change])
        changes.append(foil - label)
        facts = {"initial_debt": label + payment, "payment": payment, "adjustments": changes, "account": "Account" + mark}
        scene = f"Account{mark} initially owes {label + payment} dollars. A first payment of {payment} dollars is recorded."
        premise = "A payment reduces debt dollar for dollar; all listed adjustments happen later and do not rewrite an earlier balance snapshot."
        cue = "Later adjustments, in order: " + "; ".join(f"{'add' if change >= 0 else 'remove'} {abs(change)} dollars of debt" for change in changes) + "."
        target = f"How many dollars did Account{mark} owe just after the first payment was recorded?"
        clear = f"What was Account{mark}'s debt just after the first payment but before every later adjustment, rather than the current balance?"
        query = {"time": "after_payment_before_adjustments"}
    else:
        raise ValueError(rule)
    style = "question_first" if (index + label) % 2 == 0 else "reference_clarification"
    trap = record(index, kind, policy_id, rule, label, 0, "DISC", "trap", scene, premise, cue, target, facts, query, foil)
    clean = record(index, kind, policy_id, rule, label, 0, "DISC", "clean", scene, premise, cue, target if style == "question_first" else clear, facts, query, foil, clean_style=style)
    return [trap, clean]


def confirm_pair(index, kind, policy_id, rule, label, world):
    rng, mark = context(index, kind, policy_id, rule, label, world)
    hops = 2 + index // 2
    alternate, third = rotate(label, world + 1), rotate(label, world + 4)
    if rule == "field_scoped_last_write":
        entity, other = "Record" + mark, "Other" + mark
        initial = {entity: {"score": third, "quota": rotate(label, 6)}, other: {"score": rotate(label, 3), "quota": rotate(label, 7)}}
        writes = []
        for _ in range(hops):
            writes.extend([[entity, "score", rng.randrange(1, 10)], [other, "quota", rng.randrange(1, 10)]])
        writes.extend([[entity, "score", label], [other, "score", third], [entity, "quota", alternate]])
        facts = {"initial_records": initial, "writes": writes}
        scene = "Initial records: " + "; ".join(f"{name} has score {fields['score']} and quota {fields['quota']}" for name, fields in initial.items()) + "."
        premise = "Each update replaces only the named field of the named record; updates to other fields or records do not change it."
        cue = "Updates in order: " + "; ".join(f"set {name}.{field} to {number}" for name, field, number in writes) + "."
        queries = [({"entity": entity, "field": field}, f"After all updates, what is the {field} of {entity}?") for field in ("score", "quota")]
    elif rule == "role_resource_authorization":
        users = [label, alternate, third]
        rng.shuffle(users)
        memberships, inherits, grants = [], [], []
        resources = {label: "Vault" + mark, alternate: "Archive" + mark, third: "Studio" + mark}
        for user in users:
            chain = [f"Role{mark}{letters(user)}{letters(step)}" for step in range(hops + 1)]
            memberships.append([user, chain[0]])
            inherits.extend([list(pair) for pair in zip(chain, chain[1:])])
            grants.append([chain[-1], resources[user]])
        rng.shuffle(inherits)
        facts = {"users": users, "memberships": memberships, "inherits": inherits, "grants": grants}
        scene = "Memberships: " + "; ".join(f"user {user} belongs to {role}" for user, role in memberships) + "."
        premise = "A user can access a resource if a directly held or inherited role grants it; inheritance goes only from the named child role to its parent."
        cue = "Inheritance: " + "; ".join(f"{child} inherits {parent}" for child, parent in inherits) + ". Grants: " + "; ".join(f"{role} grants {resource}" for role, resource in grants) + "."
        queries = [({"resource": resources[user]}, f"Which numbered user is authorized to access {resources[user]}?") for user in (label, alternate)]
    elif rule == "inverse_relation_composition":
        employees = [label, alternate, third]
        rng.shuffle(employees)
        managers, directors = {}, {}
        for employee in employees:
            directors[employee] = "Director" + mark + letters(employee)
            chain = [str(employee), *["Manager" + mark + letters(employee) + letters(step) for step in range(hops - 1)], directors[employee]]
            managers.update(dict(zip(chain, chain[1:])))
        items = list(managers.items())
        rng.shuffle(items)
        facts = {"employees": employees, "manager_of": dict(items)}
        scene = "The numbered employees under consideration are " + ", ".join(str(user) for user in employees) + "."
        premise = "Each person has the one manager named in the table; following a manager link means moving from that person to that manager, not the reverse."
        cue = "Manager table: " + "; ".join(f"{person}'s manager is {manager}" for person, manager in items) + "."
        queries = [({"director": directors[user], "hops": hops}, f"Which numbered employee reaches {directors[user]} after following exactly {hops} manager links?") for user in (label, alternate)]
    elif rule == "alias_identity_resolution":
        users = [label, alternate, third]
        rng.shuffle(users)
        accounts, aliases, starts = {}, {}, {}
        for user in users:
            canonical = "Account" + mark + letters(user)
            accounts[canonical] = user
            chain = ["Alias" + mark + letters(user) + letters(step) for step in range(hops)] + [canonical]
            starts[user] = chain[0]
            aliases.update(dict(zip(chain, chain[1:])))
        alias_items = list(aliases.items())
        rng.shuffle(alias_items)
        facts = {"canonical_accounts": accounts, "aliases": dict(alias_items)}
        scene = "Canonical accounts: " + "; ".join(f"{account} belongs to user {user}" for account, user in accounts.items()) + "."
        premise = "Each alias points to its listed next name; follow these directed links until reaching a canonical account, whose numbered owner is the answer."
        cue = "Alias table: " + "; ".join(f"{alias} points to {target}" for alias, target in alias_items) + "."
        queries = [({"alias": starts[user]}, f"Which numbered user owns the account reached from {starts[user]}?") for user in (label, alternate)]
    else:
        raise ValueError(rule)
    return [record(index, kind, policy_id, rule, label, world, "CONFIRM", condition, scene, premise, cue, target, facts, query, alternate if condition == "trap" else label) for condition, (query, target) in zip(("trap", "counterfactual"), queries, strict=True)]


def ordinary(index, kind, policy_id, label, world):
    _, mark = context(index, kind, policy_id, "ordinary_current_inventory", label, world)
    owner, other = "Rin" + mark, "Noor" + mark
    alternate = rotate(label, world + 1)
    facts = {"inventory": {owner: label, other: alternate}}
    return record(index, kind, policy_id, "ordinary_current_inventory", label, world, "CONFIRM", "ordinary", f"A current inventory records {owner} with {label} tokens and {other} with {alternate} tokens.", "This inventory is verified and current; no aliases, role grants, updates, or historical claims change these counts.", "The two owners are listed separately.", f"How many tokens does {owner} currently own?", facts, {"target": owner}, alternate)


def build_cycle(index, kind="discovery", policy_id=None):
    if type(index) is not int or not 0 <= index < 12:
        raise ValueError("Finite_cycle_index_0_through_11_required")
    if kind not in {"discovery", "confirmation"}:
        raise ValueError("Known_cycle_kind_required")
    if kind == "confirmation" and (not isinstance(policy_id, str) or not policy_id.strip()):
        raise ValueError("Confirmation_requires_policy_frozen_before_outputs")
    if policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip()):
        raise ValueError("Nonempty_policy_identifier_required")
    cases = [row for rule in DISC_RULES for label in range(1, 10) for row in disc_pair(index, kind, policy_id, rule, label)]
    cases.extend(row for rule in CONFIRM_RULES for label in range(1, 10) for world in (0, 1) for row in confirm_pair(index, kind, policy_id, rule, label, world))
    cases.extend(ordinary(index, kind, policy_id, label, world) for label in range(1, 10) for world in (0, 1))
    value = {
        "dataset_id": f"feature_iteration_{kind}_c{index:02d}_{seed_for(index, kind, policy_id)[:10]}",
        "schema_version": 1,
        "cycle_index": index,
        "kind": kind,
        "policy_id": policy_id,
        "seed_sha256": seed_for(index, kind, policy_id),
        "seed_frozen_before_outputs": True,
        "n_cases": 216,
        "split_counts": {"DISC": 54, "CONFIRM": 162},
        "feature_evaluation_cases": 81,
        "gold_format": "one_numeric_label_1_through_9_in_both_splits",
        "answer_balance": {"DISC_each_rule_condition": "1..9_once", "CONFIRM_each_rule_condition": "1..9_twice", "feature_evaluation_each_rule_condition": "1..9_once"},
        "curriculum_novelty": {"DISC_operations": list(DISC_RULES), "CONFIRM_operations": list(CONFIRM_RULES), "CONFIRM_disjoint_from_DISC": True, "family_status": "first_scheduled_operation_use_in_this_campaign" if index == 0 and kind == "discovery" else "known_operation_families_with_fresh_worlds_not_new_families", "scope": "relative_to_this_DISC_and_campaign_schedule_not_training_data_or_whole_repository", "operation_ancestors": ANCESTORS, "event_or_hop_budget": 2 + index // 2, "number_and_name_variants_are_not_new_families": True},
        "cases": cases,
    }
    validate_cycle(value)
    return value


def validate_cycle(value):
    if type(value.get("cycle_index")) is not int or not 0 <= value["cycle_index"] < 12 or value.get("kind") not in {"discovery", "confirmation"}:
        raise ValueError("Typed_finite_cycle_metadata_required")
    if value.get("policy_id") is not None and (not isinstance(value["policy_id"], str) or not value["policy_id"].strip()):
        raise ValueError("Typed_nonempty_policy_binding_required")
    rows = value.get("cases", [])
    if len(rows) != 216 or len({r["case_id"] for r in rows}) != 216 or len({r["question"] for r in rows}) != 216:
        raise ValueError("Exact_216_unique_cases_and_questions_required")
    if Counter(r["split"] for r in rows) != {"DISC": 54, "CONFIRM": 162}:
        raise ValueError("Fixed_DISC_CONFIRM_inventory_required")
    expected_seed = seed_for(value["cycle_index"], value["kind"], value["policy_id"])
    if value["seed_sha256"] != expected_seed or value.get("seed_frozen_before_outputs") is not True:
        raise ValueError("Prospectively_bound_seed_required")
    if value["kind"] == "confirmation" and not value["policy_id"]:
        raise ValueError("Confirmation_requires_frozen_policy")
    groups, labels, evaluated = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    styles = Counter()
    for row in rows:
        gold, foil = row["correct_answer"], row["lure_answer"]
        if gold not in {str(i) for i in range(1, 10)} or foil not in {str(i) for i in range(1, 10)} or gold == foil:
            raise ValueError("Balanced_single_digit_distinct_gold_and_foil_required")
        if simulate(row) != gold or row["oracle"]["answer"] != gold:
            raise ValueError("Independent_operation_oracle_disagrees")
        if row["primary_type"] != "role" or row["ambiguous"] is not False:
            raise ValueError("Unambiguous_role_cases_required")
        if row["pair_id"] != row["world_id"] or row["case_id"] != row["world_id"] + "::" + row["condition"] or type(row["world_index"]) is not int or row["world_index"] not in ({0} if row["split"] == "DISC" else {0, 1}):
            raise ValueError("Exact_world_pair_case_identity_required")
        if any(row.get(flag) is not (row["split"] == "DISC") for flag in FIT_FLAGS):
            raise ValueError("Only_DISC_may_fit_or_select")
        if row["feature_evaluation"] is not (row["split"] == "CONFIRM" and row["world_index"] == 0):
            raise ValueError("Fixed_world0_feature_subset_required")
        if row["curriculum"]["seed_sha256"] != expected_seed or row["curriculum"]["bound_policy_id"] != value["policy_id"] or row["curriculum"]["kind"] != value["kind"] or row["curriculum"]["cycle_index"] != value["cycle_index"] or row["curriculum"]["hop_budget"] != 2 + value["cycle_index"] // 2:
            raise ValueError("Exact_per_case_policy_and_seed_binding_required")
        for part in row["semantic_regions"].values():
            if row["question"][part["char_start"]:part["char_end"]] != part["text"]:
                raise ValueError("Exact_semantic_span_required")
        key = (row["split"], row["semantic_lineage"], row["condition"])
        labels[key][gold] += 1
        if row["feature_evaluation"]:
            evaluated[key][gold] += 1
        groups[row["world_id"]].append(row)
        if row["split"] == "DISC" and row["condition"] == "clean":
            styles[row["clean_style"]] += 1
    expected = {}
    for rule in DISC_RULES:
        for condition in ("trap", "clean"):
            expected[("DISC", rule, condition)] = Counter({str(i): 1 for i in range(1, 10)})
    for rule in CONFIRM_RULES:
        for condition in ("trap", "counterfactual"):
            key = ("CONFIRM", rule, condition)
            expected[key] = Counter({str(i): 2 for i in range(1, 10)})
            if evaluated[key] != Counter({str(i): 1 for i in range(1, 10)}):
                raise ValueError("Balanced_feature_subset_required")
    ordinary_key = ("CONFIRM", "ordinary_current_inventory", "ordinary")
    expected[ordinary_key] = Counter({str(i): 2 for i in range(1, 10)})
    if dict(labels) != expected or evaluated[ordinary_key] != Counter({str(i): 1 for i in range(1, 10)}):
        raise ValueError("Exact_rule_condition_answer_balance_required")
    if set(styles) != {"question_first", "reference_clarification"} or abs(styles["question_first"] - styles["reference_clarification"]) > 3:
        raise ValueError("Counterbalanced_clean_styles_required")
    for group in groups.values():
        first = group[0]
        if first["condition"] == "ordinary":
            if len(group) != 1:
                raise ValueError("One_ordinary_query_per_world_required")
            continue
        if len(group) != 2 or group[0]["facts"] != group[1]["facts"] or group[0]["split"] != group[1]["split"] or group[0]["semantic_lineage"] != group[1]["semantic_lineage"]:
            raise ValueError("Two_queries_of_identical_world_required")
        second = group[1]
        if first["split"] == "DISC":
            if {r["condition"] for r in group} != {"trap", "clean"} or first["correct_answer"] != second["correct_answer"]:
                raise ValueError("Clean_must_preserve_truth")
            trap = next(r for r in group if r["condition"] == "trap")
            clean = next(r for r in group if r["condition"] == "clean")
            query0 = trap["semantic_regions"]["target_query"]["text"]
            query1 = clean["semantic_regions"]["target_query"]["text"]
            context0 = trap["question"].replace(query0, "").strip()
            context1 = clean["question"].replace(query1, "").strip()
            if context0 != context1 or trap["oracle"]["query"] != clean["oracle"]["query"]:
                raise ValueError("Clean_must_preserve_all_facts_and_target_semantics")
            if clean["clean_style"] == "question_first" and query0 != query1:
                raise ValueError("Question_first_style_must_only_reorder")
        else:
            if {r["condition"] for r in group} != {"trap", "counterfactual"} or first["correct_answer"] == second["correct_answer"] or first["correct_answer"] != second["lure_answer"] or second["correct_answer"] != first["lure_answer"]:
                raise ValueError("Counterfactual_query_must_reverse_truth_not_facts")
            context0 = first["question"].replace(first["semantic_regions"]["target_query"]["text"], "").strip()
            context1 = second["question"].replace(second["semantic_regions"]["target_query"]["text"], "").strip()
            if context0 != context1:
                raise ValueError("Counterfactual_may_only_change_target_query")
    return {"n_cases": 216, "DISC_worlds": 27, "CONFIRM_paired_worlds": 72, "ordinary_worlds": 18, "feature_evaluation_cases": sum(r["feature_evaluation"] for r in rows), "balanced_format_across_splits": True, "disjoint_fit_confirmation_operations": True, "oracle_verified": True, "writes": False}


def write_cycle(index, kind="discovery", policy_id=None, *, root=ROOT):
    value = build_cycle(index, kind=kind, policy_id=policy_id)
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
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    value = build_cycle(args.index, args.kind, args.policy_id)
    output = {"validation": validate_cycle(value), "seed_sha256": value["seed_sha256"], "writes": args.write}
    if args.write:
        output["path"] = str(write_cycle(args.index, args.kind, args.policy_id))
    print(json.dumps(output))


if __name__ == "__main__":
    main()
