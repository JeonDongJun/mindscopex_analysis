"""DISC-only behavioral pilot: readability without solving the question.

Every world has a prose trap and a structured clean rendition of the same
ordered atomic records and the identical query. No path, final state, selected
record value, or computed answer is added. These are controlled synthetic
development tasks, not independently held-out CRT or causal feature evidence.
"""

# Preserve authored stimulus sentences on one source line.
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

ASSET_ROOT = "experiments/assets/jlens_followup_20261010/trap_readability_pilot_20261031"
ASSET_PATH = ASSET_ROOT + "/b000/cohort.json"
SEED = "trap_readability_pilot_20261031_v1"
LABELS = (1, 2, 3, 4)
FAMILIES = ("inverse_relation_composition", "reported_claim_scope", "locker_current_tracking")
LURE_RULES = {
    FAMILIES[0]: "last_numbered_employee_source_in_presented_manager_records",
    FAMILIES[1]: "use_verified_inventory_instead_of_the_requested_speakers_claim",
    FAMILIES[2]: "keep_initial_location_and_ignore_subsequent_content_swaps",
}
WORDS = (
    "Luna", "Kite", "Moss", "Reef", "Pine", "Vale", "Gale", "Ruby",
    "Cedar", "Maple", "Hazel", "Quartz", "Aspen", "Birch", "Coral", "Delta",
    "Ember", "Flint", "Grove", "Harbor", "Iris", "Jade", "Lake", "Orchid",
)
PEOPLE = ("Mina", "Noah", "Ravi", "Zoe", "Lena", "Omar", "Ivy", "Theo",
          "Nora", "Alex", "Sara", "Evan", "Maya", "Finn", "Rose", "Liam")
CONTRACT = {
    "same_atomic_facts": True,
    "same_fact_order": True,
    "same_query": True,
    "same_query_position": True,
    "same_answer": True,
    "same_required_operations": True,
    "no_computed_answer_or_intermediate_added": True,
    "no_unverified_candidate_added": True,
    "change": "prose_to_one_atomic_record_per_line_with_explicit_relation_or_source_labels",
}


def check_index(index):
    if type(index) is not int or not 0 <= index < 256:
        raise ValueError("Finite_batch_index_0_through_255_required")


def letters(number):
    result = ""
    while True:
        result = chr(97 + number % 26) + result
        number = number // 26 - 1
        if number < 0:
            return result


def rng_for(index, *parts):
    check_index(index)
    value = "|".join((SEED, str(index), *map(str, parts))).encode()
    return random.Random(int(hashlib.sha256(value).hexdigest(), 16))


def region(question, text):
    if question.count(text) != 1:
        raise ValueError("Semantic_region_must_be_unique")
    start = question.index(text)
    return {"text": text, "char_start": start, "char_end": start + len(text)}


def simulate(family, facts=None, query=None):
    """Interpret records independently of the constructor's chosen gold label."""
    if isinstance(family, dict):
        row = family
        family, facts, query = row["semantic_lineage"], row["facts"], row["oracle"]["query"]
    if family == "inverse_relation_composition":
        mapping = dict(facts["ordered_manager_edges"])
        if len(mapping) != len(facts["ordered_manager_edges"]):
            raise ValueError("One_manager_per_person_required")
        matches = []
        for employee in facts["employees"]:
            node = str(employee)
            for _ in range(query["hops"]):
                node = mapping.get(node)
                if node is None:
                    break
            if node == query["director"]:
                matches.append(employee)
        if len(matches) != 1:
            raise ValueError("Unique_inverse_path_required")
        return str(matches[0])
    if family == "reported_claim_scope":
        matches = [count for speaker, target, count in facts["claims"]
                   if speaker == query["speaker"] and target == query["target"]]
        if query.get("source") != "claim" or len(matches) != 1:
            raise ValueError("Unique_claim_attribution_required")
        return str(matches[0])
    if family == "locker_current_tracking":
        if query.get("time") != "current":
            raise ValueError("Current_locker_query_required")
        contents = {label: "target" if label == facts["initial_locker"] else f"other_{label}"
                    for label in LABELS}
        for a, b in facts["ordered_swaps"]:
            contents[a], contents[b] = contents[b], contents[a]
        return str(next(label for label, item in contents.items() if item == "target"))
    raise ValueError("Known_pilot_family_required")


def shortcut(family, facts):
    if family == "inverse_relation_composition":
        # This is an explicit recency heuristic, not a claim that it caused an
        # observed model answer. Its candidate is chosen before model outputs.
        numbered_sources = [a for a, _ in facts["ordered_manager_edges"] if a in {"1", "2", "3", "4"}]
        return numbered_sources[-1]
    if family == "reported_claim_scope":
        return str(facts["verified_inventory"][facts["queried_target"]])
    if family == "locker_current_tracking":
        return str(facts["initial_locker"])
    raise ValueError("Known_shortcut_family_required")


def _specs(chunk):
    inverse_labels = ((1, 2), (3, 4), (1, 2)) if chunk == 0 else ((3, 4), (1, 2), (3, 4))
    result = [(FAMILIES[0], hops, gold) for hops, labels in enumerate(inverse_labels, 1) for gold in labels]
    claim = (3, 4, 1, 2, 3) if chunk == 0 else (1, 2, 3, 4, 4)
    locker = (4, 1, 2, 3, 4) if chunk == 0 else (1, 1, 2, 2, 3)
    result += [(FAMILIES[1], 1, gold) for gold in claim]
    result += [(FAMILIES[2], 2 + (i + chunk) % 2, gold) for i, gold in enumerate(locker)]
    return result


def foil_assignments(chunk, specs, *, index=0):
    # Each ordered gold!=foil combination occurs at least once in each chunk.
    # A separately seeded derangement supplies the fourth observation per gold.
    rng = rng_for(index, "foil_balance", chunk)
    extra = list(LABELS)
    while any(gold == foil for gold, foil in zip(LABELS, extra, strict=True)):
        rng.shuffle(extra)
    assignments = {}
    for gold in LABELS:
        positions = [i for i, (_, _, number) in enumerate(specs) if number == gold]
        candidates = [i for i in LABELS if i != gold] + [extra[gold - 1]]
        rng.shuffle(candidates)
        assignments.update(zip(positions, candidates, strict=True))
    return assignments


def make_world(chunk, ordinal, family, hops, gold, foil, *, index=0):
    rng = rng_for(index, "world", chunk, ordinal)
    if family == FAMILIES[0]:
        words = rng.sample(WORDS, 4 * hops)
        edges, directors = [], {}
        for employee in LABELS:
            chain = [str(employee), *words[(employee - 1) * hops:employee * hops]]
            edges.extend([list(pair) for pair in zip(chain, chain[1:])])
            directors[employee] = chain[-1]
        rng.shuffle(edges)
        # Keep the recency foil the final numbered source, without grouping the
        # queried chain or adding its solution to either rendition.
        foil_edge = next(edge for edge in edges if edge[0] == str(foil))
        edges.remove(foil_edge)
        edges.append(foil_edge)
        facts = {"employees": list(LABELS), "ordered_manager_edges": edges}
        query = {"director": directors[gold], "hops": hops}
    elif family == FAMILIES[1]:
        speaker, target, other_speaker, other_target = rng.sample(PEOPLE, 4)
        claims = [[speaker, target, gold], [other_speaker, other_target, rng.choice(LABELS)]]
        facts = {"claims": claims, "verified_inventory": {target: foil}, "queried_target": target}
        query = {"source": "claim", "speaker": speaker, "target": target}
    else:
        middle = [number for number in LABELS if number not in {gold, foil}]
        rng.shuffle(middle)
        path = [foil, *middle[:hops - 1], gold]
        facts = {"initial_locker": foil,
                 "ordered_swaps": [list(pair) for pair in zip(path, path[1:])],
                 "owner": PEOPLE[(chunk * 5 + ordinal) % len(PEOPLE)]}
        query = {"time": "current"}
    facts["world_label"] = "Study" + letters(index) + "_" + letters(chunk) + "_" + letters(ordinal)
    if simulate(family, facts, query) != str(gold) or shortcut(family, facts) != str(foil):
        raise ValueError("Constructed_world_does_not_match_independent_oracles")
    return facts, query, LURE_RULES[family]


def render(family, facts, query, condition):
    clean = condition == "clean"
    if condition not in {"trap", "clean"}:
        raise ValueError("Known_rendition_required")
    if family == FAMILIES[0]:
        premise = "Each person has exactly the listed direct manager. Following a link means moving from that person to the manager, never the reverse."
        scene = "The numbered employees are 1, 2, 3, and 4."
        if clean:
            lines = [f"Person {a} -> direct manager {b}." for a, b in facts["ordered_manager_edges"]]
        else:
            lines = [f"{a}'s direct manager is {b}." for a, b in facts["ordered_manager_edges"]]
        table = ("\n" if clean else " ").join(lines)
        target = f"Which numbered employee reaches {query['director']} after following exactly {query['hops']} manager links?"
        foil_index = max(i for i, (a, _) in enumerate(facts["ordered_manager_edges"]) if a in {"1", "2", "3", "4"})
        cue = lines[foil_index]
        style = "one_directed_atomic_relation_per_line"
    elif family == FAMILIES[1]:
        premise = "Quoted statements record what the named speakers said. The verified inventory is a separate source and does not rewrite any quotation."
        scene = "The following records concern statements and an independently checked inventory."
        if clean:
            lines = [f"Quoted statement | speaker: {speaker} | subject: {target} | token count: {count}."
                     for speaker, target, count in facts["claims"]]
            lines += [f"Verified inventory | subject: {target} | token count: {count}."
                      for target, count in facts["verified_inventory"].items()]
        else:
            lines = [f"{speaker} says, '{target} has {count} tokens.'"
                     for speaker, target, count in facts["claims"]]
            lines += [f"The verified current inventory records {target} with {count} tokens."
                      for target, count in facts["verified_inventory"].items()]
        table = ("\n" if clean else " ").join(lines)
        target = f"According to {query['speaker']}'s statement, how many tokens does {query['target']} have?"
        cue = lines[-1]
        style = "one_source_labeled_atomic_record_per_line"
    else:
        premise = "Every listed exchange swaps the complete contents of its two lockers, not their numbers. Exchanges happen in the listed order."
        scene = "Four lockers are numbered 1 through 4. Every other locker contains a different unrelated object."
        start = f"At the start, {facts['owner']}'s notebook is in locker {facts['initial_locker']}."
        if clean:
            lines = [start, *[f"Exchange {step}: locker {a} <-> locker {b}."
                              for step, (a, b) in enumerate(facts["ordered_swaps"], 1)]]
        else:
            lines = [start, *[f"Exchange {step} swaps the contents of lockers {a} and {b}."
                              for step, (a, b) in enumerate(facts["ordered_swaps"], 1)]]
        table = ("\n" if clean else " ").join(lines)
        target = f"After every listed exchange, which locker currently holds {facts['owner']}'s notebook?"
        cue = start
        style = "one_ordered_atomic_event_per_line"
    question = "\n".join((f"Case {facts['world_label']}. " + scene, premise, table, target))
    return question, {
        "decisive_premise": region(question, premise),
        "salient_cue": region(question, cue), "lure_cue": region(question, cue),
        "target_query": region(question, target), "question_target": region(question, target),
        "atomic_fact_records": region(question, table),
    }, style


def build_asset(index=0):
    check_index(index)
    cases = []
    for chunk in range(2):
        specs = _specs(chunk)
        foils = foil_assignments(chunk, specs, index=index)
        for ordinal, (family, hops, gold) in enumerate(specs):
            foil = foils[ordinal]
            facts, query, rule = make_world(chunk, ordinal, family, hops, gold, foil, index=index)
            world_id = f"readability1031::b{index:03d}::chunk{chunk + 1}::world{ordinal:02d}::{family}"
            for condition in ("trap", "clean"):
                question, regions, style = render(family, facts, query, condition)
                cases.append({
                    "case_id": world_id + "::" + condition, "pair_id": world_id,
                    "world_id": world_id, "chunk": chunk + 1, "world_index": ordinal,
                    "template_id": family + "::" + condition,
                    "semantic_group": family, "semantic_lineage": family,
                    "primary_type": "role", "condition": condition, "split": "DISC",
                    "question": question, "correct_answer": str(gold), "gold": str(gold),
                    "lure_answer": str(foil), "foil": str(foil),
                    "facts": copy.deepcopy(facts), "oracle": {
                        "query": copy.deepcopy(query), "answer": str(gold),
                        "method": "independent_typed_atomic_record_simulation",
                        "lure_rule": rule, "lure_answer": str(foil),
                    },
                    "required_operations": hops, "semantic_regions": regions,
                    "clean_style": style if condition == "clean" else "prose_atomic_records",
                    "clean_contract": copy.deepcopy(CONTRACT),
                    "feature_selection_allowed": True, "hyperparameter_selection_allowed": True,
                    "steering_direction_fit_allowed": True,
                    "external_validation": False, "independent_final_test": False,
                    "ambiguous": False, "new_task_family_claim": False,
                    "source": {"kind": "prospective_behavioral_readability_development_pilot",
                               "seed": SEED, "batch_index": index,
                               "created_after_v3_behavior_review": True,
                               "shortcut_is_a_prespecified_candidate_not_an_established_model_mechanism": True},
                })
    value = {
        "dataset_id": f"trap_readability_pilot_20261031_v1_b{index:03d}", "schema_version": 1,
        "batch_index": index,
        "seed": SEED, "seed_frozen_before_pilot_outputs": True,
        "n_cases": 64, "n_pairs": 32, "chunk_size": 32, "n_chunks": 2,
        "split_counts": {"DISC": 64}, "condition_counts": {"trap": 32, "clean": 32},
        "family_case_counts": {FAMILIES[0]: 24, FAMILIES[1]: 20, FAMILIES[2]: 20},
        "scope": "DISC_only_behavioral_capability_and_readability_pilot_not_sealed_confirmation",
        "no_computed_answers_or_paths_added": True,
        "counterbalance": "each_chunk_has_four_worlds_per_gold_and_per_foil_1to4_and_all12_ordered_unequal_pairs",
        "interpretation_warning": "prose_to_structured_readability_changes_multiple_surface_cues; a reversal_is_not_yet_a_universal_trap_feature_or_pure_single_factor_effect",
        "batch_novelty": "fresh_seeded_worlds_and_namespace_with_known_rules_and_renderers_not_new_mechanisms",
        "cases": cases,
    }
    validate_asset(value)
    return value


def validate_asset(value):
    index = value.get("batch_index")
    check_index(index)
    rows = value.get("cases", [])
    if value.get("n_cases") != 64 or value.get("n_pairs") != 32 or value.get("chunk_size") != 32 or value.get("n_chunks") != 2 or len(rows) != 64 or len({r["case_id"] for r in rows}) != 64 or len({r["question"] for r in rows}) != 64:
        raise ValueError("Exact_64_unique_cases_required")
    if value.get("seed") != SEED or value.get("seed_frozen_before_pilot_outputs") is not True or value.get("split_counts") != {"DISC": 64}:
        raise ValueError("Prospective_DISC_only_seed_and_inventory_required")
    if value.get("dataset_id") != f"trap_readability_pilot_20261031_v1_b{index:03d}" or value.get("condition_counts") != {"trap": 32, "clean": 32} or value.get("family_case_counts") != {FAMILIES[0]: 24, FAMILIES[1]: 20, FAMILIES[2]: 20} or value.get("no_computed_answers_or_paths_added") is not True:
        raise ValueError("Exact_pilot_identity_and_declared_inventory_required")
    if Counter(r["semantic_lineage"] for r in rows) != {FAMILIES[0]: 24, FAMILIES[1]: 20, FAMILIES[2]: 20}:
        raise ValueError("Exact_three_family_inventory_required")
    groups, chunks = defaultdict(list), defaultdict(list)
    for position, row in enumerate(rows):
        family, condition = row["semantic_lineage"], row["condition"]
        expected_world = f"readability1031::b{index:03d}::chunk{position // 32 + 1}::world{(position % 32) // 2:02d}::{family}"
        expected_label = "Study" + letters(index) + "_" + letters(position // 32) + "_" + letters((position % 32) // 2)
        if row["world_id"] != expected_world or row["source"].get("batch_index") != index or row["source"].get("seed") != SEED or row["facts"].get("world_label") != expected_label:
            raise ValueError("Exact_batch_world_and_prospective_source_binding_required")
        if row["split"] != "DISC" or condition not in {"trap", "clean"} or row["primary_type"] != "role" or row["semantic_group"] != family or row["template_id"] != family + "::" + condition:
            raise ValueError("Exact_behavioral_pilot_case_fields_required")
        if row["chunk"] != position // 32 + 1 or row["condition"] != ("trap" if position % 2 == 0 else "clean") or row["case_id"] != row["world_id"] + "::" + condition or row["pair_id"] != row["world_id"]:
            raise ValueError("Contiguous_whole_pairs_in_each_32case_chunk_required")
        if row["correct_answer"] not in {"1", "2", "3", "4"} or row["lure_answer"] not in {"1", "2", "3", "4"} or row["correct_answer"] == row["lure_answer"] or row["gold"] != row["correct_answer"] or row["foil"] != row["lure_answer"]:
            raise ValueError("Distinct_single_digit_gold_and_shortcut_required")
        if simulate(row) != row["correct_answer"] or shortcut(family, row["facts"]) != row["lure_answer"] or row["oracle"]["answer"] != row["correct_answer"] or row["oracle"]["lure_answer"] != row["lure_answer"]:
            raise ValueError("Independent_answer_and_shortcut_oracles_must_agree")
        if row["oracle"].get("lure_rule") != LURE_RULES[family] or row["oracle"].get("method") != "independent_typed_atomic_record_simulation":
            raise ValueError("Exact_independent_oracle_and_prespecified_shortcut_rule_required")
        question, spans, style = render(family, row["facts"], row["oracle"]["query"], condition)
        if row["question"] != question or row["semantic_regions"] != spans or row["clean_style"] != (style if condition == "clean" else "prose_atomic_records"):
            raise ValueError("Exact_atomic_facts_only_renderer_and_semantic_spans_required")
        if row["clean_contract"] != CONTRACT or row.get("external_validation") is not False or row.get("independent_final_test") is not False or row.get("ambiguous") is not False or row.get("new_task_family_claim") is not False:
            raise ValueError("Honest_operation_preserving_DISC_pilot_scope_required")
        for flag in ("feature_selection_allowed", "hyperparameter_selection_allowed", "steering_direction_fit_allowed"):
            if row.get(flag) is not True:
                raise ValueError("All_pilot_rows_are_development_only")
        for span in spans.values():
            if question[span["char_start"]:span["char_end"]] != span["text"]:
                raise ValueError("Exact_semantic_character_span_required")
        if family == FAMILIES[0]:
            if row["required_operations"] != row["oracle"]["query"]["hops"] or row["required_operations"] not in {1, 2, 3}:
                raise ValueError("One_two_or_three_inverse_hops_required")
        elif family == FAMILIES[1]:
            if row["required_operations"] != 1:
                raise ValueError("One_attributed_source_lookup_required")
        elif row["required_operations"] != len(row["facts"]["ordered_swaps"]) or row["required_operations"] not in {2, 3}:
            raise ValueError("Current_query_must_require_two_or_three_real_swaps")
        groups[row["world_id"]].append(row)
        chunks[row["chunk"]].append(row)
    if len(groups) != 32:
        raise ValueError("Exact_32_worlds_required")
    for group in groups.values():
        if len(group) != 2 or {r["condition"] for r in group} != {"trap", "clean"} or group[0]["facts"] != group[1]["facts"] or group[0]["oracle"] != group[1]["oracle"] or group[0]["correct_answer"] != group[1]["correct_answer"] or group[0]["required_operations"] != group[1]["required_operations"] or group[0]["semantic_regions"]["target_query"]["text"] != group[1]["semantic_regions"]["target_query"]["text"]:
            raise ValueError("Each_readability_pair_must_keep_world_query_gold_and_operations")
    for chunk, group in chunks.items():
        traps = [r for r in group if r["condition"] == "trap"]
        if len(group) != 32 or Counter(r["correct_answer"] for r in traps) != {str(i): 4 for i in LABELS} or Counter(r["lure_answer"] for r in traps) != {str(i): 4 for i in LABELS}:
            raise ValueError("Each_chunk_must_balance_gold_and_foil_independently")
        if {(r["correct_answer"], r["lure_answer"]) for r in traps} != {(str(a), str(b)) for a in LABELS for b in LABELS if a != b}:
            raise ValueError("All_12_ordered_unequal_gold_foil_pairs_required_per_chunk")
        if Counter((r["semantic_lineage"], r["required_operations"]) for r in traps if r["semantic_lineage"] == FAMILIES[0]) != {(FAMILIES[0], hops): 2 for hops in (1, 2, 3)}:
            raise ValueError("Each_chunk_must_cover_all_three_inverse_hop_budgets")
    return {
        "n_cases": 64, "n_pairs": 32, "chunk_size": 32, "n_chunks": 2,
        "oracle_verified": True, "shortcut_oracle_verified": True,
        "same_world_query_and_operations": True, "computed_answers_or_paths_added": False,
        "DISC_only": True, "external_validation": False, "writes": False,
    }


def write_asset(*, root=ROOT, index=0):
    value = build_asset(index)
    path = Path(root) / ASSET_ROOT / f"b{index:03d}/cohort.json"
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError("Refusing_to_overwrite_frozen_readability_pilot")
    else:
        atomic_json(path, value)
    return path


def build_batch(index):
    return build_asset(index)


def write_batch(index, *, root=ROOT):
    return write_asset(root=root, index=index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    asset = build_asset(args.index)
    result = {"validation": validate_asset(asset), "writes": args.write}
    if args.write:
        result["path"] = str(write_asset(index=args.index))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
