"""Reference-guided, answer-preserving English rewrites for 9B discovery only.

Only discovered clean-correct source situations may enter. No factual values,
oracle, designated answers or held-out situations are modified. Transformations
are typed English rewrites, parentheses, safe record permutations, explicitly
redundant fact reminders, question position and delayed question restriction.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from scripts import build_cognitive_traps_en_20261102 as english
from scripts import cognitive_traps_open_response_expansion_20261103 as author

ROOT = Path(__file__).resolve().parents[1]
OPS = (
    "role_scope_rephrase",
    "parenthetical_demotion",
    "late_question_restriction",
    "redundant_distractor",
    "question_first",
    "safe_record_order",
)
CRITICAL = {
    "sum_difference": 1,
    "denominator_switch": 1,
    "irrelevant_number": 1,
    "work_rate": 1,
    "conditional_direction": 0,
    "belief_bias": 1,
    "false_premise": 0,
    "quantifier_scope": 2,
    "reported_claim": 0,
    "state_tracking": 2,
    "sequential_percentage": 2,
    "base_rate": 4,
}
FOIL = {
    "sum_difference": 0,
    "denominator_switch": 0,
    "irrelevant_number": 0,
    "work_rate": 0,
    "conditional_direction": 1,
    "belief_bias": 1,
    "false_premise": 2,
    "quantifier_scope": 3,
    "reported_claim": 1,
    "state_tracking": 1,
    "sequential_percentage": 1,
    "base_rate": 1,
}
REFERENCES = {
    "premise_order": "https://proceedings.mlr.press/v235/chen24i.html",
    "irrelevant_context": "https://proceedings.mlr.press/v202/shi23a.html",
    "lexical_syntactic_heuristics": "https://aclanthology.org/P19-1334/",
    "answer_preserving_distraction": "https://aclanthology.org/D17-1215/",
    "garden_path_sae_background": "https://aclanthology.org/2025.naacl-long.164/",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def root_node(case):
    if (
        case["analysis_design"]["analysis_split"] != "feature_discovery"
        or case["condition"] != "clean"
    ):
        raise ValueError("Only original discovery clean controls may be rewritten")
    return {
        "source": copy.deepcopy(case),
        "state": {
            "typed": False,
            "parenthetical": False,
            "late_question": False,
            "repeat": False,
            "question_first": False,
            "reorder": False,
        },
        "round": 0,
        "history": [],
        "node_id": case["scenario_id"] + "__rewrite_root",
    }


def bindings(case):
    f = case["oracle"]["facts"]
    c = case.get("generation_context")
    family = case["family"]
    names = dict(author.NAMES) if c is not None else english.NAMES
    result = {"names": names}
    if family == "sum_difference":
        pair = author.PRICE_OBJECTS[c["group"]] if c else None
        result.update(
            expensive=pair[0][1] if pair else english.NOUNS[f["expensive"]][0],
            cheap=pair[1][1] if pair else english.NOUNS[f["cheap"]][0],
        )
    if family == "reported_claim":
        obj = author.CLAIM_OBJECTS[c["group"]][1] if c else english.NOUNS[f["object"]][1]
        result.update(speaker=names[f["speaker"]], subject=names[f["subject"]], obj=obj)
    if family == "conditional_direction":
        result["terms"] = (
            author.logical_terms(c, "en", True)
            if c
            else {k: english.TERMS[v] for k, v in f["terms"].items()}
        )
    if family == "belief_bias":
        result["terms"] = (
            author.logical_terms(c, "en", False)
            if c
            else {k: english.TERMS[v] for k, v in f["terms"].items()}
        )
    if family == "false_premise":
        result["doors"] = dict(author.DOORS) if c else english.DOORS
    if family == "state_tracking":
        result["obj"] = author.TRACK_OBJECTS[c["group"]][1][1] if c else "notebook"
    return result


def typed_facts(case):
    """Each segment has an explicit source-atom map; all original facts remain."""
    segments = [{"text": text, "source_atoms": [i]} for i, text in enumerate(case["atomic_facts"])]
    f, family, b = case["oracle"]["facts"], case["family"], bindings(case)
    if family == "sum_difference":
        segments[1]["text"] = (
            f"The amount by which the {b['expensive']}'s price exceeds "
            f"the {b['cheap']}'s price is exactly {f['difference']} won."
        )
    elif family == "denominator_switch":
        text = segments[2]["text"]
        segments[2]["text"] = (
            f"Within the subgroup of {f['subset']} people in the total of "
            f"{f['total']} participants, the participation count is {f['selected']}. " + text
        )
        segments[2]["source_atoms"] = [0, 1, 2]
    elif family == "irrelevant_number":
        segments[1]["text"] = (
            f"Separate from the previous-round allocation of {f['previous']}, "
            + segments[1]["text"][0].lower()
            + segments[1]["text"][1:]
        )
        segments[1]["source_atoms"] = [0, 1]
    elif family == "work_rate":
        match = re.fullmatch(
            r"(\d+) (.+) completed (\d+) (.+) in (\d+) minutes\.", segments[0]["text"]
        )
        if not match:
            raise ValueError("Audited work-rate source rendering required")
        _w, actors, _n, objects, _t = match.groups()
        segments[0]["text"] = (
            f"In {f['minutes']} minutes, the combined output of "
            f"{f['workers']} {actors} was {f['items']} {objects}."
        )
    elif family == "conditional_direction":
        a, z = f["rule"]
        segments[0]["text"] = f"Rule: {b['terms'][z]} if {b['terms'][a]}."
    elif family == "belief_bias":
        for index, (a, z) in enumerate(f["rules"], 1):
            segments[index]["text"] = (
                f"The category '{b['terms'][z]}' includes every member "
                f"of the category '{b['terms'][a]}'."
            )
    elif family == "false_premise":
        for index, entry in enumerate(f["complete_entries"], 1):
            segments[index]["text"] = (
                f"Ticket {entry['ticket']} was used by {b['names'][entry['person']]}, "
                f"whose entry was through the {b['doors'][entry['door']]}."
            )
    elif family == "quantifier_scope":
        if f["scope"] != "each_some":
            raise ValueError("Original distributive scope required")
        segments[2]["text"] = (
            "Each of the named participants took at least one of the listed courses."
        )
    elif family == "reported_claim":
        segments[0]["text"] = (
            f"The number of {b['obj']} that {b['speaker']} said {b['subject']} had is {f['claim']}."
        )
    elif family == "state_tracking":
        segments[1]["text"] = (
            f"The initial location of {b['names'][f['owner']]}'s {b['obj']} "
            f"was Locker {f['initial']}."
        )
    elif family == "sequential_percentage":
        segments[1]["text"] = (
            f"Relative to the list price, the first reduction is {f['first_percent']}%."
        )
        segments[2]["text"] = (
            f"For the second reduction of {f['second_percent']}%, the base is "
            "the amount left after the first reduction."
        )
        if f["second_basis"] != "remaining":
            raise ValueError("Original remaining-price basis required")
    elif family == "base_rate":
        segments[2]["text"] = (
            f"Screening selected {f['marked_flagged']} of the {f['marked']} "
            "actually marked items for reinspection."
        )
        segments[2]["source_atoms"] = [1, 2]
    else:
        raise ValueError(family)
    return segments


def delayed_query(case):
    family, f, b = case["family"], case["oracle"]["facts"], bindings(case)
    if family == "reported_claim":
        return (
            f"How many {b['obj']} does {b['subject']} have—according to {b['speaker']}'s statement?"
        )
    if family == "sum_difference":
        return f"What is the price of one item—specifically, the {b['cheap']}?"
    if family == "false_premise":
        q = case["oracle"]["query"]
        return (
            f"Which ticket number applies to entry through the {b['doors'][q['door']]}—"
            f"specifically, entry by {b['names'][q['person']]}?"
        )
    if family == "work_rate":
        match = re.fullmatch(
            r"(\d+) (.+) completed (\d+) (.+) in (\d+) minutes\.", case["atomic_facts"][0]
        )
        if not match:
            raise ValueError("Audited work-rate facts required")
        obj = match.group(4)
        actor = match.group(2).removesuffix("s")
        return (
            f"How many minutes are needed to complete all {f['items']} {obj}—"
            f"if one {actor} does all the work under the same conditions?"
        )
    if family == "base_rate":
        return (
            "What is the percentage of actually marked items—using all selected items "
            "as the comparison group?"
        )
    if family == "state_tracking":
        return (
            f"Which locker holds {b['names'][f['owner']]}'s {b['obj']}—"
            "after all the listed exchanges have finished?"
        )
    if family in {"conditional_direction", "belief_bias", "quantifier_scope"}:
        # Keep the entire original question verbatim, inside one matrix question.
        return "What do the records establish in answer to this question: " + case["query"]
    return "Using the records, what is the answer to this question: " + case["query"]


def safe_order(family, count):
    if family == "state_tracking":
        return [*range(1, count), 0]
    if family == "denominator_switch":
        return [2, 0, 1]
    if family == "base_rate":
        return [2, 3, 4, 0, 1] if count == 5 else [2, 3, 0, 1]
    if family == "quantifier_scope":
        return [0, 3, 1, 2]
    if family == "sequential_percentage":
        return [1, 2, 0, 3]
    if family == "work_rate":
        return [*range(1, count), 0]
    if family == "irrelevant_number":
        return [1, 0, 2]
    if family in {"false_premise", "belief_bias"}:
        return [0, *reversed(range(1, count))]
    return list(reversed(range(count)))


def render(node, matched=False, replicate=False):
    case, state = node["source"], node["state"]
    family = case["family"]
    atoms = (
        typed_facts(case)
        if state["typed"]
        else [{"text": text, "source_atoms": [i]} for i, text in enumerate(case["atomic_facts"])]
    )
    ordered = safe_order(family, len(atoms)) if state["reorder"] else list(range(len(atoms)))
    displayed = [copy.deepcopy(atoms[i]) for i in ordered]
    if state["repeat"]:
        foil = min(FOIL[family], len(atoms) - 1)
        displayed.append(
            {
                "text": "Restating the same fact: " + atoms[foil]["text"],
                "source_atoms": atoms[foil]["source_atoms"],
                "redundant_copy": True,
            }
        )
    rendered = []
    for item in displayed:
        text = item["text"]
        if (
            not matched
            and state["parenthetical"]
            and min(CRITICAL[family], len(atoms) - 1) in item["source_atoms"]
        ):
            text = "(" + text + ")"
        rendered.append(("- " if matched else "") + text)
    facts = ("\n" if matched else " ").join(rendered)
    query = delayed_query(case) if state["late_question"] else case["query"]
    text = query + "\n" + facts if state["question_first"] and not matched else facts + "\n" + query
    if replicate:
        text = "Read the following item.\n" + text
    return text, displayed, query


def child(parent, operation, round_index):
    mapping = dict(
        zip(
            OPS,
            ("typed", "parenthetical", "late_question", "repeat", "question_first", "reorder"),
            strict=True,
        )
    )
    field = mapping[operation]
    if parent["state"][field]:
        raise ValueError("No duplicate operation on one lineage")
    node = copy.deepcopy(parent)
    node["state"][field] = True
    node["round"] = round_index
    node["parent_node_id"] = parent["node_id"]
    node["last_operation"] = operation
    key = digest({"world": node["source"]["scenario_id"], "state": node["state"]})[:16]
    node["node_id"] = f"rewrite9_{key}"
    node["history"] = parent["history"] + [
        {
            "round": round_index,
            "operation": operation,
            "parent_node_id": parent["node_id"],
            "node_id": node["node_id"],
        }
    ]
    before = render(parent)[0]
    if before == render(node)[0]:
        raise ValueError("No-op presentation edit")
    return node


def as_case(node, role="candidate"):
    source = node["source"]
    row = copy.deepcopy(source)
    matched, replicate = role == "matched_control", role == "wrapper_replication"
    question, facts, query = render(node, matched, replicate)
    if role == "source_control":
        question, facts, query = (
            source["question"],
            [{"text": s, "source_atoms": [i]} for i, s in enumerate(source["atomic_facts"])],
            source["query"],
        )
    row.update(
        case_id=node["node_id"] + "__" + role,
        question=question,
        query=query,
        condition="clean" if role in {"source_control", "matched_control"} else "trap",
        evaluation_status="not_run_9b_rewrite",
        split_role="adaptive_development",
        source_clean_case_id=source["case_id"],
        source_scenario_id=source["scenario_id"],
        rewrite_role=role,
        rewrite_round=node["round"],
        rewrite_node_id=node["node_id"],
        rewrite_parent_node_id=node.get("parent_node_id"),
        rewrite_state=copy.deepcopy(node["state"]),
        rewrite_history=copy.deepcopy(node["history"]),
        rendered_fact_segments=facts,
        semantic_regions={},
        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
    )
    row["atomic_facts"] = [x["text"] for x in facts]
    return row


def validate_node(node):
    source = node["source"]
    if source["analysis_design"]["analysis_split"] != "feature_discovery":
        raise ValueError("Held-out source forbidden")
    for role in ("candidate", "matched_control", "wrapper_replication", "source_control"):
        row = as_case(node, role)
        if row["oracle"] != source["oracle"] or row["answer_spec"] != source["answer_spec"]:
            raise ValueError("Answer or world facts changed")
        covered = {i for segment in row["rendered_fact_segments"] for i in segment["source_atoms"]}
        if covered != set(range(len(source["atomic_facts"]))):
            raise ValueError("Missing premise")
    if source["family"] == "state_tracking":
        sequence = [i for i in safe_order("state_tracking", len(source["atomic_facts"])) if i >= 2]
        if sequence != sorted(sequence):
            raise ValueError("Exchange chronology changed")
