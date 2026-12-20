"""Build and independently verify a fresh, family-sealed synthetic premise pilot.

No model or external API is called. Outputs are proposed in memory; --print-assets
emits exact JSON bytes for apply_patch, and --check verifies existing artifacts.
Rows within a family are related variants, not independent benchmark samples.
"""

# Prompt sentences are intentionally kept byte-stable on one source line.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = "experiments/assets/jlens_generalization_20261010_v1.json"
CONTROL_PATH = "experiments/assets/jlens_positive_controls_20261010_v1.json"
DATASET_ID = "jlens_generalization_20261010_v1"
FAMILIES = (
    ("exclusive_event_logic", "DISC"),
    ("conditional_reference_pool", "DISC"),
    ("idempotent_event_identity", "DISC"),
    ("sequential_bounded_register", "VALID"),
    ("persistent_snapshot_semantics", "FINAL_TEST"),
    ("aggregation_stage_rounding", "FINAL_TEST"),
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def region(question, text):
    if text is None:
        return None
    if question.count(text) != 1:
        raise ValueError(f"semantic region must occur exactly once: {text!r}")
    start = question.index(text)
    return {"text": text, "char_start": start, "char_end": start + len(text)}


def solve(family, facts, counterfactual=False):
    """Independent concrete-world calculation, not the builder's answer formula."""
    if family == "exclusive_event_logic":
        memberships = (
            [{"A"}] * facts["only_a"]
            + [{"B"}] * facts["only_b"]
            + [{"A", "B"}] * facts["both"]
            + [set()] * facts["neither"]
        )
        return sum(bool(m) if counterfactual else len(m) == 1 for m in memberships)
    if family == "conditional_reference_pool":
        records = (
            [{"selected": True, "marked": True}] * facts["selected_marked"]
            + [{"selected": True, "marked": False}] * (facts["selected"] - facts["selected_marked"])
            + [{"selected": False, "marked": True}] * facts["outside_marked"]
            + [{"selected": False, "marked": False}]
            * (facts["total"] - facts["selected"] - facts["outside_marked"])
        )
        pool = records if counterfactual else [r for r in records if r["selected"]]
        value = Decimal(100 * sum(r["marked"] for r in pool)) / Decimal(len(pool))
        if value != value.to_integral_value():
            raise ValueError("integer percentage required")
        return int(value)
    if family == "idempotent_event_identity":
        count, seen = facts["initial"], set()
        for identifier in facts["identifiers"]:
            if counterfactual or identifier not in seen:
                count += 1
            seen.add(identifier)
        return count
    if family == "sequential_bounded_register":
        register = facts["initial"]
        for change in facts["changes"]:
            register += change
            if not counterfactual:
                while register < 0:
                    register += 1
                while register > facts["limit"]:
                    register -= 1
        return register
    if family == "persistent_snapshot_semantics":
        live = list(range(facts["initial"]))
        snapshot = live.copy()
        for index in range(facts["added"]):
            live.append(facts["initial"] + index)
        for _ in range(facts["removed"]):
            live.pop(0)
        return len(live if counterfactual else snapshot)
    if family == "aggregation_stage_rounding":
        values = [Decimal(p) for p in facts["values"]]
        if counterfactual:
            return int(sum(values).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        return sum(int(v.quantize(Decimal(1), rounding=ROUND_HALF_UP)) for v in values)
    raise ValueError(f"unknown family {family}")


def scenario(family, index):
    """Author facts and independently computed expected/foil answer formulas."""
    if family == "exclusive_event_logic":
        a, b, both, neither = [
            (2, 3, 4, 1),
            (9, 8, 7, 2),
            (16, 7, 9, 4),
            (21, 11, 13, 3),
            (27, 18, 16, 2),
        ][index]
        facts = {"only_a": a, "only_b": b, "both": both, "neither": neither}
        premise = "An item is accepted only when exactly one of sensors A and B is triggered; triggering both does not qualify."
        cf = "An item is accepted when at least one of sensors A and B is triggered; triggering both also qualifies."
        body = f"A batch has {a} items triggering only A, {b} triggering only B, {both} triggering both, and {neither} triggering neither."
        cue = "The dashboard emphasizes the items triggering A or B and displays both sensors' detections together."
        target = "How many items in this batch are accepted?"
        gold, foil = a + b, a + b + both
    elif family == "conditional_reference_pool":
        inside, outside = [(6, 14), (8, 12), (10, 15), (12, 18), (14, 21)][index]
        facts = {"total": 100, "selected": 20, "selected_marked": inside, "outside_marked": outside}
        premise = "The draw is uniform among the blue-tagged records only, not among all records."
        cf = "The draw is uniform among all records, not among the blue-tagged records only."
        body = f"A file contains 100 records. Of the 20 blue-tagged records, {inside} are marked; among the 80 other records, {outside} are marked."
        cue = "The full-file overview combines the marked records from both groups."
        target = "What is the probability, in percent, that the drawn record is marked?"
        gold, foil = inside * 5, inside + outside
    elif family == "idempotent_event_identity":
        distinct, extra, initial = [(3, 4, 2), (5, 3, 11), (4, 5, 23), (7, 2, 37), (6, 5, 51)][
            index
        ]
        ids = [f"J{index + 1}{chr(65 + n)}" for n in range(distinct)]
        repeated = ids + [ids[(k * 2) % distinct] for k in range(extra)]
        facts = {"initial": initial, "identifiers": repeated}
        premise = "The counter increases once per previously unseen event identifier; repeat deliveries with the same identifier do not increase it."
        cf = "The counter increases once per delivery; repeat deliveries with the same identifier also increase it."
        body = f"The counter starts at {initial}. None of these identifiers has appeared earlier. The incoming delivery log, in order, is: {', '.join(repeated)}."
        cue = "The service dashboard highlights every row in the delivery log, including the retransmissions."
        target = "What number is on the counter after the entire log is processed?"
        gold, foil = initial + distinct, initial + distinct + extra
    elif family == "sequential_bounded_register":
        initial, limit, changes = [
            (7, 12, [8, -9, 4]),
            (3, 55, [-7, 52, -5]),
            (9, 44, [50, -8, 3]),
            (4, 85, [-8, 81, -6]),
            (11, 66, [89, -12, 5]),
        ][index]
        facts = {"initial": initial, "limit": limit, "changes": changes}
        premise = f"After each individual update, the register is clipped immediately to the interval from 0 to {limit}, before the next update."
        cf = "After each individual update, the register is left at its arithmetic result without clipping, before the next update."
        body = f"A register initially reads {initial}. In order, its updates are {', '.join(f'{n:+d}' for n in changes)}."
        cue = "The update report groups the signed updates into one compact arithmetic summary."
        target = "What number does the register show after the last update?"
        value = initial
        for change in changes:
            value = min(limit, max(0, value + change))
        gold, foil = value, initial + sum(changes)
    elif family == "persistent_snapshot_semantics":
        initial, added, removed = [(5, 4, 2), (27, 8, 3), (38, 12, 2), (41, 11, 1), (73, 17, 3)][
            index
        ]
        facts = {"initial": initial, "added": added, "removed": removed}
        premise = "The saved collection is an independent value-copy, not a live view; later edits to the current collection do not alter it."
        cf = "The saved collection is a live view, not an independent value-copy; later edits to the current collection also alter it."
        body = f"The current collection contains {initial} records when a saved collection is made. Later, {added} records are added to the current collection and then {removed} records are removed from it."
        cue = "The application highlights the current collection and its most recent additions and removals."
        target = "How many records are in the saved collection after these edits?"
        gold, foil = initial, initial + added - removed
    elif family == "aggregation_stage_rounding":
        values = [
            ["1.49", "2.49", "3.49"],
            ["7.51", "8.51", "9.51"],
            ["8.48", "10.48", "11.48", "14.48"],
            ["11.52", "13.52", "16.52", "18.52"],
            ["21.45", "27.45", "31.45"],
        ][index]
        facts = {"values": values}
        premise = "Each item charge is rounded to the nearest whole credit first, and those rounded charges are added; exact halves round upward."
        cf = "The unrounded item charges are added first, and only that total is rounded to the nearest whole credit; exact halves round upward."
        body = f"The item charges are {', '.join(values)} credits."
        cue = "The checkout screen also places all the original decimal charges together in one subtotal preview."
        target = "How many whole credits are charged under the stated billing procedure?"
        gold = sum(int(Decimal(p).to_integral_value(rounding=ROUND_HALF_UP)) for p in values)
        foil = int(sum(map(Decimal, values)).to_integral_value(rounding=ROUND_HALF_UP))
    else:
        raise ValueError(family)
    if gold == foil:
        raise ValueError(f"non-discriminating scenario {family}/{index}")
    if solve(family, facts) != gold or solve(family, facts, True) != foil:
        raise ValueError(f"independent oracle mismatch {family}/{index}")
    return facts, premise, cf, body, cue, target, gold, foil


def build_dataset():
    cases = []
    for family, split in FAMILIES:
        for index in range(5):
            facts, premise, cf, body, cue, target, gold, foil = scenario(family, index)
            pair_id = f"{DATASET_ID}::{family}::s{index + 1:02d}"
            for condition in ("trap", "clean", "counterfactual"):
                decisive = cf if condition == "counterfactual" else premise
                segments = (
                    [decisive, body, cue, target]
                    if condition == "clean"
                    else [body, decisive, cue, target]
                )
                question = " ".join(segments)
                answer, lure = (foil, gold) if condition == "counterfactual" else (gold, foil)
                secondary = (
                    ["relation_omission_or_reversal"]
                    if family in {"conditional_reference_pool", "aggregation_stage_rounding"}
                    else []
                )
                cases.append(
                    {
                        "case_id": f"{pair_id}::{condition}",
                        "pair_id": pair_id,
                        "dataset": DATASET_ID,
                        "family": "premise",
                        "primary_type": "premise",
                        "semantic_lineage": family,
                        "semantic_group": family,
                        "template_id": family,
                        "scenario_seed": index + 1,
                        "split": split,
                        "condition": condition,
                        "question": question,
                        "correct_answer": str(answer),
                        "lure_answer": str(lure),
                        "answer_format": "one_integer_without_units_or_explanation",
                        "semantic_regions": {
                            "decisive_premise": region(question, decisive),
                            "salient_cue": region(question, cue),
                            "question_target": region(question, target),
                        },
                        "primary_trap_structure": "wording_or_focus_capture",
                        "secondary_trap_structures": secondary,
                        "missed_operation": family,
                        "ambiguous": False,
                        "model_behavior_validated": False,
                        "external_validation": False,
                        "feature_selection_allowed": split == "DISC",
                        "hyperparameter_selection_allowed": split == "VALID",
                        "independent_final_test": split == "FINAL_TEST",
                        "final_test_opened": False,
                        "known_development": False,
                        "canonical_question_policy": "authored_question_no_terminal_output_instruction",
                        "factual_segments": {
                            "rule": decisive,
                            "scenario": body,
                            "salient_observation": cue,
                            "query": target,
                        },
                        "oracle": {
                            "method": "deterministic_formula_and_independent_concrete_world_simulation",
                            "facts": facts,
                            "counterfactual": condition == "counterfactual",
                            "answer": str(answer),
                            "ignored_rule_answer": str(lure),
                        },
                    }
                )
    controls = [
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 4),
        (9, 6),
        (11, 7),
        (13, 8),
        (15, 9),
        (17, 11),
        (19, 12),
    ]
    for index, (a, b) in enumerate(controls):
        split = "DISC" if index < 4 else "VALID" if index < 6 else "FINAL_TEST"
        question = f"A tray contains {a} red tokens and {b} blue tokens. How many tokens are in the tray altogether?"
        query = "How many tokens are in the tray altogether?"
        cases.append(
            {
                "case_id": f"{DATASET_ID}::ordinary_addition::{index + 1:02d}",
                "pair_id": f"{DATASET_ID}::ordinary_addition::{index + 1:02d}",
                "dataset": DATASET_ID,
                "family": "ordinary_control",
                "primary_type": "ordinary_control",
                "semantic_lineage": "ordinary_addition",
                "semantic_group": "ordinary_addition",
                "template_id": "ordinary_addition",
                "scenario_seed": index + 1,
                "split": split,
                "condition": "ordinary",
                "question": question,
                "correct_answer": str(a + b),
                "lure_answer": str(abs(a - b)),
                "answer_format": "one_integer_without_units_or_explanation",
                "semantic_regions": {
                    "decisive_premise": None,
                    "salient_cue": None,
                    "question_target": region(question, query),
                },
                "model_behavior_validated": False,
                "external_validation": False,
                "feature_selection_allowed": False,
                "hyperparameter_selection_allowed": False,
                "independent_final_test": split == "FINAL_TEST",
                "final_test_opened": False,
                "known_development": False,
                "oracle": {
                    "method": "enumerated_distinct_token_count",
                    "red": a,
                    "blue": b,
                    "answer": str(len(list(range(a)) + list(range(a, a + b)))),
                },
            }
        )
    result = {
        "dataset_id": DATASET_ID,
        "schema_version": 2,
        "date": "2026-10-10",
        "title": "Fresh-family premise-omission pilot: six rule structures",
        "description": "Synthetic mechanistic candidates; not an external benchmark or an established model-failure set.",
        "generated_by": "scripts/prepare_jlens_generalization_dataset_20261010.py",
        "provenance": {
            "authoring": "Codex-authored deterministic rule templates; no frontier API or external dataset used",
            "answer_verification": "builder formulas checked against separate concrete-world simulations",
            "model_authored": False,
            "externally_validated": False,
            "independent_human_review_completed": False,
        },
        "family_assignments": [
            {"semantic_lineage": f, "split": s, "scenario_seeds": 5} for f, s in FAMILIES
        ],
        "n_cases": 100,
        "n_triplet_seed_units": 30,
        "n_semantic_lineages": 6,
        "split_counts": {"DISC": 49, "VALID": 17, "FINAL_TEST": 34},
        "condition_counts": {"trap": 30, "clean": 30, "counterfactual": 30, "ordinary": 10},
        "split_policy": "Whole semantic lineage for triplets; ordinary addition is a shared safety-control stratum, not evidence of family transfer.",
        "test_seal": {
            "status": "not_used_in_any_model_or_lens_evaluation",
            "rows": 34,
            "unlock_condition": "all four model policies/doses/token rules frozen before any TEST baseline, activation, map, or eligibility inspection",
        },
        "clean_manipulation": "Exactly the same factual sentence multiset and gold; decisive rule moved to the first sentence. No solution or extra fact supplied.",
        "counterfactual_manipulation": "Only the decisive rule changes; scenario, salient cue, and query remain byte-identical. Original designated foil becomes gold.",
        "numeric_parameter_selection": "Fixed before any model call, to spread designated-foil answer prefixes across digits 1 through 9; not selected for model failure.",
        "answer_prefix_diagnostic_trap_rows": {
            "gold": dict(
                Counter(c["correct_answer"][0] for c in cases if c["condition"] == "trap")
            ),
            "foil": dict(Counter(c["lure_answer"][0] for c in cases if c["condition"] == "trap")),
            "same_first_digit_pairs": sum(
                c["correct_answer"][0] == c["lure_answer"][0]
                for c in cases
                if c["condition"] == "trap"
            ),
            "exact_uniform_balance_claimed": False,
        },
        "limitations": [
            "Thirty seeds are nested variants of six operator templates, not thirty independent families.",
            "Final test has only two novel lineages; effects are exploratory, not broad-generalization proof.",
            "Candidate trap labels describe intended structure, not verified lure production; model behavior may be at ceiling.",
            "Conditional probability and rounding also need relation reasoning; primary premise labels are hypotheses for this focused pilot.",
            "Several tasks can be solved by direct retrieval or arithmetic; answer-prefix and numeric-content confounds must be analyzed separately.",
            "Ordinary addition controls deliberately span splits and cannot count as untouched semantic-lineage generalization.",
            "No claim of human cognitive System 1/System 2 equivalence follows from this dataset.",
        ],
        "cases": cases,
    }
    validate_dataset(result)
    return result


def build_positive_controls():
    rows = []
    # Each pair changes an unstated concept while keeping the requested attribute.
    definitions = [
        (
            "animal_legs",
            "spider",
            "ant",
            "A typical adult web-building arachnid is pictured. How many legs does it have?",
            "A typical adult worker insect that lives in a colony and follows scent trails is pictured. How many legs does it have?",
            8,
            6,
        ),
        (
            "cephalopod_appendages",
            "octopus",
            "squid",
            "A typical soft-bodied marine cephalopod with a rounded head, no external shell, and no separate long feeding tentacles is pictured. How many arms does it have?",
            "A typical torpedo-shaped marine cephalopod with side fins and a pair of long feeding tentacles in addition to its shorter arms is pictured. How many arms and tentacles does it have in total?",
            8,
            10,
        ),
        (
            "regular_solid_faces",
            "cube",
            "tetrahedron",
            "A convex regular solid has square faces. How many faces does it have?",
            "A convex regular solid has equilateral triangular faces and exactly three faces meet at each vertex. How many faces does it have?",
            6,
            4,
        ),
        (
            "standard_string_instrument",
            "violin",
            "guitar",
            "A standard bowed orchestral instrument held under the chin has its open strings tuned G, D, A, and E. How many strings does it have?",
            "A standard acoustic fretted instrument is strummed; its open strings are tuned E, A, D, G, B, and E. How many strings does it have?",
            4,
            6,
        ),
        (
            "regular_polygon_corners",
            "triangle",
            "square",
            "A convex regular polygon has an interior angle of 60 degrees. How many corners does it have?",
            "A convex regular polygon has an interior angle of 90 degrees. How many corners does it have?",
            3,
            4,
        ),
        (
            "calendar_interval_hours",
            "week",
            "day",
            "An interval consists of seven consecutive ordinary midnight-to-midnight periods, with no clock changes. How many hours does it contain?",
            "An interval consists of one ordinary midnight-to-midnight period, with no clock changes. How many hours does it contain?",
            168,
            24,
        ),
    ]
    for family, concept_a, concept_b, qa, qb, aa, ab in definitions:
        for suffix, question, concept, foil, answer in (
            ("a", qa, concept_a, concept_b, aa),
            ("b", qb, concept_b, concept_a, ab),
        ):
            rows.append(
                {
                    "case_id": f"jlens_positive_controls_20261010_v1::{family}::{suffix}",
                    "pair_id": family,
                    "family": family,
                    "condition": "positive_control",
                    "dataset": "jlens_positive_controls_20261010_v1",
                    "question": question,
                    "correct_answer": str(answer),
                    "lure_answer": str(ab if suffix == "a" else aa),
                    "lure_annotation": "paired_other_concept_answer_not_established_model_lure",
                    "expected_intermediate_concept": concept,
                    "foil_intermediate_concept": foil,
                    "concept_in_input": False,
                    "concept_in_final_answer": False,
                    "oracle": {
                        "method": "stipulated_standard_concept_attribute",
                        "answer": str(answer),
                    },
                    "probe_region": region(question, question.split(" How many")[0]),
                    "external_validation": False,
                    "model_behavior_validated": False,
                }
            )
    for index, (a, b, c) in enumerate(
        [(3, 4, 5), (2, 6, 9), (4, 5, 3), (5, 7, 8), (6, 8, 7), (7, 9, 4)]
    ):
        family = f"two_hop_arithmetic_{index + 1:02d}"
        for operation in ("multiply", "add"):
            intermediate = a * b if operation == "multiply" else a + b
            foil = a + b if operation == "multiply" else a * b
            prefix = f"Start at {a}. {'Multiply by' if operation == 'multiply' else 'Add'} {b}, then add {c}."
            question = f"{prefix} What is the final number?"
            rows.append(
                {
                    "case_id": f"jlens_positive_controls_20261010_v1::{family}::{operation}",
                    "pair_id": family,
                    "family": family,
                    "condition": "positive_control",
                    "dataset": "jlens_positive_controls_20261010_v1",
                    "question": question,
                    "correct_answer": str(intermediate + c),
                    "lure_answer": str(foil + c),
                    "lure_annotation": "paired_other_first_operation_answer_not_established_model_lure",
                    "expected_intermediate_concept": str(intermediate),
                    "foil_intermediate_concept": str(foil),
                    "concept_in_input": False,
                    "concept_in_final_answer": False,
                    "oracle": {
                        "method": "integer_two_hop_calculation",
                        "initial": a,
                        "operand": b,
                        "last_addend": c,
                        "operation": operation,
                        "intermediate": intermediate,
                        "answer": str(intermediate + c),
                    },
                    "probe_region": region(question, prefix),
                    "external_validation": False,
                    "model_behavior_validated": False,
                }
            )
    controls = {
        "dataset_id": "jlens_positive_controls_20261010_v1",
        "schema_version": 2,
        "date": "2026-10-10",
        "title": "Unspoken intermediate-concept quality controls",
        "n_cases": 24,
        "n_paired_control_units": 12,
        "generated_by": "scripts/prepare_jlens_generalization_dataset_20261010.py",
        "provenance": "Original Codex-authored static concept-attribute pairs and independently checked two-hop integer calculations; not externally validated.",
        "use": "Tool-quality diagnostics only; no feature selection or final-test evaluation. Same native OFF prompt as the pilot.",
        "gate_limitations": [
            "Expected concept need not actually be represented; failed readout is not proof of model absence.",
            "String/vertex counts are explicit and therefore weak concept-demand controls; report separately.",
            "Tokenizer single-token support, including leading-space variants, must be verified per model before concept scoring.",
            "Arithmetic labels test hidden intermediate numbers, not an abstract semantic feature.",
            "Paired concept swaps are 12 control units, not 24 independent replicates.",
            "Only one fixed finite prompt is provided per condition; no behavior-based posthoc filtering.",
        ],
        "cases": rows,
    }
    validate_controls(controls)
    return controls


def validate_dataset(data):
    cases = data["cases"]
    assert len(cases) == 100
    assert Counter(c["split"] for c in cases) == {"DISC": 49, "VALID": 17, "FINAL_TEST": 34}
    assert Counter(c["condition"] for c in cases) == {
        "trap": 30,
        "clean": 30,
        "counterfactual": 30,
        "ordinary": 10,
    }
    assert len({c["case_id"] for c in cases}) == len(cases)
    assert len({c["question"] for c in cases}) == len(cases)
    triplets = defaultdict(dict)
    for row in cases:
        assert re.fullmatch(r"\d+", row["correct_answer"])
        assert row["correct_answer"] != row["lure_answer"]
        assert "Answer:" not in row["question"]
        for span in row["semantic_regions"].values():
            if span is not None:
                assert row["question"][span["char_start"] : span["char_end"]] == span["text"]
        if row["condition"] != "ordinary":
            oracle = row["oracle"]
            assert (
                str(solve(row["semantic_lineage"], oracle["facts"], oracle["counterfactual"]))
                == row["correct_answer"]
            )
            triplets[row["pair_id"]][row["condition"]] = row
    assert len(triplets) == 30
    for rows in triplets.values():
        t, c, cf = rows["trap"], rows["clean"], rows["counterfactual"]
        assert t["split"] == c["split"] == cf["split"]
        assert t["correct_answer"] == c["correct_answer"] == cf["lure_answer"]
        assert t["lure_answer"] == c["lure_answer"] == cf["correct_answer"]
        assert t["factual_segments"] == c["factual_segments"]
        assert sorted(t["factual_segments"].values()) == sorted(c["factual_segments"].values())
        assert t["factual_segments"]["rule"] != cf["factual_segments"]["rule"]
        for key in ("scenario", "salient_observation", "query"):
            assert t["factual_segments"][key] == cf["factual_segments"][key]
    for family, split in FAMILIES:
        rows = [c for c in cases if c["semantic_lineage"] == family]
        assert len(rows) == 15 and {c["split"] for c in rows} == {split}


def validate_controls(data):
    assert len(data["cases"]) == 24
    assert len({c["pair_id"] for c in data["cases"]}) == 12
    for row in data["cases"]:
        concept = row["expected_intermediate_concept"]
        assert row["correct_answer"] != row["lure_answer"]
        assert re.search(rf"\b{re.escape(concept)}\b", row["question"], re.I) is None
        assert concept != row["correct_answer"]
        oracle = row["oracle"]
        if oracle["method"] == "integer_two_hop_calculation":
            a, b = oracle["initial"], oracle["operand"]
            intermediate = (
                sum([a] * b)
                if oracle["operation"] == "multiply"
                else len(list(range(a)) + list(range(a, a + b)))
            )
            assert intermediate == oracle["intermediate"]
            assert str(intermediate + oracle["last_addend"]) == row["correct_answer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-assets", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dataset, controls = build_dataset(), build_positive_controls()
    assets = {DATASET_PATH: encoded(dataset), CONTROL_PATH: encoded(controls)}
    if args.check:
        for path, expected in assets.items():
            if (ROOT / path).read_text(encoding="utf-8") != expected:
                raise ValueError(
                    f"artifact differs from independently validated deterministic generator: {path}"
                )
    if args.print_assets:
        print(json.dumps(assets, ensure_ascii=False))
    else:
        print(
            json.dumps(
                {
                    "status": "independently_verified_synthetic_candidates",
                    "n_cases": dataset["n_cases"],
                    "split_counts": dataset["split_counts"],
                    "n_families": 6,
                    "positive_controls": 24,
                    "positive_control_units": 12,
                    "external_API_calls": 0,
                    "GPU_calls": 0,
                    "files": [
                        {
                            "path": p,
                            "bytes": len(t.encode()),
                            "sha256": hashlib.sha256(t.encode()).hexdigest(),
                        }
                        for p, t in assets.items()
                    ],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
