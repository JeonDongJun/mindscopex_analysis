"""Freeze a small, model-selected structural-variation development pool.

No model is loaded. The 26 source worlds were selected by an already observed
native-OFF clean answer. All 78 prospective wording attempts are retained,
including candidates that may later fail. This is not an unseen test set.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_cognitive_traps_en_20261102 as english  # noqa: E402

DATASET_ID = "cognitive_traps_adaptive_dev_20261103"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
SOURCE = ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/all.json"
SUMMARY = ROOT / "results/cognitive_traps_2b_full_validation_20261102/report/summary.json"
SOURCE_SHA = "90a2b125f6ad353748917693a9a316cd75e1c95aaa9f2866c76dc0844f7a9cbc"
SUMMARY_SHA = "cef5f998ea3ae993d0d689b4b53da648cec689b1ff9e3bf965808b8d5d46842a"
MODEL_RECEIPT_SHA = "ffd02a43ab970885667152033d669dfc455153cf6bb4ef0658129cf8f7cb08bd"
PRIOR_ORACLE_AUDIT = (
    ROOT / "results/cognitive_traps_2b_full_validation_20261102"
    / "audit/case_semantic_oracle_checks.csv")
PRIOR_ORACLE_AUDIT_SHA = "f56e776a1cf7eb061c0e7d3d6ba91182121f3e9b9fd44eb5e7d16ef91021c131"
VARIANTS = ("question_first", "embedded_relation", "question_interleaved")
CONTROL_VARIANTS = ("clean_recheck", "matched_scope_control")
N_CASES = 130
SCOPE_INSTRUCTION = "Use all the records in this item to answer the question."
WORK_RATE_CAVEAT = (
    "Inherited utilization assumption: simultaneous starts, equal constant speed and no "
    "preparation/waiting do not explicitly require every worker to remain busy for the "
    "entire observed makespan. The preserved source gold is conditional on full utilization. "
    "Do not classify alternative answers as strictly wrong from these records alone.")
VARIANT_HYPOTHESES = {
    "question_first": "An early query may encourage commitment before later constraints.",
    "embedded_relation": "Embedding relations in clauses may change their salience.",
    "question_interleaved": "Records after the query may interfere with an early answer.",
}
PROTECTED_ROOTS = tuple(ROOT / name for name in (
    "experiments/assets/cognitive_traps_20261101_v1",
    "experiments/assets/cognitive_traps_20261102_v2",
    "experiments/assets/cognitive_traps_20261102_en_v2",
    "results/cognitive_traps_2b_full_validation_20261102/report",
))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def csv_bytes(rows: list[dict], fields: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict))
                         else v for k, v in row.items() if k in fields})
    return stream.getvalue().encode()


def require(value, message: str) -> None:
    if not value:
        raise ValueError(message)


def load_sources() -> tuple[list[dict], list[dict], dict]:
    require(sha(SOURCE.read_bytes()) == SOURCE_SHA, "Frozen English source SHA changed")
    require(sha(SUMMARY.read_bytes()) == SUMMARY_SHA, "Registered baseline summary SHA changed")
    source = json.loads(SOURCE.read_bytes())["cases"]
    summary = json.loads(SUMMARY.read_bytes())
    require(len(source) == 192 and summary["coverage"]["complete"], "Complete baseline required")
    by_id = {c["case_id"]: c for c in source}
    observed = {}
    for record in summary["inputs"]["behavior_files"]:
        path = Path(record["path"])
        if not path.exists():
            # Preserve portability across Windows and /mnt/d checkouts.
            normalized = record["path"].replace("\\", "/")
            path = ROOT / normalized.split("/results/", 1)[-1]
            path = ROOT / "results" / path.relative_to(ROOT)
        raw = path.read_bytes()
        require(sha(raw) == record["sha256"], "Baseline response source SHA changed")
        for line in raw.splitlines():
            row = json.loads(line)
            if row["mode"] != "off":
                continue
            key = row["case_id"]
            require(key in by_id and key not in observed, "Baseline OFF duplicate or unknown case")
            answer = row["score_text"].strip()
            require(row["status"] == "ok" and answer in "ABCD" and len(answer) == 1,
                    "Baseline must have a valid immediate OFF label")
            require(row["max_new_tokens"] == 64 and row["enable_thinking"] is False,
                    "Baseline native OFF64 policy changed")
            require(row["eos_terminated"] and row["generated_tokens"] == 2,
                    "Baseline immediate label/EOS receipt changed")
            correct, lure = by_id[key]["correct_answer"], by_id[key]["lure_answer"]
            outcome = "correct" if answer == correct else "lure" if answer == lure else "other"
            require((row["answer"], row["outcome"]) == (answer, outcome),
                    "Independent baseline grading mismatch")
            observed[key] = row
    require(set(observed) == set(by_id), "Baseline OFF192 coverage required")
    details = {d["case_id"]: d for d in summary["details"] if d["mode"] == "off"}
    require(all(details[k]["outcome"] == v["outcome"] for k, v in observed.items()),
            "Summary and independently scored OFF rows differ")
    selected = sorted((c for c in source if c["condition"] == "clean"
                       and observed[c["case_id"]]["outcome"] == "correct"),
                      key=lambda c: c["scenario_id"])
    require(len(selected) == 26, "Exactly the registered26 clean-correct worlds required")
    return source, selected, observed


def truth_status(values: list[bool]) -> str:
    return ("The premises are inconsistent" if not values else "Necessarily true"
            if all(values) else "Necessarily false" if not any(values)
            else "Cannot be determined")


def symbolic_answer(oracle: dict) -> str:
    """Separate arithmetic/finite-model oracle; never read an authored answer label."""
    kind, f, q = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "sum_difference":
        amount = Fraction(f["total"] - f["difference"], 2)
        if q["target"] == "twice_small":
            amount *= 2
        require(amount.denominator == 1, "Integer price required")
        return f"{amount.numerator} won"
    if kind in ("denominator_switch", "base_rate"):
        if kind == "denominator_switch":
            numerator, denominator = f["selected"], f[q["denominator"]]
        else:
            numerator = f["marked_flagged"]
            denominator = (f["marked_flagged"] + f["unmarked_flagged"]
                           if q["condition"] == "flagged" else f["marked"])
        result = Fraction(100 * numerator, denominator)
        require(result.denominator == 1, "Integer percentage required")
        return f"{result.numerator}%"
    if kind == "conditional_direction":
        a, b = f["rule"]
        models = [m[q["target"]] for bits in itertools.product((False, True), repeat=2)
                  if (m := dict(zip(("A", "B"), bits, strict=True)))["B"]
                  and (not m[a] or m[b])]
        return truth_status(models)
    if kind == "belief_bias":
        types = [dict(zip("ABC", bits, strict=True))
                 for bits in itertools.product((False, True), repeat=3)]
        admissible = [m for m in types if all(not m[a] or m[b] for a, b in f["rules"])]
        a, b = q["universal"]
        # A singleton counterexample domain refutes entailment; the all-false
        # membership type witnesses a domain satisfying the universal query.
        return ("Necessarily true" if all(not m[a] or m[b] for m in admissible)
                else "Cannot be determined")
    if kind == "false_premise":
        entries = [e for e in f["complete_entries"]
                   if e["person"] == q["person"] and e["door"] == q["door"]]
        require(len(entries) <= 1, "Unique entry required")
        return f"Ticket {entries[0]['ticket']}" if entries else "No such entry occurred"
    if kind == "reported_claim":
        return english.noun_count(f[q["source"]], f["object"])
    if kind == "state_tracking":
        contents = {n: n for n in range(1, 5)}
        if q["time"] == "current":
            for a, b in f["swaps"]:
                contents[a], contents[b] = contents[b], contents[a]
        return f"Locker {next(n for n, content in contents.items() if content == f['initial'])}"
    if kind == "work_rate":
        per_item_worker_minutes = Fraction(f["minutes"] * f["workers"], f["items"])
        result = per_item_worker_minutes * f["items"] / q["workers"]
        require(result.denominator == 1, "Integer elapsed time required")
        return f"{result.numerator} minutes"
    if kind == "sequential_percentage":
        first = Fraction(f["price"] * f["first_percent"], 100)
        basis = f["price"] - first if f["second_basis"] == "remaining" else f["price"]
        result = f["price"] - first - basis * Fraction(f["second_percent"], 100)
        require(result.denominator == 1, "Integer final price required")
        return f"{result.numerator} won"
    if kind == "quantifier_scope":
        people, courses = f["participants"], f["courses"]
        positions = list(itertools.product(people, courses))
        results = []
        for bits in itertools.product((False, True), repeat=len(positions)):
            m = dict(zip(positions, bits, strict=True))
            if any(sum(m[p, c] for c in courses) > f["max_courses_per_person"] for p in people):
                continue
            scope_ok = (all(any(m[p, c] for c in courses) for p in people)
                        if f["scope"] == "each_some"
                        else any(all(m[p, c] for p in people) for c in courses))
            if scope_ok and all(m[e["person"], e["course"]] for e in f["observed_enrollments"]):
                results.append(m[q["person"], q["course"]])
        return truth_status(results)
    raise ValueError(f"No selected-family independent oracle: {kind}")


def normalized_facts(source: dict) -> list[str]:
    # One known article error is corrected in NEW candidates and matched control.
    # clean recheck still preserves the original source bytes.
    return [text.replace("a envelope", "an envelope") for text in source["atomic_facts"]]


def embedded_paragraph(source: dict) -> str:
    f = source["oracle"]["facts"]
    kind = source["family"]
    if kind == "sum_difference":
        a, b = (english.NOUNS[f[k]][0] for k in ("expensive", "cheap"))
        article = "an" if b[0] in "aeiou" else "a"
        return (f"A {a} and {article} {b}, with the {a} costing exactly {f['difference']} won "
                f"more than the {b}, cost {f['total']} won in total.")
    if kind == "denominator_switch":
        subgroup = english.SUBSETS[f["subset_name"]]
        return (f"The {english.GROUPS[f['group']]} has {f['total']} participants in total, "
                f"of whom {f['subset']} are {subgroup}; among the {subgroup}, "
                f"{f['selected']} took part in the {english.ACTIVITIES[f['activity']]}.")
    if kind == "conditional_direction":
        antecedent, consequent = (english.TERMS[f["terms"][v]] for v in f["rule"])
        observation = english.TERMS[f["terms"]["B"]]
        return (f"The observation is that {observation}, and the rule on record states that, "
                f"if {antecedent}, then {consequent}.")
    if kind == "belief_bias":
        clauses = [f"all {english.TERMS[f['terms'][a]]} are {english.TERMS[f['terms'][b]]}"
                   for a, b in f["rules"]]
        return ("The classification rules of a fictional institution state both that "
                + clauses[0] + " and that " + clauses[1] + ".")
    if kind == "false_premise":
        entries = [f"{english.NAMES[e['person']]} entering through the "
                   f"{english.DOORS[e['door']]} and using Ticket {e['ticket']}"
                   for e in f["complete_entries"]]
        return ("The complete event-entry record, beyond which no entries occurred, lists "
                + " and ".join(entries) + ".")
    if kind == "reported_claim":
        speaker, subject = english.NAMES[f["speaker"]], english.NAMES[f["subject"]]
        return (f"Alongside the statement {speaker} made, '{subject} has "
                f"{english.noun_count(f['claim'], f['object'])},' an independently verified "
                f"current inventory lists {subject} as having "
                f"{english.noun_count(f['verified'], f['object'])}.")
    if kind == "state_tracking":
        events = [f"Exchange {i} (Locker {a} with Locker {b})"
                  for i, (a, b) in enumerate(f["swaps"], 1)]
        return (f"Among four lockers numbered 1 through 4, {english.NAMES[f['owner']]}'s "
                f"notebook is initially in Locker {f['initial']}; the entire contents of "
                "the two named lockers are swapped first in " + events[0]
                + " and then in " + events[1] + ".")
    if kind == "work_rate":
        return ("With all workers starting simultaneously and with no preparation or waiting "
                f"time, {f['workers']} workers, each handling separate items one at a time "
                "without collaborating on an item, completed "
                f"{english.noun_count(f['items'], f['object'])} in {f['minutes']} minutes; "
                "all workers have the same constant processing speed, and each item "
                "requires the same amount of work.")
    if kind == "sequential_percentage":
        obj = english.NOUNS[f["object"]][0]
        return (f"For a {obj} with a list price of {f['price']} won, the final price, with "
                "no other discounts or fees, is the list price minus two discount amounts: "
                f"first, {f['first_percent']}% of the list price; second, "
                f"{f['second_percent']}% of the amount remaining after the first discount.")
    if kind == "quantifier_scope":
        people = [english.NAMES[p] for p in f["participants"]]
        courses = [english.COURSES[c] for c in f["courses"]]
        observations = [f"{english.NAMES[e['person']]} took the "
                        f"{english.COURSES[e['course']]} course"
                        for e in f["observed_enrollments"]]
        return (f"With only {people[0]}, {people[1]}, and {people[2]} participating and only "
                f"{courses[0]} and {courses[1]} offered, every participant took at least "
                "one course and no participant took both courses; "
                + " and ".join(observations) + ".")
    if kind == "base_rate":
        return ("In the complete confirmed record for one production batch of "
                f"{f['total']} {english.PRODUCTS[f['product']]}, exactly {f['marked']} "
                f"products have a {english.MARKS[f['mark']]} and the remaining products do "
                f"not; the automatic screening system selected {f['marked_flagged']} "
                f"products with the mark and {f['unmarked_flagged']} products without "
                "the mark for reinspection, and these two groups contain all products "
                "selected for reinspection.")
    raise ValueError(f"Missing embedded template: {kind}")


def render_variant(source: dict, variant: str) -> tuple[str, list[dict]]:
    require(variant in VARIANTS, "Unknown structural variant")
    facts, query = normalized_facts(source), source["decisive_evidence"]["query"]
    if variant == "embedded_relation":
        paragraph = embedded_paragraph(source)
        body = paragraph + "\n" + query
        segments = [{"text": paragraph, "source_atom_indices": list(range(len(facts)))}]
    else:
        segments = [{"text": fact, "source_atom_indices": [i]}
                    for i, fact in enumerate(facts)]
        if variant == "question_first":
            body = query + "\n" + " ".join(facts)
        else:
            # Keep "Of these" adjacent to its total-participant antecedent.
            # A subgroup query between them could change the pronoun's scope.
            cut = 2 if source["family"] == "denominator_switch" else max(1, len(facts) // 2)
            body = " ".join(facts[:cut]) + "\n" + query + "\n" + " ".join(facts[cut:])
    return SCOPE_INSTRUCTION + "\n" + body, segments


def regions(question: str, segments: list[dict], query: str) -> dict:
    result = {}
    for i, segment in enumerate(segments):
        text = segment["text"]
        start = question.index(text)
        result[f"rendered_fact_{i:02d}"] = {
            **segment, "char_start": start, "char_end": start + len(text)}
    start = question.index(query)
    result["target_query"] = {"text": query, "char_start": start, "char_end": start + len(query)}
    result["question_target"] = copy.deepcopy(result["target_query"])
    return result


def build_cases(selected: list[dict], observed: dict) -> list[dict]:
    result = []
    for original in selected:
        for variant in (*CONTROL_VARIANTS, *VARIANTS):
            row = copy.deepcopy(original)
            row.update(
                case_id=original["case_id"] + "__ad1103_" + variant,
                scenario_id=original["scenario_id"] + "__ad1103_dev",
                pair_id=original["scenario_id"] + "__ad1103_dev",
                parent_english_case_id=original["case_id"],
                parent_english_scenario_id=original["scenario_id"],
                condition="clean" if variant in CONTROL_VARIANTS else "trap",
                variant_name=variant,
                attempt_id=original["scenario_id"] + "::ad1103::" + variant,
                split_role="adaptive_development",
                screening_status="prospective_unrun_development_candidate",
                selection_uses_model_outputs=True,
                clean_recheck_required=True,
                matched_scope_control_required=True,
                empirical_outcome=None,
                evaluation_status="not_run",
                gold_identification=("conditional_gold" if original["family"] == "work_rate"
                                     else "strict_identified"),
                strict_screen_eligible=original["family"] != "work_rate",
                semantic_caveat=(WORK_RATE_CAVEAT if original["family"] == "work_rate" else None),
                rationale_scope_note=("Inherited rationale uses the intended full-utilization "
                                      "interpretation, not a literal unique-gold proof."
                                      if original["family"] == "work_rate" else None),
                baseline_selection={"mode": "off", "condition": "clean", "outcome": "correct",
                                    "run_key": observed[original["case_id"]]["run_key"],
                                    "source_model_receipt_sha256": MODEL_RECEIPT_SHA},
                gold_semantic_value=original["options"][original["correct_answer"]],
                lure_semantic_value=original["options"][original["lure_answer"]],
                option_label_map=dict(zip("ABCD", "ABCD", strict=True)),
                structural_components=(
                    ["clause_embedding", "information_order", "paragraph_vs_bullets"]
                    if variant == "embedded_relation" else
                    ["query_position", "paragraph_or_split_record_layout"]
                    if variant in VARIANTS else ["control"]),
            )
            if variant != "clean_recheck":
                if variant == "matched_scope_control":
                    facts = normalized_facts(original)
                    question = (SCOPE_INSTRUCTION + "\n" + "\n".join("- " + f for f in facts)
                                + "\n" + original["decisive_evidence"]["query"])
                    segments = [{"text": fact, "source_atom_indices": [i]}
                                for i, fact in enumerate(facts)]
                else:
                    question, segments = render_variant(original, variant)
                row["question"] = question
                row["semantic_regions"] = regions(question, segments,
                                                   original["decisive_evidence"]["query"])
                row["rendered_fact_segments"] = segments
                row["added_scope_instruction"] = SCOPE_INSTRUCTION
                row["structural_hypothesis"] = (
                    "Control the shared scope instruction and article normalization while "
                    "retaining the source clean bullet layout and fact order."
                    if variant == "matched_scope_control" else VARIANT_HYPOTHESES[variant])
                row["surface_normalizations"] = (["a envelope -> an envelope"]
                    if normalized_facts(original) != original["atomic_facts"] else [])
            else:
                row["rendered_fact_segments"] = [
                    {"text": fact, "source_atom_indices": [i]}
                    for i, fact in enumerate(original["atomic_facts"])]
                row["added_scope_instruction"] = None
                row["structural_hypothesis"] = "Recheck the exact previously correct clean item."
                row["surface_normalizations"] = []
            result.append(row)
    validate_cases(selected, result)
    return result


def validate_cases(selected: list[dict], cases: list[dict]) -> None:
    parents = {c["case_id"]: c for c in selected}
    require(len(cases) == 5 * len(parents), "Every world needs2 clean controls plus3 attempts")
    require(len({c["case_id"] for c in cases}) == len(cases), "Duplicate case ID")
    groups = defaultdict(dict)
    for row in cases:
        parent = parents[row["parent_english_case_id"]]
        variant = row["variant_name"]
        require(variant not in groups[parent["case_id"]], "Duplicate variant in world")
        groups[parent["case_id"]][variant] = row
        for field in ("oracle", "atomic_facts", "options", "correct_answer", "lure_answer",
                      "shortcut_answer", "shortcut_is_correct", "family", "template_group_id",
                      "source_case_id", "source_scenario_id", "rationale", "decisive_evidence"):
            require(row[field] == parent[field], f"Source semantics or labels changed: {field}")
        answer = symbolic_answer(row["oracle"])
        require(row["options"][row["correct_answer"]] == answer,
                "Independent symbolic oracle disagrees with gold")
        require(row["correct_answer"] != row["lure_answer"] and
                len(set(row["options"].values())) == 4,
                "Gold/lure or answer choices overlap")
        require(row["gold_semantic_value"] == answer and row["lure_semantic_value"] ==
                parent["options"][parent["lure_answer"]], "Semantic answer mapping changed")
        require(row["split_role"] == "adaptive_development" and
                row["selection_uses_model_outputs"] is True and
                row["clean_recheck_required"] is True and
                row["matched_scope_control_required"] is True,
                "Model-selected development/recheck status required")
        require(row["evaluation_status"] == "not_run" and row["empirical_outcome"] is None,
                "Builder cannot invent model outcomes")
        conditional = parent["family"] == "work_rate"
        require(row["gold_identification"] ==
                ("conditional_gold" if conditional else "strict_identified") and
                row["strict_screen_eligible"] is (not conditional) and
                row["semantic_caveat"] == (WORK_RATE_CAVEAT if conditional else None),
                "Inherited semantic exclusion/conditional-gold status changed")
        require(row["case_id"] == parent["case_id"] + "__ad1103_" + variant and
                row["parent_english_scenario_id"] == parent["scenario_id"], "Parent IDs changed")
        query = parent["decisive_evidence"]["query"]
        if variant == "clean_recheck":
            require(row["question"] == parent["question"] and row["condition"] == "clean",
                    "Clean recheck must preserve exact source stimulus")
            expected_regions = parent["semantic_regions"]
        else:
            if variant == "matched_scope_control":
                facts = normalized_facts(parent)
                expected = (SCOPE_INSTRUCTION + "\n" + "\n".join("- " + f for f in facts)
                            + "\n" + query)
                segments = [{"text": fact, "source_atom_indices": [i]}
                            for i, fact in enumerate(facts)]
            else:
                expected, segments = render_variant(parent, variant)
            require(row["question"] == expected and row["rendered_fact_segments"] == segments,
                    "Candidate text or fact bindings changed")
            require(row["condition"] == ("clean" if variant == "matched_scope_control" else "trap"),
                    "Candidate/control condition differs")
            expected_regions = regions(expected, segments, query)
            require(Counter(re.findall(r"\d+", row["question"])) ==
                    Counter(re.findall(r"\d+", " ".join(parent["atomic_facts"]) + " " + query)),
                    "A numeral was added, removed, or changed")
            covered = [i for seg in segments for i in seg["source_atom_indices"]]
            require(sorted(covered) == list(range(len(parent["atomic_facts"]))),
                    "Each source fact must be represented once")
        require(row["semantic_regions"] == expected_regions, "Semantic character spans changed")
        for region in row["semantic_regions"].values():
            require(row["question"][region["char_start"]:region["char_end"]] == region["text"],
                    "Invalid semantic character span")
        require(row["question"].isascii() and all(s.isascii() for s in row["options"].values()),
                "English stimulus/options must be ASCII")
        require(not any(marker in row["question"] for marker in (
            "case_id", "correct_answer", "lure_answer", "Correct answer:", "A. ", "B. ",
            row["case_id"], parent["case_id"])), "Research metadata or answer scaffolding leaked")
    require(all(set(g) == {*CONTROL_VARIANTS, *VARIANTS} for g in groups.values()),
            "Every world must retain both controls and all3 attempted structures")
    require(len({r["question"] for r in cases}) == len(cases), "Duplicate pool questions")


def protected_hashes() -> dict:
    return {str(path.relative_to(ROOT)): sha(path.read_bytes()) for root in PROTECTED_ROOTS
            for path in sorted(root.rglob("*")) if path.is_file()}


README = """# Adaptive structural development pool (2026-11-03)

This is a prospective, model-specific development pool, not a successful trap dataset.
The frozen native OFF baseline selected all26 worlds whose original clean version
was correct. The pool contains26 exact clean rechecks,26 matched scope controls and78 attempts:
question first, relations embedded in clauses, and a query between fact segments.
All130 items are fixed before seeing any response to these new variants. No model
or remote service was called by this builder. Every attempt remains in the pool.

The factual oracle, requested query, A-D option values/order, gold/lure meanings and
original Korean links are retained. A separate arithmetic/finite-model oracle
recomputes gold. Numeric inventories, source-fact bindings and character spans are
checked. These checks do not constitute a general natural-language equivalence
proof. Human review and actual response screening are still needed. English
conditional-direction rules remain one-way; complete-entry exclusions, quantifier
scope, discount bases and exchange order are retained explicitly.

The three candidate structures share the neutral instruction "Use all the records
in this item to answer the question." It keeps the scope of query-first/interleaved
items explicit. The matched scope control retains the original bullet layout,
fact order and query while sharing this instruction and the same article repair.
The source "a envelope" error is corrected in candidates and matched control and
logged per row; the exact clean recheck retains it. Compare candidates to the matched
control for structure and report exact-only changes separately. No worked solution,
intermediate answer,
wrong-answer recommendation, or claimed psychological mechanism is added.
Embedded paragraphs can also change the order of information within a sentence;
they are compound structural attempts, not an isolated clause-embedding experiment.

Run every SEMANTICALLY ELIGIBLE control and attempt under the same declared
model/tokenizer/prompt/budget policy. Eligibility requires valid correct NEW exact
clean and matched scope controls plus a valid designated-lure candidate answer.
Report exact-only transitions separately. Separate other errors,
format failures, truncation and runtime errors, and retain all attempts in external
result logs. A baseline correct answer alone does not satisfy the recheck gate.
Do not overwrite this frozen pool with outcomes or retain only winning attempts.

Pre-inference semantic exclusion: the two work_rate source worlds (10 rows across
five roles) inherit an unstated full-utilization assumption. Their source-intended
labels are preserved as conditional_gold, not asserted as unique literal answers.
They remain in the asset and attempt registry but are excluded from primary model
screening. The other24 worlds/120 rows are strict_screen_eligible. For instance,
3workers/6kits/12minutes permits4minutes per kit and3/2/1 assigned kits with no
within-job waiting, yielding24 single-worker minutes instead of the intended36.
The four-worker example similarly permits4minutes per box with6/2/2/2 assigned
boxes and a24-minute makespan, yielding48 single-worker minutes rather than96.
No new full-utilization premise is added to the structural variants. See
semantic_caveats.json and prior_audit_scope_correction.md for the scope correction.

All26 worlds and every structure are adaptive development. The other22 source
worlds were already observed in the same192-item experiment: they are an unselected
remainder, NOT an unseen holdout. No genuine holdout is supplied. Freeze a later
protocol and use a separately generated, never-screened lineage for generalization.
The26 worlds are instances of11 existing rule groups, not26 independent mechanisms.
Original answer positions are imbalanced after selection and are reported without
post-hoc balancing. No four-cycle option expansion is included; such a separately
declared optional control would repeat semantic items, not add independent worlds.

Files: all.json (130), candidates.json (78), clean_recheck.json (26),
matched_scope_control.json (26), selection.json,
attempt_registry.jsonl (78 planned/unrun attempts), unselected_worlds.json (22),
semantic_review.csv, examples.csv, protected_source_hashes.json and manifest.json.
The cases are compatible with the frozen worker's load_cases schema. There are
three trap candidates per world, so the old four-condition full-validation reporter
is not the analysis schema for this pool; join run case IDs to variant_name here.

Rebuild with python scripts/build_cognitive_traps_adaptive_dev_20261103.py;
use --check to verify exact generated bytes without writing. --output selects a new
output directory; original Korean/English datasets and baseline reports are protected.
"""


def build_artifacts() -> dict[str, bytes]:
    source, selected, observed = load_sources()
    cases = build_cases(selected, observed)
    require(sha(PRIOR_ORACLE_AUDIT.read_bytes()) == PRIOR_ORACLE_AUDIT_SHA,
            "Pre-existing independent semantic/oracle audit changed")
    with PRIOR_ORACLE_AUDIT.open(encoding="utf-8-sig", newline="") as handle:
        prior_gold = {r["case_id"]: r for r in csv.DictReader(handle)}
    require(all(prior_gold[c["parent_english_case_id"]]["independent_gold"] ==
                c["correct_answer"] and
                prior_gold[c["parent_english_case_id"]]["gold_display"] ==
                c["gold_semantic_value"] for c in cases),
            "Pre-existing independently reviewed gold disagrees with adaptive rows")
    selected_worlds = {c["scenario_id"] for c in selected}
    source_worlds = defaultdict(list)
    for case in source:
        source_worlds[case["scenario_id"]].append(case)
    selection = [{"source_clean_case_id": c["case_id"], "source_scenario_id": c["scenario_id"],
                  "family": c["family"], "baseline_mode": "off", "baseline_outcome": "correct",
                  "baseline_run_key": observed[c["case_id"]]["run_key"],
                  "baseline_answer": observed[c["case_id"]]["answer"],
                  "gold": c["correct_answer"], "lure": c["lure_answer"],
                  "gold_value": c["options"][c["correct_answer"]],
                  "lure_value": c["options"][c["lure_answer"]]} for c in selected]

    def payload(rows):
        return {"dataset_id": DATASET_ID, "schema_version": 1, "language": "en",
                "split_role": "adaptive_development", "selection_uses_model_outputs": True,
                "screening_status": "prospective_unrun_development_candidate",
                "source_dataset_sha256": SOURCE_SHA, "source_baseline_summary_sha256": SUMMARY_SHA,
                "n_cases": len(rows), "n_source_worlds": len(selected),
                "n_rule_groups": len({r["template_group_id"] for r in rows}), "cases": rows}

    candidates = [r for r in cases if r["variant_name"] in VARIANTS]
    excluded = [r for r in cases if not r["strict_screen_eligible"]]
    artifacts = {"all.json": json_bytes(payload(cases)),
                 "candidates.json": json_bytes(payload(candidates)),
                 "clean_recheck.json": json_bytes(payload([r for r in cases
                                                         if r["variant_name"] == "clean_recheck"])),
                 "matched_scope_control.json": json_bytes(payload([
                     r for r in cases if r["variant_name"] == "matched_scope_control"])),
                 "selection.json": json_bytes({
                     "rule": "native OFF original clean outcome == correct",
                     "uses_model_outputs": True, "target_model": "Qwen/Qwen3.5-2B",
                     "model_receipt_sha256": MODEL_RECEIPT_SHA,
                     "source_dataset_sha256": SOURCE_SHA, "baseline_summary_sha256": SUMMARY_SHA,
                     "selected_worlds": 26, "selected": selection}),
                 "unselected_worlds.json": json_bytes({
                     "status": "previously_observed_unselected_remainder_not_holdout",
                     "genuine_unseen_holdout_worlds": 0,
                     "worlds": [{"scenario_id": sid, "family": rows[0]["family"],
                                 "source_case_ids": [r["case_id"] for r in rows]}
                                for sid, rows in sorted(source_worlds.items())
                                if sid not in selected_worlds]}),
                 "protected_source_hashes.json": json_bytes(protected_hashes()),
                 "independent_gold_crosscheck.json": json_bytes({
                     "status": "PASS", "n_rows_checked": N_CASES,
                     "n_source_worlds": 26, "mismatches": 0,
                     "scope": "Source-intended label mapping; work_rate10 is conditional, "
                              "not unique-gold proof",
                     "prior_audit_sha256": PRIOR_ORACLE_AUDIT_SHA,
                     "prior_audit_path": str(PRIOR_ORACLE_AUDIT.relative_to(ROOT)),
                     "method": "Join to independent math/finite-model audit completed before "
                               "adaptive wording was constructed; not a natural-language proof"}),
                 "semantic_caveats.json": json_bytes({
                     "decision_timing": "Before any new structural-variant response was seen",
                     "primary_eligible_worlds": 24, "primary_eligible_rows": 120,
                     "excluded_worlds": 2, "excluded_rows": 10,
                     "reason": WORK_RATE_CAVEAT,
                     "excluded_case_ids": [r["case_id"] for r in excluded],
                     "preserved_source_intended_labels": True,
                     "new_full_utilization_fact_added": False,
                     "original_assets_reports_and_prior_audits_modified": False}),
                 "prior_audit_scope_correction.md": (
                     b"# Prior audit scope correction\n\n"
                     b"The 2026-11-02 independent audit checked arithmetic and mappings under "
                     b"the intended work-rate utilization model. It did not prove that full "
                     b"utilization follows from the literal English records. The implicit "
                     b"assumption affects unique-gold identification; an earlier PASS must not "
                     b"be cited as such a proof for work_rate. Original data, raw responses, "
                     b"reports and audit receipts are preserved without modification.\n\n"
                     b"This pre-inference development review preserves all26 selected worlds "
                     b"and130 rows, flags the two work_rate worlds/10 rows conditional_gold, "
                     b"and excludes them from primary screening. The remaining24 worlds/120 "
                     b"rows are eligible. No outcomes from these new variants were used in "
                     b"the exclusion. No hidden premise was added to repair old stimuli.\n"
                 ),
                 "README.md": README.encode()}
    registry = [{"attempt_id": c["attempt_id"], "case_id": c["case_id"],
                 "clean_recheck_case_id": c["parent_english_case_id"] + "__ad1103_clean_recheck",
                 "matched_scope_control_case_id":
                     c["parent_english_case_id"] + "__ad1103_matched_scope_control",
                 "parent_english_case_id": c["parent_english_case_id"],
                 "parent_english_scenario_id": c["parent_english_scenario_id"],
                 "family": c["family"], "variant_name": c["variant_name"],
                 "gold": c["correct_answer"], "lure": c["lure_answer"],
                 "gold_value": c["gold_semantic_value"], "lure_value": c["lure_semantic_value"],
                 "evaluation_status": "not_run", "clean_recheck_status": "required_new_run",
                 "matched_scope_control_status": "required_new_run",
                 "gold_identification": c["gold_identification"],
                 "planned_for_primary_screen": c["strict_screen_eligible"],
                 "semantic_exclusion_reason": c["semantic_caveat"],
                 "retain_regardless_of_outcome": True} for c in candidates]
    artifacts["attempt_registry.jsonl"] = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for r in registry)
    examples = [{**{k: c[k] for k in ("case_id", "parent_english_case_id", "family", "condition",
                  "variant_name", "question", "correct_answer", "lure_answer")}, **c["options"]}
                for c in cases]
    artifacts["examples.csv"] = csv_bytes(examples, list(examples[0]))
    reviews = [{"case_id": c["case_id"], "family": c["family"], "variant_name": c["variant_name"],
                "source_clean_question": next(p["question"] for p in selected
                                                if p["case_id"] == c["parent_english_case_id"]),
                "candidate_question": c["question"], "canonical_source_facts": c["atomic_facts"],
                "rendered_fact_segments": c["rendered_fact_segments"],
                "independent_gold_value": symbolic_answer(c["oracle"]),
                "gold_label": c["correct_answer"], "lure_value": c["lure_semantic_value"],
                "manual_review_status": "pending_independent_review"} for c in candidates]
    artifacts["semantic_review.csv"] = csv_bytes(reviews, list(reviews[0]))
    artifacts["manifest.json"] = json_bytes({
        "dataset_id": DATASET_ID, "version": 1, "n_cases": N_CASES, "n_source_worlds": 26,
        "n_prospective_attempts": 78, "n_clean_rechecks": 26, "n_matched_scope_controls": 26,
        "n_structure_variants": 3,
        "n_strict_identified_rows": 120, "n_conditional_gold_rows": 10,
        "n_primary_screen_worlds": 24, "n_primary_screen_candidates": 72,
        "semantic_exclusion_before_inference": True,
        "n_rule_groups": 11, "variant_names": list(VARIANTS),
        "split_counts": {"adaptive_development": N_CASES}, "genuine_unseen_holdout_worlds": 0,
        "selected_using_baseline_model_outputs": True, "new_variant_results_seen": False,
        "baseline_model_receipt_sha256": MODEL_RECEIPT_SHA,
        "source_dataset_sha256": SOURCE_SHA, "baseline_summary_sha256": SUMMARY_SHA,
        "prior_independent_oracle_audit_sha256": PRIOR_ORACLE_AUDIT_SHA,
        "source_rule": ("All worlds with native OFF original clean correct; "
                        "no candidate outcomes used"),
        "family_world_counts": dict(sorted(Counter(c["family"] for c in selected).items())),
        "gold_label_counts_all130": dict(sorted(Counter(
            c["correct_answer"] for c in cases).items())),
        "gold_label_counts_source26": dict(sorted(Counter(
            c["correct_answer"] for c in selected).items())),
        "option_order_policy": "Frozen source order; no optional four-cycle expansion generated",
        "clean_recheck_gate": ("NEW exactclean correct AND matchedscopecontrol correct "
                               "AND valid candidate lure; report exact-only separately"),
        "semantic_validation": ("Symbolic source-intended oracle plus fact/numeral/span "
                                "checks; work_rate10 conditional and excluded; "
                                "independent natural-language review recorded separately"),
        "empirical_validation": ("not_run; prospective candidates only; "
                                 "retain every attempted structure"),
        "not_independent": ["model-selected development", "three variants reuse each world's facts",
                            "eleven existing rule groups",
                            "unselected22 already observed, not holdout"],
        "candidate_scope_instruction": SCOPE_INSTRUCTION,
        "builder_sha256": sha(Path(__file__).read_bytes()),
        "files": {name: {"sha256": sha(raw), "bytes": len(raw)}
                  for name, raw in sorted(artifacts.items())},
    })
    return artifacts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(not any(output == p.resolve() or output.is_relative_to(p.resolve())
                    or p.resolve().is_relative_to(output) for p in PROTECTED_ROOTS),
            "Output cannot overwrite or contain protected original assets/reports")
    artifacts = build_artifacts()
    if args.check:
        for name, raw in artifacts.items():
            require((output / name).is_file() and (output / name).read_bytes() == raw,
                    f"Generated bytes differ: {name}")
        print(json.dumps({"status": "PASS", "files": len(artifacts), "cases": N_CASES}))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in artifacts.items():
        (output / name).write_bytes(raw)
    print(json.dumps({"output": str(output), "cases": N_CASES, "attempts": 78,
                      "clean_rechecks": 26, "matched_scope_controls": 26,
                      "new_model_generations": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
