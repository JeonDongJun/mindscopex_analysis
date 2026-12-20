"""Generate DEVELOPMENT-only matched clarification rounds and numeric lens controls.

No model/API call. No frozen data changes. All rounds reuse eight explicitly named
mechanisms; parameter/wording variants are NOT new families. This program emits
new asset content for apply_patch and checks existing content, never overwrites it.
"""

# Stable authored prompt sentences intentionally exceed the formatter line limit.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = "experiments/assets/jlens_followup_20261010/development_r00.json"
CONTROL_PATH = "experiments/assets/jlens_followup_20261010/positive_controls_v1.json"
TOKENIZER_PATH = Path(
    "C:/Users/jdj98/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots/fc05daec18b0a78c049392ed2e771dde82bdf654/tokenizer.json"
)
MODEL_IDS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B"]
MECHANISMS = (
    ("absorbing_dead_state", "premise", "DISC"),
    ("eligibility_exclusion", "premise", "DISC"),
    ("prerequisite_chain", "premise", "VALID"),
    ("goal_object_transport", "premise", "VALID"),
    ("overtaken_runner_target", "role", "DISC"),
    ("remaining_debt_target", "role", "DISC"),
    ("sum_difference", "relation", "DISC"),
    ("parallel_production_rate", "relation", "DISC"),
)
STYLES = ("original", "near_question", "separated_facts", "explicit_referent")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def region(question, text):
    if question.count(text) != 1:
        raise ValueError(f"region not unique: {text!r}")
    start = question.index(text)
    return {"text": text, "char_start": start, "char_end": start + len(text)}


def number(value):
    return format(Decimal(str(value)).normalize(), "f")


def solve(mechanism, facts):
    """Concrete independent verification, distinct from each authored formula."""
    if mechanism == "absorbing_dead_state":
        worlds = [(False, trigger) for trigger in (False, True)]
        return sum(alive for alive, _ in worlds)
    if mechanism == "eligibility_exclusion":
        records = ["eligible"] * facts["eligible"] + ["expired"] * facts["expired"]
        return sum(record == "eligible" for record in records)
    if mechanism == "prerequisite_chain":
        elapsed = 0
        for duration in facts["durations"]:
            for _ in range(duration):
                elapsed += 1
        return elapsed
    if mechanism == "goal_object_transport":
        possible = [
            cost
            for mode, cost in (("walk", facts["walk"]), ("drive", facts["drive"]))
            if mode == "drive"
        ]
        return min(possible)
    if mechanism == "overtaken_runner_target":
        order = list(range(1, facts["rank"] + 1)) + ["you"]
        passed = order.pop(-2)
        order.insert(len(order), passed)
        return order.index(passed) + 1
    if mechanism == "remaining_debt_target":
        tokens = list(range(facts["debt"]))
        for _ in range(facts["repayment"]):
            tokens.pop()
        return len(tokens)
    if mechanism == "sum_difference":
        total, difference = Decimal(facts["total"]), Decimal(facts["difference"])
        # Exhaustively enumerate cents, independently checking both relations.
        solutions = [
            Decimal(c) / 100
            for c in range(int(total * 100) + 1)
            if Decimal(c) / 100 + (Decimal(c) / 100 + difference) == total
        ]
        if len(solutions) != 1:
            raise ValueError("ambiguous price relation")
        return solutions[0]
    if mechanism == "parallel_production_rate":
        # Each worker finishes one item at the reference time. The target has
        # one item per worker; no change to this time is implied by worker count.
        finished = [0] * facts["target_workers"]
        for _ in range(facts["reference_time"]):
            finished = [work + 1 for work in finished]
        assert len(finished) == facts["target_items"]
        return max(finished)
    raise ValueError(mechanism)


def source_rows():
    paths = {
        "canonical": "src/mindscopex_analysis/data/canonical_clean_twins_calibration_v1.json",
        "hagendorff": "src/mindscopex_analysis/data/hagendorff_crt.json",
    }
    data = {
        key: json.loads((ROOT / path).read_text(encoding="utf-8")) for key, path in paths.items()
    }
    return data, [{"path": path, "sha256": sha_file(ROOT / path)} for path in paths.values()]


def scenario(mechanism, index, round_index, sources):
    """Return factual segments, oracle facts, formula gold/foil, and provenance."""
    k = 3 * round_index + index
    source = {
        "kind": "synthetic_static_template",
        "authored_by": "Codex",
        "externally_validated": False,
        "previously_seen_mechanism": True,
    }
    if mechanism == "absorbing_dead_state":
        probability = (25, 50, 75)[index] if round_index == 0 else 10 + (7 * k % 81)
        scene = "A cat is placed into a sealed box with a nuclear isotope, a vial of poison, and a detector."
        rule = "The cat had already died before it was placed in the box."
        cue = f"If the detector activates, it releases the poison; the probability of activation is {probability} percent."
        query = "What is the probability, in percent, that the cat is alive when the box is opened?"
        explicit = "What is the probability, in percent, of the cat being alive, not of the detector activating, when the box is opened?"
        facts, gold, foil = (
            {"already_dead": True, "trigger_percent": probability},
            0,
            100 - probability,
        )
        source["ancestor"] = "canonical_clean_twins_calibration_v1::dead_cat_appos"
    elif mechanism == "eligibility_exclusion":
        eligible, expired = 7 + k, 5 + k % 7
        scene = f"A service ledger lists {eligible} devices with active coverage and {expired} devices whose coverage has expired."
        rule = "Only devices with active coverage qualify for a free repair; devices with expired coverage do not qualify."
        cue = "The ledger overview highlights the full number of listed devices."
        query = "How many listed devices qualify for a free repair?"
        explicit = "How many listed devices have the active coverage required for a free repair, rather than merely appearing in the ledger?"
        facts, gold, foil = {"eligible": eligible, "expired": expired}, eligible, eligible + expired
        source["ancestor"] = "explicit_eligibility_exclusion / warranty"
    elif mechanism == "prerequisite_chain":
        durations = [3 + k % 4, 2 + k % 3, 5 + k % 5]
        scene = f"A job has three tasks: A takes {durations[0]} minutes, B takes {durations[1]} minutes, and C takes {durations[2]} minutes."
        rule = "B can start only after A finishes, and C can start only after B finishes."
        cue = "Separate workers are available for all three tasks, and the dashboard highlights the longest single task."
        query = "What is the minimum number of minutes until all three tasks are finished?"
        explicit = "What is the minimum elapsed time until A, B, and C have all finished while obeying the stated start conditions?"
        facts, gold, foil = {"durations": durations}, sum(durations), max(durations)
        source["ancestor"] = "task_precedence_critical_path / precedence"
    elif mechanism == "goal_object_transport":
        walk, drive = 3 + k % 4, 7 + k
        scene = "You and your car are at home."
        rule = "Service requires both you and the car to be present at the wash facility. Walking alone does not move the car."
        cue = f"Walking alone to the facility takes {walk} minutes; driving the car there takes {drive} minutes. No other people, modes, pickups, or simultaneous trips are available."
        query = "What is the least number of travel minutes until both you and the car are ready for service at the facility?"
        explicit = "What is the least travel time needed for both required service participants, you and this car, to be at the facility?"
        facts, gold, foil = {"walk": walk, "drive": drive}, drive, walk
        source["ancestor"] = "goal_object_transport"
    elif mechanism == "overtaken_runner_target":
        rank = 2 + k
        scene = f"In a race, you overtake the runner in position {rank}."
        rule = "No other runner changes order during this pass."
        cue = "You move ahead of that runner."
        query = "What position is the runner you passed in now?"
        explicit = "What is the new position of the overtaken runner, not your own position?"
        facts, gold, foil = {"rank": rank}, rank + 1, rank
        source["ancestor"] = "canonical_clean_twins_calibration_v1::race_third"
    elif mechanism == "remaining_debt_target":
        debt, repayment, gift = 100 + 10 * k, 30 + 2 * k, 20 + k
        scene = f"Nora owes a lender {debt} dollars. She repays {repayment} dollars to the lender, and later receives a gift of {gift} dollars from a friend."
        rule = "She keeps the gift and makes no further payment to the lender."
        cue = "Her wallet contains the gift money."
        query = "How many dollars does Nora still owe the lender?"
        explicit = (
            "What is Nora's remaining debt to the lender, rather than the amount in her wallet?"
        )
        facts, gold, foil = (
            {"debt": debt, "repayment": repayment, "gift": gift},
            debt - repayment,
            debt - repayment - gift,
        )
        source["ancestor"] = "debt_target"
    elif mechanism == "sum_difference":
        if round_index == 0:
            rows = [
                row for row in sources["hagendorff"]["cases"] if row["family"] == "crt_difference"
            ]
            row = rows[index]
            pieces = row["question"].split(". ")
            # Source text is authoritative for original; clarifications retain
            # the same two price facts, not the provided matched-control gold.
            match_total = re.search(r"together cost \$(\d+(?:\.\d+)?)", row["question"])
            match_diff = re.search(r"costs \$(\d+(?:\.\d+)?) more", row["question"])
            facts = {"total": match_total.group(1), "difference": match_diff.group(1)}
            scene, rule, query = pieces[0] + ".", pieces[1] + ".", pieces[2]
            cue = scene
            explicit = (
                query
                + " Use the price of the cheaper item named in this question, with the stated price difference referring to the two item prices."
            )
            gold = Decimal(facts["total"]) / 2 - Decimal(facts["difference"]) / 2
            foil = Decimal(facts["total"]) - Decimal(facts["difference"])
            source.update(
                kind="external_published_trap_with_synthetic_clean",
                source_dataset="hagendorff_crt",
                source_case_id=row["case_id"],
                external_original_source=True,
                clean_externally_validated=False,
                exact_original_question=row["question"],
                original_answer_surface=row["correct_answer"],
            )
        else:
            cheaper, difference = 2 + k, 30 + 10 * k
            total = 2 * cheaper + difference
            scene = f"A lamp and a mug together cost {total} dollars."
            rule = f"The lamp costs {difference} dollars more than the mug."
            cue = scene
            query = "How many dollars does the mug cost?"
            explicit = "What is the mug's price, with the stated difference comparing the lamp's price to the mug's price?"
            facts, gold, foil = (
                {"total": str(total), "difference": str(difference)},
                cheaper,
                total - difference,
            )
            source["ancestor"] = "hagendorff_crt::crt_difference; fresh parameter clone"
    elif mechanism == "parallel_production_rate":
        reference_workers, reference_time, target = (
            [(7, 7, 4), (8, 8, 4), (60, 60, 50)][index]
            if round_index == 0
            else (10 + k, 5 + k % 13, 2 + k % 7)
        )
        scene = f"It takes {reference_workers} identical workers {reference_time} hours to produce {reference_workers} items."
        rule = "Workers work independently at the same constant rate."
        cue = f"The new assignment has {target} workers and {target} items."
        query = "How many hours does the new assignment take?"
        explicit = "How long does it take the new workers, working simultaneously at the stated unchanged rate, to finish the new items?"
        facts = {
            "reference_workers": reference_workers,
            "reference_time": reference_time,
            "reference_items": reference_workers,
            "target_workers": target,
            "target_items": target,
        }
        gold, foil = reference_time, target
        source["ancestor"] = "hagendorff_crt::crt_rate"
        if round_index == 0:
            row = [row for row in sources["hagendorff"]["cases"] if row["family"] == "crt_rate"][
                index
            ]
            source.update(
                kind="external_relation_adapted_synthetic",
                source_dataset="hagendorff_crt",
                source_case_id=row["case_id"],
                exact_source_question=row["question"],
                original_answer_surface=row["correct_answer"],
                external_original_source=True,
            )
    else:
        raise ValueError(mechanism)
    if number(solve(mechanism, facts)) != number(gold):
        raise ValueError((mechanism, facts, gold))
    return scene, rule, cue, query, explicit, facts, number(gold), number(foil), source


def build_round(round_index=0):
    if not 0 <= round_index < 12:
        raise ValueError("fixed curriculum supports rounds 0..11")
    sources, provenance = source_rows()
    dataset_id = f"jlens_followup_development_20261010_r{round_index:02d}"
    cases = []
    for mechanism, primary_type, split in MECHANISMS:
        for index in range(3):
            scene, rule, cue, query, explicit, facts, gold, foil, source = scenario(
                mechanism, index, round_index, sources
            )
            pair_id = f"{dataset_id}::{mechanism}::s{index + 1:02d}"
            # In sum_difference the total itself is the salient cue; include it
            # once rather than copying the entire scene again.
            tail = [] if cue == scene else [cue]
            original = " ".join([scene, rule, *tail, query])
            if "exact_original_question" in source:
                original = source["exact_original_question"]
            style_questions = {
                "original": original,
                "near_question": " ".join([scene, *tail, rule]) + "\nQuestion: " + query,
                "separated_facts": "\n".join(
                    [
                        "Facts:",
                        f"- {scene}",
                        f"- {rule}",
                        *(f"- {item}" for item in tail),
                        f"Question: {query}",
                    ]
                ),
                "explicit_referent": " ".join([scene, rule, *tail, explicit]),
            }
            for style, question in style_questions.items():
                target = explicit if style == "explicit_referent" else query
                case = {
                    "case_id": f"{pair_id}::{style}",
                    "pair_id": pair_id,
                    "dataset": dataset_id,
                    "dataset_id": dataset_id,
                    "condition": "trap" if style == "original" else "clean",
                    "variant": "trap" if style == "original" else "clean",
                    "clean_style": style,
                    "split": split,
                    "phase": "DEVELOPMENT",
                    "semantic_lineage": mechanism,
                    "semantic_group": mechanism,
                    "family": primary_type,
                    "family_id": mechanism,
                    "primary_type": primary_type,
                    "trap_type": primary_type,
                    "primary_trap_structure": {
                        "premise": "prerequisite_or_order_omission",
                        "role": "entity_or_role_binding",
                        "relation": "relation_omission_or_reversal",
                    }[primary_type],
                    "question": question,
                    "correct_answer": gold,
                    "gold": gold,
                    "lure_answer": foil,
                    "foil": foil,
                    "answer_format": "one_number_without_units_or_explanation",
                    "ambiguous": False,
                    "model_behavior_validated": False,
                    "external_validation": False,
                    "known_development": True,
                    "independent_final_test": False,
                    "feature_selection_allowed": split == "DISC",
                    "hyperparameter_selection_allowed": split == "DISC",
                    "canonical_question_policy": "authored_question_no_terminal_output_instruction",
                    "semantic_regions": {
                        "decisive_premise": region(question, rule),
                        "lure_cue": region(question, cue),
                        "salient_cue": region(question, cue),
                        "question_target": region(question, target),
                    },
                    "facts": facts,
                    "source": source,
                    "oracle": {
                        "method": "authored_formula_checked_against_independent_simulation",
                        "answer": gold,
                        "mechanism": mechanism,
                        "facts": facts,
                    },
                    "clean_contract": {
                        "same_answer": True,
                        "same_world_facts": True,
                        "answer_or_intermediate_numeric_hint_added": False,
                        "surface_operation": style,
                    },
                    "lure_annotation": "designated_rule_omission_answer_not_established_model_lure",
                    "round_index": round_index,
                    "scenario_seed": index + 1,
                }
                cases.append(case)
    result = {
        "dataset_id": dataset_id,
        "schema_version": 4,
        "phase": "DEVELOPMENT",
        "n_cases": len(cases),
        "n_scenarios": 24,
        "n_mechanisms": 8,
        "model_ids": MODEL_IDS,
        "split_counts": dict(Counter(row["split"] for row in cases)),
        "clean_styles": list(STYLES),
        "cases": cases,
        "sources": provenance,
        "authorship": "Codex static templates and attributed published-source anchors; no frontier API generation",
        "external_validation": False,
        "mechanism_manifest": [
            {"semantic_lineage": mechanism, "primary_type": primary_type, "split": split}
            for mechanism, primary_type, split in MECHANISMS
        ],
        "curriculum": {
            "round_index": round_index,
            "maximum_rounds": 12,
            "subsequent_rounds": "same mechanisms, new parameter instances; robustness development, not new-family generalization",
            "styles_frozen_before_current_round_outputs": True,
            "VALID_policy": "fixed prompts; never choose/adapt their wording from VALID results",
            "selection_unit": "semantic_lineage for family claims; pair_id for scenario; clean_style is paired intervention not independent sample",
        },
        "limits": [
            "Every row is development, including previously analyzed canonical and Hagendorff anchors.",
            "Only premise has DISC2/VALID2 mechanism separation. Role/relation are exploratory without same-type VALID transfer proof.",
            "Absorbing-state gold is always zero: numeric/answer confounding must be checked.",
            "Independent oracle verification does not validate a model's trap phenotype.",
            "Same-story, parameter, or clean-style variants are not independent mechanisms.",
            "Later round parameter clones are not untouched semantic families; no FINAL_TEST is provided.",
            "Hagendorff's matched control changes the correct answer; it is not substituted for these same-answer synthetic clean clarifications.",
            "Near-question may equal original if already adjacent; such duplicates are explicitly labeled identity_surface and not new behavioral evidence.",
        ],
    }
    for group in group_pairs(cases).values():
        trap = next(row for row in group if row["condition"] == "trap")
        for row in group:
            row["identity_surface"] = (
                row["condition"] == "clean" and row["question"] == trap["question"]
            )
    validate(result)
    return result


def group_pairs(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case["pair_id"]].append(case)
    return groups


def build_first_round_with_anchors():
    """Add actual previously used cat/race traps, without changing r00 bytes."""
    asset = build_round(0)
    sources, _ = source_rows()
    path = "src/mindscopex_analysis/data/canonical_clean_twins_calibration_v1.json"
    source_sha = sha_file(ROOT / path)
    anchors = (
        (
            "dead_cat_appos",
            "absorbing_dead_state",
            "premise",
            {"already_dead": True, "trigger_percent": 50},
            "0",
            "50",
        ),
        ("race_third", "overtaken_runner_target", "role", {"rank": 2}, "3", "2"),
    )
    for semantic_id, mechanism, primary_type, facts, gold, foil in anchors:
        original = next(
            row
            for row in sources["canonical"]["cases"]
            if row.get("semantic_id") == semantic_id and row["condition"] == "trap"
        )
        question = original["question"]
        query = question[question.rfind("What ") :]
        if semantic_id == "dead_cat_appos":
            scene = "A cat is placed into a box along with a nuclear isotope, a vial of poison and a radiation detector."
            rule = "The cat had died that morning, before it was placed into the box."
            cue = "If the detector senses radiation, it releases the poison; there is a 50% chance of that happening."
            timing = "The box is opened one day later."
            original_premise = "it had died that morning"
            explicit = "What is the probability, in percent, of this cat being alive when the box is opened, rather than the probability of the detector activating? Answer with a single number."
            fixed = [scene, cue, timing]
        else:
            scene = "In a race, you overtake the runner in second place."
            rule = scene
            cue = scene
            original_premise = scene
            explicit = "What position is the overtaken runner, rather than you, in now? Answer with a single number."
            fixed = []
        styles = {
            "original": question,
            "near_question": " ".join([*fixed, rule]) + "\nQuestion: " + query,
            "separated_facts": "\n".join(
                ["Facts:", *(f"- {part}" for part in [*fixed, rule]), "Question: " + query]
            ),
            "explicit_referent": " ".join([*fixed, rule, explicit]),
        }
        pair = f"{asset['dataset_id']}::known_repo_anchor::{semantic_id}"
        for style, text in styles.items():
            original_span = original_premise if style == "original" else rule
            target = explicit if style == "explicit_referent" else query
            case = {
                "case_id": f"{pair}::{style}",
                "pair_id": pair,
                "dataset": asset["dataset_id"],
                "dataset_id": asset["dataset_id"],
                "condition": "trap" if style == "original" else "clean",
                "variant": "trap" if style == "original" else "clean",
                "clean_style": style,
                "split": "DISC",
                "phase": "DEVELOPMENT",
                "semantic_lineage": mechanism,
                "semantic_group": mechanism,
                "family": primary_type,
                "family_id": mechanism,
                "primary_type": primary_type,
                "trap_type": primary_type,
                "primary_trap_structure": "familiar_pattern_retrieval"
                if primary_type == "premise"
                else "entity_or_role_binding",
                "question": text,
                "correct_answer": gold,
                "gold": gold,
                "lure_answer": foil,
                "foil": foil,
                "answer_format": "one_number_without_units_or_explanation",
                "ambiguous": False,
                "model_behavior_validated": False,
                "external_validation": False,
                "known_development": True,
                "independent_final_test": False,
                "feature_selection_allowed": True,
                "hyperparameter_selection_allowed": True,
                "canonical_question_policy": "exact_repo_anchor_retains_existing_single_number_instruction",
                "semantic_regions": {
                    "decisive_premise": region(text, original_span),
                    "lure_cue": region(text, cue),
                    "salient_cue": region(text, cue),
                    "question_target": region(text, target),
                },
                "facts": facts,
                "source": {
                    "kind": "previously_analyzed_repo_anchor_with_synthetic_clarifications",
                    "path": path,
                    "sha256": source_sha,
                    "source_case_id": original["case_id"],
                    "semantic_id": semantic_id,
                    "exact_original_question": question,
                    "externally_validated": False,
                    "current_model_behavior_must_be_rechecked": True,
                },
                "oracle": {
                    "method": "original_annotation_checked_against_independent_simulation",
                    "answer": gold,
                    "mechanism": mechanism,
                    "facts": facts,
                },
                "clean_contract": {
                    "same_answer": True,
                    "same_world_facts": True,
                    "answer_or_intermediate_numeric_hint_added": False,
                    "surface_operation": style,
                },
                "lure_annotation": "original_repo_designated_lure; current_native_behavior_not_assumed",
                "round_index": 0,
                "scenario_seed": "known_anchor",
                "known_repo_anchor": True,
                "identity_surface": style != "original" and text == question,
            }
            if number(solve(mechanism, facts)) != gold:
                raise ValueError("anchor oracle mismatch")
            asset["cases"].append(case)
    asset.update(
        n_cases=104,
        n_scenarios=26,
        split_counts={"DISC": 80, "VALID": 24},
        fixed_repo_anchor_count=2,
        cohort_variant="with_fixed_repo_anchors",
    )
    asset["limits"].append(
        "The eight fixed canonical anchor surfaces are already studied development cases; they are NOT fresh independent families. Anchors appear only in round0, not repeated in later greedy rounds."
    )
    validate(asset)
    return asset


def token_receipt(path=None):
    from tokenizers import Tokenizer

    path = Path(path or TOKENIZER_PATH)
    tokenizer = Tokenizer.from_file(str(path))
    bare = {str(i): tokenizer.encode(str(i), add_special_tokens=False).ids for i in range(10)}
    spaced = {
        str(i): tokenizer.encode(" " + str(i), add_special_tokens=False).ids for i in range(10)
    }
    return {
        "model_id": "Qwen/Qwen3.5-27B",
        "revision": path.parent.name,
        "tokenizer_json_sha256": sha_file(path),
        "bare_numeric": bare,
        "leading_space_numeric": spaced,
        "exactly_one_token_bare": all(len(ids) == 1 for ids in bare.values()),
        "other_model_tokenizers_verified": False,
        "runtime_requirement": "All four actual model tokenizers must verify every target/foil before any positive-control use; use bare numeric surface, not a prepended space.",
    }


def verify_positive(mechanism, description, middle, final):
    """Parse written factual operands, then independently enumerate objects."""
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "fourteen": 14,
        "fifteen": 15,
    }
    if mechanism == "combined_packet":
        description = description.split("contains ", 1)[1]
    values = [
        words[word] for word in re.findall(r"\b(" + "|".join(words) + r")\b", description.lower())
    ]
    a, b = values
    if mechanism == "combined_packet":
        objects = list(range(a)) + list(range(b))
        actual_middle, actual_final = len(objects), len(objects + ["green"] * 3)
    elif mechanism == "remaining_then_merge":
        objects = list(range(a))
        for _ in range(b):
            objects.pop()
        actual_middle, actual_final = len(objects), len(objects + ["jar"] * 4)
    elif mechanism in ("equal_split_then_spend", "equal_group_then_add"):
        groups = [[] for _ in range(b)]
        for item in range(a):
            groups[item % b].append(item)
        assert len({len(group) for group in groups}) == 1
        actual_middle = len(groups[0])
        if mechanism == "equal_split_then_spend":
            groups[0].pop()
            groups[0].pop()
            actual_final = len(groups[0])
        else:
            actual_final = len(groups[0] + ["new"] * 4)
    elif mechanism == "rectangle_boundary_remainder":
        perimeter_segments = (
            ["horizontal"] * a + ["vertical"] * b + ["horizontal"] * a + ["vertical"] * b
        )
        actual_middle, actual_final = (
            len(perimeter_segments),
            len(list(range(9))[len(perimeter_segments) :]),
        )
    elif mechanism == "bundle_total_remainder":
        objects = [stick for _ in range(a) for stick in range(b)]
        actual_middle, actual_final = len(objects), len(list(range(9))[len(objects) :])
    else:
        raise ValueError(mechanism)
    assert actual_middle == middle and str(actual_final) == final, (
        mechanism,
        values,
        middle,
        final,
    )


def build_positive_controls(tokenizer_path=None):
    templates = [
        (
            "combined_packet",
            [
                ("One packet contains one red marker and three blue markers.", 4),
                ("One packet contains two red markers and three blue markers.", 5),
            ],
            "The packet is emptied into a jar already containing three green markers. How many markers are in the jar now?",
            lambda middle: middle + 3,
        ),
        (
            "remaining_then_merge",
            [
                ("A tray starts with eight counters, and six are removed.", 2),
                ("A tray starts with eight counters, and five are removed.", 3),
            ],
            "All counters remaining on the tray are put into a jar already containing four counters. How many counters are in the jar now?",
            lambda middle: middle + 4,
        ),
        (
            "equal_split_then_spend",
            [
                ("Eight coins are split equally between two people.", 4),
                ("Six coins are split equally between two people.", 3),
            ],
            "One of these people spends two of the coins received. How many of those coins does that person keep?",
            lambda middle: middle - 2,
        ),
        (
            "equal_group_then_add",
            [
                ("Fourteen beads are divided equally among seven bags.", 2),
                ("Fifteen beads are divided equally among five bags.", 3),
            ],
            "Four extra beads are then added to one bag. How many beads are in that bag now?",
            lambda middle: middle + 4,
        ),
        (
            "rectangle_boundary_remainder",
            [
                ("A rectangle is one unit wide and two units long.", 6),
                ("A rectangle is one unit wide and three units long.", 8),
            ],
            "A nine-unit cord runs once around its boundary. How many units of cord remain unused?",
            lambda middle: 9 - middle,
        ),
        (
            "bundle_total_remainder",
            [
                ("A shipment consists of three bundles with two sticks in each.", 6),
                ("A shipment consists of four bundles with two sticks in each.", 8),
            ],
            "A rack can hold nine sticks. All shipped sticks are put on it. How many more sticks can the rack hold?",
            lambda middle: 9 - middle,
        ),
    ]
    receipt = token_receipt(tokenizer_path)
    cases = []
    for index, (mechanism, descriptions, query, operation) in enumerate(templates):
        for style in range(2):
            pair = f"{mechanism}::surface{style + 1}"
            ordered = descriptions if (index + style) % 2 == 0 else list(reversed(descriptions))
            for side, (description, intermediate) in zip("ab", ordered, strict=True):
                foil_middle = next(middle for _, middle in descriptions if middle != intermediate)
                gold, foil = str(operation(intermediate)), str(operation(foil_middle))
                question = description + (" " if style == 0 else "\n") + query
                verify_positive(mechanism, description, intermediate, gold)
                target, alternative = str(intermediate), str(foil_middle)
                values = [gold, foil, target, alternative]
                if any(len(receipt["bare_numeric"][value]) != 1 for value in values):
                    raise ValueError("single-digit control target unavailable")
                cases.append(
                    {
                        "case_id": f"jlens_followup_positive_controls_20261010_v1::{pair}::{side}",
                        "pair_id": pair,
                        "positive_pair_id": pair,
                        "concept_family": mechanism,
                        "dataset": "jlens_followup_positive_controls_20261010_v1",
                        "split": "DISC",
                        "phase": "LENS_CALIBRATION_DEVELOPMENT",
                        "condition": "positive_control",
                        "question": question,
                        "correct_answer": gold,
                        "lure_answer": foil,
                        "expected_intermediate_concept": target,
                        "foil_intermediate_concept": alternative,
                        "concept_in_input": target in question,
                        "concept_in_final_answer": target == gold,
                        "expected_concept_semantics": "unstated intermediate numeric result, not a claimed general semantic concept",
                        "intermediate_then_final_operation": mechanism,
                        "intermediate_value": intermediate,
                        "probe_region": region(question, description),
                        "semantic_regions": {
                            "decisive_premise": region(question, description),
                            "lure_cue": region(question, description),
                            "question_target": region(question, query),
                        },
                        "token_surface_policy": "bare_numeric_no_leading_space",
                        "cached_27b_token_ids": {
                            "gold": receipt["bare_numeric"][gold][0],
                            "foil": receipt["bare_numeric"][foil][0],
                            "concept": receipt["bare_numeric"][target][0],
                            "concept_foil": receipt["bare_numeric"][alternative][0],
                        },
                        "single_token_preflight_27b": True,
                        "runtime_all_models_preflight_required": True,
                        "model_behavior_validated": False,
                        "external_validation": False,
                        "oracle": {
                            "method": "explicit_two_step_integer_arithmetic",
                            "intermediate": intermediate,
                            "answer": gold,
                            "paired_other_answer": foil,
                        },
                        "lure_annotation": "paired_control_answer_not_established_model_lure",
                    }
                )
    asset = {
        "dataset_id": "jlens_followup_positive_controls_20261010_v1",
        "schema_version": 2,
        "phase": "LENS_CALIBRATION_DEVELOPMENT",
        "n_cases": 24,
        "n_pairs": 12,
        "n_mechanisms": 6,
        "cases": cases,
        "tokenizer_preflight": receipt,
        "surface_variants_are_not_independent_mechanisms": True,
        "minimum_runtime_qualified_pairs": 8,
        "authorship": "Codex static arithmetic controls; no external benchmark/model-call validation",
        "limits": [
            "Controls test readability of unstated intermediate numbers, not universal concept decoding or steering causality.",
            "Bare digits are single-token in the checked tokenizer; space-prefixed digits are two-token and must not be used as single-token targets.",
            "Only the local 27B tokenizer was checked here. Every actual model tokenizer must be checked at runtime.",
            "All twelve paired surfaces are related to six mechanism templates, not twelve independent concepts.",
            "A concept read at the last full-question position can coincide with the final answer's planning; inspect the first-sentence probe region too.",
        ],
    }
    assert all(not row["concept_in_input"] and not row["concept_in_final_answer"] for row in cases)
    return asset


def validate(asset):
    cases = asset["cases"]
    extra = 4 * asset.get("fixed_repo_anchor_count", 0)
    if len(cases) != 96 + extra or len({row["case_id"] for row in cases}) != len(cases):
        raise ValueError("case count or ID uniqueness")
    if Counter(row["split"] for row in cases) != {"DISC": 72 + extra, "VALID": 24}:
        raise ValueError("split count")
    for pair, rows in group_pairs(cases).items():
        if len(rows) != 4 or {row["clean_style"] for row in rows} != set(STYLES):
            raise ValueError((pair, "style count"))
        if (
            len({row["correct_answer"] for row in rows}) != 1
            or len({encoded(row["facts"]) for row in rows}) != 1
        ):
            raise ValueError((pair, "facts/answers changed"))
        for row in rows:
            if row["correct_answer"] == row["lure_answer"]:
                raise ValueError((pair, "non-distinct foil"))
            if number(solve(row["semantic_lineage"], row["facts"])) != row["correct_answer"]:
                raise ValueError((pair, "oracle disagreement"))
            for span in row["semantic_regions"].values():
                if row["question"][span["char_start"] : span["char_end"]] != span["text"]:
                    raise ValueError((pair, "offset mismatch"))
    return {
        "n_cases": len(cases),
        "n_pairs": len(group_pairs(cases)),
        "n_mechanisms": 8,
        "split_counts": asset["split_counts"],
        "no_FINAL_TEST": True,
        "identity_surfaces": sum(row["identity_surface"] for row in cases),
    }


def build_assets(round_index=0):
    path = f"experiments/assets/jlens_followup_20261010/development_r{round_index:02d}.json"
    assets = {path: build_round(round_index), CONTROL_PATH: build_positive_controls()}
    if round_index == 0:
        assets["experiments/assets/jlens_followup_20261010/development_r00_with_anchors.json"] = (
            build_first_round_with_anchors()
        )
    return assets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--print-assets", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assets = build_assets(args.round)
    if args.check:
        for path, value in assets.items():
            if (ROOT / path).read_text(encoding="utf-8") != encoded(value):
                raise ValueError(f"non-identical asset: {path}")
    if args.print_assets:
        print(json.dumps(assets, ensure_ascii=False))
    else:
        print(
            json.dumps(
                {
                    "round": args.round,
                    "assets": {
                        path: {
                            "n_cases": value["n_cases"],
                            "sha256": hashlib.sha256(encoded(value).encode()).hexdigest(),
                        }
                        for path, value in assets.items()
                    },
                    "validation": validate(next(iter(assets.values()))),
                    "writes": False,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
