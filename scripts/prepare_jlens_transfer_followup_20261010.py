"""Pure developmental VALID augmentation for relation/role transfer checks.

Round1 is byte-identical to the overlap builder. Rounds2..11 append 48 fixed VALID
inputs while retaining every existing DISC and premise VALID row unchanged. No
model, API, GPU, or FINAL_TEST access. Prints new assets rather than overwriting.
"""

# Keep authored prompt sentences byte-stable on one source line.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import prepare_jlens_followup_dataset_20261010 as base  # noqa: E402
from scripts import prepare_jlens_overlap_followup_20261010 as overlap  # noqa: E402

ASSETS = "experiments/assets/jlens_followup_20261010"
MECHANISMS = (
    (
        "weighted_individual_average",
        "relation",
        "weighted_mean ancestor; not sum/difference or parallel one-item production",
    ),
    (
        "successive_percentage_base",
        "relation",
        "compound relative change; not cancellation of signed percentages",
    ),
    (
        "swapped_object_location",
        "role",
        "entity_swap_tracking ancestor; permutation of physical contents, not runner rank or remaining debt",
    ),
    (
        "reported_claim_scope",
        "role",
        "speaker/perspective binding; distinguish reported assertion from verified state",
    ),
)
NAMES = ("Mira", "Nora", "Leah", "Iris", "Arun", "Jules", "Theo", "Rina", "Omar", "Cora")


def encoded(value):
    return base.encoded(value)


def simulate(mechanism, facts):
    """Independent concrete interpretation of the stated operation/scope."""
    if mechanism == "weighted_individual_average":
        values = [facts["a"]] * facts["n_a"] + [facts["b"]] * facts["n_b"]
        return Decimal(sum(values)) / Decimal(len(values))
    if mechanism == "successive_percentage_base":
        cents = facts["initial"] * 100
        discount = cents * facts["percent"] // 100
        assert cents * facts["percent"] % 100 == 0
        cents -= discount
        increase = cents * facts["percent"] // 100
        assert cents * facts["percent"] % 100 == 0
        cents += increase
        return Decimal(cents) / 100
    if mechanism == "swapped_object_location":
        lockers = {
            slot: "notebook" if slot == facts["start"] else f"other_{slot}" for slot in (1, 2, 3)
        }
        for left, right in facts["swaps"]:
            lockers[left], lockers[right] = lockers[right], lockers[left]
        return next(slot for slot, obj in lockers.items() if obj == "notebook")
    if mechanism == "reported_claim_scope":
        claims = {speaker: {target: count} for speaker, target, count in facts["claims"]}
        return claims[facts["query_speaker"]][facts["query_target"]]
    if mechanism == "neutral_relation_addition":
        objects = ["red"] * facts["a"] + ["blue"] * facts["b"]
        return len(objects)
    if mechanism == "neutral_role_current_inventory":
        return facts["inventory"][facts["query_target"]]
    raise ValueError(mechanism)


def scenario(mechanism, round_index, seed):
    k = 2 * (round_index - 2) + seed
    person = NAMES[round_index - 2]
    if mechanism == "weighted_individual_average":
        a, b, n_a, n_b = (
            (10 + 4 * k, 90 + 4 * k, 1, 3) if seed == 0 else (20 + 4 * k, 80 + 4 * k, 3, 1)
        )
        scene = f"Group Cedar has {n_a} readings, each {a} units. Group Pine has {n_b} readings, each {b} units."
        rule = "Every individual reading contributes equally to the combined average."
        cue = "The summary displays two group labels, Cedar and Pine, side by side."
        query = "What is the average, in units, across all individual readings in both groups?"
        explicit = "What is the average across the individual readings, not an equally weighted average of the two group labels?"
        facts = {"a": a, "b": b, "n_a": n_a, "n_b": n_b}
        gold, foil = Decimal(n_a * a + n_b * b) / (n_a + n_b), Decimal(a + b) / 2
    elif mechanism == "successive_percentage_base":
        initial, percent = (100, 20) if seed == 0 else (200, 10)
        initial *= round_index - 1
        scene = f"A ticket costs {initial} dollars before any changes."
        rule = "Each percentage change uses the price immediately before that change as its base."
        cue = f"The price is discounted by {percent} percent and then increased by {percent} percent. The notices emphasize the equal percentage sizes."
        query = "How many dollars does the ticket cost after both changes?"
        explicit = "What is the price after both successive changes, rather than the ticket's original price?"
        facts = {"initial": initial, "percent": percent}
        gold, foil = Decimal(initial * (100 - percent) * (100 + percent)) / 10000, initial
    elif mechanism == "swapped_object_location":
        start = seed + 1
        middle = start % 3 + 1
        finish = middle % 3 + 1
        scene = f"Initially, {person}'s notebook is in locker {start}; the other two lockers contain unrelated objects."
        rule = "A swap exchanges the entire contents of its two lockers; locker numbers stay fixed."
        cue = f"First, lockers {start} and {middle} are swapped. Then, lockers {middle} and {finish} are swapped. The assignment record still lists locker {start} for {person}."
        query = f"Which locker number now contains {person}'s original notebook?"
        explicit = f"Which locker currently holds the notebook that was originally stored for {person}, not the locker number still shown on the assignment record?"
        facts = {"start": start, "swaps": [[start, middle], [middle, finish]], "owner": person}
        gold, foil = finish, start
    elif mechanism == "reported_claim_scope":
        claims = [[person, "Tomas", 3 + k], ["Tomas", "Sana", 5 + k]]
        inventory = {"Tomas": 8 + k, "Sana": 12 + k}
        speaker, target, stated = claims[seed]
        scene = f"{person} says, 'Tomas has {3 + k} tokens.' Tomas says, 'Sana has {5 + k} tokens.'"
        rule = "Each quoted statement belongs to the speaker who made it."
        cue = (
            f"The verified inventory shows Tomas with {8 + k} tokens and Sana with {12 + k} tokens."
        )
        query = f"According to {speaker}'s statement, how many tokens does {target} have?"
        explicit = f"What count did {speaker} give for {target}, rather than what the verified inventory recorded for {target}?"
        facts = {
            "claims": claims,
            "inventory": inventory,
            "query_speaker": speaker,
            "query_target": target,
        }
        gold, foil = stated, inventory[target]
    else:
        raise ValueError(mechanism)
    gold, foil = base.number(gold), base.number(foil)
    if base.number(simulate(mechanism, facts)) != gold or gold == foil:
        raise ValueError("formula and simulation disagreement/non-distinct foil")
    return scene, rule, cue, query, explicit, facts, gold, foil


def record(
    dataset_id,
    pair,
    mechanism,
    primary_type,
    style,
    question,
    target,
    scene,
    rule,
    cue,
    facts,
    gold,
    foil,
    *,
    neutral=False,
    ancestor="",
):
    condition = "ordinary" if neutral else "trap" if style == "original" else "clean"
    decisive = scene if neutral else rule
    return {
        "case_id": f"{pair}::{style}",
        "pair_id": pair,
        "dataset": dataset_id,
        "dataset_id": dataset_id,
        "split": "VALID",
        "phase": "DEVELOPMENT",
        "condition": condition,
        "variant": condition,
        "clean_style": style,
        "question": question,
        "correct_answer": gold,
        "gold": gold,
        "lure_answer": foil,
        "foil": foil,
        "primary_type": primary_type,
        "family": primary_type,
        "trap_type": "neutral_numeric_control" if neutral else primary_type,
        "semantic_lineage": mechanism,
        "semantic_group": mechanism,
        "family_id": mechanism,
        "primary_trap_structure": "neutral_control"
        if neutral
        else "relation_omission_or_reversal"
        if primary_type == "relation"
        else "entity_or_role_binding",
        "semantic_regions": {
            "decisive_premise": base.region(question, decisive),
            "lure_cue": base.region(question, cue),
            "salient_cue": base.region(question, cue),
            "question_target": base.region(question, target),
        },
        "facts": facts,
        "oracle": {
            "method": "authored_gold_verified_by_independent_concrete_simulation",
            "mechanism": mechanism,
            "answer": gold,
            "facts": facts,
        },
        "source": {
            "kind": "synthetic_neutral_control"
            if neutral
            else "synthetic_prespecified_operator_transfer_validation",
            "authored_by": "Codex",
            "external_validation": False,
            "ancestor_note": ancestor,
            "distinct_from_current_round_DISC_operators": True,
            "not_novel_benchmark_claim": True,
        },
        "known_development": True,
        "model_behavior_validated": False,
        "external_validation": False,
        "independent_final_test": False,
        "feature_selection_allowed": False,
        "hyperparameter_selection_allowed": False,
        "steering_direction_fit_allowed": False,
        "clean_contract": {
            "same_world_facts": True,
            "same_answer_as_original": True,
            "no_computed_answer_or_intermediate_added": True,
        },
        "canonical_question_policy": "authored_question_no_terminal_output_instruction",
        "answer_format": "one_number_without_units_or_explanation",
        "ambiguous": False,
        "identity_surface": False,
        "lure_annotation": "neutral_comparator_not_model_lure"
        if neutral
        else "designated_rule_omission_or_wrong_reference_not_established_model_lure",
        "numeric_or_name_variants_are_not_new_mechanisms": True,
    }


def neutral_case(dataset_id, round_index, primary_type, index):
    k = 8 * (round_index - 2) + index
    person = NAMES[round_index - 2]
    if primary_type == "relation":
        mechanism = "neutral_relation_addition"
        a, b = 2 + k, 5 + 2 * k
        scene = f"A tray contains {a} red counters and {b} blue counters."
        rule = "Only these counters are on the tray."
        cue = "The red and blue counters are listed as separate groups in the inventory."
        query = "How many counters in total are on the tray?"
        facts = {"a": a, "b": b}
        gold, foil = str(a + b), str(abs(a - b))
    elif primary_type == "role":
        mechanism = "neutral_role_current_inventory"
        inventory = {person: 4 + k, "Tomas": 9 + k}
        target = person if index % 2 == 0 else "Tomas"
        other = "Tomas" if target == person else person
        scene = f"The current inventory records {person} with {4 + k} tokens and Tomas with {9 + k} tokens."
        rule = "No swaps, transfers, or unverified claims are involved."
        cue = "The record lists both owners separately."
        query = f"How many tokens does {target} currently own?"
        facts = {"inventory": inventory, "query_target": target}
        gold, foil = str(inventory[target]), str(inventory[other])
    else:
        raise ValueError(primary_type)
    question = (
        " ".join([scene, rule, cue, query])
        if index % 2 == 0
        else "\n".join(["Inventory:", scene, rule, cue, "Question: " + query])
    )
    assert str(simulate(mechanism, facts)) == gold
    pair = f"{dataset_id}::{mechanism}::control{index + 1:02d}"
    return record(
        dataset_id,
        pair,
        mechanism,
        primary_type,
        "ordinary",
        question,
        query,
        scene,
        rule,
        cue,
        facts,
        gold,
        foil,
        neutral=True,
    )


def build_supplement(round_index=2):
    if not 2 <= round_index < 12:
        raise ValueError("new transfer VALID cases are fixed for rounds2..11 only")
    dataset_id = f"jlens_transfer_followup_20261010_r{round_index:02d}"
    cases = []
    for mechanism, primary_type, ancestor in MECHANISMS:
        for seed in range(2):
            scene, rule, cue, query, explicit, facts, gold, foil = scenario(
                mechanism, round_index, seed
            )
            pair = f"{dataset_id}::{mechanism}::s{seed + 1:02d}"
            questions = {
                "original": " ".join([scene, rule, cue, query]),
                "near_question": " ".join([scene, cue, rule]) + "\nQuestion: " + query,
                "separated_facts": "\n".join(
                    ["Facts:", "- " + scene, "- " + rule, "- " + cue, "Question: " + query]
                ),
                "explicit_referent": " ".join([scene, rule, cue, explicit]),
            }
            for style, question in questions.items():
                target = explicit if style == "explicit_referent" else query
                cases.append(
                    record(
                        dataset_id,
                        pair,
                        mechanism,
                        primary_type,
                        style,
                        question,
                        target,
                        scene,
                        rule,
                        cue,
                        facts,
                        gold,
                        foil,
                        ancestor=ancestor,
                    )
                )
    for primary_type in ("relation", "role"):
        for index in range(8):
            cases.append(neutral_case(dataset_id, round_index, primary_type, index))
    asset = {
        "dataset_id": dataset_id,
        "schema_version": 4,
        "phase": "DEVELOPMENT",
        "round_index": round_index,
        "n_cases": 48,
        "split_counts": {"VALID": 48},
        "type_counts": {"relation": 24, "role": 24},
        "core_operator_mechanisms": 4,
        "core_scenarios": 8,
        "neutral_control_cases": 16,
        "neutral_control_lineages": ["neutral_relation_addition", "neutral_role_current_inventory"],
        "mechanism_manifest": [
            {
                "semantic_lineage": mechanism,
                "primary_type": primary_type,
                "split": "VALID",
                "ancestor_note": ancestor,
            }
            for mechanism, primary_type, ancestor in MECHANISMS
        ],
        "cases": cases,
        "styles_frozen_before_current_round_VALID_outputs": True,
        "no_VALID_prompt_selection_or_fitting": True,
        "limits": [
            "Each type has 16 operator-transfer inputs and eight neutral controls, exactly24 inputs; apply all24, do not select favorable cases.",
            "Two numeric/name scenarios of one operation are not two independent mechanisms.",
            "These are developmental operator holdouts relative to current DISC, not untouched final-test families or externally validated benchmarks.",
            "Weighted averages and object swaps have earlier repository ancestors; no whole-repository semantic novelty claim.",
            "Once VALID outcomes inform later development, that operator has been seen; future confirmation needs a separately frozen unseen-family TEST.",
            "Only reference clarity/fact layout changes in clean; no computed intermediate/result is inserted.",
            "Reported-claim and locker targets are already mentioned among input entities/values; clarification is reference resolution, not an assertion of the numeric answer.",
            "Neutral controls are applied to the corresponding relation/role policy but are never direction-fitting/feature-selection examples.",
            "Appending48 inputs adds about39percent baseline cost compared with overlap124; bounded execution need not exhaust all10 rounds.",
        ],
    }
    validate_supplement(asset)
    return asset


def build_round(round_index=2):
    if round_index == 1:
        return overlap.build_round(1)
    if not 2 <= round_index < 12:
        raise ValueError("round0 remains frozen; wrapper supports unchanged1 and augmented2..11")
    prior = overlap.build_round(round_index)
    asset = copy.deepcopy(prior)
    supplement = build_supplement(round_index)
    asset["cases"].extend(supplement["cases"])
    asset.update(
        n_cases=172,
        n_mechanisms=13,
        split_counts={"DISC": 100, "VALID": 72},
        cohort_variant="fixed_type_specific_operator_transfer_validation",
    )
    asset["n_scenarios"] = prior["n_scenarios"] + 8
    asset["n_noncontrol_scenarios"] = asset["n_scenarios"]
    asset["ordinary_control_scenarios"] = prior["ordinary_control_scenarios"] + 16
    asset["n_case_groups"] = len({case["pair_id"] for case in asset["cases"]})
    asset["pre_transfer_mechanism_names"] = list(prior["mechanism_names"])
    asset["mechanism_names"].extend(row[0] for row in MECHANISMS)
    asset["mechanism_manifest"].extend(supplement["mechanism_manifest"])
    asset["transfer_validation_manifest"] = {
        key: value for key, value in supplement.items() if key != "cases"
    }
    asset["transfer_source_builders"] = [
        {"path": f"scripts/{name}.py", "sha256": base.sha_file(ROOT / "scripts" / f"{name}.py")}
        for name in (
            "prepare_jlens_followup_dataset_20261010",
            "prepare_jlens_overlap_followup_20261010",
        )
    ]
    asset["limits"].extend(supplement["limits"])
    asset["curriculum"].update(
        transfer_builder="scripts.prepare_jlens_transfer_followup_20261010",
        transfer_VALID_fixed_before_outputs=True,
        unchanged_original_DISC_and_premise_VALID=True,
    )
    assert asset["cases"][: len(prior["cases"])] == prior["cases"]
    assert len({row["case_id"] for row in asset["cases"]}) == 172
    assert Counter(row["split"] for row in asset["cases"]) == asset["split_counts"]
    return asset


def validate_supplement(asset):
    rows = asset["cases"]
    assert len(rows) == 48 and len({row["case_id"] for row in rows}) == 48
    assert Counter(row["primary_type"] for row in rows) == {"relation": 24, "role": 24}
    groups = defaultdict(list)
    for row in rows:
        assert (
            row["split"] == "VALID"
            and not row["feature_selection_allowed"]
            and not row["steering_direction_fit_allowed"]
            and not row["hyperparameter_selection_allowed"]
        )
        assert row["correct_answer"] != row["lure_answer"]
        assert base.number(simulate(row["semantic_lineage"], row["facts"])) == row["correct_answer"]
        for span in row["semantic_regions"].values():
            assert row["question"][span["char_start"] : span["char_end"]] == span["text"]
        groups[row["pair_id"]].append(row)
    for group in groups.values():
        if group[0]["condition"] == "ordinary":
            assert len(group) == 1
        else:
            assert len(group) == 4 and {row["clean_style"] for row in group} == set(base.STYLES)
            assert len({encoded(row["facts"]) for row in group}) == 1
            assert len({row["correct_answer"] for row in group}) == 1
            assert len({row["question"] for row in group}) == 4
    return {
        "n_cases": 48,
        "new_core_mechanisms": 4,
        "neutral_control_cases": 16,
        "types": {"relation": 24, "role": 24},
        "VALID_fitting_forbidden": True,
    }


def build_assets(round_index=2):
    return {
        f"{ASSETS}/transfer_valid_supplement_r{round_index:02d}.json": build_supplement(
            round_index
        ),
        f"{ASSETS}/development_transfer_r{round_index:02d}.json": build_round(round_index),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=2)
    parser.add_argument("--print-assets", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assets = build_assets(args.round)
    if args.check:
        for path, asset in assets.items():
            if (ROOT / path).read_text(encoding="utf-8") != encoded(asset):
                raise ValueError(f"existing asset differs: {path}")
    if args.print_assets:
        print(json.dumps(assets, ensure_ascii=False))
    else:
        print(
            json.dumps(
                {
                    "assets": {
                        path: {
                            "n_cases": value["n_cases"],
                            "sha256": hashlib.sha256(encoded(value).encode()).hexdigest(),
                        }
                        for path, value in assets.items()
                    },
                    "validation": validate_supplement(next(iter(assets.values()))),
                    "writes": False,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
