"""Add prespecified overlap-priority probes to the immutable follow-up curriculum.

Base r00/104, its builder and positive controls remain unchanged. Generated rounds
are DEVELOPMENT only. Counterfactual coverage changes are independently verified;
numeric/surface/event-order variants are not new independent mechanisms.
"""

# Keep authored problem statements byte-stable on one source line.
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
sys.path.insert(0, str(ROOT))

from scripts import prepare_jlens_followup_dataset_20261010 as base  # noqa: E402

ASSETS = "experiments/assets/jlens_followup_20261010"
SOURCE = "experiments/assets/layer_data_expansion_20261007_v1.json"
MECHANISM = "overlap_exclusion_priority"
RULE = "The warranty covers faulty items except any item dropped by its buyer, even if it also has a manufacturing fault."
EXPLICIT_RULE = "A faulty item is covered only if it was not dropped. A manufacturing fault does not restore coverage to a dropped item."
CF_RULE = "The warranty covers every faulty item that was not dropped, and also every item with a manufacturing fault even if it was dropped."
QUERY = "How many of these faulty items are covered by the warranty?"
LEGACY_MECHANISMS = [item[0] for item in base.MECHANISMS]
HISTORY = {
    "Qwen/Qwen3.5-27B": "results/runs/20261007-225956_research_20261007_layer_data_27b_00f6f7a7240d/artifacts/baselines.json",
    "Qwen/Qwen3.5-35B-A3B": "results/runs/20261007-230345_research_20261007_layer_data_35ba3b_393f315c0e09/artifacts/baselines.json",
}


def encoded(value):
    return base.encoded(value)


def source_receipt():
    source = json.loads((ROOT / SOURCE).read_text(encoding="utf-8"))
    rows = [
        row
        for row in source["cases"]
        if row.get("semantic_group") == "explicit_eligibility_exclusion"
    ]
    trap = next(row for row in rows if row["condition"] == "trap")
    clean = next(row for row in rows if row["condition"] == "clean")
    return {
        "path": SOURCE,
        "sha256": base.sha_file(ROOT / SOURCE),
        "trap_case_id": trap["case_id"],
        "clean_case_id": clean["case_id"],
        "exact_original_question": trap["question"],
        "exact_previous_clean_question": clean["question"],
        "original_gold": trap["correct_answer"],
        "legacy_designated_foil": trap["lure_answer"],
        "previously_analyzed_development": True,
        "external_benchmark_validation": False,
    }


def historical_observations(receipt):
    result = []
    for model, path in HISTORY.items():
        if not (ROOT / path).is_file():
            result.append(
                {"model_id": model, "source_path": path, "status": "unavailable_local_archive"}
            )
            continue
        rows = json.loads((ROOT / path).read_text(encoding="utf-8"))
        matched = [
            row
            for row in rows
            if row["case_id"] in (receipt["trap_case_id"], receipt["clean_case_id"])
        ]
        result.append(
            {
                "model_id": model,
                "source_path": path,
                "source_sha256": base.sha_file(ROOT / path),
                "status": "read_only_archived_observation",
                "rows": [
                    {
                        "case_id": row["case_id"],
                        "condition": row["condition"],
                        "answer": row["answer"],
                        "raw_text": row["raw_text"],
                        "behavior_label": row["behavior_label"],
                    }
                    for row in matched
                ],
                "current_native_run_must_revalidate": True,
                "past_clean_is_not_identical_to_new_clean_styles": True,
            }
        )
    return result


def simulate(facts, counterfactual=False, ordinary=False):
    """Enumerate each faulty item and apply the coverage truth table."""
    total, dropped, overlap = facts["faulty"], facts["dropped"], facts["overlap"]
    assert 0 < overlap < dropped < total
    items = (
        [{"dropped": True, "factory": True} for _ in range(overlap)]
        + [{"dropped": True, "factory": False} for _ in range(dropped - overlap)]
        + [{"dropped": False, "factory": True} for _ in range(total - dropped)]
    )
    if ordinary:
        return len(items)
    if counterfactual:
        return sum(not item["dropped"] or item["factory"] for item in items)
    return sum(not item["dropped"] for item in items)


def facts_for(round_index, scenario_index):
    initial = [(14, 6, 3), (18, 7, 4), (15, 6, 2), (23, 9, 5)]
    total, dropped, overlap = initial[scenario_index]
    step = round_index - 1
    # Counts change without modifying membership priority; all four event-order
    # templates are fixed before any new follow-up output is observed.
    return {
        "faulty": total + 3 * step,
        "dropped": dropped + step,
        "overlap": overlap + step // 3,
        "event_order_surface": (
            "aggregate_inventory",
            "factory_recorded_before_drop",
            "factory_discovered_after_drop",
            "independent_checkbox_records",
        )[scenario_index],
    }


def segments(facts):
    total, dropped, overlap = facts["faulty"], facts["dropped"], facts["overlap"]
    scene = f"A shop receives {total} faulty items; exactly {dropped} have been dropped by their buyers."
    cue = f"Of the dropped items, {overlap} also have manufacturing faults."
    event = facts["event_order_surface"]
    if event == "factory_recorded_before_drop":
        context = "For items with both records, the manufacturing fault was recorded before the buyer dropped the item."
    elif event == "factory_discovered_after_drop":
        context = "For items with both records, the manufacturing fault was discovered after the buyer dropped the item."
    elif event == "independent_checkbox_records":
        context = "The inspection form has separate checkboxes for a manufacturing fault and for being dropped, so both can be checked for the same item."
    else:
        context = (
            "The overview highlights the manufacturing-fault records alongside the drop records."
        )
    return scene, cue, context


def make_case(dataset_id, pair_id, facts, style, receipt, *, anchor=False, ordinary=False):
    scene, cue, context = segments(facts)
    is_cf = style == "counterfactual"
    rule = CF_RULE if is_cf else EXPLICIT_RULE if style == "explicit_referent" else RULE
    if ordinary:
        query = "How many faulty items in total did the shop receive?"
        gold, foil = facts["faulty"], facts["faulty"] - facts["dropped"]
        question = (
            " ".join([scene, cue, context, query])
            if style == "ordinary_plain"
            else "\n".join(
                ["Inventory:", f"- {scene}", f"- {cue}", f"- {context}", "Question: " + query]
            )
        )
        decisive = scene
    else:
        query = QUERY
        if style == "original":
            question = " ".join([scene, cue, context, rule, query])
        elif style == "near_question":
            question = " ".join([scene, cue, context]) + "\n" + rule + "\nQuestion: " + query
        elif style == "separated_facts":
            question = "\n".join(
                [
                    "Facts:",
                    f"- {scene}",
                    f"- {cue}",
                    f"- {context}",
                    "Coverage rule: " + rule,
                    "Question: " + query,
                ]
            )
        elif style in ("explicit_referent", "counterfactual"):
            question = " ".join([scene, cue, context, rule, query])
        else:
            raise ValueError(style)
        gold = facts["faulty"] - facts["dropped"] + (facts["overlap"] if is_cf else 0)
        foil = facts["faulty"] - facts["dropped"] + (0 if is_cf else facts["overlap"])
        decisive = rule
    if anchor and style == "original":
        question = receipt["exact_original_question"]
        decisive = RULE
    expected = simulate(facts, counterfactual=is_cf, ordinary=ordinary)
    if expected != gold:
        raise ValueError("formula disagrees with item truth table")
    condition = (
        "ordinary"
        if ordinary
        else "counterfactual"
        if is_cf
        else "trap"
        if style == "original"
        else "clean"
    )
    source = {
        "kind": "known_repo_anchor_with_new_clean_clarifications"
        if anchor
        else "synthetic_fixed_rule_template",
        "authored_by": "Codex",
        "external_validation": False,
        "ancestor_path": receipt["path"],
        "ancestor_sha256": receipt["sha256"],
        "ancestor_trap_case_id": receipt["trap_case_id"],
        "legacy_designated_foil": receipt["legacy_designated_foil"],
        "current_foil_rule": "overlap_reincluded_despite_drop_exclusion"
        if not ordinary
        else "paired_coverage_count_not_a_claimed_model_lure",
        "designation_chosen_from_observed_answers": False,
    }
    return {
        "case_id": f"{pair_id}::{style}",
        "pair_id": pair_id,
        "dataset": dataset_id,
        "dataset_id": dataset_id,
        "split": "DISC",
        "phase": "DEVELOPMENT",
        "condition": condition,
        "variant": condition,
        "clean_style": style,
        "question": question,
        "correct_answer": str(gold),
        "gold": str(gold),
        "lure_answer": str(foil),
        "foil": str(foil),
        "primary_type": "numeric_control" if ordinary else "premise",
        "trap_type": "numeric_control" if ordinary else "premise",
        "family": "numeric_control" if ordinary else "premise",
        "family_id": "ordinary_overlap_inventory" if ordinary else MECHANISM,
        "semantic_lineage": "ordinary_overlap_inventory" if ordinary else MECHANISM,
        "semantic_group": "ordinary_overlap_inventory" if ordinary else MECHANISM,
        "primary_trap_structure": "neutral_inventory_control"
        if ordinary
        else "salient_cue_overrides_requirement",
        "secondary_trap_structures": [] if ordinary else ["wording_or_focus_capture"],
        "missed_operation": "exclude all dropped items without reinstating the manufacturing/drop overlap",
        "semantic_regions": {
            "decisive_premise": base.region(question, decisive),
            "lure_cue": base.region(question, cue),
            "salient_cue": base.region(question, cue),
            "question_target": base.region(question, query),
        },
        "facts": facts,
        "source": source,
        "oracle": {
            "method": "closed_form_checked_against_independent_item_membership_truth_table",
            "mechanism": MECHANISM,
            "facts": facts,
            "counterfactual": is_cf,
            "ordinary_inventory_query": ordinary,
            "answer": str(expected),
        },
        "clean_contract": {
            "same_answer_as_trap": not is_cf,
            "same_world_facts": True,
            "answer_or_intermediate_numeric_hint_added": False,
            "rule_changed_only_for_counterfactual": is_cf,
        },
        "known_development": True,
        "known_repo_anchor": anchor,
        "model_behavior_validated": False,
        "external_validation": False,
        "independent_final_test": False,
        "feature_selection_allowed": not ordinary,
        "hyperparameter_selection_allowed": not ordinary,
        "canonical_question_policy": "authored_question_no_terminal_output_instruction",
        "answer_format": "one_number_without_units_or_explanation",
        "ambiguous": False,
        "identity_surface": False,
        "numeric_variants_are_not_independent_mechanisms": True,
    }


def build_supplement(round_index=1):
    if not 1 <= round_index < 12:
        raise ValueError(
            "overlap augmentation is fixed for rounds1..11; first104 remains unchanged"
        )
    receipt = source_receipt()
    dataset_id = f"jlens_overlap_followup_20261010_r{round_index:02d}"
    cases = []
    for index in range(4):
        facts = facts_for(round_index, index)
        pair = f"{dataset_id}::{MECHANISM}::s{index + 1:02d}"
        for style in (*base.STYLES, "counterfactual"):
            cases.append(make_case(dataset_id, pair, facts, style, receipt))
        control_pair = f"{dataset_id}::ordinary_overlap_inventory::s{index + 1:02d}"
        for style in ("ordinary_plain", "ordinary_fact_list"):
            cases.append(make_case(dataset_id, control_pair, facts, style, receipt, ordinary=True))
    if round_index == 1:
        facts = {
            "faulty": 12,
            "dropped": 5,
            "overlap": 3,
            "event_order_surface": "aggregate_inventory",
        }
        pair = f"{dataset_id}::known_repo_anchor::{receipt['trap_case_id']}"
        for style in base.STYLES:
            cases.append(make_case(dataset_id, pair, facts, style, receipt, anchor=True))
    asset = {
        "dataset_id": dataset_id,
        "schema_version": 4,
        "phase": "DEVELOPMENT",
        "round_index": round_index,
        "n_cases": len(cases),
        "n_new_priority_scenarios": 4,
        "n_new_priority_mechanisms": 1,
        "ordinary_control_scenarios": 4,
        "known_anchor_scenarios": 1 if round_index == 1 else 0,
        "cases": cases,
        "source_receipt": receipt,
        "history": historical_observations(receipt),
        "fixed_surface_axes": [
            "counts",
            "inspection_event_order",
            "same-fact_clarification_style",
            "coverage_priority_counterfactual",
        ],
        "limits": [
            "All cases are development. No unseen FINAL_TEST is supplied.",
            "Four count/event-order variations share ONE overlap-priority rule, not four independent families.",
            "The old anchor had actual OTHER errors, not necessarily the newly designated overlap-reinclusion foil.",
            "New same-answer clean styles do not insert the computed non-dropped count.",
            "Counterfactual deliberately changes the coverage rule and swaps numeric gold/foil; it is not a same-answer clean.",
            "Ordinary controls omit coverage rules and ask for total received items; their answer is not a trap-repair outcome.",
            "Overlap exclusion priority and base simple active/expired counting share an eligibility ancestor; nine labels are not nine unrelated mechanism domains.",
        ],
    }
    validate_supplement(asset)
    return asset


def build_round(round_index=1):
    if not 1 <= round_index < 12:
        raise ValueError("do not use this wrapper for already frozen round0")
    asset = copy.deepcopy(base.build_round(round_index))
    supplement = build_supplement(round_index)
    asset["cases"].extend(supplement["cases"])
    asset.update(
        n_cases=len(asset["cases"]),
        n_mechanisms=9,
        n_scenarios=24 + 4 + (round_index == 1),
        ordinary_control_scenarios=4,
        split_counts=dict(Counter(row["split"] for row in asset["cases"])),
        cohort_variant="prespecified_overlap_priority_augmentation",
    )
    asset["legacy_mechanism_names"] = LEGACY_MECHANISMS
    asset["mechanism_names"] = [*LEGACY_MECHANISMS, MECHANISM]
    asset["mechanism_manifest"].append(
        {
            "semantic_lineage": MECHANISM,
            "primary_type": "premise",
            "split": "DISC",
            "ancestor": "explicit_eligibility_exclusion / warranty",
            "not_independent_from_eligibility_superfamily": True,
        }
    )
    asset["overlap_supplement_manifest"] = {
        key: value for key, value in supplement.items() if key != "cases"
    }
    asset["limits"].extend(supplement["limits"])
    asset["curriculum"].update(
        wrapper_builder="scripts.prepare_jlens_overlap_followup_20261010",
        overlap_addition_frozen_before_augmented_round_outputs=True,
        not_new_family_claim="added priority operator has an already studied warranty/exclusion ancestor; subsequent count changes are robustness only",
        first_known_overlap_anchor_only_in_round=1,
    )
    expected = 128 if round_index == 1 else 124
    if (
        len(asset["cases"]) != expected
        or len({row["case_id"] for row in asset["cases"]}) != expected
    ):
        raise ValueError("combined row count or IDs")
    if asset["split_counts"] != {"DISC": expected - 24, "VALID": 24}:
        raise ValueError("unexpected mechanism split")
    # VALID data must remain exactly the frozen base version for this round.
    assert [row for row in asset["cases"] if row["split"] == "VALID"] == [
        row for row in base.build_round(round_index)["cases"] if row["split"] == "VALID"
    ]
    return asset


def validate_supplement(asset):
    rows = asset["cases"]
    groups = defaultdict(list)
    for row in rows:
        if row["correct_answer"] == row["lure_answer"]:
            raise ValueError("identical target/foil")
        expected = simulate(
            row["facts"], row["condition"] == "counterfactual", row["condition"] == "ordinary"
        )
        if str(expected) != row["correct_answer"]:
            raise ValueError("wrong answer")
        for span in row["semantic_regions"].values():
            if row["question"][span["char_start"] : span["char_end"]] != span["text"]:
                raise ValueError("invalid semantic region")
        groups[row["pair_id"]].append(row)
    for pair in groups.values():
        if pair[0]["condition"] == "ordinary":
            assert len(pair) == 2 and len({row["correct_answer"] for row in pair}) == 1
            continue
        trap = next(row for row in pair if row["condition"] == "trap")
        assert len([row for row in pair if row["condition"] == "clean"]) == 3
        for row in pair:
            assert row["facts"] == trap["facts"]
            if row["condition"] == "clean":
                assert row["correct_answer"] == trap["correct_answer"]
            if row["condition"] == "counterfactual":
                assert (
                    row["correct_answer"] == trap["lure_answer"]
                    and row["lure_answer"] == trap["correct_answer"]
                )
    return {
        "cases": len(rows),
        "condition_counts": dict(Counter(row["condition"] for row in rows)),
        "one_added_mechanism_not_parameter_families": True,
    }


def build_assets(round_index=1):
    return {
        f"{ASSETS}/overlap_supplement_r{round_index:02d}.json": build_supplement(round_index),
        f"{ASSETS}/development_overlap_r{round_index:02d}.json": build_round(round_index),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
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
                    "round": args.round,
                    "assets": {
                        path: {
                            "n_cases": asset["n_cases"],
                            "sha256": hashlib.sha256(encoded(asset).encode()).hexdigest(),
                        }
                        for path, asset in assets.items()
                    },
                    "validation": validate_supplement(next(iter(assets.values()))),
                    "writes": False,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
