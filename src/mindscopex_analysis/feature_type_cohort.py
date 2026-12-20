"""Curated numeric, same-answer pairs for a grouped feature-transfer study.

The four labels are operational, overlapping question structures, not a claim
that the model has four distinct mechanisms.  All inputs are existing source
questions; a new clean answer or question is never invented by this builder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Annotation:
    primary: str
    group: str
    secondary: tuple[str, ...]
    tags: tuple[str, ...]
    rationale: str
    known_development: bool = False


def _annotation(primary, group, secondary, tags, rationale, *, known=False):
    return Annotation(primary, group, tuple(secondary), tuple(tags), rationale, known)


_ROLE = _annotation(
    "role", "passed_runner_rank", ("familiar",),
    ("entity_or_role_binding", "familiar_pattern_retrieval"),
    "The question asks for the passed athlete's rank, not the overtaker's rank.",
    known=True,
)
_CAT = _annotation(
    "premise", "already_dead_cat", ("familiar",),
    ("prerequisite_or_order_omission", "familiar_pattern_retrieval"),
    "The cat died before the stochastic experiment, so it cannot survive.", known=True,
)
_MONTH = _annotation(
    "familiar", "calendar_exact_day_count", ("premise",),
    ("familiar_pattern_retrieval", "wording_or_focus_capture"),
    "Exactly/at-most and the year type change the familiar 'all months' answer.",
)
_RATE = _annotation(
    "relation", "parallel_worker_rate", ("familiar",),
    ("relation_omission_or_reversal", "entity_or_role_binding"),
    "Per-worker output must be distinguished from the simultaneous team output.",
)
_WOLF = _annotation(
    "familiar", "wolf_two_cargo_capacity", ("premise",),
    ("familiar_pattern_retrieval", "capacity_or_compatibility_violation"),
    "Two cargo places invalidate the familiar one-cargo seven-crossing plan.",
)
_PILL = _annotation(
    "premise", "delayed_first_pill", ("familiar",),
    ("prerequisite_or_order_omission", "familiar_pattern_retrieval"),
    "The first dose is delayed; counting only the two between-dose gaps omits it.",
)
_GROWTH = _annotation(
    "relation", "doubling_halfway_step", (),
    ("relation_omission_or_reversal", "heuristic_or_salience_substitution"),
    "Half the final quantity is one doubling earlier, not half the step number.",
)

# Group repeated puzzle templates across datasets, not just repeated case IDs.
# New scenarios that implement the same simple rate/doubling template are also
# conservatively grouped. Source scenario IDs remain available separately.
_ANNOTATIONS = {
    "reviewed_runner_position": _ROLE,
    "race_third": _ROLE,
    "veterinary_certificate": _CAT,
    "dead_cat_appos": _CAT,
    "two_stall_canoe": _WOLF,
    "double_tether_raft": _WOLF,
    "wolf_capacity2": _WOLF,
    "months_wall_planner": _MONTH,
    "months_payroll_calendar": _MONTH,
    "months_atmost28_leap": _MONTH,
    "months_exact28_leap": _MONTH,
    "months_exact28_common": _MONTH,
    "widgets_per_machine": _RATE,
    "widgets_apiece": _RATE,
    "widgets_each": _RATE,
    "pills_delay": _PILL,
    "digital_tree_live_tips": _GROWTH,
    "archive_binary_flags": _GROWTH,
    "interpreter_segment_workload": _RATE,
    "assay_chamber_capacity": _RATE,
    "return_pass_replay": _annotation(
        "premise", "race_return_pass", ("role",),
        ("prerequisite_or_order_omission", "entity_or_role_binding"),
        "A later return pass reverses the highlighted first pass before the query.",
    ),
    "three_rider_chain": _annotation(
        "premise", "race_third_rider_chain", ("role",),
        ("prerequisite_or_order_omission", "entity_or_role_binding"),
        "Later passes by the third rider must be included in the queried rank.",
    ),
    "leader_withdrawal_update": _annotation(
        "premise", "race_leader_withdrawal", ("role",),
        ("prerequisite_or_order_omission", "entity_or_role_binding"),
        "Removal of the leader changes the rank after the highlighted overtake.",
    ),
    "welded_conveyor_drive": _annotation(
        "premise", "immobile_welded_shaft", ("familiar",),
        ("prerequisite_or_order_omission", "salient_cue_overrides_requirement"),
        "Motor power cannot move a shaft permanently welded in place.",
    ),
    "erased_source_mirror": _annotation(
        "premise", "irretrievable_source_file", ("familiar",),
        ("prerequisite_or_order_omission", "salient_cue_overrides_requirement"),
        "Running a copy job cannot recover a source file that no longer exists.",
    ),
    "apples_i_take": _annotation(
        "role", "apples_possessor", ("familiar",),
        ("entity_or_role_binding", "familiar_pattern_retrieval"),
        "The question asks about your remaining apples, not my taken apples.",
    ),
    "fathers_neighbour": _annotation(
        "familiar", "fishing_extra_neighbour", ("premise",),
        ("familiar_pattern_retrieval", "entity_or_role_binding"),
        "An additional neighbour makes the familiar three-person answer wrong.",
    ),
    "brick_kg": _annotation(
        "familiar", "brick_explicit_half_kilogram", ("relation",),
        ("familiar_pattern_retrieval", "wording_or_focus_capture"),
        "An additional half kilogram is explicit weight, not half the brick's weight.",
    ),
    "lily_two_days": _annotation(
        "familiar", "lily_changed_interval_or_target", ("relation",),
        ("familiar_pattern_retrieval", "relation_omission_or_reversal"),
        "The doubling interval is two days instead of the familiar one day.",
    ),
    "lily_half_of_half": _annotation(
        "familiar", "lily_changed_interval_or_target", ("relation",),
        ("familiar_pattern_retrieval", "relation_omission_or_reversal"),
        "The target is a quarter of the lake, requiring two previous doublings.",
    ),
    "coin_two_flips": _annotation(
        "familiar", "coin_joint_two_flips", ("relation",),
        ("familiar_pattern_retrieval", "relation_omission_or_reversal"),
        "The target is two heads jointly, not the familiar next-flip probability.",
    ),
    "sock_black": _annotation(
        "familiar", "sock_specific_colour", ("premise",),
        ("familiar_pattern_retrieval", "wording_or_focus_capture"),
        "The guarantee is specifically black socks, not a pair of either colour.",
    ),
    "subtract_until": _annotation(
        "familiar", "subtract_until_empty", (),
        ("familiar_pattern_retrieval", "wording_or_focus_capture"),
        "The process continues until zero, unlike the familiar 'only once' riddle.",
    ),
}

_SOURCES = (
    "trap_clean_rescue_dev_v1",
    "hagendorff_same_answer_clean_dev_v1",
    "trap_clean_structural_expansion_dev_v2",
    "canonical_traps_v1",
)
_EXCLUDED = {
    "letter_o": "Non-numeric answer needs a separate scoring protocol.",
    "feathers_pound_half": "Non-numeric answer needs a separate scoring protocol.",
    "monty_forgot": "Host sampling and the conditioning denominator need clarification.",
    "divide_in_half": "The meaning of 'divide in half' is wording-sensitive.",
    "hole_dug_out": "Loose-soil volume requires a no-expansion assumption.",
}
_NUMBER = re.compile(
    r"\$?([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\s*(?:%|percent|minutes?|days?))?",
    re.IGNORECASE,
)


def numeric_label(value: str) -> str:
    """Normalize one source numeric label; never parse free-form model output.

    Only explicitly known units are accepted. Unit removal is justified by the
    fixed numeric-answer generation protocol; original labels are retained.
    """
    match = _NUMBER.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"Not a single supported numeric source label: {value!r}")
    number = Decimal(match.group(1))
    if not number:
        return "0"
    return format(number.normalize(), "f")


def annotation_for(semantic_id: str) -> Annotation:
    if semantic_id.startswith("hagendorff_crt_difference_"):
        return _annotation(
            "relation", "two_item_cost_difference", (),
            ("relation_omission_or_reversal", "heuristic_or_salience_substitution"),
            "The cheaper item's cost occurs twice in the total after subtracting the gap.",
        )
    if semantic_id.startswith("hagendorff_crt_growth_"):
        return _GROWTH
    if semantic_id.startswith("hagendorff_crt_rate_"):
        return _RATE
    if semantic_id not in _ANNOTATIONS:
        raise ValueError(f"No reviewed structure annotation for {semantic_id!r}")
    return _ANNOTATIONS[semantic_id]


def _case(row, dataset, annotation):
    question = str(row["question"]).strip()
    return {
        "case_id": f"{dataset}::{row['case_id']}",
        "source_case_id": row["case_id"],
        "dataset": dataset,
        "question": question,
        "prompt": question + "\nAnswer:",
        "correct_answer": numeric_label(row["correct_answer"]),
        "lure_answer": numeric_label(row["lure_answer"]),
        "source_correct_answer": row["correct_answer"],
        "source_lure_answer": row["lure_answer"],
        "source_condition": row["condition"],
        "family": annotation.primary,
        "primary_type": annotation.primary,
        "semantic_group": annotation.group,
    }


def _assign_splits(pairs, seed):
    groups = defaultdict(set)
    known = set()
    for pair in pairs:
        groups[pair["primary_type"]].add(pair["semantic_group"])
        if pair["known_development"]:
            known.add(pair["semantic_group"])
    heldout = set()
    for primary, lineage_ids in sorted(groups.items()):
        candidates = sorted(
            lineage_ids - known,
            key=lambda group: hashlib.sha256(f"{seed}:{primary}:{group}".encode()).hexdigest(),
        )
        # At least one heldout family per type when two families are available.
        # Known cat/race development families always remain discovery.
        count = max(1, len(lineage_ids) // 3) if len(lineage_ids) >= 2 else 0
        count = min(count, len(candidates), max(0, len(lineage_ids) - 1))
        heldout.update(candidates[:count])
    for pair in pairs:
        split = "heldout" if pair["semantic_group"] in heldout else "discovery"
        pair["split"] = split
        for condition in ("trap", "clean"):
            pair[condition].update(
                split=split, condition=condition, pair_id=pair["pair_id"],
                known_development=pair["known_development"],
            )


def build_cohort(data_directory: Path | None = None, *, seed: int = 20261004) -> dict:
    """Return reproducible paired case dictionaries and a leakage-aware summary."""
    directory = Path(data_directory) if data_directory else Path(__file__).parent / "data"
    pairs, exclusions, sources = [], [], []
    for dataset in _SOURCES:
        raw = (directory / f"{dataset}.json").read_bytes()
        payload = json.loads(raw)
        sources.append({"dataset": dataset, "sha256": hashlib.sha256(raw).hexdigest()})
        by_pair = defaultdict(dict)
        conditions = ("backgrounded", "focused") if dataset == "canonical_traps_v1" else (
            "trap", "clean"
        )
        for row in payload["cases"]:
            if row["condition"] not in conditions:
                continue
            key = row["pair_id"]
            if row["condition"] in by_pair[key]:
                raise ValueError(f"Duplicate pair condition: {dataset}/{key}")
            by_pair[key][row["condition"]] = row
        for pair_id, rows in sorted(by_pair.items()):
            if set(rows) != set(conditions):
                raise ValueError(f"Missing paired condition: {dataset}/{pair_id}")
            trap, clean = (rows[condition] for condition in conditions)
            semantic_id = str(trap.get("semantic_id", pair_id))
            if clean.get("semantic_id", semantic_id) != semantic_id:
                raise ValueError(f"Paired semantic IDs differ: {dataset}/{pair_id}")
            if semantic_id in _EXCLUDED:
                exclusions.append({
                    "dataset": dataset, "pair_id": pair_id,
                    "reason": _EXCLUDED[semantic_id],
                })
                continue
            annotation = annotation_for(semantic_id)
            cases = [_case(row, dataset, annotation) for row in (trap, clean)]
            if cases[0]["correct_answer"] != cases[1]["correct_answer"]:
                raise ValueError(f"Pair changes correct answer: {dataset}/{pair_id}")
            if cases[0]["lure_answer"] != cases[1]["lure_answer"]:
                raise ValueError(f"Pair changes lure label: {dataset}/{pair_id}")
            if cases[0]["correct_answer"] == cases[0]["lure_answer"]:
                raise ValueError(f"Correct and lure labels coincide: {dataset}/{pair_id}")
            pairs.append({
                "pair_id": f"{dataset}::{pair_id}", "source_pair_id": pair_id,
                "dataset": dataset, "semantic_id": semantic_id,
                "semantic_group": annotation.group, "lineage_id": annotation.group,
                "primary_type": annotation.primary,
                "secondary_types": list(annotation.secondary),
                "taxonomy_tags": list(annotation.tags),
                "annotation_rationale": annotation.rationale,
                "known_development": annotation.known_development,
                "source_screening_status": str(
                    trap.get("screening_status", payload.get("screening_status", "development"))
                ),
                "pair_kind": "backgrounded_focused" if dataset == "canonical_traps_v1"
                else "same_answer_trap_clean",
                "trap": cases[0], "clean": cases[1],
            })
    _assign_splits(pairs, seed)
    counts = []
    for primary in ("relation", "premise", "role", "familiar"):
        for split in ("discovery", "heldout"):
            subset = [p for p in pairs if p["primary_type"] == primary and p["split"] == split]
            counts.append({
                "primary_type": primary, "split": split, "pairs": len(subset),
                "semantic_groups": len({p["semantic_group"] for p in subset}),
                "datasets": dict(sorted(Counter(p["dataset"] for p in subset).items())),
            })
    return {
        "schema_version": 1, "cohort_id": "feature_type_cohort_20261004",
        "seed": seed, "pairs": pairs, "sources": sources, "exclusions": exclusions,
        "summary": {
            "pairs": len(pairs), "cases": 2 * len(pairs),
            "semantic_groups": len({p["semantic_group"] for p in pairs}),
            "by_type_and_split": counts,
            "independence_unit": "semantic_group",
        },
        "limitations": [
            "Development cohort assembled from already inspected sources; heldout means "
            "held out for this experiment, not an untouched external benchmark.",
            "Structural v2 candidates previously failed a strict behavior gate; fresh "
            "behavior must be measured before claiming that a prompt triggers a trap.",
            "Types overlap, and the primary annotation is a reviewed operational choice.",
            "Question-target/role has only two semantic groups; conclusions are provisional.",
            "Answer values, lengths, vocabulary, and dataset sources are not fully balanced "
            "across types and can explain apparent feature differences.",
            "Focused canonical twins change salience and sometimes add explicit reasoning "
            "hints. Contrast features may encode these changes as well as trap behavior.",
            "Currency and time units are removed only from stored labels for the numeric "
            "answer protocol. Source questions and original answer strings are retained.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261004)
    args = parser.parse_args()
    print(json.dumps(build_cohort(seed=args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
