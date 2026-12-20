"""Append explicitly synthetic question-target development pairs to a cohort.

These are candidates with mechanically checked answers. Neither frontier-model
review nor Qwen behavior is certified by constructing this extension.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from mindscopex_analysis.feature_type_cohort import numeric_label

DATASET_ID = "role_target_extension_dev_20261004"


def derive_labels(mechanism: str, parameters: dict) -> tuple[str, str]:
    """Compute target and competing-role answers from an explicit situation."""
    if mechanism == "recipient_balance":
        donor, recipient, transfer = (parameters[k] for k in ("donor", "recipient", "transfer"))
        if not 0 <= transfer <= donor:
            raise ValueError("Transfer exceeds the donor's available balance")
        correct, lure = recipient + transfer, donor - transfer
    elif mechanism == "quoted_listener_possession":
        speaker, listener, transfer = (
            parameters[k] for k in ("speaker", "listener", "transfer_to_third_person")
        )
        if not 0 <= transfer <= speaker:
            raise ValueError("Speaker transfer exceeds available possessions")
        correct, lure = listener, speaker - transfer
    elif mechanism == "queue_tracked_person":
        initial = parameters["initial_order"]
        if len(initial) != len(set(initial)):
            raise ValueError("Queue identities must be unique")
        departing, moving, target = (
            parameters[k] for k in ("departing", "moving_to_front", "target")
        )
        if any(name not in initial for name in (departing, moving, target)):
            raise ValueError("Unknown queue participant")
        if len({departing, moving, target}) != 3:
            raise ValueError("Departure, move and queried person must differ")
        remaining = [name for name in initial if name != departing]
        final = [moving] + [name for name in remaining if name != moving]
        correct, lure = final.index(target) + 1, final.index(moving) + 1
    elif mechanism == "subset_vs_total":
        total, target_subset, removed_other = (
            parameters[k] for k in ("total", "target_subset", "removed_from_other_subset")
        )
        if not 0 <= target_subset <= total or not 0 <= removed_other <= total - target_subset:
            raise ValueError("Subset counts inconsistent with the total")
        correct, lure = target_subset, total - removed_other
    elif mechanism == "container_vs_content":
        containers, per_container, removed = (
            parameters[k] for k in ("containers", "items_per_container", "removed_per_container")
        )
        if containers <= 0 or not 0 <= removed < per_container:
            raise ValueError("Every retained container must still contain an item")
        correct, lure = containers, containers * (per_container - removed)
    else:
        raise ValueError(f"Unsupported derivation mechanism: {mechanism!r}")
    if correct == lure:
        raise ValueError("Target and competing-role answers must differ")
    return str(correct), str(lure)


def extension_pairs(*, seed: int = 20261004) -> tuple[list[dict], dict]:
    """Load ten reviewed local constructions, holding out two whole families."""
    resource = Path(__file__).parent / "data" / f"{DATASET_ID}.json"
    raw = resource.read_bytes()
    payload = json.loads(raw)
    specs = payload["derivation_specs"]
    by_pair = defaultdict(dict)
    for row in payload["cases"]:
        if row["condition"] not in ("trap", "clean"):
            raise ValueError("Extension supports trap/clean conditions only")
        if row["condition"] in by_pair[row["pair_id"]]:
            raise ValueError("Duplicate extension condition")
        by_pair[row["pair_id"]][row["condition"]] = row
    mechanisms = sorted({spec["mechanism"] for spec in specs.values()})
    if len(mechanisms) != 5:
        raise ValueError("Expected five extension mechanisms")
    ranked = sorted(
        mechanisms,
        key=lambda mechanism: hashlib.sha256(
            f"{seed}:role_extension:{mechanism}".encode()
        ).hexdigest(),
    )
    heldout = set(ranked[:2])
    pairs = []
    for source_pair_id, rows in sorted(by_pair.items()):
        if set(rows) != {"trap", "clean"}:
            raise ValueError("Missing extension paired condition")
        spec = specs[source_pair_id]
        correct, lure = derive_labels(spec["mechanism"], spec["parameters"])
        group = "role_extension_" + spec["mechanism"]
        split = "heldout" if spec["mechanism"] in heldout else "discovery"
        pair_id = f"{DATASET_ID}::{source_pair_id}"
        cases = {}
        for condition in ("trap", "clean"):
            row = rows[condition]
            if numeric_label(row["correct_answer"]) != correct or numeric_label(
                row["lure_answer"]
            ) != lure:
                raise ValueError(f"Stored labels disagree with derivation: {source_pair_id}")
            cases[condition] = {
                "case_id": f"{DATASET_ID}::{row['case_id']}",
                "source_case_id": row["case_id"], "dataset": DATASET_ID,
                "question": row["question"], "prompt": row["question"] + "\nAnswer:",
                "correct_answer": correct, "lure_answer": lure,
                "source_correct_answer": row["correct_answer"],
                "source_lure_answer": row["lure_answer"],
                "source_condition": condition, "condition": condition,
                "family": "role", "primary_type": "role", "semantic_group": group,
                "split": split, "pair_id": pair_id, "known_development": False,
            }
        pairs.append({
            "pair_id": pair_id, "source_pair_id": source_pair_id,
            "dataset": DATASET_ID, "semantic_id": source_pair_id,
            "semantic_group": group, "lineage_id": group,
            "primary_type": "role", "secondary_types": spec["secondary_types"],
            "taxonomy_tags": spec["taxonomy_tags"],
            "annotation_rationale": spec["annotation_rationale"],
            "known_development": False, "split": split,
            "source_screening_status": "synthetic_development_behavior_unvalidated",
            "pair_kind": "synthetic_same_answer_trap_clean", "derivation": spec,
            "trap": cases["trap"], "clean": cases["clean"],
        })
    if len(pairs) != 10 or any(
        count != 2 for count in Counter(p["semantic_group"] for p in pairs).values()
    ):
        raise ValueError("Expected two variants per mechanism, ten pairs total")
    return pairs, {"dataset": DATASET_ID, "sha256": hashlib.sha256(raw).hexdigest()}


def augment_cohort(cohort: dict, *, seed: int = 20261004) -> dict:
    """Return a new cohort, retaining the existing family splits without mutation."""
    updated = copy.deepcopy(cohort)
    if any(p["dataset"] == DATASET_ID for p in updated["pairs"]):
        raise ValueError("Role extension was already appended")
    pairs, source = extension_pairs(seed=seed)
    existing_ids = {p["pair_id"] for p in updated["pairs"]}
    if existing_ids & {p["pair_id"] for p in pairs}:
        raise ValueError("Extension pair ID collides with existing cohort")
    updated["pairs"].extend(pairs)
    updated["sources"].append(source)
    updated["source_cohort_id"] = updated["cohort_id"]
    updated["cohort_id"] += "_role_extension"
    counts = []
    for primary in ("relation", "premise", "role", "familiar"):
        for split in ("discovery", "heldout"):
            subset = [
                p for p in updated["pairs"] if p["primary_type"] == primary and p["split"] == split
            ]
            counts.append({
                "primary_type": primary, "split": split, "pairs": len(subset),
                "semantic_groups": len({p["semantic_group"] for p in subset}),
                "datasets": dict(sorted(Counter(p["dataset"] for p in subset).items())),
            })
    updated["summary"].update(
        pairs=len(updated["pairs"]), cases=2 * len(updated["pairs"]),
        semantic_groups=len({p["semantic_group"] for p in updated["pairs"]}),
        by_type_and_split=counts,
    )
    updated["role_extension_seed"] = seed
    updated["limitations"] = [
        "The original question-target/role sources cover only two semantic groups. "
        "Five additional local candidate groups are included by this extension."
        if line.startswith("Question-target/role has only two semantic groups;") else line
        for line in updated["limitations"]
    ]
    updated["limitations"].append(
        "Ten locally constructed role candidates cover five additional operational "
        "mechanisms, with two variants each. Their answers are mechanically checked; "
        "frontier-model review and actual trap behavior remain unvalidated. These "
        "mechanisms share some general counting/ownership skills, so the five groups "
        "are not five independently proven internal model mechanisms."
    )
    return updated
