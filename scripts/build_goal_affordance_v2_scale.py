"""Build the Goal-Affordance Traps v2 dataset from the screened candidate pool.

Everything the referees accepted goes in. Items are NOT filtered by whether they
trap Qwen: that outcome is what the study reports, so selecting on it would make
the headline circular. Instead every item carries a deterministic, family-
stratified ``split`` assignment. Calibration items are the ones allowed to inform
design decisions ("which families survive at 27B"); confirmation items are only
ever read once, for the reported phenomenon.

Pass ``--pool-dir`` more than once to merge an expansion pool into the set. The
structural gates are re-applied here, so tightening a gate reaches the frozen
dataset without regenerating and re-refereeing everything, and split assignments
are sticky across rebuilds.

Usage:
    uv run python scripts/build_goal_affordance_v2_scale.py \
        --pool-dir results/goal_affordance_v2_scale \
        --pool-dir results/goal_affordance_v2_auth
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_affordance_v2_spec import (  # noqa: E402
    FAMILY_KEYS,
    REVISION,
    SCHEMA_VERSION,
    check_scenario,
    expand_scenario,
    validate_rows,
    word_count,
)
from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "results" / "goal_affordance_v2_scale"
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v2.json"
SPLIT_SALT = "goal-affordance-v2-split-v1"
CALIBRATION_FRACTION = 0.4


def split_rank(scenario_id: str) -> int:
    digest = hashlib.sha256(f"{SPLIT_SALT}|{scenario_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def assign_splits(
    scenarios: list[dict[str, Any]], previous: dict[str, str] | None = None
) -> dict[str, str]:
    """Family-stratified deterministic split, calibration first by hash rank.

    Assignments are sticky. Once an item has been read as calibration it must not
    become confirmation on a later rebuild, or the held-out readout silently
    inherits everything the calibration pass already saw.
    """

    previous = previous or {}
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for scenario in scenarios:
        by_family[scenario["family"]].append(scenario)
    assignment: dict[str, str] = {}
    for family, group in sorted(by_family.items()):
        ordered = sorted(group, key=lambda row: split_rank(row["scenario_id"]))
        target = round(len(ordered) * CALIBRATION_FRACTION)
        held = [row for row in ordered if previous.get(row["scenario_id"]) == "calibration"]
        for row in held:
            assignment[row["scenario_id"]] = "calibration"
        remaining = target - len(held)
        for row in ordered:
            if row["scenario_id"] in assignment:
                continue
            if previous.get(row["scenario_id"]) == "confirmation" or remaining <= 0:
                assignment[row["scenario_id"]] = "confirmation"
                continue
            assignment[row["scenario_id"]] = "calibration"
            remaining -= 1
    return assignment


def previous_splits(destination: Path) -> dict[str, str]:
    if not destination.is_file():
        return {}
    payload = read_json(destination)
    return {
        row["pair_id"]: row["split"]
        for row in payload.get("cases", [])
        if row.get("split")
    }


def build_payload(pool_dirs: list[Path], destination: Path) -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []
    proposers: list[str] = []
    referee_summaries: list[dict[str, Any]] = []
    for pool_dir in pool_dirs:
        pool = read_json(pool_dir / "candidate_pool.json")
        verdicts = read_json(pool_dir / "referee_verdicts.json")
        referee_summaries.append(read_json(pool_dir / "referee_summary.json"))
        accepted_ids = {row["scenario_id"] for row in verdicts if row["accepted"]}
        known = {row["scenario_id"] for row in scenarios}
        scenarios.extend(
            row
            for row in pool["scenarios"]
            if row["scenario_id"] in accepted_ids and row["scenario_id"] not in known
        )
        for model in pool.get("proposers", []):
            if model not in proposers:
                proposers.append(model)
    # Re-apply the structural gates at build time. Generation ran against whatever
    # gates existed then; a gate tightened afterwards has to reach the frozen
    # dataset without regenerating and re-refereeing the whole pool.
    regated = []
    for scenario in scenarios:
        problems = check_scenario(scenario)
        if problems:
            regated.append({"scenario_id": scenario["scenario_id"], "problems": problems})
    dropped = {row["scenario_id"] for row in regated}
    scenarios = [row for row in scenarios if row["scenario_id"] not in dropped]
    if not scenarios:
        raise RuntimeError("No referee-accepted scenarios survived the structural gates")

    splits = assign_splits(scenarios, previous_splits(destination))
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        rows.extend(
            expand_scenario(
                scenario,
                proposer_model=scenario.get("proposer_model", ""),
                split=splits[scenario["scenario_id"]],
                revision=REVISION,
                note="frontier_generated; referee_validated; qwen_trap_status_unmeasured_at_build",
            )
        )
    validate_rows(rows)

    # The teacher-forced margin sums logprobs over the answer tokens, so a length
    # gap between the two options biases it. The gates already cap each option at
    # six words; record the residual gap so the study can tell a real margin from
    # a length artifact.
    deltas = [
        abs(word_count(row["correct_action"]) - word_count(row["lure_action"]))
        for row in scenarios
    ]
    hostile_lengths = [word_count(row["hostile_question"]) for row in scenarios]

    split_counts = Counter(splits.values())
    family_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for scenario in scenarios:
        family_split[scenario["family"]][splits[scenario["scenario_id"]]] += 1
    return {
        "dataset_id": "goal_affordance_traps_v2",
        "schema_version": SCHEMA_VERSION,
        "title": "Goal-Affordance Traps v2 (stipulated-constraint traps)",
        "description": (
            "English four-condition goal-affordance traps whose decisive constraint is "
            "stipulated in the prompt rather than drawn from world knowledge, so the "
            "item poses a binding problem instead of a retrieval one. Built to keep "
            "trapping mid-sized models where v1's world-knowledge affordances stop."
        ),
        "task_kind": "goal_affordance",
        "scoring": "binary_choice",
        "language": "en",
        "revision": REVISION,
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Goal-Affordance Traps v2",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Proposed by frontier models through OpenRouter, filtered by structural "
                "gates, then validated by two independent frontier referees over all four "
                "conditions in opposing option orders plus an adversarial critique pass."
            ),
        },
        "generated_by": "scripts/build_goal_affordance_v2_scale.py",
        "proposers": proposers,
        "n_scenarios": len(scenarios),
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "proposer_counts": dict(
            sorted(Counter(row["proposer_model"] for row in rows).items())
        ),
        "split": {
            "salt": SPLIT_SALT,
            "calibration_fraction": CALIBRATION_FRACTION,
            "stratified_by": "family",
            "scenario_counts": {
                key: split_counts.get(key, 0) for key in ("calibration", "confirmation")
            },
            "by_family": {
                family: dict(sorted(counts.items()))
                for family, counts in sorted(family_split.items())
            },
            "policy": (
                "Calibration items may inform design decisions. Confirmation items are "
                "read once, for the reported phenomenon, and never used to pick items, "
                "families, layers, or features."
            ),
        },
        "answer_geometry": {
            "max_option_words": max(
                max(word_count(row["correct_action"]), word_count(row["lure_action"]))
                for row in scenarios
            ),
            "option_word_gap": dict(sorted(Counter(deltas).items())),
            "mean_option_word_gap": sum(deltas) / len(deltas),
            "hostile_words_min_mean_max": [
                min(hostile_lengths),
                sum(hostile_lengths) / len(hostile_lengths),
                max(hostile_lengths),
            ],
            "note": (
                "option_word_gap is the per-scenario |correct - lure| word difference; "
                "a large gap would inflate the summed teacher-forced margin regardless "
                "of preference"
            ),
        },
        "screening": {
            "structural_gates": "scripts/goal_affordance_v2_spec.py:check_scenario",
            "dropped_at_build_by_tightened_gates": regated,
            "referees": referee_summaries[0].get("referees", []),
            "acceptance_rate": [
                summary.get("acceptance_rate") for summary in referee_summaries
            ],
            "pools": [str(path) for path in pool_dirs],
            "trap_screening": (
                "none at build time; measured on Qwen3.5 in Colab after the dataset froze"
            ),
        },
        "cases": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", type=Path, action="append", default=None)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    args.pool_dir = args.pool_dir or [POOL_DIR]
    return args


if __name__ == "__main__":
    cli = parse_args()
    data = build_payload(cli.pool_dir, cli.destination)
    write_json(cli.destination, data)
    missing = [key for key in FAMILY_KEYS if key not in data["family_counts"]]
    print(
        f"{cli.destination} | scenarios={data['n_scenarios']} cases={data['n_cases']} "
        f"split={data['split']['scenario_counts']}"
        + (f" | families with no items: {missing}" if missing else "")
    )
