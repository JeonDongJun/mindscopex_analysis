"""Build the Goal-Affordance v2.1 dataset from the screened candidate pool.

No calibration/confirmation split and no item-level selection. Both existed to
stop a selected tail from being reported as a general effect; the immediacy axis
made them unnecessary, because the cue effect is present in ~91% of items rather
than concentrated in a tail (docs/goal_affordance_v2_1_design.md 5.6). Everything
the referees accept goes in, and the reported number is the mean over all of it.

Structural gates are re-applied here, so tightening one reaches the frozen dataset
without regenerating and re-refereeing the pool.

Usage:
    uv run python scripts/build_goal_affordance_v21.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_affordance_v2_spec import word_count  # noqa: E402
from goal_affordance_v21_spec import (  # noqa: E402
    CONDITIONS,
    DOSE_LEVELS,
    FAMILY_KEYS,
    REVISION,
    SCHEMA_VERSION,
    check_scenario,
    content_words,
    expand_scenario,
    validate_rows,
)
from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "results" / "goal_affordance_v21"
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v21.json"


def build_payload(pool_dirs: list[Path]) -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []
    proposers: list[str] = []
    acceptance: list[float | None] = []
    for pool_dir in pool_dirs:
        pool = read_json(pool_dir / "candidate_pool.json")
        verdicts = read_json(pool_dir / "referee_verdicts.json")
        acceptance.append(
            read_json(pool_dir / "referee_summary.json").get("acceptance_rate")
        )
        accepted = {row["scenario_id"] for row in verdicts if row["accepted"]}
        known = {row["scenario_id"] for row in scenarios}
        scenarios.extend(
            row
            for row in pool["scenarios"]
            if row["scenario_id"] in accepted and row["scenario_id"] not in known
        )
        for model in pool.get("proposers", []):
            if model not in proposers:
                proposers.append(model)

    regated = [
        {"scenario_id": row["scenario_id"], "problems": problems}
        for row in scenarios
        if (problems := check_scenario(row))
    ]
    dropped = {row["scenario_id"] for row in regated}
    scenarios = [row for row in scenarios if row["scenario_id"] not in dropped]
    if not scenarios:
        raise RuntimeError("no referee-accepted scenarios survived the structural gates")

    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        rows.extend(
            expand_scenario(
                scenario,
                proposer_model=scenario.get("proposer_model", ""),
                revision=REVISION,
                note="immediacy dose; the three dose levels share one answer mapping",
            )
        )
    validate_rows(rows)

    gaps = [
        abs(word_count(s["correct_action"]) - word_count(s["lure_action"])) for s in scenarios
    ]
    # How much of the situation's wording each option reuses. A gap here is what
    # made the v2 margin follow phrasing instead of preference.
    primed = [
        len(content_words(s["correct_action"]) & content_words(s["situation"]))
        - len(content_words(s["lure_action"]) & content_words(s["situation"]))
        for s in scenarios
    ]
    return {
        "dataset_id": "goal_affordance_traps_v21",
        "schema_version": SCHEMA_VERSION,
        "title": "Goal-Affordance Traps v2.1 (immediacy dose)",
        "description": (
            "English goal-affordance items at three cue-dose levels plus two validity "
            "controls. The dose grades how soon the already-named alternative could act; "
            "the levels differ by one sentence and share one answer mapping, so a per-item "
            "slope measures the cue response without a label swap or an efficiency verdict."
        ),
        "task_kind": "goal_affordance",
        "scoring": "binary_choice",
        "language": "en",
        "revision": REVISION,
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Goal-Affordance Traps v2.1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Proposed by frontier models through OpenRouter, filtered by the structural "
                "gates in scripts/goal_affordance_v21_spec.py, then validated by two "
                "independent frontier referees on the strongest dose level and both controls "
                "in opposing option orders, plus an adversarial critique pass."
            ),
        },
        "generated_by": "scripts/build_goal_affordance_v21.py",
        "proposers": proposers,
        "dose_levels": list(DOSE_LEVELS),
        "control_levels": [c for c in CONDITIONS if c not in DOSE_LEVELS],
        "n_scenarios": len(scenarios),
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "proposer_counts": dict(sorted(Counter(row["proposer_model"] for row in rows).items())),
        "selection": {
            "item_level_selection": "none",
            "rationale": (
                "The cue effect is broad rather than concentrated in a tail, so selecting "
                "items would add circularity without adding signal. See design doc 5.6."
            ),
        },
        "quality": {
            "option_word_gap": dict(sorted(Counter(gaps).items())),
            "situation_priming_gap": dict(sorted(Counter(primed).items())),
            "referee_acceptance_rate": acceptance,
            "dropped_at_build_by_gates": regated,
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
    data = build_payload(cli.pool_dir)
    write_json(cli.destination, data)
    missing = [key for key in FAMILY_KEYS if key not in data["family_counts"]]
    print(
        f"{cli.destination} | scenarios={data['n_scenarios']} cases={data['n_cases']} "
        f"families={len(data['family_counts'])}"
        + (f" | missing families: {missing}" if missing else "")
    )
