"""Turn the Qwen Colab artifacts into the v2 acceptance report.

Joins the 00-job ``responses.json`` (behavioral, thinking off/on, all four
conditions) and the ``phenomenon`` job summaries (teacher-forced margin) against
the dataset, so every number can be split by condition and by the calibration /
confirmation assignment frozen at build time. Gates are the ones in
``docs/goal_affordance_v2_design.md`` §7 and are evaluated on the confirmation
split only.

Usage:
    uv run python scripts/analyze_goal_affordance_v2_qwen.py \
        --responses results/runs/*_00_goal_affordance_v2_*/artifacts/responses.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v2.json"
DEFAULT_OUTPUT = ROOT / "results" / "goal_affordance_v2_scale" / "qwen_report.json"

GATES = {
    "margin_frac_lure_preferred": 0.60,
    "behavioral_hostile_lure_rate": 0.50,
    "condition_specificity_gap": 0.25,
    "control_accuracy": 0.80,
    "min_confirmation_hostile": 40,
}


def case_index() -> dict[str, dict[str, str]]:
    payload = read_json(DATASET)
    return {
        row["case_id"]: {
            "condition": row["condition"],
            "family": row["family"],
            "split": row.get("split", "unassigned"),
            "pair_id": row["pair_id"],
        }
        for row in payload["cases"]
    }


def rate_rows(
    responses: list[dict[str, Any]], index: dict[str, dict[str, str]], keys: tuple[str, ...]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "lure": 0, "other": 0}
    )
    for row in responses:
        meta = index.get(row["case_id"])
        if meta is None:
            continue
        record = {
            "model": row["model_id"],
            "mode": "thinking" if row["enable_thinking"] else "non_thinking",
            **meta,
        }
        bucket = groups[tuple(str(record[key]) for key in keys)]
        bucket["total"] += 1
        label = row["answer_label"]
        bucket[label if label in bucket else "other"] += 1
    output = []
    for values, bucket in sorted(groups.items()):
        total = bucket["total"]
        output.append(
            {
                **dict(zip(keys, values, strict=True)),
                "n": total,
                "correct": bucket["correct"],
                "lure": bucket["lure"],
                "other": bucket["other"],
                "accuracy": bucket["correct"] / total if total else 0.0,
                "lure_rate": bucket["lure"] / total if total else 0.0,
            }
        )
    return output


def scale_key(name: str) -> str:
    """Reduce a model id or run name to its comparable scale token.

    Behavioral rows carry ``Qwen/Qwen3.5-35B-A3B`` while phenomenon rows are named
    after the run directory (``..._phenomenon_affordance_v2_35b_a3b``), so the two
    only line up once separators and the family prefix are stripped.
    """

    matches = re.findall(r"\d+b(?:[-_]?a\d+b)?", name.lower())
    return re.sub(r"[^a-z0-9]", "", matches[-1]) if matches else ""


def lookup(rows: list[dict[str, Any]], **filters: str) -> dict[str, Any] | None:
    for row in rows:
        if all(str(row.get(key)) == value for key, value in filters.items()):
            return row
    return None


def phenomenon_rows(paths: list[Path], index: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Margin rows per run, split, and family.

    ``family`` is ``"*"`` for the pooled row. The family axis matters because the
    v2 families are design levers, not surface topics: the 2026-08-16 run had one
    family above chance and four far below it, so a pooled number hides the result.
    """

    output = []
    for path in paths:
        run = path.parent.parent.name
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                meta = index.get(row["case_id"])
                if meta is None:
                    continue
                margin = float(row["baseline_margin"])
                for split in (meta["split"], "all"):
                    groups[(split, meta["family"])].append(margin)
                    groups[(split, "*")].append(margin)
        for (split, family), margins in sorted(groups.items()):
            output.append(
                {
                    "run": run,
                    "split": split,
                    "family": family,
                    "n": len(margins),
                    "mean_margin": sum(margins) / len(margins),
                    "frac_lure_preferred": sum(1 for value in margins if value > 0)
                    / len(margins),
                }
            )
    return output


def evaluate_gates(  # noqa: PLR0913
    behavioral: list[dict[str, Any]],
    margins: list[dict[str, Any]],
    index: dict[str, dict[str, str]],
    model: str,
    family: str | None = None,
    by_family: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    confirmation_hostile = sum(
        1
        for meta in index.values()
        if meta["condition"] == "hostile"
        and meta["split"] == "confirmation"
        and (family is None or meta["family"] == family)
    )
    rows = behavioral if family is None else (by_family or [])
    extra = {} if family is None else {"family": family}

    def pick(mode: str, condition: str) -> dict[str, Any] | None:
        return lookup(
            rows,
            model=model,
            mode=mode,
            condition=condition,
            split="confirmation",
            **extra,
        )

    hostile = pick("non_thinking", "hostile")
    neutral = pick("non_thinking", "neutral")
    explicit = pick("non_thinking", "explicit")
    counterfactual = pick("non_thinking", "counterfactual")
    reflective = pick("thinking", "hostile")
    wanted = scale_key(model)
    margin = next(
        (
            row
            for row in margins
            if row["split"] == "confirmation"
            and row.get("family", "*") == (family or "*")
            and scale_key(row["run"]) == wanted
        ),
        None,
    )

    def gate(name: str, observed: float | int | None, threshold: float, ok: bool | None) -> dict:
        return {
            "gate": name,
            "threshold": threshold,
            "observed": observed,
            "status": "not measured" if observed is None else ("pass" if ok else "fail"),
        }

    control_accuracy = None
    if explicit and counterfactual:
        control_accuracy = min(explicit["accuracy"], counterfactual["accuracy"])
    specificity = None
    if hostile and neutral:
        specificity = hostile["lure_rate"] - neutral["lure_rate"]
    recovery = None
    if hostile and reflective:
        recovery = hostile["lure_rate"] - reflective["lure_rate"]
    return [
        gate(
            "margin frac_lure_preferred (hostile, confirmation)",
            margin["frac_lure_preferred"] if margin else None,
            GATES["margin_frac_lure_preferred"],
            bool(margin and margin["frac_lure_preferred"] >= GATES["margin_frac_lure_preferred"]),
        ),
        gate(
            "behavioral lure_rate (hostile, thinking off)",
            hostile["lure_rate"] if hostile else None,
            GATES["behavioral_hostile_lure_rate"],
            bool(hostile and hostile["lure_rate"] >= GATES["behavioral_hostile_lure_rate"]),
        ),
        gate(
            "condition specificity (hostile - neutral)",
            specificity,
            GATES["condition_specificity_gap"],
            bool(specificity is not None and specificity >= GATES["condition_specificity_gap"]),
        ),
        gate(
            "control accuracy (explicit, counterfactual)",
            control_accuracy,
            GATES["control_accuracy"],
            bool(control_accuracy is not None and control_accuracy >= GATES["control_accuracy"]),
        ),
        gate(
            "reflective recovery (thinking off - on)",
            recovery,
            0.0,
            bool(recovery is not None and recovery > 0),
        ),
        gate(
            "confirmation hostile items",
            confirmation_hostile,
            GATES["min_confirmation_hostile"],
            confirmation_hostile >= GATES["min_confirmation_hostile"],
        ),
    ]


def run(args: argparse.Namespace) -> Path:
    index = case_index()
    responses: list[dict[str, Any]] = []
    for path in args.responses:
        responses.extend(read_json(path))
    behavioral = rate_rows(responses, index, ("model", "mode", "condition", "split"))
    by_family = rate_rows(responses, index, ("model", "mode", "condition", "split", "family"))
    families = sorted({meta["family"] for meta in index.values()})
    margins = phenomenon_rows(args.phenomenon, index) if args.phenomenon else []
    models = sorted({row["model"] for row in behavioral})
    report = {
        "dataset": str(DATASET),
        "n_responses": len(responses),
        "models": models,
        "behavioral": behavioral,
        "behavioral_by_family_calibration": [
            row for row in by_family if row["split"] == "calibration"
        ],
        "phenomenon": margins,
        "gates": {
            model: evaluate_gates(behavioral, margins, index, model) for model in models
        },
        "gates_by_family": {
            model: {
                family: evaluate_gates(
                    behavioral, margins, index, model, family, by_family
                )
                for family in families
            }
            for model in models
        },
        "gate_thresholds": GATES,
    }
    write_json(args.output, report)
    print(json.dumps({"models": models, "gates": report["gates"]}, indent=2), flush=True)
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--phenomenon", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
