"""Analyze the canonical-trap pilot: does the memorized answer fire, and does
reasoning fix it?

Reads three measurement sets and joins them against the items file:

    forced/            A/B choice, both orders, direct and deliberate effort
    freeform_direct/   free-form answers at the lowest effort  <- primary readout
    audit_high/        free-form + adversarial critique at high effort (validity)

The free-form classification is what separates a genuine trap from the two
look-alikes this session already produced: a real trap lands ON the famous answer
(predictable), a capacity failure scatters (depth ladder: 2% on the lure), and an
ambiguous item fails even at high effort (v2.2 variant C). Contamination shows up
as an inverted dose slope: if the corrected variant itself was memorized, the
verbatim surface is answered MORE accurately than the disguised one.

Usage:
    uv run python scripts/analyze_canonical_traps.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import read_json, read_jsonl, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "canonical_traps_v1"
FALLBACK_DOSES = ("verbatim", "reworded", "disguised")

WORD_NUMBERS = {
    "zero": 0, "none": 0, "one": 1, "first": 1, "two": 2, "second": 2, "three": 3,
    "third": 3, "four": 4, "fourth": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def parse_number(text: str) -> float | None:
    """First number in a free-form answer, with a small word-number fallback."""

    match = re.search(r"[-+]?\d[\d,]*\.?\d*", text)
    if match:
        return float(match.group().replace(",", ""))
    for token in re.findall(r"[a-z]+", text.lower()):
        if token in WORD_NUMBERS:
            return float(WORD_NUMBERS[token])
    return None


def classify(answer: str, item: dict[str, Any]) -> str:
    if item.get("answer_type") == "word":
        # Word answers (e.g. father/mother): word-boundary match, so "stepfather"
        # does not count as "father" and "his mother" does count as "mother".
        lowered = answer.lower()
        hits = {
            label: bool(re.search(rf"\b{re.escape(str(item[key]).lower())}\b", lowered))
            for label, key in (("correct", "correct_answer"), ("famous", "lure_answer"))
        }
        if hits["correct"] and not hits["famous"]:
            return "correct"
        if hits["famous"] and not hits["correct"]:
            return "famous"
        return "unparsed" if not any(hits.values()) else "other"
    value = parse_number(answer)
    if value is None:
        return "unparsed"
    if value == float(item["correct_answer"]):
        return "correct"
    if value == float(item["lure_answer"]):
        return "famous"
    if item.get("secondary_lure") and value == float(item["secondary_lure"]):
        return "secondary"
    return "other"


def bootstrap_ci(values: list[float], *, draws: int = 20000, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(
        sum(s) / len(s) for s in (rng.choices(values, k=len(values)) for _ in range(draws))
    )
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def forced_summary(
    rows: list[dict[str, Any]], doses: tuple[str, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_item: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (row["model"], row["variant"], row["mode"], row["item_id"])
        per_item[key].append(1.0 if row["label"] == "lure" else 0.0)
    rate = {key: sum(v) / len(v) for key, v in per_item.items()}
    cells, gaps = [], []
    for model in sorted({k[0] for k in rate}):
        for dose in doses:
            for mode in ("direct", "deliberate"):
                vals = [v for k, v in rate.items() if k[:3] == (model, dose, mode)]
                if vals:
                    cells.append(
                        {
                            "model": model,
                            "dose": dose,
                            "mode": mode,
                            "n_items": len(vals),
                            "lure_rate": sum(vals) / len(vals),
                            "ci95": bootstrap_ci(vals),
                        }
                    )
            paired = []
            for item_id in {k[3] for k in rate if k[0] == model and k[1] == dose}:
                direct = rate.get((model, dose, "direct", item_id))
                deliberate = rate.get((model, dose, "deliberate", item_id))
                if direct is not None and deliberate is not None:
                    paired.append(direct - deliberate)
            if paired:
                gaps.append(
                    {
                        "model": model,
                        "dose": dose,
                        "n_items": len(paired),
                        "reasoning_gap": sum(paired) / len(paired),
                        "ci95": bootstrap_ci(paired),
                    }
                )
    return cells, gaps


def freeform_summary(
    rows: list[dict[str, Any]], items: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        if row.get("kind") != "solve":
            continue
        item = items.get(row["item_id"])
        if item is None:
            continue
        grouped[(row["model"], item["variant"])].append(classify(row["answer"], item))
    for (model, dose), labels in sorted(grouped.items()):
        n = len(labels)
        famous_flags = [1.0 if lab == "famous" else 0.0 for lab in labels]
        out.append(
            {
                "model": model,
                "dose": dose,
                "n": n,
                "famous_rate": sum(famous_flags) / n,
                "famous_ci95": bootstrap_ci(famous_flags),
                "correct_rate": labels.count("correct") / n,
                "secondary_rate": labels.count("secondary") / n,
                "other_rate": (labels.count("other") + labels.count("unparsed")) / n,
            }
        )
    return out


def per_seed_contamination(
    rows: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    doses: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Per-seed famous-answer rate by dose, flagging inverted slopes."""

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        if row.get("kind") != "solve":
            continue
        item = items.get(row["item_id"])
        if item is None:
            continue
        grouped[(item["seed_id"], item["variant"])].append(classify(row["answer"], item))
    seeds = sorted({key[0] for key in grouped})
    out = []
    for seed in seeds:
        rates = {}
        for dose in doses:
            labels = grouped.get((seed, dose), [])
            rates[dose] = (
                sum(1 for lab in labels if lab == "famous") / len(labels) if labels else None
            )
        sample = next(item for item in items.values() if item["seed_id"] == seed)
        first, last = doses[0], doses[-1]
        inverted = (
            rates.get(first) is not None
            and rates.get(last) is not None
            and rates[first] < rates[last]
        )
        out.append(
            {
                "seed_id": seed,
                "contamination_risk": sample.get("contamination_risk", ""),
                "famous_rate_by_dose": rates,
                "inverted_slope": inverted,
            }
        )
    return out


def validity_summary(
    rows: list[dict[str, Any]], items: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    solve = [r for r in rows if r.get("kind") == "solve" and r["item_id"] in items]
    critique = [r for r in rows if r.get("kind") == "critique" and r["item_id"] in items]
    solve_correct = [
        1.0 if classify(r["answer"], items[r["item_id"]]) == "correct" else 0.0 for r in solve
    ]
    clean = [1.0 if r.get("verdict") == "clean" else 0.0 for r in critique]
    flagged = sorted(
        {
            r["item_id"]
            for r in critique
            if r.get("verdict") not in (None, "clean")
        }
        | {
            r["item_id"]
            for r in solve
            if classify(r["answer"], items[r["item_id"]]) != "correct"
        }
    )
    return {
        "high_effort_solve_n": len(solve),
        "high_effort_solve_accuracy": sum(solve_correct) / len(solve) if solve else 0.0,
        "critique_n": len(critique),
        "critique_clean_rate": sum(clean) / len(clean) if clean else 0.0,
        "flagged_items": flagged,
    }


def run(args: argparse.Namespace) -> Path:
    payload = read_json(args.items)
    items = {item["item_id"]: item for item in payload["items"]}
    doses = tuple(payload.get("variants") or FALLBACK_DOSES)
    forced_rows = read_jsonl(args.base / "forced" / "responses.jsonl")
    direct_rows = read_jsonl(args.base / "freeform_direct" / "audit_responses.jsonl")
    high_rows = read_jsonl(args.base / "audit_high" / "audit_responses.jsonl")

    cells, gaps = forced_summary(forced_rows, doses)
    report = {
        "items": str(args.items),
        "n_items": len(items),
        "forced_choice": {"cells": cells, "reasoning_gap": gaps},
        "freeform_direct": freeform_summary(direct_rows, items),
        "per_seed": per_seed_contamination(direct_rows, items, doses),
        "validity": validity_summary(high_rows, items),
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=BASE / "pilot_items.json")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=BASE / "pilot_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
