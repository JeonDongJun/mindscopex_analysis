"""Per-item cue dose slope from the phenomenon runs.

Reports three things, in the order they can invalidate each other:

1. the slope itself -- mean(strong - none), and how many items are monotone;
2. the same slope on the lexically balanced subset, because a cue clause that
   names the lure's referent primes it regardless of any cue response;
3. the across-item correlation between two models, which is what cross-model
   item selection (9B screen, 27B report) actually depends on.

Usage:
    uv run python scripts/analyze_goal_affordance_dose.py \
        --phenomenon results/runs/*_dose_v1_*/artifacts/phenomenon.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics as st
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_affordance_v2_spec import containment, proper_nouns  # noqa: E402
from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_dose_v1.json"
DEFAULT_OUTPUT = ROOT / "results" / "goal_affordance_dose" / "dose_report.json"
# Items whose echo shift moves less than this across dose levels are treated as
# lexically balanced: the cue changed the situation, not the wording overlap.
ECHO_TOLERANCE = 0.05


def scale_key(name: str) -> str:
    matches = re.findall(r"\d+b(?:[-_]?a\d+b)?", name.lower())
    return re.sub(r"[^a-z0-9]", "", matches[-1]) if matches else name


def bootstrap_ci(values: list[float], *, draws: int = 20000, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den if den else 0.0


def load_dataset(path: Path) -> tuple[dict[str, dict[str, Any]], tuple[str, ...]]:
    """Cases keyed by id, plus the dose levels in ascending order.

    The levels come from the dataset rather than a constant here, because the axis
    itself is under revision: the persuasion axis (none/weak/strong) was replaced by
    an immediacy axis (none/offered/immediate) after the verdict step measured zero.
    """

    payload = read_json(path)
    levels = tuple(payload.get("dose_levels") or ("none", "weak", "strong"))
    return {row["case_id"]: row for row in payload["cases"]}, levels


def echo_shift(row: dict[str, Any]) -> float:
    return containment(row["lure_answer"], row["question"]) - containment(
        row["correct_answer"], row["question"]
    )


def per_item(
    path: Path, cases: dict[str, dict[str, Any]], levels: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    margins: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            margins[row["case_id"]] = float(row["baseline_margin"])
    items: dict[str, dict[str, Any]] = {}
    for case_id, margin in margins.items():
        case = cases.get(case_id)
        if case is None:
            continue
        item = items.setdefault(
            case["pair_id"],
            {"family": case["family"], "margin": {}, "echo": {}, "named_options": bool(
                proper_nouns(case["correct_answer"]) or proper_nouns(case["lure_answer"])
            )},
        )
        item["margin"][case["condition"]] = margin
        item["echo"][case["condition"]] = echo_shift(case)
    complete = {}
    low, high = levels[0], levels[-1]
    for pair_id, item in items.items():
        if set(item["margin"]) != set(levels):
            continue
        item["slope"] = item["margin"][high] - item["margin"][low]
        ordered = [item["margin"][level] for level in levels]
        item["monotone"] = all(a < b for a, b in zip(ordered, ordered[1:], strict=False))
        item["echo_drift"] = max(item["echo"].values()) - min(item["echo"].values())
        complete[pair_id] = item
    return complete


def summarize(label: str, items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    slopes = [item["slope"] for item in items.values()]
    balanced = {k: v for k, v in items.items() if v["echo_drift"] <= ECHO_TOLERANCE}
    unnamed = {k: v for k, v in items.items() if not v["named_options"]}
    by_family: dict[str, list[float]] = {}
    for item in items.values():
        by_family.setdefault(item["family"], []).append(item["slope"])
    return {
        "run": label,
        "n": len(items),
        "mean_slope": st.mean(slopes) if slopes else 0.0,
        "median_slope": st.median(slopes) if slopes else 0.0,
        "ci95": bootstrap_ci(slopes),
        "frac_positive": sum(1 for s in slopes if s > 0) / len(slopes) if slopes else 0.0,
        "frac_monotone": sum(1 for i in items.values() if i["monotone"]) / len(items)
        if items
        else 0.0,
        "lexically_balanced": {
            "n": len(balanced),
            "mean_slope": st.mean([i["slope"] for i in balanced.values()]) if balanced else 0.0,
            "ci95": bootstrap_ci([i["slope"] for i in balanced.values()]),
            "frac_monotone": sum(1 for i in balanced.values() if i["monotone"]) / len(balanced)
            if balanced
            else 0.0,
        },
        "options_without_names": {
            "n": len(unnamed),
            "mean_slope": st.mean([i["slope"] for i in unnamed.values()]) if unnamed else 0.0,
        },
        "by_family": {
            family: {"n": len(values), "mean_slope": st.mean(values)}
            for family, values in sorted(by_family.items())
        },
    }


def run(args: argparse.Namespace) -> Path:
    cases, levels = load_dataset(args.dataset)
    runs = {}
    for path in args.phenomenon:
        label = path.parent.parent.name
        runs[label] = per_item(path, cases, levels)

    summaries = [summarize(label, items) for label, items in sorted(runs.items())]
    cross = []
    labels = sorted(runs)
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            shared = sorted(set(runs[left]) & set(runs[right]))
            if len(shared) < 3:
                continue
            xs = [runs[left][p]["slope"] for p in shared]
            ys = [runs[right][p]["slope"] for p in shared]
            quartile = max(1, len(shared) // 4)

            def top(label: str, size: int = quartile) -> set[str]:
                return set(sorted(shared, key=lambda p: -runs[label][p]["slope"])[:size])

            cross.append(
                {
                    "left": left,
                    "right": right,
                    "n": len(shared),
                    "pearson_r": pearson(xs, ys),
                    # What cross-model selection needs: do the two models agree on
                    # which items respond most strongly to the cue?
                    "top_quartile_overlap": len(top(left) & top(right)) / quartile,
                }
            )

    report = {
        "dataset": str(args.dataset),
        "levels": list(levels),
        "echo_tolerance": ECHO_TOLERANCE,
        "runs": summaries,
        "cross_model": cross,
        "items": {
            label: {
                pair_id: {
                    "family": item["family"],
                    "margin": item["margin"],
                    "slope": item["slope"],
                    "monotone": item["monotone"],
                    "echo_drift": item["echo_drift"],
                    "named_options": item["named_options"],
                }
                for pair_id, item in sorted(items.items())
            }
            for label, items in sorted(runs.items())
        },
    }
    write_json(args.output, report)
    print(json.dumps({"runs": summaries, "cross_model": cross}, indent=2, ensure_ascii=False))
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phenomenon", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
