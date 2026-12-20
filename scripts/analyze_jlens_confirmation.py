"""Summarize preselected J-Lens readouts with a case-level uncertainty check."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def correlation(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else math.nan


def estimate(rows: list[dict[str, str]]) -> dict[str, float]:
    final = [float(row["final_choice_margin"]) for row in rows]
    jacobian = [float(row["j_margin"]) for row in rows]
    plain = [float(row["logit_lens_margin"]) for row in rows]
    j_r = correlation(jacobian, final)
    plain_r = correlation(plain, final)
    return {
        "j_r": j_r,
        "plain_r": plain_r,
        "delta_r": j_r - plain_r,
        "j_sign_accuracy": sum(
            (j > 0) == (y > 0) for j, y in zip(jacobian, final, strict=True)
        ) / len(rows),
        "plain_sign_accuracy": sum(
            (p > 0) == (y > 0) for p, y in zip(plain, final, strict=True)
        ) / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    readouts = args.run_dir / "artifacts" / "j_lens_readouts.csv"
    with readouts.open(encoding="utf-8", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    grouped: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    for row in all_rows:
        if row["condition"] == "hostile":
            grouped[(int(row["layer"]), int(row["position"]))].append(row)

    rng = random.Random(20261002)
    report = []
    for (layer, position), rows in sorted(grouped.items()):
        families: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            families[row["family"]].append(row)
        deltas = []
        for _ in range(args.draws):
            sample = [
                rng.choice(family_rows)
                for family_rows in families.values()
                for _ in range(len(family_rows))
            ]
            delta = estimate(sample)["delta_r"]
            if math.isfinite(delta):
                deltas.append(delta)
        deltas.sort()
        report.append(
            {
                "layer": layer,
                "position": position,
                "n": len(rows),
                **estimate(rows),
                "stratified_case_bootstrap_delta_r_95pct": [
                    deltas[int(0.025 * (len(deltas) - 1))],
                    deltas[int(0.975 * (len(deltas) - 1))],
                ],
                "bootstrap_fraction_delta_r_le_zero": (
                    sum(value <= 0 for value in deltas) / len(deltas)
                ),
            }
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
