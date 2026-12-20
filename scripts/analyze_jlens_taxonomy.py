#!/usr/bin/env python3
"""Reanalyse the frozen 9B J-Lens held-out set by taxonomy domain.

All three Hagendorff families have the same broad primary trap structure
(relation omission/reversal).  This is a *within-structure domain* comparison,
not evidence about the other taxonomy structures or SAE features.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DOMAIN = {
    "crt_difference": "quantity_difference",
    "crt_rate": "rate_and_work",
    "crt_growth": "growth_and_doubling",
}
PRIMARY_SITES = {(15, -6), (23, -12)}


def analyse(readouts: list[dict]) -> list[dict]:
    by_key: dict[tuple[str, int, int], dict[str, dict]] = defaultdict(dict)
    for row in readouts:
        site = (int(row["layer"]), int(row["position"]))
        if site in PRIMARY_SITES:
            by_key[(row["case_id"], *site)][row["condition"]] = row
    groups: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for (case_id, layer, position), arms in by_key.items():
        if set(arms) != {"hostile", "control"}:
            continue
        hostile, control = arms["hostile"], arms["control"]
        groups[(DOMAIN[hostile["family"]], layer, position)].append({
            "case_id": case_id,
            "final": float(hostile["final_choice_margin"]),
            "j": float(hostile["j_margin"]),
            "plain": float(hostile["logit_lens_margin"]),
            "j_pair_delta": float(hostile["j_margin"]) - float(control["j_margin"]),
            "plain_pair_delta": float(hostile["logit_lens_margin"]) - float(control["logit_lens_margin"]),
        })
    out: list[dict] = []
    for (domain, layer, position), cases in sorted(groups.items()):
        n = len(cases)
        out.append({
            "domain": domain,
            "primary_trap_structure": "relation_omission_or_reversal",
            "layer": layer, "position": position, "n": n,
            "final_lure_preferred": sum(row["final"] > 0 for row in cases),
            "j_sign_correct": sum((row["j"] > 0) == (row["final"] > 0) for row in cases),
            "logit_sign_correct": sum((row["plain"] > 0) == (row["final"] > 0) for row in cases),
            "j_mean_trap_control_delta": sum(row["j_pair_delta"] for row in cases) / n,
            "logit_mean_trap_control_delta": sum(row["plain_pair_delta"] for row in cases) / n,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readouts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.readouts.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = analyse(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
