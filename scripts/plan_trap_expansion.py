#!/usr/bin/env python3
"""Say which memes are worth authoring another edit for, and which are not.

Reads measured choice margins and ranks each meme by whether an extra edit can
plausibly push it across the decision boundary, which is what produces a
discordant pair -- two edits of one meme landing on opposite sides.

    uv run python scripts/plan_trap_expansion.py \\
        --margins results/runs/<run>/artifacts/choice_margins.csv \\
        --output-json results/canonical_trap_structure/expansion_targets.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mindscopex_analysis.expansion_targeting import (  # noqa: E402
    DEFAULT_REACHABLE_RATIO,
    DEFAULT_SENSITIVITY_DISCOUNT,
    family_profiles,
    rank_targets,
    render_markdown,
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margins", required=True, type=Path)
    parser.add_argument("--base-condition", default="backgrounded")
    parser.add_argument("--contrast-condition", default="focused")
    parser.add_argument("--sensitivity-discount", type=float, default=DEFAULT_SENSITIVITY_DISCOUNT)
    parser.add_argument("--reachable-ratio", type=float, default=DEFAULT_REACHABLE_RATIO)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", type=Path)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    with args.margins.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"pair_id", "family", "condition", "choice_margin"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{args.margins}: missing columns {', '.join(missing)}")
        rows = list(reader)

    profiles = family_profiles(
        rows,
        base_condition=args.base_condition,
        contrast_condition=args.contrast_condition,
    )
    if not profiles:
        raise ValueError(
            f"{args.margins}: no meme had both {args.base_condition} and "
            f"{args.contrast_condition} margins"
        )
    ranked = rank_targets(
        profiles,
        sensitivity_discount=args.sensitivity_discount,
        reachable_ratio=args.reachable_ratio,
    )
    tiers: dict[str, list[str]] = {}
    for row in ranked:
        tiers.setdefault(row["tier"], []).append(row["family"])

    result = {
        "margins": str(args.margins),
        "base_condition": args.base_condition,
        "contrast_condition": args.contrast_condition,
        "sensitivity_discount": args.sensitivity_discount,
        "reachable_ratio": args.reachable_ratio,
        "n_memes": len(ranked),
        "tiers": tiers,
        "targets": ranked,
        "reading": (
            "A discordant pair holds the meme constant, removing the roughly three "
            "quarters of margin variance that is meme identity. Author from the top "
            "tier down; unreachable memes cannot be pushed across by rewording."
        ),
    }
    _write_text_atomic(args.output_json, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    _write_text_atomic(
        args.output_markdown or args.output_json.with_suffix(".md"), render_markdown(ranked)
    )
    print(f"Wrote {args.output_json}")
    for tier in ("have", "priority", "reachable", "borderline", "unreachable"):
        names = tiers.get(tier, [])
        print(f"  {tier:12s} {len(names):2d}  {', '.join(names)}")
    return result


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
