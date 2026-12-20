#!/usr/bin/env python3
"""Ask which structural features separate canonical traps that fire from those that do not.

The firing law names three structural properties (retrieval key preserved,
decisive edit backgrounded, answer one or two steps away). This script measures
them and contrasts the groups, with a mandatory positive control: the same
features are first run on the backgrounded-vs-focused split, which is known to
be a real contrast. If the features cannot see that, a null on fired/not-fired
is a statement about the features, not about the law.

    uv run python scripts/analyze_trap_structure.py \\
        --dataset src/mindscopex_analysis/data/canonical_traps_v1.json \\
        --label-from-note qwen27b_status --fired-value fires \\
        --output-json results/canonical_trap_structure/canonical_traps_v1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mindscopex_analysis.trap_structure import (  # noqa: E402
    aggregate_by,
    compare_groups,
    render_markdown,
    structure_table,
)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--label-from-note",
        default="qwen27b_status",
        help="key=value field in each case note that carries the measured outcome.",
    )
    parser.add_argument("--fired-value", default="fires")
    parser.add_argument(
        "--condition",
        default="backgrounded",
        help="Which edited surface to analyse; the contrast is within it.",
    )
    parser.add_argument("--control-condition", default="focused")
    parser.add_argument(
        "--protocol",
        default="full_string_margin",
        help="How the outcome was measured; mixing protocols is refused.",
    )
    parser.add_argument(
        "--margins",
        type=Path,
        help=(
            "choice_margins.csv; when given, the label comes from choice_margin > "
            "--margin-gate instead of the note, and the protocol becomes choice_margin."
        ),
    )
    parser.add_argument("--margin-gate", type=float, default=0.0)
    parser.add_argument(
        "--unit",
        default="family",
        choices=("family", "case"),
        help=(
            "Independence unit. Seeds of one meme share an answer shape, so 'case' "
            "counts months and widgets three times each."
        ),
    )
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", type=Path)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = _read_json(args.dataset)
    rows = structure_table(dataset["cases"])

    pattern = re.compile(rf"(?:^|[;\s]){re.escape(args.label_from_note)}=([^;]*)")
    outcome: dict[str, str] = {}
    for case in dataset["cases"]:
        found = pattern.search(str(case.get("note") or ""))
        if found:
            outcome[str(case.get("case_id"))] = found.group(1).strip()

    margins: dict[str, float] = {}
    if args.margins:
        with args.margins.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                margins[str(row["case_id"])] = float(row["choice_margin"])

    protocol = "choice_margin" if margins else args.protocol
    for row in rows:
        row["protocol"] = protocol
        row["outcome"] = outcome.get(str(row["case_id"]))
        row["choice_margin"] = margins.get(str(row["case_id"]))

    # Positive control first: can these features see a contrast we know is real?
    def label(row: dict[str, Any]) -> bool | None:
        if margins:
            value = row.get("choice_margin")
            return None if value is None else value > args.margin_gate
        return row["outcome"] == args.fired_value if row["outcome"] else None

    control_rows = [
        dict(r) for r in rows if r["condition"] in (args.condition, args.control_condition)
    ]
    for row in control_rows:
        row["fired"] = row["condition"] == args.condition
        row["unit_key"] = f"{row['family']}::{row['condition']}"
    control = compare_groups(
        aggregate_by(control_rows, "unit_key") if args.unit == "family" else control_rows
    )

    target = [dict(r) for r in rows if r["condition"] == args.condition]
    for row in target:
        row["fired"] = label(row)
    contrast = compare_groups(aggregate_by(target, "family") if args.unit == "family" else target)

    best_control = max(
        (abs(f.get("separation_d") or 0.0) for f in control["features"]), default=0.0
    )
    best_contrast = max(
        (abs(f.get("separation_d") or 0.0) for f in contrast["features"]), default=0.0
    )
    result = {
        "dataset_id": dataset.get("dataset_id"),
        "condition": args.condition,
        "unit": args.unit,
        "protocol": protocol,
        "control_condition": args.control_condition,
        "label": f"{args.label_from_note}={args.fired_value}",
        "positive_control": control,
        "contrast": contrast,
        "max_separation_control": best_control,
        "max_separation_contrast": best_contrast,
        "verdict": (
            "features_insensitive"
            if best_control < 0.8
            else ("separates" if best_contrast >= 0.8 else "no_structural_separation")
        ),
        "rows": rows,
    }
    markdown = (
        "# Trap structure analysis\n\n"
        f"Dataset: `{result['dataset_id']}` · label `{result['label']}`\n\n"
        f"Verdict: **{result['verdict']}** "
        f"(control max |d| {best_control:.2f}, contrast max |d| {best_contrast:.2f})\n\n"
        "## Positive control — "
        f"{args.condition} vs {args.control_condition}\n\n"
        + render_markdown(control)
        + f"\n## Contrast — fired vs not, within {args.condition}\n\n"
        + render_markdown(contrast)
    )
    _write_text_atomic(args.output_json, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    _write_text_atomic(args.output_markdown or args.output_json.with_suffix(".md"), markdown)
    print(f"Wrote {args.output_json}")
    print(
        f"verdict={result['verdict']}  control |d|={best_control:.2f}  "
        f"contrast |d|={best_contrast:.2f}"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
