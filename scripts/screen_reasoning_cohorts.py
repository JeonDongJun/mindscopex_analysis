"""Build behavior- and margin-gated cohorts from a reasoning-gap report.

Usage:
    uv run python scripts/screen_reasoning_cohorts.py
    uv run python scripts/screen_reasoning_cohorts.py --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mindscopex_analysis.cohort_screening import render_markdown, screen_reasoning_cohorts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"
DEFAULT_REASONING = ROOT / "results" / "canonical_traps_final" / "qwen_reasoning_gap_20260830.json"
DEFAULT_MARGINS = ROOT / "results" / "canonical_traps_final" / "qwen_report.json"
DEFAULT_JSON = ROOT / "results" / "canonical_traps_final" / "outcome_gated_cohorts_20260830.json"
DEFAULT_MARKDOWN = ROOT / "results" / "canonical_traps_final" / "outcome_gated_cohorts_20260830.md"


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reasoning-report", type=Path, default=DEFAULT_REASONING)
    parser.add_argument("--margin-report", type=Path, default=DEFAULT_MARGINS)
    parser.add_argument("--model")
    parser.add_argument("--margin-model")
    parser.add_argument("--primary-condition", action="append", dest="primary_conditions")
    parser.add_argument("--trap-condition", default="backgrounded")
    parser.add_argument("--resolved-condition", default="focused")
    parser.add_argument("--margin-threshold", type=float, default=0.5)
    parser.add_argument("--min-behavior-fraction", type=float, default=2 / 3)
    parser.add_argument("--min-trials", type=int, default=1)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-markdown", type=Path, default=DEFAULT_MARKDOWN)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = args.dataset.resolve()
    reasoning_path = args.reasoning_report.resolve()
    margin_path = args.margin_report.resolve()
    primary_conditions = tuple(args.primary_conditions or ("backgrounded", "focused"))
    report = screen_reasoning_cohorts(
        read_json(dataset_path),
        read_json(reasoning_path),
        read_json(margin_path),
        model=args.model,
        margin_model=args.margin_model,
        primary_conditions=primary_conditions,
        trap_condition=args.trap_condition,
        resolved_condition=args.resolved_condition,
        margin_threshold=args.margin_threshold,
        min_behavior_fraction=args.min_behavior_fraction,
        min_trials=args.min_trials,
    )
    report["inputs"] = {
        "dataset": str(dataset_path),
        "reasoning_report": str(reasoning_path),
        "margin_report": str(margin_path),
    }
    output_json = args.output_json.resolve()
    output_markdown = args.output_markdown.resolve()
    write_text_atomic(
        output_json,
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    write_text_atomic(output_markdown, render_markdown(report))
    print(f"COHORT_JSON={output_json}")
    print(f"COHORT_MARKDOWN={output_markdown}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    run(parse_args())
