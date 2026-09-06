#!/usr/bin/env python3
"""Screen paired CRT trap/clean-twin cases and write JSON/Markdown reports."""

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

from mindscopex_analysis.clean_twin_screening import (  # noqa: E402
    render_markdown,
    screen_clean_twin_candidates,
)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_response_files(paths: list[Path]) -> list[dict[str, Any]] | None:
    if not paths:
        return None
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = _read_json(path)
        if not isinstance(payload, list):
            raise ValueError(f"{path}: response JSON must contain a list")
        for index, row in enumerate(payload):
            if not isinstance(row, dict):
                raise ValueError(f"{path}: response row {index} must be an object")
            rows.append(row)
    return rows


def _read_phenomenon(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: phenomenon CSV has no header")
        required = {"case_id", "baseline_margin", "baseline_mean_margin"}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path}: missing CSV columns: {', '.join(missing)}")
        return list(reader)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply paired clean-twin margin, behavior, and token-length gates."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--phenomenon", required=True, type=Path)
    parser.add_argument(
        "--no-thinking-responses",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Optional response JSON; repeat for multiple files.",
    )
    parser.add_argument(
        "--thinking-responses",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Optional thinking-response JSON; repeat for multiple files.",
    )
    parser.add_argument("--model-id")
    parser.add_argument("--trap-condition", default="trap")
    parser.add_argument("--clean-condition", default="clean_twin")
    parser.add_argument("--margin-threshold", default=0.5, type=float)
    parser.add_argument("--behavior-threshold", default=2 / 3, type=float)
    parser.add_argument("--thinking-threshold", default=2 / 3, type=float)
    parser.add_argument("--max-token-delta", default=4, type=int)
    parser.add_argument("--min-token-ratio", default=0.9, type=float)
    parser.add_argument("--max-token-ratio", default=1.1, type=float)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument(
        "--output-markdown",
        type=Path,
        help="Defaults to the JSON output path with a .md suffix.",
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = _read_json(args.dataset)
    if not isinstance(dataset, dict):
        raise ValueError(f"{args.dataset}: dataset JSON must contain an object")
    phenomenon_rows = _read_phenomenon(args.phenomenon)
    no_thinking_rows = _read_response_files(args.no_thinking_responses)
    thinking_rows = _read_response_files(args.thinking_responses)

    result = screen_clean_twin_candidates(
        dataset,
        phenomenon_rows,
        no_thinking_rows,
        thinking_rows,
        trap_condition=args.trap_condition,
        clean_condition=args.clean_condition,
        margin_threshold=args.margin_threshold,
        behavior_threshold=args.behavior_threshold,
        thinking_threshold=args.thinking_threshold,
        max_token_delta=args.max_token_delta,
        min_token_ratio=args.min_token_ratio,
        max_token_ratio=args.max_token_ratio,
        model_id=args.model_id,
    )
    markdown_path = args.output_markdown or args.output_json.with_suffix(".md")
    result["inputs"] = {
        "dataset": str(args.dataset),
        "phenomenon": str(args.phenomenon),
        "no_thinking_responses": [str(path) for path in args.no_thinking_responses],
        "thinking_responses": [str(path) for path in args.thinking_responses],
    }
    _write_text_atomic(
        args.output_json,
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text_atomic(markdown_path, render_markdown(result))
    print(f"Wrote {args.output_json}")
    print(f"Wrote {markdown_path}")
    print("Selected pairs: " + (", ".join(result["selected_pair_ids"]) or "none"))
    print("Selected traps: " + (", ".join(result["selected_trap_case_ids"]) or "none"))
    return result


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
