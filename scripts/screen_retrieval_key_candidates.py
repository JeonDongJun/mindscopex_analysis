#!/usr/bin/env python3
"""Screen candidate memes for a live retrieval key and write JSON/Markdown reports.

Run this before authoring any trap wording: the memes it promotes are the only
ones whose famous answer Qwen3.5-27B actually retrieves, and only those can
carry a canonical-answer trap.

    uv run python scripts/screen_retrieval_key_candidates.py \\
        --dataset src/mindscopex_analysis/data/canonical_retrieval_keys_v1.json \\
        --margins results/runs/<choice-margin run>/artifacts/choice_margins.csv \\
        --output-json results/canonical_retrieval_keys/screen.json

``--phenomenon`` remains as a backwards-compatible alias for archived runs.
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

from mindscopex_analysis.retrieval_key_screening import (  # noqa: E402
    DEFAULT_MARGIN_THRESHOLD,
    render_markdown,
    screen_retrieval_key_candidates,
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
        fields = set(reader.fieldnames)
        if "case_id" not in fields:
            raise ValueError(f"{path}: missing CSV column: case_id")
        if "choice_margin" not in fields and "baseline_margin" not in fields:
            raise ValueError(
                f"{path}: expected choice_margin or baseline_margin CSV column"
            )
        return list(reader)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Promote candidate memes whose famous answer is retrieved, not computed."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--margins",
        "--phenomenon",
        dest="phenomenon",
        required=True,
        type=Path,
        help="Protocol-aligned choice_margins.csv (or an archived phenomenon.csv).",
    )
    parser.add_argument(
        "--no-thinking-responses",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Optional reasoning-off response JSON; repeat for multiple files.",
    )
    parser.add_argument("--margin-threshold", default=DEFAULT_MARGIN_THRESHOLD, type=float)
    parser.add_argument("--behavior-threshold", default=2 / 3, type=float)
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

    result = screen_retrieval_key_candidates(
        dataset,
        phenomenon_rows,
        no_thinking_rows,
        margin_threshold=args.margin_threshold,
        behavior_threshold=args.behavior_threshold,
    )
    result["inputs"] = {
        "dataset": str(args.dataset),
        "phenomenon": str(args.phenomenon),
        "no_thinking_responses": [str(path) for path in args.no_thinking_responses],
    }
    markdown_path = args.output_markdown or args.output_json.with_suffix(".md")
    _write_text_atomic(
        args.output_json,
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text_atomic(markdown_path, render_markdown(result))
    print(f"Wrote {args.output_json}")
    print(f"Wrote {markdown_path}")
    promoted = ", ".join(row["meme"] for row in result["promoted"]) or "none"
    print(f"Promoted to trap authoring ({result['n_promoted']}/{result['n_memes']}): {promoted}")
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
