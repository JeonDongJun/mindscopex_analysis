"""Apply frozen protocol-aligned gates to a trap/clean candidate dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mindscopex_analysis.choice_twin_screening import (  # noqa: E402
    render_choice_twin_markdown,
    screen_choice_twins,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--margins", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", type=Path)
    parser.add_argument("--margin-threshold", default=0.5, type=float)
    parser.add_argument("--max-token-delta", default=4, type=int)
    parser.add_argument("--min-token-ratio", default=0.9, type=float)
    parser.add_argument("--max-token-ratio", default=1.1, type=float)
    args = parser.parse_args()

    report = screen_choice_twins(
        read_json(args.dataset),
        read_json(args.margins),
        margin_threshold=args.margin_threshold,
        max_token_delta=args.max_token_delta,
        min_token_ratio=args.min_token_ratio,
        max_token_ratio=args.max_token_ratio,
    )
    write_json(args.output_json, report)
    markdown = render_choice_twin_markdown(report)
    if args.output_markdown:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
    print(markdown, end="")


if __name__ == "__main__":
    main()
