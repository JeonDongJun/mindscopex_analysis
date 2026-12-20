"""Compare strict trap/clean crossings across Qwen choice-margin runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from select_qwen_matched_pairs import pair_decisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--run", action="append", required=True, metavar="LABEL=RUN_DIR",
        help="May be given repeatedly; each run needs artifacts/choice_margins.json",
    )
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    print("| model | strict pairs / families | exploratory pairs / families | strict IDs |")
    print("|---|---:|---:|---|")
    for raw in args.run:
        label, sep, path = raw.partition("=")
        if not sep or not label or not path:
            parser.error(f"invalid --run {raw!r}; use LABEL=RUN_DIR")
        run_dir = Path(path)
        margins = json.loads(
            (run_dir / "artifacts" / "choice_margins.json").read_text(encoding="utf-8")
        )
        strict = [row for row in pair_decisions(dataset, margins, threshold=0.5) if row["selected"]]
        exploratory = [
            row for row in pair_decisions(dataset, margins, threshold=0.25) if row["selected"]
        ]
        strict_families = {row["family"] for row in strict}
        exploratory_families = {row["family"] for row in exploratory}
        print(
            f"| {label} | {len(strict)} / {len(strict_families)} | "
            f"{len(exploratory)} / {len(exploratory_families)} | "
            + ", ".join(f"{row['family']}:{row['semantic_id']}" for row in strict)
            + " |"
        )


if __name__ == "__main__":
    main()
