"""Print an audit table for model-specific trap/clean free-generation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def safe_cell(value: object, limit: int = 80) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        "| model | family | variant | condition | mode | answer | label | "
        "reasoning tokens | cap |"
    )
    print("|---|---|---|---|---|---|---|---:|:---:|")
    for run_dir in args.run_dirs:
        rows = json.loads((run_dir / "artifacts" / "responses.json").read_text(encoding="utf-8"))
        for row in rows:
            case_id = str(row["case_id"])
            variant = case_id.split("_sol_", 1)[-1].rsplit("__", 1)[0]
            condition = case_id.rsplit("__", 1)[-1]
            model = str(row["model_id"]).split("/")[-1]
            print(
                f"| {model} | {row['family']} | {variant} | {condition} | "
                f"{row['mode']} | {safe_cell(row.get('answer', ''))} | "
                f"{row.get('evaluation_label')} | {row.get('reasoning_tokens')} | "
                f"{'yes' if row.get('hit_max_tokens') else 'no'} |"
            )


if __name__ == "__main__":
    main()
