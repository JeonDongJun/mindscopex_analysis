"""Select behavior-valid trap/clean pairs from a Qwen choice-margin run.

The choice margin is lure-minus-correct. A strict pair therefore needs a
positive trap margin and a negative clean margin. The selector keeps the full
source rows, adds the measured evidence, and writes both a reusable dataset and
a compact audit report.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def pair_decisions(
    dataset: dict[str, Any],
    margins: list[dict[str, Any]],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    """Return one auditable decision per complete trap/clean pair."""

    score_by_case = {str(row["case_id"]): row for row in margins}
    cases_by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for case in dataset["cases"]:
        cases_by_pair[str(case["pair_id"])][str(case["condition"])] = case

    decisions: list[dict[str, Any]] = []
    for pair_id, conditions in sorted(cases_by_pair.items()):
        missing_conditions = sorted({"trap", "clean"} - set(conditions))
        missing_scores = sorted(
            condition
            for condition, case in conditions.items()
            if str(case["case_id"]) not in score_by_case
        )
        if missing_conditions or missing_scores:
            decisions.append(
                {
                    "pair_id": pair_id,
                    "family": next(iter(conditions.values())).get("family", ""),
                    "selected": False,
                    "reason": "incomplete_pair_or_scores",
                    "missing_conditions": missing_conditions,
                    "missing_scores": missing_scores,
                }
            )
            continue

        trap = score_by_case[str(conditions["trap"]["case_id"])]
        clean = score_by_case[str(conditions["clean"]["case_id"])]
        trap_margin = float(trap["choice_margin"])
        clean_margin = float(clean["choice_margin"])
        selected = trap_margin >= threshold and clean_margin <= -threshold
        decisions.append(
            {
                "pair_id": pair_id,
                "family": conditions["trap"].get("family", ""),
                "semantic_id": conditions["trap"].get("semantic_id", ""),
                "selected": selected,
                "reason": "strict_crossing" if selected else "failed_strict_crossing",
                "threshold": threshold,
                "trap_margin": trap_margin,
                "clean_margin": clean_margin,
                "contrast": trap_margin - clean_margin,
                "trap_preference": trap.get("preferred_answer"),
                "clean_preference": clean.get("preferred_answer"),
            }
        )
    return decisions


def selected_dataset(
    source: dict[str, Any],
    decisions: list[dict[str, Any]],
    *,
    dataset_id: str,
) -> dict[str, Any]:
    selected = {row["pair_id"]: row for row in decisions if row["selected"]}
    prefix = re.sub(r"[^a-z0-9]+", "_", dataset_id.casefold()).strip("_")
    cases: list[dict[str, Any]] = []
    for case in source["cases"]:
        evidence = selected.get(str(case["pair_id"]))
        if evidence is None:
            continue
        source_case_id = str(case["case_id"])
        source_pair_id = str(case["pair_id"])
        cases.append(
            {
                **case,
                "case_id": f"{prefix}__{source_case_id}",
                "pair_id": f"{prefix}__{source_pair_id}",
                "source_case_id": source_case_id,
                "source_pair_id": source_pair_id,
                "screening_status": "qwen_2b_strict_matched_pair",
                "choice_margin_evidence": {
                    "threshold": evidence["threshold"],
                    "trap_margin": evidence["trap_margin"],
                    "clean_margin": evidence["clean_margin"],
                    "contrast": evidence["contrast"],
                },
            }
        )
    family_counts: dict[str, int] = defaultdict(int)
    for case in cases:
        family_counts[str(case["family"])] += 1
    return {
        **{key: value for key, value in source.items() if key != "cases"},
        "dataset_id": dataset_id,
        "title": "Qwen3.5-2B behavior-valid synthetic matched pairs",
        "description": (
            "Frontier-proposed trap/clean pairs retained only when Qwen3.5-2B "
            "strictly prefers the lure on trap and the correct answer on clean."
        ),
        "screening_status": "qwen_2b_strict_matched_pair",
        "selection_note": "Development-selected; requires sealed confirmation variants.",
        "n_pairs": len(selected),
        "n_cases": len(cases),
        "family_counts": dict(sorted(family_counts.items())),
        "cases": cases,
    }


def markdown_report(decisions: list[dict[str, Any]]) -> str:
    selected = [row for row in decisions if row["selected"]]
    complete = [row for row in decisions if "trap_margin" in row]
    lines = [
        "# Qwen synthetic matched-pair screen",
        "",
        f"- candidates: {len(decisions)} pairs",
        f"- complete scores: {len(complete)} pairs",
        f"- strict crossings: {len(selected)} pairs",
        f"- independent families retained: {len({row['family'] for row in selected})}",
        "",
        "| family | variant | trap margin | clean margin | contrast | selected |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for row in sorted(
        complete,
        key=lambda item: (not item["selected"], -float(item["contrast"])),
    ):
        lines.append(
            f"| {row['family']} | {row['semantic_id']} | {row['trap_margin']:+.3f} | "
            f"{row['clean_margin']:+.3f} | {row['contrast']:+.3f} | "
            f"{'yes' if row['selected'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "> Positive margin means lure preference; negative margin means correct preference.",
            "> This is a development screen, not a confirmatory benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--margins", required=True, type=Path)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.threshold <= 0:
        parser.error("--threshold must be positive")

    source = read_json(args.dataset)
    margins = read_json(args.margins)
    decisions = pair_decisions(source, margins, threshold=args.threshold)
    output = selected_dataset(source, decisions, dataset_id=args.dataset_id)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "pair_decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.report_dir / "screen.md").write_text(markdown_report(decisions), encoding="utf-8")
    print(
        f"selected={output['n_pairs']}/{len(decisions)} pairs across "
        f"{len(output['family_counts'])} families"
    )
    print(f"dataset={args.output}")
    print(f"report={args.report_dir / 'screen.md'}")


if __name__ == "__main__":
    main()
