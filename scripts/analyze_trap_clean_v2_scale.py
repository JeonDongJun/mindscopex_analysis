"""Summarize the GPT-6/Opus 5.5 trap-clean candidate screen by Qwen size."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "trap_clean_structural_expansion_dev_v2"
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / f"{DATASET_ID}.json"
HOSTED = ROOT / "results" / "trap_clean_structural_v2_qwen_hosted_20261004.json"
OUTPUT_JSON = ROOT / "results" / "trap_clean_structural_v2_scale_summary.json"
OUTPUT_MD = ROOT / "results" / "trap_clean_structural_v2_scale_summary.md"


def _valid(row: dict[str, Any]) -> bool:
    return (
        "error" not in row
        and row.get("final_answer_format_ok") is True
        and row.get("reasoning_detected") is False
    )


def _count(rows: list[dict[str, Any]], label: str) -> int:
    return sum(_valid(row) and row.get("answer_label") == label for row in rows)


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    pair_cases: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for case in dataset["cases"]:
        pair_cases[case["pair_id"]][case["condition"]] = case
    run_files = sorted(
        (ROOT / "results" / "runs").glob(
            "*_trap_clean_structural_v2_qwen_*_20261004/artifacts/responses.json"
        )
    )
    if len(run_files) != 3:
        raise ValueError(f"expected 3 local run files, found {len(run_files)}: {run_files}")
    all_rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for path in run_files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        all_rows.extend(rows)
        for row in rows:
            sources[row["model_id"]] = "local G4"
    hosted_rows = json.loads(HOSTED.read_text(encoding="utf-8"))["rows"]
    all_rows.extend(hosted_rows)
    for row in hosted_rows:
        sources[row["model_id"]] = "hosted OpenRouter"

    by_model_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        by_model_case[(row["model_id"], row["case_id"])].append(row)
    sizes = ("0.8b", "2b", "4b", "9b", "27b", "35b-a3b", "122b-a10b", "397b-a17b")

    def _size_index(model: str) -> int:
        suffix = model.casefold().removeprefix("qwen/qwen3.5-")
        return sizes.index(suffix)

    models = sorted(sources, key=_size_index)
    model_results: list[dict[str, Any]] = []
    pair_matrix: list[dict[str, Any]] = []
    for model in models:
        model_rows = [row for row in all_rows if row["model_id"] == model]
        strict_pairs: list[str] = []
        exploratory_pairs: list[str] = []
        for pair_id, conditions in pair_cases.items():
            trap = by_model_case[(model, conditions["trap"]["case_id"])]
            clean = by_model_case[(model, conditions["clean"]["case_id"])]
            if len(trap) != 4 or len(clean) != 4:
                raise ValueError(f"{model} {pair_id}: expected 4 repeats per condition")
            trap_lure = _count(trap, "lure")
            clean_correct = _count(clean, "correct")
            all_valid = sum(_valid(row) for row in trap + clean) == 8
            if all_valid and trap_lure >= 3 and clean_correct >= 3:
                strict_pairs.append(pair_id)
            if all_valid and trap_lure >= 2 and clean_correct >= 2:
                exploratory_pairs.append(pair_id)
            pair_matrix.append(
                {
                    "model_id": model,
                    "pair_id": pair_id,
                    "family": conditions["trap"]["family"],
                    "trap_lure": trap_lure,
                    "trap_correct": _count(trap, "correct"),
                    "clean_correct": clean_correct,
                    "clean_lure": _count(clean, "lure"),
                    "valid_repeats": sum(_valid(row) for row in trap + clean),
                    "strict": pair_id in strict_pairs,
                }
            )
        counts = Counter(row.get("answer_label", "error") for row in model_rows)
        model_results.append(
            {
                "model_id": model,
                "source": sources[model],
                "n_responses": len(model_rows),
                "labels": dict(counts),
                "invalid_format": sum(
                    row.get("final_answer_format_ok") is False for row in model_rows
                ),
                "reasoning_detected": sum(
                    row.get("reasoning_detected") is True for row in model_rows
                ),
                "strict_pairs": strict_pairs,
                "exploratory_pairs": exploratory_pairs,
            }
        )
    summary = {
        "dataset_id": DATASET_ID,
        "n_pairs": len(pair_cases),
        "n_cases": len(dataset["cases"]),
        "n_repeats_per_case": 4,
        "strict_rule": "all 8 pair responses valid, trap lure >=3/4, clean correct >=3/4",
        "exploratory_rule": "all 8 pair responses valid, trap lure >=2/4, clean correct >=2/4",
        "hosted_caveat": (
            "OpenRouter is not the local Qwen chat-template protocol; 397B provider "
            "sometimes emitted reasoning despite effort=none and exceeded max_tokens=64. "
            "Those responses are excluded from valid-response pair screening."
        ),
        "models": model_results,
        "pair_matrix": pair_matrix,
        "local_run_files": [str(path.relative_to(ROOT)) for path in run_files],
        "hosted_file": str(HOSTED.relative_to(ROOT)),
    }
    OUTPUT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Qwen3.5 size sweep: GPT-6/Opus 5.5 trap-clean candidates",
        "",
        f"Dataset: `{DATASET_ID}`; {len(pair_cases)} pairs / "
        f"{len(dataset['cases'])} cases; 4 repeats each.",
        "",
        "Strict pair: all 8 responses format-valid and no observed reasoning; "
        "trap lure ≥3/4 and clean correct ≥3/4.",
        "",
        "| model | source | correct/72 | lure/72 | other/72 | both/72 | format bad | "
        "reasoning observed | strict pairs | exploratory pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in model_results:
        labels = result["labels"]
        lines.append(
            f"| {result['model_id']} | {result['source']} | "
            f"{labels.get('correct', 0)} | {labels.get('lure', 0)} | "
            f"{labels.get('other', 0)} | {labels.get('both', 0)} | "
            f"{result['invalid_format']} | "
            f"{result['reasoning_detected']} | {len(result['strict_pairs'])} | "
            f"{len(result['exploratory_pairs'])} |"
        )
    lines.extend(["", "## Strict pairs by model", ""])
    for result in model_results:
        lines.append(
            f"- {result['model_id']}: "
            + (", ".join(result["strict_pairs"]) or "none")
        )
    lines.extend(["", "## Protocol caveat", "", summary["hosted_caveat"], ""])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUTPUT_JSON}\n{OUTPUT_MD}")


if __name__ == "__main__":
    main()
