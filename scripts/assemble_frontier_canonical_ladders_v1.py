"""Freeze validated frontier canonical candidates with their observed evidence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "results" / "frontier_canonical_ladders_targeted_20260917"
SOURCE = (
    ROOT
    / "src"
    / "mindscopex_analysis"
    / "data"
    / "frontier_canonical_ladders_targeted_v1.json"
)
OUTPUT = (
    ROOT
    / "src"
    / "mindscopex_analysis"
    / "data"
    / "frontier_canonical_ladders_validated_v1.json"
)

SELECTED = {
    "frontier_synth_months_openai_gpt_5_6_sol_date_picker_february_29_02": {
        "analysis_role": "primary_matched_control",
        "target_model": "openai/gpt-5.6-sol",
        "status": "direct_trap_clean_validated_reasoning_partial",
    },
    "frontier_synth_widgets_openai_gpt_5_6_sol_per_machine_log_entries_03": {
        "analysis_role": "primary_reasoning_gap",
        "target_model": "google/gemini-3-flash-preview",
        "status": "direct_lure_and_reasoning_recovery_validated",
    },
    "frontier_synth_widgets_openai_gpt_5_6_sol_separate_five_widget_orders_04": {
        "analysis_role": "exploratory_reasoning_gap",
        "target_model": "google/gemini-3-flash-preview",
        "status": "direct_lure_validated_reasoning_partial",
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _counts(
    rows: list[dict[str, Any]], *, model: str, case_id: str
) -> dict[str, int]:
    labels = [
        str(row["label"])
        for row in rows
        if row["model"] == model and row["case_id"] == case_id
    ]
    return dict(Counter(labels))


def build() -> dict[str, Any]:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    direct = _read_jsonl(RUN_ROOT / "direct_confirmation" / "responses.jsonl")
    reasoning = _read_jsonl(RUN_ROOT / "reasoning_confirmation" / "responses.jsonl")
    months_clean = _read_jsonl(
        RUN_ROOT / "months_clean_confirmation" / "responses.jsonl"
    )
    clean_smoke = _read_jsonl(RUN_ROOT / "clean_stage1" / "responses.jsonl")

    cases: list[dict[str, Any]] = []
    pair_evidence: dict[str, Any] = {}
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for row in source["cases"]:
        by_pair.setdefault(str(row["pair_id"]), []).append(row)
    for pair_id, spec in SELECTED.items():
        pair = by_pair[pair_id]
        trap = next(row for row in pair if row["condition"] == "trap")
        clean = next(row for row in pair if row["condition"] == "clean")
        target = spec["target_model"]
        clean_rows = months_clean if "months" in pair_id else clean_smoke
        evidence = {
            **spec,
            "direct_trap": _counts(direct, model=target, case_id=trap["case_id"]),
            "high_reasoning_trap": _counts(
                reasoning, model=target, case_id=trap["case_id"]
            ),
            "direct_clean": _counts(
                clean_rows, model=target, case_id=clean["case_id"]
            ),
        }
        pair_evidence[pair_id] = evidence
        for row in pair:
            validated_pair_id = pair_id.replace(
                "frontier_synth_", "frontier_validated_", 1
            )
            cases.append(
                {
                    **row,
                    "source_case_id": row["case_id"],
                    "case_id": row["case_id"].replace(
                        "frontier_synth_", "frontier_validated_", 1
                    ),
                    "pair_id": validated_pair_id,
                    "analysis_role": spec["analysis_role"],
                    "screening_status": spec["status"],
                    "target_model": target,
                    "validation_evidence": evidence,
                }
            )

    months_id = next(pair for pair in SELECTED if "months" in pair)
    widget_primary = next(
        pair for pair in SELECTED if "per_machine_log_entries" in pair
    )
    assert pair_evidence[months_id]["direct_trap"] == {"lure": 4}
    assert pair_evidence[months_id]["direct_clean"] == {"correct": 4}
    assert pair_evidence[widget_primary]["direct_trap"] == {"lure": 4}
    assert pair_evidence[widget_primary]["high_reasoning_trap"] == {"correct": 2}

    payload = {
        "dataset_id": "frontier_canonical_ladders_validated_v1",
        "schema_version": 1,
        "title": "Model-specific frontier canonical traps — validated development v1",
        "description": (
            "Frontier-generated development items with repeated direct-answer screening. "
            "Model-specific evidence is attached per pair; this is not a held-out benchmark."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {"authors": "MindScopeX project", "year": 2026},
        "selection_warning": (
            "Selected on the reported target-model behavior. Use newly sealed variants for "
            "confirmatory claims."
        ),
        "independence_unit": "family",
        "n_pairs": len(SELECTED),
        "n_cases": len(cases),
        "family_counts": dict(Counter(row["family"] for row in cases)),
        "conditions": ["trap", "clean"],
        "pair_evidence": pair_evidence,
        "cases": cases,
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = build()
    print(f"Wrote {OUTPUT} with {result['n_pairs']} validated development pairs")
