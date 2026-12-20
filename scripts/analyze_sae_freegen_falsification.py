"""Summarize completed development scans without treating seeds as new items."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    strict_numeric_label,
    strict_numeric_output,
    summarize,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(run):
    artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
    summary = read(artifacts / "summary.json")
    candidates = read(artifacts / "candidates.json")
    baselines = read(artifacts / "baselines.json")
    responses = read(artifacts / "responses.json")
    mismatches = 0
    for row in [*baselines, *responses]:
        label = strict_numeric_label(row["raw_text"], row["correct_answer"], row["lure_answer"])
        mismatches += label != row["answer_label"]
        row["answer_label"] = label
        row["strict_numeric_output"] = strict_numeric_output(row["raw_text"])
        if "baseline_raw_text" in row:
            row["baseline_label"] = strict_numeric_label(
                row["baseline_raw_text"], row["correct_answer"], row["lure_answer"]
            )
    groups = summarize(responses)
    summary["groups"] = groups
    summary["strict_rescoring_label_changes"] = mismatches
    summary["archived_strict_numeric_errors"] = summary["strict_numeric_errors"]
    summary["strict_numeric_errors"] = sum(not r["strict_numeric_output"] for r in responses)
    output = []
    for candidate in candidates:
        selected = [
            r
            for r in groups
            if r["source_pair"] == candidate["source_pair"]
            and r["feature_id"] == candidate["feature_id"]
        ]

        def get(condition, role, arm):
            return [
                r
                for r in selected
                if r["condition"] == condition and r["target_role"] == role and r["arm"] == arm
            ]

        own = get("trap", "discovery_pair", "remove_full")[0]
        half = get("trap", "discovery_pair", "remove_half")[0]
        other = get("trap", "cross_family_development", "remove_full")[0]
        clean = get("clean", "discovery_pair", "remove_full")[0]
        addition = get("clean", "discovery_pair", "add_source")[0]
        random = [
            r for r in selected if r["case_id"] == own["case_id"] and r["arm"].startswith("random_")
        ]
        controls = get("numeric_control", "numeric_control", "remove_full")
        output.append(
            {
                "layer": summary["layer_zero_based"],
                "source_family": candidate["source_family"],
                "feature_id": candidate["feature_id"],
                "source_pair": candidate["source_pair"],
                "n_repeats": own["n"],
                "baseline_correct": own["baseline_correct"],
                "baseline_lure": own["baseline_lure"],
                "remove_half_correct": half["correct"],
                "remove_full_correct": own["correct"],
                "lure_to_correct": own["lure_to_correct"],
                "random_correct_min": min(r["correct"] for r in random),
                "random_correct_max": max(r["correct"] for r in random),
                "clean_baseline_correct": clean["baseline_correct"],
                "clean_remove_correct": clean["correct"],
                "clean_add_correct": addition["correct"],
                "clean_add_correct_to_wrong": addition["correct_to_wrong"],
                "other_trap_baseline_correct": other["baseline_correct"],
                "other_trap_remove_correct": other["correct"],
                "other_trap_activation": other["feature_activation"],
                "numeric_n": sum(r["n"] for r in controls),
                "numeric_baseline_correct": sum(r["baseline_correct"] for r in controls),
                "numeric_remove_correct": sum(r["correct"] for r in controls),
                "numeric_correct_to_wrong": sum(r["correct_to_wrong"] for r in controls),
                "numeric_active_cases": sum(r["feature_activation"] != 0 for r in controls),
                "source_trap_activation": candidate["trap_activation"],
                "source_clean_activation": candidate["clean_activation"],
                "numeric_errors": sum(r["strict_numeric_errors"] for r in selected),
                "run": str(run),
            }
        )
    return summary, baselines, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    runs = []
    for run in args.runs:
        summary, baselines, feature_rows = summarize_run(run)
        rows.extend(feature_rows)
        runs.append({k: v for k, v in summary.items() if k != "groups"})
        print(
            "LAYER",
            summary["layer_zero_based"],
            "seconds",
            summary["elapsed_seconds"],
            "identity",
            summary["identity_mismatches"],
            "format",
            summary["strict_numeric_errors"],
        )
        for case_id in dict.fromkeys(r["case_id"] for r in baselines):
            chosen = [r for r in baselines if r["case_id"] == case_id]
            print(case_id, [(r["seed"], r["answer"], r["answer_label"]) for r in chosen])
    (args.output_dir / "comparison.json").write_text(
        json.dumps({"runs": runs, "features": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "feature_comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
