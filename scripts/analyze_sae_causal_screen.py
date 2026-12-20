"""Report frozen-candidate confirmation separately from outcome-selected discovery."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(run):
    artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
    summary = read(artifacts / "summary.json")
    records = read(artifacts / "responses.json")
    baselines = read(artifacts / "baselines.json")
    selected = read(artifacts / "selected_features.json")
    config = read(artifacts / "config_snapshot.json")
    discovery_seeds = set(config["generation"]["discovery_seeds"])
    confirmation_seeds = set(config["generation"]["confirmation_seeds"])
    assert not discovery_seeds & confirmation_seeds
    assert summary["n_interventions"] == len(records)
    assert summary["n_selected"] == len(selected)
    assert all(r["seed"] in confirmation_seeds for r in records if r["phase"] == "confirmation")
    assert all(r["seed"] in discovery_seeds for r in records if r["phase"] == "discovery")
    baseline_by_key = {(r["case_id"], r["seed"]): r for r in baselines}
    for r in records:
        base = baseline_by_key[r["case_id"], r["seed"]]
        assert r["baseline_raw_text"] == base["raw_text"]
        assert r["baseline_label"] == base["answer_label"]
        assert r["prefill_patch_count"] == 1
    identity = [r for r in records if r["phase"] == "identity"]
    assert all(r["raw_text"] == r["baseline_raw_text"] for r in identity)
    groups = summary["groups"]
    comparison = []
    for candidate in selected:
        chosen = [
            r
            for r in groups
            if r["phase"] == "confirmation"
            and all(r[k] == candidate[k] for k in ("source_case", "site", "feature_id"))
        ]
        for case_id in dict.fromkeys(r["case_id"] for r in chosen):
            arms = {r["arm"]: r for r in chosen if r["case_id"] == case_id}
            full = arms["remove_full"]
            randoms = [r for arm, r in arms.items() if arm.startswith("random_")]
            comparison.append(
                {
                    "layer": summary["layer"],
                    "site": candidate["site"],
                    "feature_id": candidate["feature_id"],
                    "discovery_role": candidate["role"],
                    "source_case": candidate["source_case"],
                    "case_id": case_id,
                    "condition": full["condition"],
                    "is_source": case_id == candidate["source_case"],
                    "n": full["n"],
                    "baseline_correct": full["baseline_correct"],
                    "remove_half_correct": arms["remove_half"]["correct"],
                    "remove_full_correct": full["correct"],
                    "add_source_correct": arms["add_source"]["correct"],
                    "random_correct_min": min(r["correct"] for r in randoms),
                    "random_correct_max": max(r["correct"] for r in randoms),
                    "remove_lure_to_correct": full["lure_to_correct"],
                    "remove_correct_to_wrong": full["correct_to_wrong"],
                    "activation": full["activation"],
                    "remove_edit_l2": full["edit_l2"],
                    "run": str(run),
                }
            )
    inventory = {
        "run": str(run),
        **{k: v for k, v in summary.items() if k != "groups"},
        "phase_counts": dict(Counter(r["phase"] for r in records)),
        "format_errors_by_phase": dict(
            Counter(r["phase"] for r in records if not r["strict_numeric_output"])
        ),
        "truncations": sum(r["hit_max_tokens"] for r in records),
        "reasoning_output_rows": sum(bool(r["reasoning_tokens"]) for r in records),
        "generation_seconds_note": "Excludes duplicate capture-only forward passes; "
        "use elapsed_seconds for full job time.",
        "confirmation_baselines": [r for r in baselines if r["seed"] in confirmation_seeds],
    }
    return inventory, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    runs, cases = [], []
    for run in args.runs:
        inventory, comparisons = summarize_run(run)
        runs.append(inventory)
        cases.extend(comparisons)
        print(
            "LAYER",
            inventory["layer"],
            "scan",
            inventory["n_scan_features"],
            "selected",
            inventory["n_selected"],
            "phases",
            inventory["phase_counts"],
            "seconds",
            round(inventory["elapsed_seconds"]),
        )
        for r in comparisons:
            if (
                r["is_source"]
                or r["remove_full_correct"] != r["baseline_correct"]
                or r["add_source_correct"] != r["baseline_correct"]
            ):
                print(json.dumps(r, ensure_ascii=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps({"runs": runs, "cases": cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "confirmation.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]) if cases else [])
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    main()
