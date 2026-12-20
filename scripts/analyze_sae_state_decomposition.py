"""Compare whole-state, SAE-only, and error-only interventions on actual answers."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def output_audit(records):
    return {
        "parsed_reasoning_token_rows": sum(bool(r["reasoning_tokens"]) for r in records),
        "raw_think_tag_rows": sum(
            "<think>" in r["raw_text"] or "</think>" in r["raw_text"] for r in records
        ),
        "non_numeric_untagged_rows": sum(
            not r["strict_numeric_output"]
            and "<think>" not in r["raw_text"]
            and "</think>" not in r["raw_text"]
            for r in records
        ),
        "reasoning_metric_note": "Parsed token count alone does not rule out untagged reasoning. "
        "Inspect all nonnumeric raw outputs; empty responses are not reasoning either.",
    }


def summarize_run(run):
    artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
    summary = read(artifacts / "summary.json")
    records = read(artifacts / "responses.json")
    baselines = read(artifacts / "baselines.json")
    baseline_by_key = {(r["case_id"], r["seed"]): r for r in baselines}
    assert len(records) == summary["n_interventions"]
    for row in records:
        base = baseline_by_key[(row["case_id"], row["seed"])]
        assert row["prefill_patch_count"] == 1
        assert row["baseline_raw_text"] == base["raw_text"]
        assert row["baseline_label"] == base["answer_label"]
        if row["source_case"] == "identity":
            assert row["raw_text"] == base["raw_text"]
    groups = summary["groups"]
    comparison = []
    for source in dict.fromkeys(r["source_case"] for r in groups if r["source_case"] != "identity"):
        own = [r for r in groups if r["source_case"] == source]
        for case_id in dict.fromkeys(r["case_id"] for r in own):
            arms = {r["arm"]: r for r in own if r["case_id"] == case_id}
            components = summary.get("components", ["full", "sae", "error"])
            full = arms[components[0] + "_full"]
            row = {
                "layer": summary["layer"],
                "source_case": source,
                "case_id": case_id,
                "is_source": case_id == source,
                "condition": full["condition"],
                "n": full["n"],
                "baseline_correct": full["baseline_correct"],
            }
            for component in components:
                randoms = [r for arm, r in arms.items() if arm.startswith(component + "_random_")]
                row.update(
                    {
                        component + "_half_correct": arms[component + "_half"]["correct"],
                        component + "_full_correct": arms[component + "_full"]["correct"],
                        component + "_random_min": min(r["correct"] for r in randoms),
                        component + "_random_max": max(r["correct"] for r in randoms),
                        component + "_edit_l2": arms[component + "_full"]["edit_l2"],
                    }
                )
            row["run"] = str(run)
            comparison.append(row)
    inventory = {
        **{k: v for k, v in summary.items() if k != "groups"},
        "run": str(run),
        "norms": read(artifacts / "decomposition_norms.json"),
        "identity_n": sum(r["source_case"] == "identity" for r in records),
        **output_audit(records),
        "baselines": baselines,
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
            "responses",
            inventory["n_interventions"],
            "seconds",
            round(inventory["elapsed_seconds"]),
            "format",
            inventory["strict_numeric_errors"],
        )
        for row in comparisons:
            if row["is_source"]:
                print(json.dumps(row, ensure_ascii=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps({"runs": runs, "cases": cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]) if cases else [])
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    main()
