"""Verify and summarize the recovered answer-only experiment rows."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/jobs"))

from ct_or_clear_v03_qwen_native_20261115 import grade  # noqa: E402
from qwen9b_answer_only_grammar import accepts  # noqa: E402

COHORT = ROOT / "experiments/assets/qwen9b_tsp_thinking_20261122/cohort.json"


def verify_rows(rows, cases):
    keys = {row["key"] for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate result keys")
    for row in rows:
        spec = cases[row["case_id"]]["answer_spec"]
        text = row["response"]
        if len(row["final_ids"]) > 64:
            raise ValueError("An answer exceeded the token cap")
        if row["terminated"] and not accepts(spec["kind"], text):
            raise ValueError("Completed output could not have passed the constrained grammar")
        if grade(spec, text, not row["terminated"]) != row["grade"]:
            raise ValueError("Regrading did not reproduce the recorded result")


def report(path):
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for w in cohort["worlds"] for c in w["roles"].values()}
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Bad archive CRC")

        def get(name, default):
            full = f"run/{name}"
            if full not in archive.namelist():
                return default
            data = archive.read(full)
            if full.endswith(".jsonl"):
                # A live snapshot can catch the writer part way through one final row.
                return [json.loads(line) for line in data.split(b"\n")[:-1] if line]
            return json.loads(data)

        baseline, raw, validation, transfer = (
            get(f"{name}.jsonl", []) for name in ("baseline", "raw", "validation", "transfer")
        )
        for rows in (baseline, raw, validation, transfer):
            verify_rows(rows, cases)
        audit = {
            name: get(f"{name}.json", {})
            for name in ("qa", "raw_summary", "fixed_policy", "transfer_summary", "final")
        }

    base = {r["key"]: r for r in baseline}
    retained = sum(
        base.get(f"{w['world_id']}/trap", {}).get("outcome") == "lure"
        and base.get(f"{w['world_id']}/control", {}).get("outcome") == "correct"
        for w in cohort["worlds"]
    )
    summary = {}
    for name in ("on", "random"):
        rows = [r for r in raw if r["condition"] == name]
        changes = [r["margin_delta"] for r in rows]
        summary[name] = {
            "observations": len(rows),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "unique_correct_worlds": len(
                {r["world_id"] for r in rows if r["outcome"] == "correct"}
            ),
            "margin_positive": sum(x > 0 for x in changes),
            "median_margin_delta": statistics.median(changes) if changes else None,
        }
    return {
        "behavior_rows": len(baseline),
        "behavior_identical_native_ids": sum(
            r["final_ids"] == cases[r["case_id"]]["reference_off"]["generated_ids"]
            for r in baseline
        ),
        "raw_rows": len(raw),
        "raw_completed": sum(r["terminated"] for r in raw),
        "validation_rows": len(validation),
        "transfer_rows": len(transfer),
        "grammar_tsp": retained,
        "baseline_transitions": dict(
            Counter(f"{r['role']}/{r['native_outcome']}/{r['outcome']}" for r in baseline)
        ),
        "raw_interventions": summary,
        **audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    content = json.dumps(report(args.snapshot), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(content, encoding="utf-8")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
