"""Audit and summarize a complete or in-progress TSP50 snapshot."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "experiments/assets/qwen9b_tsp_thinking_20261122/cohort.json"


def counts(rows, field):
    return dict(sorted(Counter(row[field] for row in rows).items()))


def archive_rows(snapshot, name):
    if name not in snapshot.namelist():
        return []
    lines = snapshot.read(name).split(b"\n")
    rows = [json.loads(line) for line in lines[:-1] if line.strip()]
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate keys in {name}")
    return rows


def report(snapshot_path, cohort_path):
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    worlds = {world["world_id"]: world for world in cohort["worlds"]}
    with zipfile.ZipFile(snapshot_path) as archive:
        baseline = archive_rows(archive, "run/baseline.jsonl")
        raw = archive_rows(archive, "run/raw.jsonl")
        sae = archive_rows(archive, "run/sae_transfer.jsonl")
        same = archive_rows(archive, "run/sae_same_case.jsonl")
        raw_summary = (
            json.loads(archive.read("run/raw_summary.json"))
            if "run/raw_summary.json" in archive.namelist()
            else {}
        )
        sae_summary = (
            json.loads(archive.read("run/sae_summary.json"))
            if "run/sae_summary.json" in archive.namelist()
            else {}
        )

    arms, keyed = {}, {}
    for row in baseline:
        world_id, role, mode = row["key"].split("/")
        if role not in ("control", "trap") or mode not in ("off", "on"):
            raise ValueError("Unexpected behavioral condition")
        case = worlds[world_id]["roles"][role]
        if row["case_id"] != case["case_id"]:
            raise ValueError("Baseline source case mismatch")
        if mode == "off":
            ref = case["reference_off"]["generated_ids"]
            if row["baseline_ids_match"] != (row["final_ids"] == ref):
                raise ValueError("OFF token match flag is inconsistent")
        if mode == "on":
            n = row["reasoning_generated_tokens"]
            if n != len(row["reasoning_generated_ids"]) or n > 2048:
                raise ValueError("ON reasoning exceeds the frozen token contract")
            if row["close_origin"] == "budget_forced":
                if n != 2048 or row["outcome"] != "reasoning_budget_exhausted":
                    raise ValueError("Forced close appears outside its frozen reporting scope")
                if not row["injected_ids"]:
                    raise ValueError("Forced close has no inserted token IDs")
        if len(row["final_ids"]) > 64:
            raise ValueError("Final answer exceeds the frozen token contract")
        arms.setdefault(f"{role}/{mode}", []).append(row)
        keyed[world_id, role, mode] = row

    recovery_ids = []
    for world_id in worlds:
        c = keyed.get((world_id, "control", "off"), {})
        t = keyed.get((world_id, "trap", "off"), {})
        on = keyed.get((world_id, "trap", "on"), {})
        if (
            c.get("baseline_ids_match")
            and t.get("baseline_ids_match")
            and c["outcome"] == "correct"
            and t["outcome"] == "lure"
            and on.get("outcome") == "correct"
        ):
            recovery_ids.append(world_id)
    on_rows = [r for arm, rows in arms.items() if arm.endswith("/on") for r in rows]
    times = [r["elapsed_seconds"] for r in on_rows]
    intervention = {}
    for row in sae:
        if row["split"] == "train" or row["split"] != worlds[row["world_id"]]["split"]:
            raise ValueError("SAE transfer row violates the frozen split")
        original = worlds[row["world_id"]]["roles"][row["role"]]["reference_off"]
        if row["old_outcome"] != original["grade"]["outcome"]:
            raise ValueError("SAE source grade mismatch")
        if row["condition"] == "identity" and row["final_ids"] != original["generated_ids"]:
            raise ValueError("Identity changed the original tokens")
        k = f"{row['split']}/{row['condition']}/{row['role']}"
        stats = intervention.setdefault(k, Counter())
        stats["observed"] += 1
        stats["reference_correct"] += row["old_outcome"] == "correct"
        stats["reference_correct_lost"] += (
            row["old_outcome"] == "correct" and row["outcome"] != "correct"
        )
        stats["reference_lure"] += row["old_outcome"] == "lure"
        stats["lure_correct"] += row["old_outcome"] == "lure" and row["outcome"] == "correct"
        stats["lure_correct_final_only"] += (
            row["old_outcome"] == "lure" and row["outcome"] == "correct" and row["final_only"]
        )

    return {
        "behavior_rows": len(baseline),
        "behavior_complete": len(baseline) == 200,
        "arm_outcomes": {arm: counts(rows, "outcome") for arm, rows in sorted(arms.items())},
        "on_close_origin": counts(on_rows, "close_origin"),
        "forced_close_secondary": counts(
            [r for r in on_rows if r["close_origin"] == "budget_forced"], "secondary_outcome"
        ),
        "off_original_ids_match": sum(
            r["baseline_ids_match"]
            for arm, rows in arms.items()
            if arm.endswith("/off")
            for r in rows
        ),
        "recovery": len(recovery_ids),
        "recovery_by_split": counts([worlds[i] for i in recovery_ids], "split"),
        "recovery_by_family": counts([worlds[i] for i in recovery_ids], "family"),
        "thinking_tokens": sum(r["reasoning_generated_tokens"] for r in on_rows),
        "on_generation_seconds": sum(times),
        "on_median_seconds": statistics.median(times) if times else None,
        "raw_rows": len(raw),
        "raw_summary": raw_summary,
        "sae_same_case_rows": len(same),
        "sae_transfer_rows": len(sae),
        "sae_summary_status": sae_summary.get("status"),
        "sae_effects": intervention,
    }


def publish(snapshot, out):
    result = json.dumps(report(snapshot, COHORT), ensure_ascii=False, indent=2) + "\n"
    if out:
        temp = out.with_suffix(".tmp")
        temp.write_text(result, encoding="utf-8")
        temp.replace(out)
    else:
        print(result, end="")


def watch(snapshot, out):
    last = None
    deadline = time.monotonic() + 4 * 3600 + 300
    cleanup = snapshot.parent / "cleanup.json"
    while time.monotonic() < deadline:
        done = cleanup.exists()
        try:
            if snapshot.exists() and (revision := snapshot.stat().st_mtime_ns) != last:
                publish(snapshot, out)
                last = revision
        except (OSError, zipfile.BadZipFile):
            if done:
                raise
        if done:
            return
        time.sleep(20)
    raise TimeoutError("No controller cleanup record within the reporting window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        if args.out is None:
            parser.error("--watch requires --out")
        watch(args.snapshot, args.out)
    else:
        publish(args.snapshot, args.out)


if __name__ == "__main__":
    main()
