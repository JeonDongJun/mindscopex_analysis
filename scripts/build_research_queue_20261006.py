"""Build a new, finite October 6 causal-feature queue without modifying older runs."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan

PAGE_ID = "3f00df78-43fe-8137-a20b-c01e930af603"


def behavior_job(size: str, chunk: int, kind: str = "initial") -> dict:
    base = f"research_20261006_behavior_{size}_common_chunk{chunk:02d}"
    suffix = {
        "initial": "budget2048",
        "retry": "budget8192_retry",
        "confirmation": "sampling_confirmation",
    }[kind]
    name = base + "_" + suffix
    large = size in {"27b", "35b_a3b"}
    timeout = 10800 if large else 7200
    if kind == "confirmation":
        timeout = 21600 if large else 14400
    job = {
        "id": name,
        "config": f"experiments/configs/{name}.toml",
        "timeout_seconds": timeout,
        "max_attempts": 1,
        "collection_timeout_seconds": 600,
        "max_collection_attempts": 3,
        "min_remaining_seconds": (7200 if large else 3600)
        if kind == "confirmation"
        else (2700 if large else 1200),
        "evaluation_role": "development",
        "study_question": (
            "Same DEV trap/clean pairs: OFF64 versus ON2048, with separate length-limit counts."
            if kind == "initial"
            else (
                "Retry only exact truncated ON attempts with 8192 tokens; "
                "do not repeat completed attempts."
            )
            if kind == "retry"
            else (
                "Freeze DEV pairs with OFF lure and clean success; "
                "16 new seeds measure sampling stability, not new-family generalization."
            )
        ),
        "analysis": [
            {
                "argv": ["{python}", "scripts/analyze_overnight_run.py", "{run_dir}"],
                "timeout_seconds": 300,
            }
        ],
    }
    if kind != "initial":
        job["when"] = {
            "job": base + "_budget2048",
            "relative_path": "analysis.json",
            "json_key": "signals.reasoning_truncated_cases"
            if kind == "retry"
            else "signals.behavior_lure_candidate_pairs",
            "op": ">",
            "value": 0,
        }
    return job


def build_plan() -> dict:
    source = json.loads(
        (ROOT / "experiments/assets/research_20261006_sae_job_specs.json").read_text(
            encoding="utf-8"
        )
    )
    sae = {job["id"]: copy.deepcopy(job) for job in source["jobs"]}
    for job in sae.values():
        # Cold download/installation and file collection were absent from the old estimate.
        job["timeout_seconds"] = max(7200, job["timeout_seconds"])
        job["collection_timeout_seconds"] = 600
        job["max_collection_attempts"] = 3
        job["min_remaining_seconds"] = max(2400, job.get("min_remaining_seconds", 0))
    order = [
        "l47_group_matrix",
        "l55_group_matrix",
        "l47_group_confirmation",
        "l55_group_confirmation",
        "l47_common_refinement",
        "new_types_l47_discovery",
        "new_types_l55_discovery",
        "new_types_l47_confirmation",
        "new_types_l55_confirmation",
        "l47_familiar_refinement",
        "l47_premise_refinement",
        "l55_top24_refinement",
    ]
    jobs = [sae["research_20261006_" + name] for name in order]
    # One behavior runtime starts immediately alongside the two causal interventions.
    jobs.insert(2, behavior_job("27b", 1))
    jobs.insert(5, behavior_job("9b", 1))
    # A finished, truncated shard can trigger its exact-attempt retry immediately.
    jobs[3:3] = [behavior_job("27b", 1, "retry")]
    for chunk in range(2, 6):
        for size in ("9b", "27b"):
            jobs.extend([behavior_job(size, chunk), behavior_job(size, chunk, "retry")])
    jobs.append(behavior_job("9b", 1, "retry"))
    # Additional sizes are behavior comparisons only, not cross-model SAE transfers.
    for chunk in range(1, 6):
        for size in ("2b", "4b", "0p8b", "35b_a3b"):
            jobs.append(behavior_job(size, chunk))
    for chunk in range(1, 6):
        for size in ("9b", "27b"):
            jobs.append(behavior_job(size, chunk, "confirmation"))
    for chunk in range(1, 6):
        for size in ("2b", "4b", "0p8b", "35b_a3b"):
            jobs.append(behavior_job(size, chunk, "confirmation"))
    return validate_plan(
        {
            "deadline": "2026-10-06T23:00:00+09:00",
            "session_prefix": "research1006",
            "sessions": [f"research1006-{letter}" for letter in "abc"],
            "adopt_sessions": [],
            "cleanup_reserve_seconds": 300,
            "queue_extension_grace_seconds": 90000,
            "checkpoint_interval_seconds": 600,
            "session_retry_seconds": 600,
            "notion_page_id": PAGE_ID,
            "evaluation_role": "development",
            "jobs": jobs,
        },
        ROOT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiments/queues/research_20261006.json"
    )
    args = parser.parse_args()
    plan = build_plan()
    if args.output.exists() and json.loads(args.output.read_text("utf-8")) != plan:
        parser.error(
            "Refusing to overwrite an existing different queue; append through the live protocol"
        )
    atomic_json(args.output, plan)
    print(
        json.dumps(
            {
                "plan": str(args.output),
                "deadline": plan["deadline"],
                "jobs": len(plan["jobs"]),
                "first_jobs": [job["id"] for job in plan["jobs"][:3]],
            }
        )
    )


if __name__ == "__main__":
    main()
