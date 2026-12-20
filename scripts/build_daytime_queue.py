"""Derive the October 5 recovery queue without altering the interrupted queue."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402


def new_job(name: str, question: str, *, timeout: int = 7200) -> dict:
    return {
        "id": name,
        "config": f"experiments/configs/{name}.toml",
        "timeout_seconds": timeout,
        "max_attempts": 2,
        "min_remaining_seconds": 480,
        "study_question": question,
        "analysis": [{
            "argv": ["{python}", "scripts/analyze_overnight_run.py", "{run_dir}"],
            "timeout_seconds": 300,
        }],
    }


def build_plan(original: dict) -> dict:
    plan = copy.deepcopy(original)
    plan.update(
        deadline="2026-10-05T20:00:00+09:00",
        session_prefix="research-1005",
        sessions=[f"research-1005-{letter}" for letter in "abc"],
        adopt_sessions=[],
        queue_extension_grace_seconds=300,
        recovery_source="experiments/queues/overnight_20261004.json",
        recovery_reason="00:10 KST local status-file PermissionError; incomplete runs preserved",
    )
    old_jobs = {job["id"]: job for job in plan["jobs"]}
    new_jobs = {}
    for layer, support in ((55, 2), (47, 2), (63, 2), (55, 1)):
        name = f"daytime_roleext_L{layer}_k16_s{support}_20261005"
        new_jobs[name] = new_job(
            name,
            "Expanded cohort; frozen discovery features tested only on heldout groups; "
            f"L{layer}, minimum {support} discovery groups, eight seeds",
        )
    for layer in (55, 47, 63):
        source = f"daytime_roleext_L{layer}_k16_s2_20261005"
        confirmation = f"daytime_frozen_confirm_L{layer}_20261005"
        new_jobs[confirmation] = new_job(
            confirmation,
            "Freeze discovered IDs and test sixteen new seeds only when heldout "
            "net correct gain includes genuine lure-to-correct transitions",
        )
        new_jobs[confirmation]["when"] = {
            "job": source,
            "relative_path": "analysis.json",
            "json_key": "signals.heldout_trap_lure_rescue_case_arms",
            "op": ">",
            "value": 0,
        }
    for size in ("9b", "27b"):
        source = f"daytime_behavior_{size}_balanced_budget4096_20261005"
        retry = f"daytime_behavior_{size}_balanced_budget8192_retry_20261005"
        new_jobs[source] = new_job(
            source,
            "Group-balanced OFF/ON behavior, including every new role candidate",
            timeout=10800,
        )
        new_jobs[retry] = new_job(retry, "Only truncated ON cases; increased output budget")
        new_jobs[retry]["when"] = {
            "job": source,
            "relative_path": "analysis.json",
            "json_key": "signals.reasoning_truncated_cases",
            "op": ">",
            "value": 0,
        }

    order = [
        "overnight_group_refinement_L55_20261004",
        "daytime_roleext_L55_k16_s2_20261005",
        "daytime_behavior_9b_balanced_budget4096_20261005",
        "daytime_frozen_confirm_L55_20261005",
        "daytime_frozen_confirm_L47_20261005",
        "daytime_frozen_confirm_L63_20261005",
        "daytime_roleext_L47_k16_s2_20261005",
        "daytime_roleext_L63_k16_s2_20261005",
        "daytime_roleext_L55_k16_s1_20261005",
        "daytime_behavior_27b_balanced_budget4096_20261005",
        "daytime_behavior_9b_balanced_budget8192_retry_20261005",
        "daytime_behavior_27b_balanced_budget8192_retry_20261005",
        "overnight_type_L55_k16_s2_r0_20261004",
        "overnight_type_L47_k16_s2_r0_20261004",
        "overnight_type_L63_k16_s2_r0_20261004",
        "overnight_behavior_2b_budget4096_20261004",
        "overnight_behavior_4b_budget4096_20261004",
        "overnight_behavior_0p8b_budget4096_20261004",
        "overnight_behavior_35b_a3b_budget4096_20261004",
    ]
    merged = {**old_jobs, **new_jobs}
    ordered = [merged.pop(name) for name in order]
    # Retain interrupted-queue definitions, but put weaker generic-gain follow-ups
    # after all genuine-lure tests and independent behavior checks.
    preferred = [j for j in merged.values() if not j["id"].startswith("overnight_frozen_confirm_")]
    legacy = [j for j in merged.values() if j["id"].startswith("overnight_frozen_confirm_")]
    plan["jobs"] = ordered + preferred + legacy
    return validate_plan(plan, ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiments/queues/daytime_20261005.json"
    )
    parser.add_argument(
        "--reorder-only", action="store_true",
        help="Apply priority changes only if every existing job definition remains identical.",
    )
    args = parser.parse_args()
    original = json.loads((ROOT / "experiments/queues/overnight_20261004.json").read_text("utf-8"))
    plan = build_plan(original)
    if args.output.exists():
        existing = json.loads(args.output.read_text("utf-8"))
        if existing != plan:
            prior = {j["id"]: j for j in existing["jobs"]}
            desired = {j["id"]: j for j in plan["jobs"]}
            controls = {k: v for k, v in existing.items() if k != "jobs"}
            new_controls = {k: v for k, v in plan.items() if k != "jobs"}
            if not args.reorder_only or prior != desired or controls != new_controls:
                parser.error("existing recovery queue differs; refusing to overwrite live changes")
            atomic_json(args.output, plan)
    else:
        atomic_json(args.output, plan)
    print(json.dumps({
        "plan": str(args.output), "deadline": plan["deadline"],
        "jobs": len(plan["jobs"]), "first_jobs": [j["id"] for j in plan["jobs"][:3]],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
