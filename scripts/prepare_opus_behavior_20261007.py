"""Prepare a separate, finite four-size batch for a frozen Opus candidate asset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_targeted_multimodel_behavior_v2_20261007 import (  # noqa: E402
    build_inputs,
)

QUEUE = Path("experiments/queues/opus_type_behavior_20261007.json")
SNAPSHOT = Path("results/analysis/opus_type_behavior_20261007/state.json")
NATIVE = Path("/home/jdj98/mindscopex_supervision/opus_type_behavior_20261007/state.json")
MODELS = ("2B", "9B", "27B", "35B-A3B")
PREFIX = "opus1007"


def plan_for(jobs, *, deadline):
    if not jobs or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Unique_nonempty_new_jobs_required")
    return {
        "deadline": deadline,
        "session_prefix": PREFIX,
        "sessions": [PREFIX + "-" + x for x in ("a", "b", "c")],
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "checkpoint_interval_seconds": 300,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "evaluation_role": "development",
        "decoding": "greedy",
        "batch_scope": "Opus reviewed candidates; common inputs; no SAE or steering",
        "jobs": jobs,
    }


def candidate_inventory(asset):
    rows = asset.get("cases", [])
    if not rows:
        raise ValueError("Reviewed_nonempty_candidate_asset_required")
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair_id"], []).append(row)
    for own in pairs.values():
        mapping = {row["condition"]: row for row in own}
        if len(own) != 3 or set(mapping) != {"trap", "clean", "counterfactual"}:
            raise ValueError("Each_frozen_pair_requires_trap_clean_counterfactual")
        if mapping["trap"]["correct_answer"] != mapping["clean"]["correct_answer"]:
            raise ValueError("Trap_clean_answer_must_match")
        if mapping["counterfactual"]["correct_answer"] == mapping["trap"]["correct_answer"]:
            raise ValueError("Counterfactual_answer_must_change")
        if len({r["primary_type"] for r in own}) != 1:
            raise ValueError("Pair_type_must_match")
    return {"unique_inputs": len(rows), "paired_scenarios": len(pairs)}


def prepare(asset_path, *, root=ROOT, apply=False, deadline=None):
    root = Path(root).resolve()
    resolved = (root / asset_path).resolve()
    if not resolved.is_relative_to(root / "experiments/assets") or resolved.is_symlink():
        raise ValueError("New_asset_must_be_inside_repository_assets")
    inventory = candidate_inventory(json.loads(resolved.read_bytes()))
    files, jobs = build_inputs(
        str(resolved.relative_to(root)).replace("\\", "/"),
        dataset_key="opus_type_v1",
        model_keys=MODELS,
        root=root,
    )
    deadline = deadline or (datetime.now(UTC) + timedelta(hours=4)).isoformat()
    plan = plan_for(jobs, deadline=deadline)
    targets = [root / QUEUE, root / SNAPSHOT, NATIVE]
    if apply:
        if not sys.platform.startswith("linux"):
            raise ValueError("Apply_only_in_owned_native_WSL_environment")
        prior = json.loads(
            (root / "results/analysis/targeted_validation_20261007/state.json").read_bytes()
        )
        if (
            prior.get("supervisor_status") != "queue_exhausted"
            or prior.get("active_sessions")
            or prior.get("protected_sessions")
            or prior.get("cpu_analysis_active_job_ids")
            or prior.get("cpu_analysis_waiting_job_ids")
        ):
            raise ValueError("Prior_owned_batch_must_be_finished_before_new_batch")
        if any(path.exists() for path in targets):
            raise ValueError("Never_overwrite_an_existing_batch")
        for path, raw in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(raw)
        validate_plan(plan, root)
        atomic_json(root / QUEUE, plan)
    return {
        "applied": apply,
        **inventory,
        "model_sizes": list(MODELS),
        "jobs": len(jobs),
        "sessions": plan["sessions"],
        "deadline": deadline,
        "queue": str(root / QUEUE),
        "native_state": str(NATIVE),
        "snapshot": str(root / SNAPSHOT),
        "source_dataset_sha256": jobs[0]["dataset_sha256"],
        "old_queue_and_state_writes": 0,
        "new_model_generations": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--deadline")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, apply=args.apply, deadline=args.deadline)))
