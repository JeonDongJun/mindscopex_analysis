"""Start an independent finite validation batch without replaying completed jobs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    atomic_json,
    fingerprint,
    validate_plan,
)

OLD_QUEUE = Path("experiments/queues/greedy_20261006.json")
OLD_STATE = Path("results/analysis/greedy_20261006/state.json")
QUEUE = Path("experiments/queues/targeted_validation_20261007.json")
SNAPSHOT = Path("results/analysis/targeted_validation_20261007/state.json")
NATIVE_STATE = Path("/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json")
PREFIX = "targeted1007"
DEADLINE = "2026-10-07T05:30:00+09:00"


def combine(old_plan, old_state, additions, *, deadline=DEADLINE):
    """Retain exact terminal history; only explicitly supplied new jobs can run."""
    if old_plan["deadline"] != old_state["deadline"]:
        raise ValueError("Original_queue_state_deadline_mismatch")
    old_jobs = {job["id"]: job for job in old_plan["jobs"]}
    if len(old_jobs) != len(old_plan["jobs"]) or set(old_jobs) != set(old_state["jobs"]):
        raise ValueError("Original_history_must_be_complete_and_unique")
    for name, job in old_jobs.items():
        prior = old_state["jobs"][name]
        if prior.get("status") not in TERMINAL or prior.get("fingerprint") != fingerprint(job):
            raise ValueError("Only_exact_terminal_history_can_be_imported")
    names = [job["id"] for job in additions]
    if not names or len(set(names)) != len(names) or set(names) & set(old_jobs):
        raise ValueError("New_jobs_must_be_unique_and_not_historical")
    plan = {
        "deadline": deadline,
        "session_prefix": PREFIX,
        "sessions": [PREFIX + "-" + suffix for suffix in ("a", "b", "c")],
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "queue_extension_grace_seconds": 1800,
        "checkpoint_interval_seconds": 300,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "evaluation_role": "development",
        "decoding": "greedy",
        "batch_scope": "Structural27B, frozen cat-feature new cases, targeted data pilot",
        "jobs": copy.deepcopy(old_plan["jobs"] + additions),
    }
    state = {
        "version": 1,
        "jobs": copy.deepcopy(old_state["jobs"]),
        "owned_sessions": [],
        "unavailable_sessions": [],
        "deadline": deadline,
        "session_prefix": PREFIX,
        "session_retry_at": {},
        "protected_sessions": {},
        "active_sessions": {},
        "supervisor_status": "prepared",
        "imported_terminal_job_ids": list(old_jobs),
        "history_note": "Imported evidence only; no historical experiment is replayed.",
    }
    return plan, state


def prepare(proposal_path, *, root=ROOT, native_state=NATIVE_STATE, apply=False):
    root = Path(root).resolve()
    proposal = json.loads(Path(proposal_path).read_bytes())
    additions = proposal.get("new_jobs", proposal.get("jobs"))
    if not isinstance(additions, list):
        raise ValueError("Proposal_requires_new_jobs_list")
    old_plan_raw = (root / OLD_QUEUE).read_bytes()
    old_state_raw = (root / OLD_STATE).read_bytes()
    plan, state = combine(json.loads(old_plan_raw), json.loads(old_state_raw), additions)
    validate_plan(plan, root)
    state["imported_queue_sha256"] = hashlib.sha256(old_plan_raw).hexdigest()
    state["imported_state_sha256"] = hashlib.sha256(old_state_raw).hexdigest()
    target_state = Path(native_state)
    if apply:
        if not sys.platform.startswith("linux") or target_state != NATIVE_STATE:
            raise ValueError("Native_state_must_use_the_exact_owned_WSL_location")
        targets = [root / QUEUE, root / SNAPSHOT, target_state]
        if any(path.exists() for path in targets):
            raise ValueError("Fresh_batch_targets_must_not_already_exist")
        if (
            (root / OLD_QUEUE).read_bytes() != old_plan_raw
            or (root / OLD_STATE).read_bytes() != old_state_raw
        ):
            raise ValueError("Original_history_changed_during_preparation")
        atomic_json(target_state, state)
        atomic_json(root / SNAPSHOT, state)
        atomic_json(root / QUEUE, plan)
    return {
        "applied": apply,
        "queue": str(root / QUEUE),
        "state": str(target_state),
        "snapshot": str(root / SNAPSHOT),
        "deadline": plan["deadline"],
        "sessions": plan["sessions"],
        "imported_terminal_jobs": len(state["jobs"]),
        "new_jobs": names if (names := [job["id"] for job in additions]) else [],
        "original_history_replayed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.proposal, apply=args.apply), ensure_ascii=True))


if __name__ == "__main__":
    main()
