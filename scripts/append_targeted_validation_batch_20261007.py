"""Append validated finite follow-ups to the owned live batch, never replace jobs."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts.prepare_targeted_validation_20261007 import PREFIX, QUEUE  # noqa: E402


def append_jobs(plan, additions):
    if plan.get("session_prefix") != PREFIX or plan.get("adopt_sessions") != []:
        raise ValueError("Only_the_exact_owned_validation_batch_may_be_extended")
    existing = {j["id"]: j for j in plan["jobs"]}
    incoming = [j["id"] for j in additions]
    if not incoming or len(set(incoming)) != len(incoming):
        raise ValueError("Nonempty_unique_proposal_required")
    new = []
    for job in additions:
        if job["id"] in existing:
            if existing[job["id"]] != job:
                raise ValueError("An_existing_frozen_job_cannot_be_changed")
            continue
        if job.get("max_attempts", 1) != 1:
            raise ValueError("Model_executions_are_once_only_by_default")
        if job.get("decoding") != "greedy":
            raise ValueError("Greedy_protocol_required")
        new.append(copy.deepcopy(job))
    result = copy.deepcopy(plan)
    result["jobs"].extend(new)
    return result, [job["id"] for job in new]


def insert_new_before_pending(plan, state, additions):
    """Prioritize only new work; all original jobs and their relative order remain."""
    if state.get("session_prefix") != PREFIX:
        raise ValueError("Exact_owned_state_required_for_priority_insertion")
    for job in plan["jobs"]:
        prior = state.get("jobs", {}).get(job["id"])
        if prior is None or prior.get("fingerprint") != fingerprint(job):
            raise ValueError("Every_original_definition_must_match_the_owned_state")
    appended, names = append_jobs(plan, additions)
    if not names:
        return appended, names
    boundary = next((i for i, job in enumerate(plan["jobs"])
                     if state["jobs"][job["id"]]["status"] == "pending"), len(plan["jobs"]))
    incoming = {job["id"]: job for job in appended["jobs"] if job["id"] in names}
    original = copy.deepcopy(plan["jobs"])
    appended["jobs"] = (
        original[:boundary] + [incoming[name] for name in names] + original[boundary:]
    )
    return appended, names


def prepare(proposal_path, *, root=ROOT, apply=False, priority_state=None):
    root = Path(root).resolve()
    proposal = json.loads(Path(proposal_path).read_bytes())
    additions = proposal.get("new_jobs", proposal.get("jobs"))
    if not isinstance(additions, list):
        raise ValueError("Proposal_requires_a_jobs_list")
    path = root / QUEUE
    before = path.read_bytes()
    plan = json.loads(before)
    if priority_state is None:
        proposed, names = append_jobs(plan, additions)
    else:
        proposed, names = insert_new_before_pending(
            plan, json.loads(Path(priority_state).read_bytes()), additions
        )
    validate_plan(proposed, root)
    if apply and names:
        if path.read_bytes() != before:
            raise ValueError("Queue_changed_during_validation")
        atomic_json(path, proposed)
    return {"applied": apply, "appended_job_ids": names, "jobs_in_queue": len(proposed["jobs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--priority-state", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.proposal, apply=args.apply,
                             priority_state=args.priority_state), ensure_ascii=True))


if __name__ == "__main__":
    main()
