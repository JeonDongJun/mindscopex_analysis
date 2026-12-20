"""PURE pending-slot priority proposal; only the coordinating root may use --apply.

The default reads snapshots and prints a receipt. --apply changes queue order
only, using queue/state byte guards immediately before an atomic queue replace.
No controller state, PID, kernel, model, config or scientific definition changes.
CAS is a guarded single-writer operation, not a lock on the live supervisor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint, validate_plan  # noqa: E402

QUEUE = "experiments/queues/targeted_validation_20261007.json"
PREFIX = "targeted1007"
DOSE = "research_20261007_targeted_j_guided_disc_dose_421d0ebd5fd7"
PRIORITY = (DOSE, *(f"targeted_20261007_typepilot96v2_27b_c{i:02d}" for i in (1, 2, 3)))
MODEL = "Qwen/Qwen3.5-27B"
REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
ASSET = "experiments/assets/targeted_type_expansion_20261007_v2.json"
ASSET_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
DOSE_ASSET = "experiments/assets/" + DOSE + ".json"
DOSE_SHA = "3929202770b4712491e5b60fbac3026b49ff91ecc650e580ca6378eaf5e290e3"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def guarded_state_equal(before, current):
    """Ignore only a forward-moving top-level heartbeat, not scheduling state.

    The live supervisor saves updated_at on each poll. All jobs, fingerprints,
    PID/history/session ownership, protection and deadline fields still compare
    exactly. A whitespace-only rewrite is not a sanctioned heartbeat change.
    """
    if before == current:
        return True
    left, right = json.loads(before), json.loads(current)
    left_time, right_time = left.get("updated_at"), right.get("updated_at")
    if not isinstance(left_time, str) or not isinstance(right_time, str):
        return False
    try:
        earlier, later = datetime.fromisoformat(left_time), datetime.fromisoformat(right_time)
        if earlier.tzinfo is None or later.tzinfo is None or later <= earlier:
            return False
    except (ValueError, TypeError):
        return False
    left.pop("updated_at")
    right.pop("updated_at")
    return encoded(left) == encoded(right)


def encoded(plan):
    return (json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def verify_priority_config(entry, *, root=ROOT):
    root, name = Path(root).resolve(), entry["id"]
    expected_path = "experiments/configs/" + name + ".toml"
    if name not in PRIORITY or entry["config"] != expected_path:
        raise ValueError("Canonical_priority_ID_config_whitelist_required")
    path = (root / expected_path).resolve()
    if not path.is_relative_to(root / "experiments/configs"):
        raise ValueError("Priority_config_must_stay_in_repository")
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode("utf8"))
    if (
        config["run"]["name"] != name
        or config["model"]["id"] != MODEL
        or config["model"].get("revision") != REVISION
        or config["model"].get("dtype") != "bfloat16"
    ):
        raise ValueError("Actual_priority_27B_pinned_BF16_config_required")
    asset, sha = (DOSE_ASSET, DOSE_SHA) if name == DOSE else (ASSET, ASSET_SHA)
    if (
        config["probe"]["cohort_path"] != asset
        or config["provenance"]["cohort_path"] != asset
        or config["provenance"]["cohort_sha256"] != sha
        or digest((root / asset).read_bytes()) != sha
    ):
        raise ValueError("Frozen_priority_cohort_SHA_routing_changed")
    if name == DOSE:
        if config["run"]["job"] != "targeted_j_guided_disc_dose":
            raise ValueError("Actual_frozen_DISC_dose_job_required")
    elif (
        config["run"]["job"] != "targeted_multimodel_behavior"
        or config["probe"]["chunk"] != int(name[-2:])
        or config["probe"]["global_case_count"] != 96
        or config["probe"]["chunk_case_count"] != 32
        or entry.get("model_id") != MODEL
        or entry.get("dataset_sha256") != ASSET_SHA
    ):
        raise ValueError("Actual_generic_V1_typepilot27B_chunk_required")
    return {
        "config_path": expected_path,
        "config_sha256": digest(raw),
        "asset_path": asset,
        "asset_sha256": sha,
    }


def propose(plan, state, *, root=ROOT):
    """Stable priority permutation only within slots pending in this snapshot."""
    root = Path(root).resolve()
    if (
        plan.get("session_prefix") != PREFIX
        or state.get("session_prefix") != PREFIX
        or plan.get("adopt_sessions") != []
        or plan.get("sessions") != [PREFIX + "-" + s for s in ("a", "b", "c")]
    ):
        raise ValueError("Exact_owned_targeted_batch_and_no_adopted_sessions_required")
    validate_plan(plan, root=root)
    records = state.get("jobs")
    if not isinstance(records, dict):
        raise ValueError("Actual_live_job_state_required")
    jobs = plan["jobs"]
    missing_state = []
    for entry in jobs:
        prior = records.get(entry["id"])
        if not isinstance(prior, dict):
            missing_state.append(entry["id"])
        elif prior.get("fingerprint") != fingerprint(entry):
            raise ValueError("Every_queued_definition_state_fingerprint_must_match:" + entry["id"])
        elif type(prior.get("status")) is not str or not prior["status"]:
            raise ValueError("Explicit_actual_job_status_required:" + entry["id"])
    by_id = {j["id"]: j for j in jobs}
    missing_priority = [name for name in PRIORITY if name not in by_id]
    receipt = {
        "role": "pending_slots_only_scheduling_receipt",
        "priority_whitelist": list(PRIORITY),
        "missing_priority_names": missing_priority,
        "missing_state_names": missing_state,
        "queue_write_requested": False,
        "queue_writes_performed": 0,
        "state_writes_performed": 0,
        "PID_or_kernel_changes": 0,
        "scientific_definition_changes": 0,
        "proposed_order_only_not_execution_claim": True,
    }
    if missing_priority or missing_state:
        receipt.update(status="waiting_priority_admission_or_live_state", changed=False)
        return plan, receipt
    priority_proofs = {name: verify_priority_config(by_id[name], root=root) for name in PRIORITY}
    slots = [i for i, job in enumerate(jobs) if records[job["id"]]["status"] == "pending"]
    prioritized = [by_id[name] for name in PRIORITY if records[name]["status"] == "pending"]
    remainder = [jobs[i] for i in slots if jobs[i]["id"] not in PRIORITY]
    replacement = prioritized + remainder
    new_jobs = list(jobs)
    for index, entry in zip(slots, replacement, strict=True):
        new_jobs[index] = entry
    proposed = {**plan, "jobs": new_jobs}
    validate_plan(proposed, root=root)
    exact_definitions = {j["id"]: fingerprint(j) for j in new_jobs} == {
        j["id"]: fingerprint(j) for j in jobs
    }
    fixed_positions = all(new_jobs[i] is jobs[i] for i in range(len(jobs)) if i not in slots)
    other_order = [j["id"] for j in new_jobs if j["id"] in {j["id"] for j in remainder}] == [
        j["id"] for j in remainder
    ]
    if not exact_definitions or not fixed_positions or not other_order:
        raise ValueError("Scheduling_permutation_invariants_failed")
    receipt.update(
        status="ready",
        changed=[j["id"] for j in jobs] != [j["id"] for j in new_jobs],
        pending_slots=slots,
        prioritized_pending_names=[j["id"] for j in prioritized],
        skipped_nonpending_priority={
            name: records[name]["status"]
            for name in PRIORITY
            if records[name]["status"] != "pending"
        },
        original_pending_order=[jobs[i]["id"] for i in slots],
        proposed_pending_order=[new_jobs[i]["id"] for i in slots],
        all_definition_fingerprints_unchanged=exact_definitions,
        all_nonpending_positions_and_objects_unchanged=fixed_positions,
        other_pending_relative_order_unchanged=other_order,
        priority_config_proofs=priority_proofs,
    )
    return proposed, receipt


def apply_guarded(
    queue_path, state_path, before_queue, before_state, proposed, receipt, *, root=ROOT
):
    """Root-only opt-in. Reject stale queue/state/config snapshots before commit."""
    queue_path, state_path, root = Path(queue_path), Path(state_path), Path(root).resolve()
    canonical = root / QUEUE
    if queue_path.is_symlink() or queue_path.resolve() != canonical or canonical.is_symlink():
        raise ValueError("Only_exact_owned_targeted_queue_may_be_reordered")
    checked, checked_receipt = propose(
        json.loads(before_queue), json.loads(before_state), root=root
    )
    if fingerprint(checked) != fingerprint(proposed) or any(
        receipt.get(k) != v for k, v in checked_receipt.items()
    ):
        raise ValueError("Only_independently_recomputed_pending_permutation_may_be_applied")
    if receipt["status"] != "ready":
        raise ValueError("Priority_admission_and_live_state_required_before_apply")
    if queue_path.read_bytes() != before_queue or not guarded_state_equal(
        before_state, state_path.read_bytes()
    ):
        raise ValueError("Queue_or_live_state_changed_retry_from_fresh_snapshot")
    validate_plan(proposed, root=root)
    for proof in receipt["priority_config_proofs"].values():
        if (
            digest((root / proof["config_path"]).read_bytes()) != proof["config_sha256"]
            or digest((root / proof["asset_path"]).read_bytes()) != proof["asset_sha256"]
        ):
            raise ValueError("Frozen_priority_inputs_changed_before_schedule_commit")
    result = {
        **receipt,
        "queue_write_requested": True,
        "queue_before_sha256": digest(before_queue),
        "state_snapshot_sha256": digest(before_state),
    }
    if not receipt["changed"]:
        return {**result, "status": "unchanged", "queue_after_sha256": digest(before_queue)}
    payload = encoded(proposed)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=canonical.parent, suffix=".priority.tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # No live-state lock or PID changes. This is a snapshot CAS guard,
        # under the coordinating root's single queue-writer discipline.
        commit_state = state_path.read_bytes()
        if queue_path.read_bytes() != before_queue or not guarded_state_equal(
            before_state, commit_state
        ):
            raise ValueError("Queue_or_live_state_changed_before_atomic_replace")
        os.replace(temporary, canonical)
        temporary = None
        if canonical.read_bytes() != payload:
            raise ValueError("Concurrent_queue_writer_after_commit_manual_review_required")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {
        **result,
        "status": "applied",
        "queue_writes_performed": 1,
        "queue_after_sha256": digest(payload),
        "state_snapshot_checked_before_commit": True,
        "state_commit_sha256": digest(commit_state),
        "only_forward_top_level_heartbeat_ignored": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="Coordinating root only; scheduling order only"
    )
    args = parser.parse_args()
    if args.queue.is_symlink() or args.queue.resolve() != ROOT / QUEUE:
        raise ValueError("Only_exact_owned_targeted_queue_allowed")
    queue_raw, state_raw = args.queue.read_bytes(), args.state.read_bytes()
    proposed, receipt = propose(json.loads(queue_raw), json.loads(state_raw))
    receipt.update(
        queue_before_sha256=digest(queue_raw),
        state_snapshot_sha256=digest(state_raw),
        proposed_queue_sha256=digest(encoded(proposed)),
        helper_source_sha256=digest(Path(__file__).read_bytes()),
    )
    if args.apply:
        receipt = apply_guarded(args.queue, args.state, queue_raw, state_raw, proposed, receipt)
    else:
        receipt["mode"] = "dry_run_no_files_written"
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
