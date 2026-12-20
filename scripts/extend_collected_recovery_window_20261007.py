"""Bounded scheduling extension after a controller crash, never a model replay.

Only exact-owned, FULL-collected interrupted jobs may be handed back. A single
known missing-launcher-receipt case is recorded as failed, never as success.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tomllib
import zipfile
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    atomic_json,
    fingerprint,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts.inspect_targeted_validation_20261007 import NATIVE, SESSIONS  # noqa: E402

QUEUE = ROOT / "experiments/queues/targeted_validation_20261007.json"
SNAPSHOT = ROOT / "results/analysis/targeted_validation_20261007/state.json"
DEADLINE = "2026-10-07T09:00:00+09:00"
INTERRUPTED = {"running", "analyzing", "analysis_waiting", "collecting"}
CAT_ID = "research_20261007_cat_pair_a1e75312a1be"
CAT_ARCHIVE_SHA = "f4b961662f650c9bb40eb6e7064fa1509b97c1013ce79d96310c9c3d90aa71a8"
MISSING_CLI = "original_launcher_completion_receipt_missing_after_host_crash"


def running_owner(state_path):
    """Inspect argv; never signal or inspect credentials."""
    target = str(state_path)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if (
            any(a.endswith("/experiments/runners/overnight_research.py") for a in argv)
            and "--state" in argv
            and argv[argv.index("--state") + 1] == target
        ):
            return True
    return False


def extended(plan, state, evidence, health, *, deadline=DEADLINE, now=None):
    now = utc_now() if now is None else now
    end = parse_deadline(deadline)
    if (
        plan.get("session_prefix") != "targeted1007"
        or state.get("session_prefix") != "targeted1007"
        or plan.get("sessions") != list(SESSIONS)
        or plan.get("adopt_sessions") != []
        or not set(state.get("owned_sessions", [])).issubset(SESSIONS)
        or state.get("protected_sessions")
    ):
        raise ValueError("Exact_owned_unprotected_batch_required")
    if (
        plan["deadline"] != state["deadline"]
        or end <= parse_deadline(plan["deadline"])
        or not now < end <= now + timedelta(hours=3)
    ):
        raise ValueError("Later_bounded_recovery_window_required")
    jobs = {j["id"]: j for j in plan["jobs"]}
    if len(jobs) != len(plan["jobs"]) or set(jobs) != set(state["jobs"]):
        raise ValueError("Complete_original_job_history_required")
    for name, record in state["jobs"].items():
        if record.get("fingerprint") != fingerprint(jobs[name]):
            raise ValueError("Original_job_definition_changed")
        if record.get("status") not in TERMINAL | INTERRUPTED | {"pending", "retry_wait"}:
            raise ValueError("Unknown_job_status")
    active = state.get("active_sessions", {})
    if not set(active).issubset(state["owned_sessions"]):
        raise ValueError("Active_sessions_must_be_exactly_owned")
    interrupted = {name for name, r in state["jobs"].items() if r.get("status") in INTERRUPTED}
    if len(set(active.values())) != len(active) or set(active.values()) != interrupted:
        raise ValueError("Every_interrupted_job_requires_one_owned_session")
    if set(evidence) != set(active):
        raise ValueError("Every_interrupted_session_needs_FULL_transport_evidence")
    failures = {}
    for session, name in active.items():
        record, proof = state["jobs"][name], evidence[session]
        missing_cat = (
            session == "targeted1007-b"
            and name == CAT_ID
            and proof.get("transport_verified") is False
            and proof.get("missing_original_launcher_receipt") is True
            and proof.get("reason_code") == MISSING_CLI
            and record.get("status") == "running"
        )
        if (
            session not in SESSIONS
            or record.get("session") != session
            or record.get("status") not in INTERRUPTED
            or (proof.get("transport_verified") is not True and not missing_cat)
            or proof.get("scientific_checked") is not False
            or proof.get("job_fingerprint") != fingerprint(jobs[name])
        ):
            raise ValueError("Interrupted_FULL_evidence_identity_invalid")
        if missing_cat:
            failures[name] = proof
    for session in state["owned_sessions"]:
        code = health.get(session, {}).get("health_code")
        if code == "remote_idle":
            continue
        if (
            session == "targeted1007-b"
            and CAT_ID in failures
            and code == "local_session_missing"
            and health[session].get("verified_retirement_receipt") is True
        ):
            continue
        if (
            session == "targeted1007-c"
            and code == "local_session_missing"
            and health[session].get("verified_retirement_receipt") is True
        ):
            continue
        raise ValueError("Owned_kernel_not_idle_or_exactly_retired")
    new_plan, new_state = copy.deepcopy(plan), copy.deepcopy(state)
    new_plan["deadline"] = new_state["deadline"] = deadline
    for name, proof in failures.items():
        new_state["jobs"][name].update(
            status="failed",
            error=MISSING_CLI,
            failure_kind="original_execution_receipt_missing",
            run_dir=proof["run_directory"],
            finished_at=now.isoformat(),
            full_verified_success=False,
            interrupted_receipt_evidence=proof,
        )
        new_state["active_sessions"].pop("targeted1007-b")
        if health["targeted1007-b"]["health_code"] == "local_session_missing":
            new_state["owned_sessions"].remove("targeted1007-b")
    new_state["collected_recovery_window"] = {
        "from": plan["deadline"],
        "to": deadline,
        "at_utc": now.isoformat(),
        "reason": "Finish FULL-collected checks and bounded meaningful follow-ups after crash",
        "user_request_minimum_07_not_hard_stop": True,
        "job_definitions_changed": False,
        "scientific_success_promoted": False,
        "workflow_failures_recorded": list(failures),
        "model_execution_replayed": False,
        "collected_transport_evidence": evidence,
    }
    return new_plan, new_state


def missing_cat_launcher_receipt(root, job, record, session):
    """Record a real missing receipt, not an invented successful CLI exit."""
    from scripts.retire_targeted_lost_runtime_20261007 import file_sha, resolve_run

    if (
        session != "targeted1007-b"
        or job["id"] != CAT_ID
        or record.get("status") != "running"
        or record.get("session") != session
        or record.get("fingerprint") != fingerprint(job)
    ):
        raise ValueError("Only_exact_interrupted_cat_launcher_receipt_failure")
    run, _ = resolve_run(Path(root).resolve(), job, record, session)
    if (run / "exec_status.json").exists():
        raise ValueError("Existing_original_execution_receipt_must_not_be_overridden")
    config_raw = (Path(root) / job["config"]).read_bytes()
    config = tomllib.loads(config_raw.decode("utf8"))
    if config["run"]["name"] != CAT_ID or (run / "config.toml").read_bytes() != config_raw:
        raise ValueError("Exact_submitted_cat_config_required")
    marker = json.loads((run / "collection_status.json").read_bytes())
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    progress = json.loads((run / "artifacts/progress.json").read_bytes())
    log = (run / "artifacts/job.log").read_text(encoding="utf8").splitlines()
    if (
        marker.get("status") != "collected"
        or marker.get("session") != session
        or manifest.get("run_name") != CAT_ID
        or manifest.get("job") != "targeted_cat_pair_sufficiency"
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or progress.get("stage") != "complete"
        or type(progress.get("completed")) is not int
        or progress["completed"] != 18
        or type(progress.get("total")) is not int
        or progress["total"] != 18
        or "DONE native cat-v4 LOFO24: 18 collected conditions" not in log
    ):
        raise ValueError("Collected_original_job_markers_missing_no_execution_success_assumed")
    archive_sha = file_sha(run / "artifacts.zip")
    if archive_sha != CAT_ARCHIVE_SHA:
        raise ValueError("Pinned_actual_cat_FULL_archive_required")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        names = archive.namelist()
        declared = {row["name"]: row for row in manifest["files"]}
        if (
            len(names) != len(set(names))
            or archive.testzip() is not None
            or len(declared) != len(manifest["files"])
            or set(names) != set(declared) | {"artifact_manifest.json"}
        ):
            raise ValueError("Pinned_cat_FULL_inventory_or_CRC_invalid")
        for name in names:
            if Path(name).name != name:
                raise ValueError("Pinned_cat_FULL_member_path_invalid")
            raw = archive.read(name)
            if raw != (run / "artifacts" / name).read_bytes():
                raise ValueError("Pinned_cat_FULL_unpacked_bytes_differ")
            if name in declared and (
                type(declared[name].get("size")) is not int
                or declared[name]["size"] != len(raw)
                or declared[name]["sha256"] != hashlib.sha256(raw).hexdigest()
            ):
                raise ValueError("Pinned_cat_FULL_member_hash_invalid")
    upload = json.loads((run / "source_upload_receipt.json").read_bytes())
    source_sha = file_sha(run / "source.zip")
    if (
        upload.get("status") != "verified_complete_source_upload"
        or upload.get("session") != session
        or upload.get("source_sha256") != source_sha
        or upload.get("source_size_bytes") != (run / "source.zip").stat().st_size
    ):
        raise ValueError("Original_cat_source_upload_not_verified")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or archive.read(job["config"]) != config_raw:
            raise ValueError("Original_cat_source_config_or_CRC_invalid")
    return {
        "transport_verified": False,
        "scientific_checked": False,
        "missing_original_launcher_receipt": True,
        "reason_code": MISSING_CLI,
        "job_fingerprint": fingerprint(job),
        "run_directory": str(run),
        "archive_sha256": archive_sha,
        "source_zip_sha256": source_sha,
        "original_job_marker_sha256": file_sha(run / "artifacts/job.log"),
        "model_execution_replayed": False,
        "original_cli_returncode": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", default=DEADLINE)
    parser.add_argument("--retirement-receipt", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--retire-missing-cat-cache", action="store_true")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        raise ValueError("Owned_native_Linux_environment_required")
    from experiments.runners.artifact_transport import probe_existing_kernel
    from scripts.retire_targeted_lost_runtime_20261007 import (
        check_collected_full,
        no_active_owners,
        resolve_run,
    )

    with StateLock(NATIVE.with_suffix(".watchdog.lock")), StateLock(NATIVE.with_suffix(".lock")):
        no_active_owners()
        if running_owner(NATIVE):
            raise ValueError("Existing_controller_must_not_be_interrupted")
        before_plan, before_state = QUEUE.read_bytes(), NATIVE.read_bytes()
        plan, state = json.loads(before_plan), json.loads(before_state)
        jobs = {j["id"]: j for j in plan["jobs"]}
        evidence = {}
        for session, name in state.get("active_sessions", {}).items():
            record = state["jobs"][name]
            run, _ = resolve_run(ROOT, jobs[name], record, session)
            evidence[session] = (
                missing_cat_launcher_receipt(ROOT, jobs[name], record, session)
                if session == "targeted1007-b"
                and name == CAT_ID
                and not (run / "exec_status.json").exists()
                else check_collected_full(ROOT, jobs[name], record, session)
            )
        health = {s: probe_existing_kernel(s, timeout=10) for s in state["owned_sessions"]}
        retirements = {}
        if (
            args.apply
            and args.retire_missing_cat_cache
            and health.get("targeted1007-b", {}).get("health_code") == "remote_kernel_missing"
            and evidence.get("targeted1007-b", {}).get("reason_code") == MISSING_CLI
        ):
            from experiments.runners.lost_runtime_recovery import (
                RecoveryRefused,
                retire_lost_registration,
            )

            def checkpoint(root, job, record, session):
                if (
                    QUEUE.read_bytes() != before_plan
                    or NATIVE.read_bytes() != before_state
                    or running_owner(NATIVE)
                ):
                    raise RecoveryRefused("owned_context_changed_before_retirement")
                return missing_cat_launcher_receipt(root, job, record, session)

            result = retire_lost_registration(
                "targeted1007-b",
                root=ROOT,
                job=jobs[CAT_ID],
                state=state["jobs"][CAT_ID],
                checkpoint_check=checkpoint,
            )
            if (
                result.get("status") != "retired_stale_local_registration"
                or result.get("checkpoint") != evidence["targeted1007-b"]
                or result.get("remote_runtime_deleted") is not False
            ):
                raise ValueError("Exact_missing_cat_registration_retirement_refused")
            retirements["targeted1007-b"] = result
            atomic_json(NATIVE.parent / "cat_pair_local_retirement_receipt.json", result)
            health["targeted1007-b"] = probe_existing_kernel("targeted1007-b", timeout=10)
            health["targeted1007-b"]["verified_retirement_receipt"] = True
        elif (
            health.get("targeted1007-b", {}).get("health_code") == "local_session_missing"
            and evidence.get("targeted1007-b", {}).get("reason_code") == MISSING_CLI
        ):
            result = json.loads(
                (NATIVE.parent / "cat_pair_local_retirement_receipt.json").read_bytes()
            )
            if (
                result.get("status") != "retired_stale_local_registration"
                or result.get("session") != "targeted1007-b"
                or result.get("checkpoint") != evidence["targeted1007-b"]
                or result.get("remote_runtime_deleted") is not False
            ):
                raise ValueError("Prior_missing_cat_retirement_receipt_not_verified")
            retirements["targeted1007-b"] = result
            health["targeted1007-b"]["verified_retirement_receipt"] = True
        if health.get("targeted1007-c", {}).get("health_code") == "local_session_missing":
            if args.retirement_receipt is None:
                raise ValueError("Exact_retirement_receipt_required")
            retired = json.loads(args.retirement_receipt.read_bytes())
            if (
                retired.get("status") != "retired_stale_local_registration"
                or retired.get("session") != "targeted1007-c"
                or retired.get("remote_runtime_deleted") is not False
                or retired.get("checkpoint") != evidence.get("targeted1007-c")
            ):
                raise ValueError("Retirement_receipt_does_not_match_fresh_FULL_check")
            health["targeted1007-c"]["verified_retirement_receipt"] = True
        proposed, resumed = extended(plan, state, evidence, health, deadline=args.deadline)
        resumed["collected_recovery_window"]["local_registration_retirements"] = retirements
        validate_plan(proposed, ROOT)
        no_active_owners()
        if (
            running_owner(NATIVE)
            or QUEUE.read_bytes() != before_plan
            or NATIVE.read_bytes() != before_state
        ):
            raise ValueError("Controller_or_source_changed_during_recovery_check")
        if args.apply:
            receipt = NATIVE.parent / "collected_recovery_window_receipt.json"
            if receipt.exists():
                raise ValueError("Recovery_window_already_recorded")
            atomic_json(
                receipt,
                {
                    "prior_queue": plan,
                    "prior_state": state,
                    "prior_queue_sha256": hashlib.sha256(before_plan).hexdigest(),
                    "prior_state_sha256": hashlib.sha256(before_state).hexdigest(),
                    "new_deadline": args.deadline,
                    "recovery": resumed["collected_recovery_window"],
                },
            )
            atomic_json(NATIVE, resumed)
            atomic_json(QUEUE, proposed)
            atomic_json(SNAPSHOT, resumed)
        print(
            json.dumps(
                {
                    "applied": args.apply,
                    "deadline": args.deadline,
                    "FULL_collected_sessions": list(evidence),
                    "scientific_success_promoted": False,
                    "workflow_failures_recorded": resumed["collected_recovery_window"][
                        "workflow_failures_recorded"
                    ],
                    "model_replays": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
