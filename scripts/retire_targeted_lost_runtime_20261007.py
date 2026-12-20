"""Retire only the lost targeted1007-c local registration, with FULL transport proof.

Transport evidence never certifies scientific analysis. Default is read-only;
only --apply invokes the existing bounded two-GET/404/cache-CAS retirement.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.lost_runtime_recovery import RecoveryRefused  # noqa: E402
from experiments.runners.overnight_research import StateLock, fingerprint  # noqa: E402

SESSION = "targeted1007-c"
JOB_ID = "research_20261007_route_decode_transfer_0a398a54c687_h02"
PREFIX = "targeted1007"
OWNED = ("targeted1007-a", "targeted1007-b", SESSION)
TRANSPORT_STATUS = "collected_FULL_transport_verified_science_not_checked"
SCRIPT = "scripts/retire_targeted_lost_runtime_20261007.py"
BLOCKED_SCRIPTS = frozenset(("overnight_research.py", "watch_targeted_presentation_20261007.py"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for raw in iter(lambda: handle.read(1048576), b""):
            value.update(raw)
    return value.hexdigest()


def object_json(path):
    value = json.loads(Path(path).read_bytes())
    if type(value) is not dict:
        raise RecoveryRefused("transport_metadata_not_object")
    return value


def scoped(root, value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise RecoveryRefused("unsafe_repository_path")
    candidate = Path(value)
    if ".." in candidate.parts:
        raise RecoveryRefused("unsafe_repository_path")
    target = (root / candidate).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise RecoveryRefused("missing_scoped_repository_file")
    return target


def zip_inventory(archive):
    infos = archive.infolist()
    names = [item.filename for item in infos]
    if len(names) != len(set(names)):
        raise RecoveryRefused("duplicate_zip_members")
    for item in infos:
        name = PurePosixPath(item.filename)
        if (
            name.is_absolute()
            or ".." in name.parts
            or "\\" in item.filename
            or (item.external_attr >> 16) & 0o170000 == 0o120000
        ):
            raise RecoveryRefused("unsafe_zip_member")
    if archive.testzip() is not None:
        raise RecoveryRefused("zip_crc_failed")
    return {item.filename: item for item in infos if not item.is_dir()}


def launcher_matches(root, run, job, session):
    try:
        value = object_json(run / "launcher_manifest.json")
        return (
            value.get("session") == session
            and scoped(root, value.get("config")) == scoped(root, job.get("config"))
            and value.get("payload", {}).get("run_name") == job.get("id")
        )
    except (OSError, ValueError, TypeError):
        return False


def resolve_run(root, job, state, session):
    value = state.get("run_dir")
    if value is not None:
        if not isinstance(value, str) or not value:
            raise RecoveryRefused("invalid_state_run_directory")
        run = Path(value).resolve()
        if not run.is_relative_to(root / "results/runs") or not run.is_dir():
            raise RecoveryRefused("state_run_directory_outside_repository")
        if not launcher_matches(root, run, job, session):
            raise RecoveryRefused("launcher_state_run_identity_mismatch")
        return run, False
    candidates = [
        path
        for path in (root / "results/runs").iterdir()
        if path.is_dir() and launcher_matches(root, path, job, session)
    ]
    if len(candidates) != 1:
        raise RecoveryRefused("null_run_directory_requires_unique_exact_launcher")
    return candidates[0].resolve(), True


def check_collected_full(root, job, state, session):
    """Stdlib-only, no mutation: job-state binding and every collected FULL byte."""
    root = Path(root).resolve()
    if (
        session not in OWNED
        or type(job) is not dict
        or type(state) is not dict
        or state.get("session") != session
        or state.get("config") != job.get("config")
        or state.get("fingerprint") != fingerprint(job)
        or not isinstance(job.get("id"), str)
        or not re.fullmatch(r"(?:research_|targeted_)20261007_[A-Za-z0-9_-]+", job["id"])
    ):
        raise RecoveryRefused("owned_job_state_fingerprint_identity_required")
    config_path = scoped(root, job["config"])
    config_raw = config_path.read_bytes()
    config = tomllib.loads(config_raw.decode("utf8"))
    if config.get("run", {}).get("name") != job["id"]:
        raise RecoveryRefused("config_job_name_mismatch")
    run, inferred = resolve_run(root, job, state, session)
    if (run / "config.toml").read_bytes() != config_raw:
        raise RecoveryRefused("submitted_current_config_bytes_differ")
    launcher = object_json(run / "launcher_manifest.json")
    remote = "/content/mindscopex_artifacts/" + job["id"]
    payload = launcher.get("payload", {})
    if (
        payload.get("job") != config["run"].get("job")
        or payload.get("remote_output_root") != "/content/mindscopex_artifacts"
    ):
        raise RecoveryRefused("launcher_execution_identity_mismatch")
    receipt = object_json(run / "collection_receipt.json")
    status = object_json(run / "collection_status.json")
    execution = object_json(run / "exec_status.json")
    archive_path = run / "artifacts.zip"
    archive_sha = file_sha(archive_path)
    if (
        receipt.get("scope") != "full"
        or status.get("status") != "collected"
        or status.get("compute_status") != "validated_complete"
        or status.get("session") != session
        or Path(status.get("run_dir", "")).resolve() != run
        or status.get("remote_run_dir") != remote
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("done_marker_seen") is not True
        or execution.get("failure_codes") != []
        or receipt.get("archive_sha256") != archive_sha
        or execution.get("archive_sha256") != archive_sha
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != archive_path.stat().st_size
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest") != []
    ):
        raise RecoveryRefused("FULL_collection_or_original_execution_not_verified")
    verified = {}
    with zipfile.ZipFile(archive_path) as archive:
        members = zip_inventory(archive)
        manifest_raw = archive.read("artifact_manifest.json")
        manifest = json.loads(manifest_raw)
        if (
            type(manifest) is not dict
            or manifest.get("run_name") != job["id"]
            or manifest.get("job") != config["run"]["job"]
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != 0
            or manifest.get("remote_run_dir") != remote
            or type(manifest.get("files")) is not list
        ):
            raise RecoveryRefused("FULL_manifest_execution_identity_mismatch")
        rows = manifest["files"]
        names = [row.get("name") for row in rows if type(row) is dict]
        if len(names) != len(rows) or len(names) != len(set(names)):
            raise RecoveryRefused("FULL_manifest_duplicate_or_invalid_members")
        if set(names) | {"artifact_manifest.json"} != set(members):
            raise RecoveryRefused("FULL_manifest_inventory_mismatch")
        expected = {row["name"]: row for row in rows}
        expected["artifact_manifest.json"] = {
            "size": len(manifest_raw),
            "sha256": sha(manifest_raw),
        }
        for name, info in members.items():
            record = expected[name]
            path = run / "artifacts" / name
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to((run / "artifacts").resolve())
                or type(record.get("size")) is not int
                or record["size"] != info.file_size
                or record["size"] != path.stat().st_size
                or not isinstance(record.get("sha256"), str)
            ):
                raise RecoveryRefused("FULL_member_size_or_path_invalid")
            digest = hashlib.sha256()
            with archive.open(name) as packed, path.open("rb") as local:
                while raw := packed.read(1048576):
                    if local.read(len(raw)) != raw:
                        raise RecoveryRefused("FULL_unpacked_member_bytes_differ")
                    digest.update(raw)
                if local.read(1):
                    raise RecoveryRefused("FULL_unpacked_member_size_differ")
            if digest.hexdigest() != record["sha256"]:
                raise RecoveryRefused("FULL_member_hash_mismatch")
            verified[name] = digest.hexdigest()
            if name.endswith(".json"):
                entry = receipt.get("json_files", {}).get(name, {})
                if (
                    entry.get("sha256") != verified[name]
                    or type(entry.get("size")) is not int
                    or entry.get("size") != info.file_size
                ):
                    raise RecoveryRefused("FULL_JSON_collection_receipt_mismatch")
        if set(receipt.get("json_files", {})) != {n for n in members if n.endswith(".json")}:
            raise RecoveryRefused("FULL_JSON_collection_inventory_mismatch")
    progress = object_json(run / "artifacts/progress.json")
    if (
        progress.get("stage") != "complete"
        or type(progress.get("completed")) is not int
        or type(progress.get("total")) is not int
        or progress["total"] <= 0
        or progress["completed"] != progress["total"]
        or not re.search(rb"^DONE\b", (run / "artifacts/job.log").read_bytes(), re.MULTILINE)
    ):
        raise RecoveryRefused("original_DONE_or_complete_progress_missing")
    if job["id"] == JOB_ID and not re.search(
        rb"^DONE route decode transfer: 48/48 actual generations; [0-9]+ native forwards\s*$",
        (run / "artifacts/job.log").read_bytes(),
        re.MULTILINE,
    ):
        raise RecoveryRefused("exact_h02_original_DONE_missing")
    snapshot = object_json(run / "artifacts/config_snapshot.json")
    if snapshot.get("run") != config["run"]:
        raise RecoveryRefused("collected_config_snapshot_run_mismatch")
    upload = object_json(run / "source_upload_receipt.json")
    source_path = run / "source.zip"
    source_sha = file_sha(source_path)
    if (
        upload.get("status") != "verified_complete_source_upload"
        or upload.get("session") != session
        or upload.get("source_sha256") != source_sha
        or type(upload.get("source_size_bytes")) is not int
        or upload["source_size_bytes"] != source_path.stat().st_size
        or upload.get("original_source_bytes_changed") is not False
        or upload.get("remote") != payload.get("remote_source_archive")
    ):
        raise RecoveryRefused("original_source_upload_SHA_or_identity_mismatch")
    with zipfile.ZipFile(source_path) as archive:
        source_members = zip_inventory(archive)
        config_name = config_path.relative_to(root).as_posix()
        driver_name = payload.get("job_path")
        if (
            config_name not in source_members
            or archive.read(config_name) != config_raw
            or not isinstance(driver_name, str)
            or driver_name not in source_members
            or archive.read(driver_name) != scoped(root, driver_name).read_bytes()
        ):
            raise RecoveryRefused("original_source_config_or_driver_bytes_mismatch")
    metadata = {
        name: file_sha(run / name)
        for name in (
            "launcher_manifest.json",
            "exec_status.json",
            "collection_status.json",
            "collection_receipt.json",
            "source_upload_receipt.json",
        )
    }
    return {
        "status": TRANSPORT_STATUS,
        "transport_verified": True,
        "session": session,
        "job_id": job["id"],
        "job_fingerprint": fingerprint(job),
        "run_directory": str(run),
        "run_directory_resolved_from_unique_launcher": inferred,
        "archive_sha256": archive_sha,
        "source_zip_sha256": source_sha,
        "config_sha256": sha(config_raw),
        "full_member_sha256": verified,
        "metadata_sha256": metadata,
        "completed_transport_conditions": progress["total"],
        "original_scientific_status": state.get("status"),
        "scientific_checked": False,
        "full_verified_success": False,
    }


def no_active_owners(*, proc_root=Path("/proc")):
    if os.name != "posix" or not proc_root.is_dir():
        raise RecoveryRefused("native_process_inventory_required")
    for directory in proc_root.iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            raw = (directory / "cmdline").read_bytes()
        except FileNotFoundError:
            continue
        except OSError:
            raise RecoveryRefused("native_process_inventory_unreadable") from None
        argv = [item.decode("utf8", "replace") for item in raw.split(b"\0") if item]
        if any(Path(arg).name in BLOCKED_SCRIPTS for arg in argv):
            raise RecoveryRefused("controller_or_watcher_process_present")
    return {"native_process_inventory_checked": True, "controller_or_watcher_present": False}


def checked_context(root, queue_path, state_path):
    plan, state = object_json(queue_path), object_json(state_path)
    if (
        plan.get("session_prefix") != PREFIX
        or plan.get("sessions") != list(OWNED)
        or plan.get("adopt_sessions", []) != []
        or state.get("session_prefix") != PREFIX
        or SESSION not in state.get("owned_sessions", [])
    ):
        raise RecoveryRefused("exact_owned_targeted_batch_required")
    jobs = plan.get("jobs")
    states = state.get("jobs")
    if type(jobs) is not list or type(states) is not dict:
        raise RecoveryRefused("owned_batch_job_inventory_missing")
    ids = [item.get("id") for item in jobs if type(item) is dict]
    if len(ids) != len(jobs) or len(ids) != len(set(ids)) or JOB_ID not in ids:
        raise RecoveryRefused("owned_batch_job_inventory_invalid")
    for job in jobs:
        recorded = states.get(job["id"])
        if type(recorded) is not dict or recorded.get("fingerprint") != fingerprint(job):
            raise RecoveryRefused("owned_batch_job_fingerprint_mismatch")
    job = jobs[ids.index(JOB_ID)]
    record = states[JOB_ID]
    if record.get("session") != SESSION or record.get("status") != "analyzing":
        raise RecoveryRefused("exact_C_original_analyzing_job_required")
    return job, record


def worker(request):
    from experiments.runners.lost_runtime_recovery import retire_lost_registration

    root = Path(request["root"]).resolve()
    queue_path, state_path = Path(request["queue"]), Path(request["state"])

    def checkpoint(root, job, state, session):
        no_active_owners()
        if (
            file_sha(queue_path) != request["queue_sha256"]
            or file_sha(state_path) != request["state_sha256"]
            or job != request["job"]
            or state != request["job_state"]
            or session != SESSION
        ):
            raise RecoveryRefused("owned_context_CAS_changed")
        current_job, current_state = checked_context(root, queue_path, state_path)
        if current_job != job or current_state != state:
            raise RecoveryRefused("owned_context_changed")
        return check_collected_full(root, job, state, session)

    return retire_lost_registration(
        SESSION,
        root=root,
        job=request["job"],
        state=request["job_state"],
        checkpoint_check=checkpoint,
    )


def run(root, queue_path, state_path, *, apply=False):
    if type(apply) is not bool:
        raise RecoveryRefused("strict_boolean_apply_required")
    root, queue_path, state_path = (
        Path(root).resolve(),
        Path(queue_path).resolve(),
        Path(state_path).resolve(),
    )
    no_active_owners()
    with contextlib.ExitStack() as stack:
        stack.enter_context(StateLock(state_path.with_suffix(".watchdog.lock")))
        stack.enter_context(StateLock(state_path.with_suffix(".lock")))
        no_active_owners()
        queue_sha, state_sha = file_sha(queue_path), file_sha(state_path)
        job, record = checked_context(root, queue_path, state_path)
        proof = check_collected_full(root, job, record, SESSION)
        result = {"status": "transport_verified_no_registration_write", "session": SESSION}
        if apply:
            from experiments.runners.artifact_transport import _kernel_health_command

            request = {
                "root": str(root),
                "queue": str(queue_path),
                "state": str(state_path),
                "queue_sha256": queue_sha,
                "state_sha256": state_sha,
                "job": job,
                "job_state": record,
            }
            program = (
                "import json,sys;from pathlib import Path;request=json.load(sys.stdin);"
                "root=Path(request['root']);sys.path[:0]=[str(root),str(root/'src')];"
                "from scripts.retire_targeted_lost_runtime_20261007 import worker;"
                "print(json.dumps(worker(request)))"
            )
            completed = subprocess.run(
                [_kernel_health_command(SESSION, 15)[0], "-c", program],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if completed.returncode != 0 or len(completed.stdout or "") > 16384:
                raise RecoveryRefused("CLI_retirement_worker_failed")
            result = json.loads(completed.stdout)
            if (
                type(result) is not dict
                or result.get("session") != SESSION
                or result.get("status") not in {"preserved", "retired_stale_local_registration"}
            ):
                raise RecoveryRefused("CLI_retirement_worker_reply_invalid")
            if result["status"] == "retired_stale_local_registration" and (
                set(result)
                != {
                    "status",
                    "session",
                    "assignment_get_observations",
                    "exact_kernel_http_status",
                    "endpoint_sha256",
                    "checkpoint",
                    "remote_runtime_deleted",
                }
                or result.get("remote_runtime_deleted") is not False
                or type(result.get("assignment_get_observations")) is not int
                or result["assignment_get_observations"] != 2
                or type(result.get("exact_kernel_http_status")) is not int
                or result["exact_kernel_http_status"] != 404
                or not re.fullmatch(r"[0-9a-f]{64}", result.get("endpoint_sha256", ""))
                or result.get("checkpoint") != proof
            ):
                raise RecoveryRefused("CLI_retirement_worker_proof_invalid")
            if result["status"] == "preserved" and (
                set(result) != {"status", "session", "reason_code"}
                or not re.fullmatch(r"[A-Za-z0-9_]{1,128}", result.get("reason_code", ""))
            ):
                raise RecoveryRefused("CLI_retirement_worker_unsafe_reply")
        if file_sha(queue_path) != queue_sha or file_sha(state_path) != state_sha:
            raise RecoveryRefused("owned_queue_or_scientific_state_changed")
        receipt = {
            **result,
            "schema_version": 1,
            "apply": apply,
            "result": result,
            "transport_proof": proof,
            "queue_sha256": queue_sha,
            "state_sha256": state_sha,
            "utility_source_sha256": file_sha(root / SCRIPT),
            "scientific_status_changed": False,
            "queue_changed": False,
            "remote_runtime_deleted": False,
            "checkpoint": proof,
        }
        if apply:
            from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed

            relative = (
                "results/analysis/targeted_validation_20261007/runtime_retirement/"
                + JOB_ID
                + "_"
                + sha(json.dumps(receipt, sort_keys=True).encode())[:12]
                + ".json"
            )
            save_fixed(
                root / relative, (json.dumps(receipt, indent=2, ensure_ascii=False) + "\n").encode()
            )
            receipt["receipt_path"] = relative
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        result = run(ROOT, args.queue, args.state, apply=args.apply)
    except Exception as error:
        result = {
            "status": "preserved",
            "session": SESSION,
            "reason_code": str(error)
            if isinstance(error, RecoveryRefused)
            else "verification_failed_" + type(error).__name__,
            "scientific_status_changed": False,
            "queue_changed": False,
            "remote_runtime_deleted": False,
        }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
