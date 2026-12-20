"""Opt-in evidence for completed remote work after a local transport disconnect.

This never changes exec_status.json, stops a process, or contacts Colab. A
negative/local CLI return code stays a transport failure, not a fabricated zero.
Only a fully verified remote archive can establish separate compute completion.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import stat
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal, TypedDict

FAILURE = re.compile(r"\bJOB_FAILED\b")
ALLOWED_JOBS = {"sae_type_intervention", "cohort_reasoning_behavior"}
COMMON_FILES = {
    "artifact_manifest.json", "summary.json", "progress.json", "config_snapshot.json",
    "runtime.json", "baselines.json", "responses.json", "job.log",
}


class RecoveryResult(TypedDict):
    status: Literal["recovered_remote_complete"]
    compute_status: Literal["validated_remote_complete"]
    local_transport_status: Literal["failed"]
    original_cli_returncode: int
    normal_cli_success: Literal[False]
    remote_job_returncode: Literal[0]
    run_name: str
    job: str
    session: str
    original_cli_pid: int
    original_launcher_pid: int
    archive_sha256: str
    archive_bytes: int
    members_verified: int
    baseline_rows: int
    intervention_rows: int
    progress_complete: Literal[True]
    identity_mismatches: Literal[0]
    evidence_fingerprints: dict[str, str]


class RecoveryEvidenceError(ValueError):
    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


def require(condition, code):
    if not condition:
        raise RecoveryEvidenceError(code)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as error:
        raise RecoveryEvidenceError("required_json_unreadable") from error


def integer(value, *, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def fingerprints(run):
    names = ("config.toml", "launcher_manifest.json", "exec_status.json",
             "collection_receipt.json", "source.zip")
    result = {}
    for name in names:
        path = run / name
        if name == "source.zip" and not path.exists():
            continue
        require(path.is_file(), "local_fingerprint_file_missing")
        result[name] = digest_file(path)
    if (run / "remote_exec.log").is_file():
        result["remote_exec.log"] = digest_file(run / "remote_exec.log")
    return result


def remote_evidence(run_dir):
    """Verify the source of compute truth independently of a local CLI exit."""
    try:
        return _remote_evidence(run_dir)
    except RecoveryEvidenceError:
        raise
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
        # Malformed metadata is not a route to success or an unsanitized traceback.
        raise RecoveryEvidenceError("invalid_or_unreadable_recovery_evidence") from error


def _remote_evidence(run_dir):
    run = Path(run_dir).resolve()
    launch = json_file(run / "launcher_manifest.json")
    execution = json_file(run / "exec_status.json")
    receipt = json_file(run / "collection_receipt.json")
    collection = json_file(run / "collection_status.json")
    payload = launch.get("payload", {})
    name, job, session = payload.get("run_name"), payload.get("job"), launch.get("session")
    require(job in ALLOWED_JOBS and isinstance(name, str) and name
            and isinstance(session, str) and session, "unsupported_or_missing_run_identity")
    require(isinstance(execution.get("returncode"), int)
            and not isinstance(execution.get("returncode"), bool),
            "original_cli_returncode_missing")
    require(not execution.get("failure_codes"), "explicit_remote_job_failure")
    require(receipt.get("scope") == "full"
            and receipt.get("remote_file_manifest_available") is True,
            "verified_full_archive_required")
    require(not receipt.get("not_collected_from_full_manifest", []), "full_archive_members_missing")
    expected_remote = payload.get("remote_output_root", "").rstrip("/") + "/" + name
    require(collection.get("status") == "collected"
            and collection.get("session") == session
            and collection.get("remote_run_dir") == expected_remote,
            "collection_run_identity_mismatch")
    archive = run / "artifacts.zip"
    require(archive.is_file(), "verified_full_archive_required")
    archive_sha = digest_file(archive)
    require(archive_sha == receipt.get("archive_sha256")
            and archive.stat().st_size == receipt.get("archive_bytes"),
            "archive_receipt_sha_mismatch")
    if execution.get("archive_sha256") is not None:
        require(execution["archive_sha256"] == archive_sha, "original_archive_sha_mismatch")
    artifacts = run / "artifacts"
    files, json_data = {}, {}
    try:
        with zipfile.ZipFile(archive) as bundle:
            infos = [item for item in bundle.infolist() if not item.is_dir()]
            names = [item.filename for item in infos]
            require(len(names) == len(set(names)), "duplicate_zip_member")
            require(bundle.testzip() is None, "zip_crc_failed")
            required = COMMON_FILES | ({"identity_audit.json"} if job == "sae_type_intervention"
                                       else set())
            require(required.issubset(names), "required_archive_member_missing")
            for item in infos:
                relative = PurePosixPath(item.filename)
                require(not relative.is_absolute() and ".." not in relative.parts
                        and "\\" not in item.filename
                        and not stat.S_ISLNK(item.external_attr >> 16), "unsafe_zip_member")
                local = artifacts / Path(*relative.parts)
                require(local.resolve().is_relative_to(artifacts.resolve()) and local.is_file(),
                        "unpacked_archive_member_missing")
                digest = hashlib.sha256()
                size = 0
                with bundle.open(item) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(block)
                        digest.update(block)
                require(size == local.stat().st_size and digest.hexdigest() == digest_file(local),
                        "local_member_differs_from_archive")
                files[item.filename] = {"size": size, "sha256": digest.hexdigest()}
                if item.filename.endswith(".json"):
                    metadata = receipt.get("json_files", {}).get(item.filename)
                    require(metadata is not None
                            and all(metadata.get(k) == v for k, v in files[item.filename].items()),
                            "json_member_receipt_mismatch")
                    json_data[item.filename] = json_file(local)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise RecoveryEvidenceError("archive_verification_failed") from error
    manifest = json_data["artifact_manifest.json"]
    require(manifest.get("run_name") == name and manifest.get("job") == job
            and manifest.get("remote_run_dir") == expected_remote,
            "remote_manifest_identity_mismatch")
    require(integer(manifest.get("job_returncode")) and manifest["job_returncode"] == 0,
            "remote_manifest_reports_failure")
    records = manifest.get("files", [])
    require(isinstance(records, list) and all(isinstance(r, dict) for r in records)
            and len(records) == len({r.get("name") for r in records}),
            "invalid_remote_file_manifest")
    require({r.get("name") for r in records} == set(files) - {"artifact_manifest.json"},
            "remote_manifest_member_set_mismatch")
    for record in records:
        require(all(record.get(k) == v for k, v in files[record["name"]].items()),
                "remote_manifest_member_sha_mismatch")
    local_output = (run / "remote_exec.log").read_text(
        encoding="utf-8", errors="replace"
    ) if (run / "remote_exec.log").is_file() else ""
    job_output = (artifacts / "job.log").read_text(encoding="utf-8", errors="replace")
    require(FAILURE.search(local_output + "\n" + job_output) is None,
            "explicit_remote_job_failure")
    try:
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RecoveryEvidenceError("original_config_unreadable") from error
    snapshot = dict(json_data["config_snapshot.json"])
    snapshot.pop("effective_generation_policy", None)
    snapshot.pop("sae_operation", None)
    require(snapshot == config and config.get("run", {}).get("name") == name
            and config["run"].get("job") == job, "archived_config_identity_mismatch")
    if payload.get("source") == "archive":
        require((run / "source.zip").is_file(), "original_source_archive_missing")
    runtime, summary, progress = (json_data[n + ".json"] for n in
                                  ("runtime", "summary", "progress"))
    baselines, rows = json_data["baselines.json"], json_data["responses.json"]
    require(isinstance(baselines, list) and isinstance(rows, list)
            and all(isinstance(row, dict) for row in baselines + rows),
            "invalid_response_ledgers")
    model_id = config.get("model", {}).get("id")
    seeds = config.get("generation", {}).get("seeds", [42])
    require(isinstance(model_id, str) and model_id
            and isinstance(seeds, list) and seeds and all(integer(seed) for seed in seeds)
            and runtime.get("model_id") == model_id
            and runtime.get("generation_seeds", runtime.get("seeds")) == seeds,
            "runtime_model_or_seed_mismatch")
    require(all(r.get("model_id") == model_id and integer(r.get("seed"))
                and r.get("seed") in seeds
                for r in baselines + rows), "response_model_or_seed_mismatch")
    baseline_cases = {r.get("case_id") for r in baselines}
    require(all(isinstance(case, str) and case for case in baseline_cases)
            and all(r.get("case_id") in baseline_cases for r in rows),
            "response_case_identity_mismatch")
    baseline_keys = [(r.get("case_id"), r.get("seed"), r.get("enable_thinking"))
                     for r in baselines]
    require(len(baseline_keys) == len(set(baseline_keys)), "duplicate_baseline_response")
    require(all(integer(value) for value in (
                summary.get("n_baselines"), receipt.get("baseline_rows"),
                progress.get("n_baselines"), summary.get("n_interventions"),
                receipt.get("intervention_rows"), progress.get("n_responses")))
            and summary.get("n_baselines") == len(baselines)
            and receipt.get("baseline_rows") == len(baselines)
            and progress.get("n_baselines") == len(baselines)
            and summary.get("n_interventions") == len(rows)
            and receipt.get("intervention_rows") == len(rows)
            and progress.get("n_responses") == len(rows), "response_counts_mismatch")
    require(integer(summary.get("n_cases"), minimum=1)
            and len(baseline_cases) == summary["n_cases"],
            "case_counts_mismatch")
    require(progress.get("stage") == "complete" and integer(progress.get("total"), minimum=1)
            and integer(progress.get("completed"), minimum=1)
            and progress.get("completed") == progress["total"], "remote_progress_incomplete")
    require(integer(summary.get("identity_mismatches"))
            and summary["identity_mismatches"] == 0, "identity_control_failed")
    if job == "sae_type_intervention":
        layer = config["model"].get("layer")
        identity = json_data["identity_audit.json"]
        require(integer(layer) and integer(runtime.get("layer_zero_based"))
                and integer(summary.get("layer"))
                and runtime.get("layer_zero_based") == layer and summary.get("layer") == layer,
                "runtime_layer_mismatch")
        require(integer(identity.get("mismatches")) and identity["mismatches"] == 0
                and integer(identity.get("n")) and identity["n"] == len(baselines)
                and identity.get("all_cases_all_seeds") is True, "identity_control_failed")
        generated, reused = (summary.get("n_generated_interventions"),
                             summary.get("n_noop_reused"))
        require(integer(generated) and integer(reused) and generated + reused == len(rows),
                "generation_and_noop_counts_mismatch")
        require(all(r.get("enable_thinking") is False for r in baselines + rows),
                "response_thinking_mode_mismatch")
        done = re.compile(r"^DONE L" + re.escape(str(layer)) + r":\s*"
                          + str(len(rows)) + r" intervention rows\s*$", re.MULTILINE)
    else:
        require(summary.get("model_id") == model_id, "summary_model_mismatch")
        done = re.compile(r"^DONE " + re.escape(str(model_id)) + r":\s*"
                          + str(len(baselines)) + r" behavior responses\s*$", re.MULTILINE)
    require(done.search(job_output) is not None, "genuine_job_done_marker_missing")
    return {"run": run, "run_name": name, "job": job, "session": session,
            "original_cli_returncode": execution["returncode"],
            "remote_job_returncode": 0, "archive_sha256": archive_sha,
            "archive_bytes": archive.stat().st_size, "members_verified": len(files),
            "baseline_rows": len(baselines), "intervention_rows": len(rows),
            "progress_complete": True, "identity_mismatches": 0,
            "fingerprints": fingerprints(run)}


def record_disconnect_journal(run_dir, *, cli_pid, launcher_pid, original_cli_returncode,
                              apply=False):
    """Record observed transport evidence only; this function never sends a signal."""
    require(isinstance(apply, bool), "explicit_journal_write_boolean_required")
    evidence = remote_evidence(run_dir)
    require(integer(cli_pid, minimum=1) and integer(launcher_pid, minimum=1)
            and cli_pid != launcher_pid, "invalid_original_process_identity")
    require(isinstance(original_cli_returncode, int)
            and not isinstance(original_cli_returncode, bool)
            and original_cli_returncode != 0
            and original_cli_returncode == evidence["original_cli_returncode"],
            "original_cli_returncode_mismatch")
    journal = {"schema_version": 1, "event_type": "local_execution_transport_disconnected",
               "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
               "run_name": evidence["run_name"], "job": evidence["job"],
               "session": evidence["session"], "local_run_directory_name": evidence["run"].name,
               "original_cli_returncode": original_cli_returncode,
               "original_cli_pid": cli_pid, "original_launcher_pid": launcher_pid,
               "source_fingerprints": evidence["fingerprints"],
               "verified_remote_archive_sha256": evidence["archive_sha256"],
               "remote_job_returncode": 0,
               "interpretation": "Remote compute completed; original local CLI transport failed."}
    path = evidence["run"] / "transport_disconnect.json"
    if path.exists():
        previous = json_file(path)
        require(isinstance(previous, dict), "invalid_disconnect_journal")
        require({k: v for k, v in previous.items() if k != "recorded_at"}
                == {k: v for k, v in journal.items() if k != "recorded_at"},
                "refusing_changed_disconnect_journal")
        return previous
    if apply:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".transport_disconnect-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(journal, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            require(not path.exists(), "disconnect_journal_created_concurrently")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return journal


def verify_recovered_remote_completion(run_dir: str | Path, *, allow_transport_disconnect=False,
                                       journal_path: str | Path | None = None) -> RecoveryResult:
    evidence = remote_evidence(run_dir)
    require(evidence["original_cli_returncode"] != 0, "not_a_transport_failure_recovery")
    require(allow_transport_disconnect is True, "explicit_transport_recovery_opt_in_required")
    journal = json_file(journal_path or evidence["run"] / "transport_disconnect.json")
    require(isinstance(journal, dict), "invalid_disconnect_journal")
    require(integer(journal.get("schema_version"), minimum=1)
            and journal["schema_version"] == 1
            and journal.get("event_type") == "local_execution_transport_disconnected",
            "invalid_disconnect_journal")
    require(integer(journal.get("original_cli_pid"), minimum=1)
            and integer(journal.get("original_launcher_pid"), minimum=1)
            and journal["original_cli_pid"] != journal["original_launcher_pid"],
            "invalid_original_process_identity")
    require(all(journal.get(key) == evidence[key] for key in
                ("run_name", "job", "session", "original_cli_returncode"))
            and journal.get("local_run_directory_name") == evidence["run"].name,
            "disconnect_journal_run_identity_mismatch")
    require(journal.get("source_fingerprints") == evidence["fingerprints"]
            and journal.get("verified_remote_archive_sha256") == evidence["archive_sha256"]
            and integer(journal.get("remote_job_returncode"))
            and journal["remote_job_returncode"] == 0,
            "disconnect_journal_fingerprint_mismatch")
    return {"status": "recovered_remote_complete", "compute_status": "validated_remote_complete",
            "local_transport_status": "failed", "original_cli_returncode":
            evidence["original_cli_returncode"], "normal_cli_success": False,
            "remote_job_returncode": 0, "run_name": evidence["run_name"],
            "job": evidence["job"], "session": evidence["session"],
            "original_cli_pid": journal["original_cli_pid"],
            "original_launcher_pid": journal["original_launcher_pid"],
            "archive_sha256": evidence["archive_sha256"],
            "archive_bytes": evidence["archive_bytes"],
            "members_verified": evidence["members_verified"],
            "baseline_rows": evidence["baseline_rows"],
            "intervention_rows": evidence["intervention_rows"],
            "progress_complete": True, "identity_mismatches": 0,
            "evidence_fingerprints": evidence["fingerprints"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--allow-transport-disconnect", action="store_true")
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--record-disconnect", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--cli-pid", type=int)
    parser.add_argument("--launcher-pid", type=int)
    parser.add_argument("--original-cli-returncode", type=int)
    args = parser.parse_args()
    if args.apply and not args.record_disconnect:
        parser.error("--apply only writes an explicitly requested disconnect journal")
    try:
        if args.record_disconnect:
            result = record_disconnect_journal(
                args.run_dir, cli_pid=args.cli_pid, launcher_pid=args.launcher_pid,
                original_cli_returncode=args.original_cli_returncode, apply=args.apply,
            )
        else:
            result = verify_recovered_remote_completion(
                args.run_dir, allow_transport_disconnect=args.allow_transport_disconnect,
                journal_path=args.journal,
            )
        print(json.dumps(result, ensure_ascii=False))
    except (RecoveryEvidenceError, OSError, KeyError, TypeError) as error:
        code = (error.reason_code if isinstance(error, RecoveryEvidenceError)
                else type(error).__name__)
        print(json.dumps({"status": "recovery_refused", "reason_code": code}))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
