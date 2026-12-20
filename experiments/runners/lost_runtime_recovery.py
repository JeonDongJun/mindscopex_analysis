"""Narrow, fail-closed retirement of a lost runtime's stale local registration.

There is no remote deletion, allocation, cell execution, success promotion, or
execution-status rewrite here. A preserved checkpoint is a separate diagnostic;
it never replaces verified full artifact collection. All network callbacks are
bounded read-only GETs, executed only by an explicitly restarted supervisor.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import time
import tomllib
import zipfile
from pathlib import Path

CHECKPOINT_FILES = {
    "config_snapshot.json",
    "runtime.json",
    "baselines.json",
    "responses.json",
    "summary.json",
    "progress.json",
    "job.log",
}
CHECKPOINT_STATUS = "compute_complete_checkpoint_only_transport_unverified"


class RecoveryRefused(ValueError):
    """Expose a short reason code, never credentials or arbitrary server text."""


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def relative_file(root, relative):
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise RecoveryRefused("unsafe_evidence_path")
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.exists():
        raise RecoveryRefused("missing_evidence_path")
    return target


def object_json(path):
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise RecoveryRefused("evidence_not_object")
    return payload


def typed_attempts(rows):
    if not isinstance(rows, list) or not rows:
        raise RecoveryRefused("missing_attempt_keys")
    keys = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("case_id"), str)
            or not row["case_id"]
            or row.get("enable_thinking") is not True
            or type(row.get("seed")) is not int
            or row["seed"] != 42
        ):
            raise RecoveryRefused("invalid_typed_attempt_key")
        keys.append((row["case_id"], True, 42))
    if len(keys) != len(set(keys)):
        raise RecoveryRefused("duplicate_attempt_key")
    return set(keys)


def preserved_checkpoint(root, job, state, session):
    """Recheck copied bytes, original submitted input, and full 4096 predecessor."""
    root = Path(root).resolve()
    directory = root / "results/analysis/greedy_20261006/checkpoint_recoveries" / job["id"]
    if not directory.resolve().is_relative_to(root):
        raise RecoveryRefused("unsafe_checkpoint_directory")
    manifest_path = directory / "recovery_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = object_json(manifest_path)
    expected_relative = directory.relative_to(root).as_posix()
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("status") != CHECKPOINT_STATUS
        or manifest.get("job_id") != job["id"]
        or manifest.get("session") != session
        or state.get("session") != session
        or manifest.get("recovery_directory") != expected_relative
        or manifest.get("full_verified_success") is not False
        or manifest.get("checkpoint_files_unmodified") is not True
        or not isinstance(manifest.get("files"), dict)
        or set(manifest["files"]) != CHECKPOINT_FILES
    ):
        raise RecoveryRefused("checkpoint_manifest_identity_invalid")
    payloads = {}
    for name in CHECKPOINT_FILES:
        raw = (directory / name).read_bytes()
        recorded = manifest["files"][name]
        if (
            not isinstance(recorded, dict)
            or type(recorded.get("size_bytes")) is not int
            or recorded["size_bytes"] != len(raw)
            or recorded.get("sha256") != sha256(raw)
        ):
            raise RecoveryRefused("checkpoint_file_hash_mismatch")
        if name != "job.log":
            payloads[name] = json.loads(raw)
    run = relative_file(root, manifest.get("source_run_directory"))
    if not run.is_relative_to(root / "results/runs") or run != Path(state["run_dir"]).resolve():
        raise RecoveryRefused("checkpoint_source_run_mismatch")
    config_bytes = (run / "config.toml").read_bytes()
    if (
        sha256(config_bytes) != manifest.get("submitted_config_sha256")
        or config_bytes != relative_file(root, job["config"]).read_bytes()
    ):
        raise RecoveryRefused("submitted_config_hash_mismatch")
    config = tomllib.loads(config_bytes.decode())
    gen = config["generation"]
    policy = {
        "do_sample": False,
        "num_beams": 1,
        "decoding": "greedy",
        "temperature": None,
        "sampling_parameters": None,
    }
    if (
        json.dumps(config, sort_keys=True)
        != json.dumps(payloads["config_snapshot.json"], sort_keys=True)
        or config["run"].get("name") != job["id"]
        or config["run"].get("job") != "cohort_reasoning_behavior"
        or config["model"].get("id") != "Qwen/Qwen3.5-27B"
        or gen.get("enable_thinking") is not True
        or gen.get("do_sample") is not False
        or type(gen.get("num_beams")) is not int
        or gen["num_beams"] != 1
        or gen.get("seeds") != [42]
        or type(gen.get("max_new_tokens")) is not int
        or gen["max_new_tokens"] != 8192
    ):
        raise RecoveryRefused("checkpoint_execution_recipe_mismatch")
    launcher = object_json(run / "launcher_manifest.json")
    if (
        launcher.get("session") != session
        or Path(launcher.get("config", "")).resolve() != (root / job["config"]).resolve()
        or launcher.get("payload", {}).get("run_name") != job["id"]
    ):
        raise RecoveryRefused("checkpoint_launcher_identity_mismatch")
    source_zip = (run / "source.zip").read_bytes()
    if sha256(source_zip) != manifest.get("source_input_zip_sha256"):
        raise RecoveryRefused("checkpoint_source_input_zip_mismatch")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None:
            raise RecoveryRefused("checkpoint_input_zip_crc_failed")
        cohort_path, selection_path = (
            config["probe"][field] for field in ("cohort_path", "case_selection_path")
        )
        cohort_raw, selection_raw = archive.read(cohort_path), archive.read(selection_path)
        if (
            manifest.get("cohort_path") != cohort_path
            or manifest.get("selection_path") != selection_path
            or sha256(cohort_raw) != manifest.get("cohort_sha256")
            or sha256(cohort_raw) != config["provenance"].get("cohort_sha256")
            or sha256(selection_raw) != manifest.get("selection_sha256")
        ):
            raise RecoveryRefused("checkpoint_submitted_inputs_mismatch")
    cohort, selection = json.loads(cohort_raw), json.loads(selection_raw)
    cases = {}
    for pair in cohort["pairs"]:
        for condition in ("trap", "clean"):
            row = pair[condition]
            if row["case_id"] in cases:
                raise RecoveryRefused("duplicate_submitted_case")
            cases[row["case_id"]] = {
                **row,
                "pair_id": pair["pair_id"],
                "target_type": pair["primary_type"],
                "semantic_group": pair["semantic_group"],
                "split": pair["split"],
                "dataset": pair["dataset"],
            }
    expected = typed_attempts(manifest.get("expected_attempt_keys"))
    requested = typed_attempts(selection.get("attempt_keys"))
    selected_ids = selection.get("case_ids")
    if (
        len(expected) != 4
        or expected != requested
        or not isinstance(selected_ids, list)
        or len(selected_ids) != len(set(selected_ids))
        or set(selected_ids) != {key[0] for key in expected}
        or not set(selected_ids) <= set(cases)
    ):
        raise RecoveryRefused("checkpoint_exact_four_attempts_mismatch")
    rows = payloads["baselines.json"]
    if typed_attempts(rows) != expected:
        raise RecoveryRefused("checkpoint_attempt_inventory_incomplete")
    for row in rows:
        original = cases[row["case_id"]]
        if (
            any(
                row.get(field) != original.get(field)
                for field in (
                    "prompt",
                    "correct_answer",
                    "lure_answer",
                    "pair_id",
                    "target_type",
                    "semantic_group",
                    "split",
                    "condition",
                    "dataset",
                )
            )
            or row.get("model_id") != config["model"]["id"]
            or type(row.get("token_budget")) is not int
            or row["token_budget"] != 8192
            or row.get("effective_generation_policy") != policy
            or row.get("mode") != "thinking"
            or not isinstance(row.get("raw_text"), str)
            or type(row.get("hit_max_tokens")) is not bool
            or type(row.get("valid_complete_answer")) is not bool
            or row.get("scoring_status")
            not in {"completed", "truncated", "invalid_protocol", "invalid_format"}
            or row["valid_complete_answer"] != (row["scoring_status"] == "completed")
            or row["hit_max_tokens"] != (row["scoring_status"] == "truncated")
        ):
            raise RecoveryRefused("checkpoint_row_identity_or_completion_invalid")
    progress, summary, runtime = (
        payloads[name] for name in ("progress.json", "summary.json", "runtime.json")
    )
    if (
        payloads["responses.json"] != []
        or progress.get("stage") != "complete"
        or any(
            type(progress.get(key)) is not int or progress[key] != 4
            for key in ("completed", "total", "n_baselines")
        )
        or type(progress.get("n_responses")) is not int
        or progress["n_responses"] != 0
        or type(summary.get("n_baselines")) is not int
        or summary["n_baselines"] != 4
        or type(summary.get("n_interventions")) is not int
        or summary["n_interventions"] != 0
        or type(summary.get("n_cases")) is not int
        or summary["n_cases"] != 4
        or runtime.get("model_id") != config["model"]["id"]
        or runtime.get("seeds") != [42]
        or runtime.get("modes") != [True]
        or runtime.get("max_new_tokens") != 8192
        or runtime.get("effective_generation_policy") != policy
        or summary.get("effective_generation_policy") != policy
        or not re.search(rb"\bDONE\b", (directory / "job.log").read_bytes())
    ):
        raise RecoveryRefused("checkpoint_completion_evidence_mismatch")
    validation = manifest.get("content_validation", {})
    if (
        not isinstance(validation, dict)
        or any(
            validation.get(key) is not True
            for key in (
                "all_expected_attempts_present",
                "progress_complete",
                "summary_counts_match",
                "raw_parser_and_strict_scoring_recomputed",
            )
        )
        or type(validation.get("unique_typed_attempts")) is not int
        or validation["unique_typed_attempts"] != 4
    ):
        raise RecoveryRefused("checkpoint_independent_review_missing")
    budget_run = relative_file(root, manifest.get("source_budget_run_directory"))
    if not budget_run.is_relative_to(root / "results/runs"):
        raise RecoveryRefused("unsafe_budget_source_run")
    budget_receipt_bytes = (budget_run / "collection_receipt.json").read_bytes()
    if sha256(budget_receipt_bytes) != manifest.get("source_budget_collection_receipt_sha256"):
        raise RecoveryRefused("budget_source_receipt_hash_mismatch")
    budget, receipt = verified_budget_source(
        budget_run,
        (
            "baselines.json",
            "responses.json",
            "summary.json",
            "config_snapshot.json",
            "progress.json",
            "runtime.json",
            "artifact_manifest.json",
        ),
    )
    if receipt["archive_sha256"] != manifest.get("source_budget_archive_sha256"):
        raise RecoveryRefused("budget_source_archive_hash_mismatch")
    budget_config = tomllib.loads((budget_run / "config.toml").read_text(encoding="utf-8"))
    if (
        json.dumps(budget_config, sort_keys=True)
        != json.dumps(budget["config_snapshot.json"], sort_keys=True)
        or budget_config["run"]["name"] != config["provenance"].get("source_job")
        or budget_config["model"]["id"] != config["model"]["id"]
        or budget_config["generation"].get("system_prompt") != gen.get("system_prompt")
        or budget_config["generation"].get("thinking_max_new_tokens") != 4096
        or type(budget["artifact_manifest.json"].get("job_returncode")) is not int
        or budget["artifact_manifest.json"]["job_returncode"] != 0
    ):
        raise RecoveryRefused("budget_source_recipe_mismatch")
    original_truncated = typed_attempts(
        [
            row
            for row in budget["baselines.json"]
            if row.get("enable_thinking") is True and row.get("hit_max_tokens") is True
        ]
    )
    if original_truncated != expected:
        raise RecoveryRefused("budget_source_exact_truncated_subset_mismatch")
    if manifest_path.read_bytes() != manifest_bytes:
        raise RecoveryRefused("checkpoint_manifest_changed_during_verification")
    return {
        "manifest_path": manifest_path.relative_to(root).as_posix(),
        "manifest_sha256": sha256(manifest_bytes),
        "completed_attempts": 4,
        "status": CHECKPOINT_STATUS,
        "full_verified_success": False,
        "source_run_directory": manifest["source_run_directory"],
    }


def verified_budget_source(run, required):
    """Stdlib-only full-source collection verification for the controller venv."""
    receipt = object_json(run / "collection_receipt.json")
    status = object_json(run / "collection_status.json")
    execution = object_json(run / "exec_status.json")
    raw = (run / "artifacts.zip").read_bytes()
    if (
        receipt.get("scope") != "full"
        or status.get("status") != "collected"
        or status.get("compute_status") != "validated_complete"
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("done_marker_seen") is not True
        or execution.get("failure_codes")
        or receipt.get("archive_sha256") != sha256(raw)
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != len(raw)
        or execution.get("archive_sha256") != sha256(raw)
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest")
    ):
        raise RecoveryRefused("budget_source_not_verified_full_collection")
    payloads = {}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        if archive.testzip() is not None:
            raise RecoveryRefused("budget_source_zip_crc_failed")
        for name in required:
            content = (run / "artifacts" / name).read_bytes()
            recorded = receipt.get("json_files", {}).get(name, {})
            if (
                archive.read(name) != content
                or recorded.get("sha256") != sha256(content)
                or type(recorded.get("size")) is not int
                or recorded["size"] != len(content)
            ):
                raise RecoveryRefused("budget_source_critical_file_unverified")
            payloads[name] = json.loads(content)
    if (
        type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != len(payloads["baselines.json"])
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != len(payloads["responses.json"])
        or payloads["progress.json"].get("stage") != "complete"
        or type(payloads["progress.json"].get("completed")) is not int
        or type(payloads["progress.json"].get("total")) is not int
        or payloads["progress.json"]["total"] <= 0
        or payloads["progress.json"].get("completed") != payloads["progress.json"].get("total")
    ):
        raise RecoveryRefused("budget_source_full_ledger_incomplete")
    return payloads, receipt


def assignment_endpoints(assignments):
    from scripts.refresh_colab_proxy_tokens import value

    if not isinstance(assignments, (list, tuple)):
        raise RecoveryRefused("assignment_get_not_a_valid_inventory")
    endpoints = []
    for record in assignments:
        endpoint = value(record, "endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise RecoveryRefused("assignment_inventory_identity_missing")
        endpoints.append(endpoint)
    if len(set(endpoints)) != len(endpoints):
        raise RecoveryRefused("duplicate_assignment_endpoint")
    return set(endpoints)


def retire_lost_registration(
    session,
    *,
    root,
    job,
    state,
    store=None,
    fetch_assignments=None,
    probe=None,
    checkpoint_check=None,
    now=None,
):
    """Retire exactly one stale cache row while holding the shared cache lock.

    The caller must own/quarantine the session and hold its supervisor state lock.
    Two identical successful fresh assignment GET inventories bracket a cached-token
    kernel GET404. Cache identity is reread before writing. Unknown/expired credentials,
    presence, a changed inventory or changed identity always preserve the registration.
    """
    from scripts.refresh_colab_proxy_tokens import (
        RefreshCandidate,
        fetch_existing_assignments,
        probe_fresh_connection,
        token_expiry,
    )

    fetch_assignments = fetch_assignments or fetch_existing_assignments
    probe = probe or probe_fresh_connection
    checkpoint_check = checkpoint_check or preserved_checkpoint
    clock = now if callable(now) else (lambda: time.time() if now is None else now)
    try:
        if store is None:
            from colab_cli.state import StateStore

            store = StateStore()
        checkpoint = checkpoint_check(root, job, state, session)
        with store._lock_exclusive() as stream:
            stream.seek(0)
            records = json.loads(stream.read())
            if not isinstance(records, dict) or not isinstance(records.get(session), dict):
                raise RecoveryRefused("cached_exact_session_missing")
            original = copy.deepcopy(records[session])
            if (
                original.get("name") != session
                or any(
                    not isinstance(original.get(key), str) or not original[key]
                    for key in ("endpoint", "kernel_id", "token", "url")
                )
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", original["kernel_id"])
            ):
                raise RecoveryRefused("cached_connection_identity_incomplete")
            expiry = token_expiry(original["token"])
            if expiry is None or expiry <= clock() + 30:
                raise RecoveryRefused("cached_token_expiry_unknown_or_unsafe")
            candidate = RefreshCandidate(
                session,
                original["endpoint"],
                original["kernel_id"],
                original["token"],
                original["url"],
                original["token"],
                original["url"],
            )
            first = assignment_endpoints(fetch_assignments())
            if original["endpoint"] in first:
                raise RecoveryRefused("cached_endpoint_still_assigned")
            health = probe(candidate)
            if (
                not isinstance(health, dict)
                or type(health.get("http_status")) is not int
                or health["http_status"] != 404
            ):
                raise RecoveryRefused("exact_cached_kernel_not_confirmed_404")
            second = assignment_endpoints(fetch_assignments())
            if second != first or original["endpoint"] in second:
                raise RecoveryRefused("assignment_inventory_changed_or_endpoint_reappeared")
            if expiry <= clock() + 30:
                raise RecoveryRefused("cached_token_expired_during_verification")
            repeated = checkpoint_check(root, job, state, session)
            if repeated != checkpoint:
                raise RecoveryRefused("checkpoint_evidence_changed_during_absence_check")
            stream.seek(0)
            latest = json.loads(stream.read())
            if not isinstance(latest, dict) or latest.get(session) != original:
                raise RecoveryRefused("cached_connection_changed_before_retirement")
            updated = copy.deepcopy(latest)
            del updated[session]
            store._write_data(stream, json.dumps(updated, ensure_ascii=False, indent=2))
        return {
            "status": "retired_stale_local_registration",
            "session": session,
            "assignment_get_observations": 2,
            "exact_kernel_http_status": 404,
            "endpoint_sha256": sha256(original["endpoint"].encode()),
            "checkpoint": checkpoint,
            "remote_runtime_deleted": False,
        }
    except Exception as error:
        return {
            "status": "preserved",
            "session": session,
            "reason_code": str(error)
            if isinstance(error, RecoveryRefused)
            else "verification_failed_" + type(error).__name__,
        }


def retire_lost_registration_via_cli(session, *, root, job, state, command=None):
    """Use the CLI's interpreter, not the stdlib-only supervisor interpreter."""
    from experiments.runners.artifact_transport import _kernel_health_command

    script = (
        "import json,sys;from pathlib import Path;"
        "request=json.load(sys.stdin);root=Path(request['root']);"
        "sys.path[:0]=[str(root),str(root/'src')];"
        "from experiments.runners.lost_runtime_recovery import retire_lost_registration;"
        "result=retire_lost_registration(request['session'],root=root,job=request['job'],"
        "state=request['state']);print(json.dumps(result,separators=(',',':')))"
    )
    try:
        runner = command or subprocess.run
        result = runner(
            [_kernel_health_command(session, 15)[0], "-c", script],
            input=json.dumps(
                {"root": str(Path(root).resolve()), "session": session, "job": job, "state": state}
            ),
            capture_output=True,
            text=True,
            check=False,
            timeout=55,
        )
        if result.returncode != 0 or len(result.stdout or "") > 8192:
            raise RecoveryRefused("cli_recovery_adapter_failed")
        payload = json.loads(result.stdout or "")
        if (
            not isinstance(payload, dict)
            or payload.get("session") != session
            or payload.get("status") not in {"preserved", "retired_stale_local_registration"}
        ):
            raise RecoveryRefused("cli_recovery_adapter_invalid_reply")
        if payload["status"] == "preserved":
            if (
                set(payload) != {"status", "session", "reason_code"}
                or not isinstance(payload["reason_code"], str)
                or not re.fullmatch(r"[A-Za-z0-9_]{1,128}", payload["reason_code"])
            ):
                raise RecoveryRefused("cli_recovery_adapter_unsafe_reply")
        elif (
            set(payload)
            != {
                "status",
                "session",
                "assignment_get_observations",
                "exact_kernel_http_status",
                "endpoint_sha256",
                "checkpoint",
                "remote_runtime_deleted",
            }
            or type(payload["assignment_get_observations"]) is not int
            or payload["assignment_get_observations"] != 2
            or type(payload["exact_kernel_http_status"]) is not int
            or payload["exact_kernel_http_status"] != 404
            or payload["remote_runtime_deleted"] is not False
            or not isinstance(payload["endpoint_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", payload["endpoint_sha256"])
            or not isinstance(payload["checkpoint"], dict)
            or payload["checkpoint"].get("full_verified_success") is not False
            or type(payload["checkpoint"].get("completed_attempts")) is not int
            or payload["checkpoint"]["completed_attempts"] != 4
            or payload["checkpoint"].get("status") != CHECKPOINT_STATUS
            or set(payload["checkpoint"])
            != {
                "manifest_path",
                "manifest_sha256",
                "completed_attempts",
                "status",
                "full_verified_success",
                "source_run_directory",
            }
        ):
            raise RecoveryRefused("cli_recovery_adapter_unsafe_reply")
        return payload
    except Exception as error:
        return {
            "status": "preserved",
            "session": session,
            "reason_code": str(error)
            if isinstance(error, RecoveryRefused)
            else "cli_recovery_adapter_" + type(error).__name__,
        }
