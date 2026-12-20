"""Exact-owned idle runtime recovery for the October 31 factorial campaign.

Only a stale local CLI registration is retired. This module never allocates,
deletes a remote runtime, executes a cell, or promotes scientific results.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

OWNED = frozenset(f"jfactor1031-{letter}" for letter in "abcd")
BLOCKING = frozenset({
    "running", "launching", "collecting", "analyzing", "awaiting_collection",
    "collect_wait", "analysis_wait", "analysis_waiting", "awaiting_remote_completion",
    "compute_complete_awaiting_collection",
})
MAX_RECOVERY_ATTEMPTS = 8
LOST_PROTECTED_STATUSES = frozenset({"awaiting_collection", "awaiting_remote_completion"})


def assert_owned_idle(state, name):
    """Collection, analysis and foreign registrations always take precedence."""
    if (name not in OWNED or name not in state.get("owned_sessions", [])
            or name in state.get("active_sessions", {})
            or name in state.get("protected_sessions", {})
            or name in state.get("analysis_waiting", {})):
        raise ValueError("exact_owned_idle_unprotected_session_required")
    for row in state.get("jobs", {}).values():
        if row.get("session") == name and row.get("status") in BLOCKING:
            raise ValueError("active_or_uncollected_job_must_be_preserved")


def local_pid_alive(pid):
    if pid is None:
        return False
    if type(pid) is not int or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True


def assert_protected_loss_candidate(state, name, job_id):
    """Only an exact uncollected job with no surviving local process qualifies."""
    row = state.get("jobs", {}).get(job_id)
    if (name not in OWNED or name not in state.get("owned_sessions", [])
            or state.get("protected_sessions", {}).get(name) != job_id
            or name in state.get("active_sessions", {})
            or name in state.get("analysis_waiting", {})
            or not isinstance(row, dict) or row.get("session") != name
            or row.get("status") not in LOST_PROTECTED_STATUSES
            or local_pid_alive(row.get("pid"))):
        raise ValueError("exact_protected_uncollected_inactive_job_required")
    for other_id, other in state.get("jobs", {}).items():
        if (other_id != job_id and other.get("session") == name
                and other.get("status") in BLOCKING):
            raise ValueError("another_uncollected_job_claims_session")
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def receipt_path(state_path, name, job_id):
    job_hash = hashlib.sha256(job_id.encode()).hexdigest()[:24]
    return state_path.parent / "runtime_absence_receipts" / f"{name}-{job_hash}.json"


def validate_absence_receipt(payload, name, job_id, state_hash):
    expected = {
        "schema_version", "session", "job_id", "job_state_sha256", "endpoint_sha256",
        "kernel_id_sha256", "assignment_absence_reads", "exact_kernel_http_status",
        "remote_runtime_mutated", "full_verified_success", "proof_created_unix",
    }
    if (not isinstance(payload, dict) or set(payload) != expected
            or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1
            or payload.get("session") != name or payload.get("job_id") != job_id
            or payload.get("job_state_sha256") != state_hash
            or payload.get("remote_runtime_mutated") is not False
            or payload.get("full_verified_success") is not False
            or type(payload.get("assignment_absence_reads")) is not int
            or payload["assignment_absence_reads"] != 2
            or type(payload.get("exact_kernel_http_status")) is not int
            or payload["exact_kernel_http_status"] != 404
            or type(payload.get("proof_created_unix")) not in (int, float)
            or payload["proof_created_unix"] <= 0):
        raise ValueError("durable_runtime_absence_receipt_invalid")
    for key in ("job_state_sha256", "endpoint_sha256", "kernel_id_sha256"):
        if (not isinstance(payload.get(key), str)
                or not re.fullmatch("[0-9a-f]{64}", payload[key])):
            raise ValueError("durable_runtime_absence_receipt_hash_invalid")


def protected_reply(name, job_id, path, payload):
    raw = path.read_bytes()
    if json.loads(raw) != payload:
        raise ValueError("durable_runtime_absence_receipt_readback_failed")
    return {"session": name, "status": "retired_stale_local_registration",
            "job_id": job_id, "absence_receipt": str(path),
            "absence_receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "assignment_absence_reads": 2, "exact_kernel_http_status": 404,
            "endpoint_sha256": payload["endpoint_sha256"],
            "remote_runtime_mutated": False}


def endpoints(assignments):
    from scripts.refresh_colab_proxy_tokens import value

    if not isinstance(assignments, list):
        raise ValueError("successful_assignment_list_required")
    rows = [value(item, "endpoint") for item in assignments]
    if (any(not isinstance(item, str) or not item for item in rows)
            or len(rows) != len(set(rows))):
        raise ValueError("assignment_inventory_identity_invalid")
    return set(rows)


def verify_absence(expected, first, second, health):
    if (not isinstance(expected, dict) or expected.get("name") not in OWNED
            or any(not isinstance(expected.get(key), str) or not expected[key]
                   for key in ("endpoint", "kernel_id", "token", "url"))
            or expected.get("running")):
        raise ValueError("exact_nonrunning_cached_connection_required")
    before, after = endpoints(first), endpoints(second)
    if before != after or expected["endpoint"] in before:
        raise ValueError("two_unchanged_absent_assignment_inventories_required")
    if (not isinstance(health, dict) or health.get("source") != "jupyter_rest"
            or health.get("health_code") != "remote_kernel_missing"
            or type(health.get("http_status")) is not int
            or health["http_status"] != 404 or health.get("local_running") is not False):
        raise ValueError("exact_kernel_404_no_local_execution_required")


def retire_idle_registration(name, state_path, *, apply=False, store=None,
                             fetch_assignments=None, probe=None, protected_job_id=None):
    """Bracket an exact GET404 with authenticated assignment inventories.

    The cache compare-and-swap and a second state ownership check occur under
    the CLI's stable lock; every unrelated row and unknown field is preserved.
    """
    from scripts.refresh_colab_proxy_tokens import fetch_existing_assignments

    state_path = Path(state_path)
    def load():
        return json.loads(state_path.read_bytes())
    state_hash = None
    if protected_job_id is None:
        assert_owned_idle(load(), name)
    else:
        if not apply or not isinstance(protected_job_id, str) or not protected_job_id:
            raise ValueError("protected_loss_retirement_requires_explicit_job_and_apply")
        state_hash = assert_protected_loss_candidate(load(), name, protected_job_id)
    if store is None:
        from colab_cli.state import StateStore

        store = StateStore()
    if probe is None:
        from experiments.runners.artifact_transport import probe_existing_kernel

        probe = probe_existing_kernel
    fetch_assignments = fetch_assignments or fetch_existing_assignments
    cached = store.get(name)
    if cached is None:
        if protected_job_id is not None:
            # Crash between cache CAS and supervisor save: use the *prior*
            # independently verified absence receipt, never absence of cache alone.
            path = receipt_path(state_path, name, protected_job_id)
            payload = json.loads(path.read_bytes())
            validate_absence_receipt(payload, name, protected_job_id, state_hash)
            return protected_reply(name, protected_job_id, path, payload)
        return {"session": name, "status": "already_local_missing",
                "remote_runtime_mutated": False}
    expected = (cached.model_dump(mode="json") if hasattr(cached, "model_dump")
                else copy.deepcopy(dict(cached)))
    first = list(fetch_assignments())
    health = probe(name, timeout=10)
    second = list(fetch_assignments())
    verify_absence(expected, first, second, health)
    protected_receipt = None
    if protected_job_id is not None:
        from experiments.runners.overnight_research import atomic_json

        if assert_protected_loss_candidate(load(), name, protected_job_id) != state_hash:
            raise ValueError("protected_job_changed_during_absence_verification")
        path = receipt_path(state_path, name, protected_job_id)
        protected_receipt = {
            "schema_version": 1, "session": name, "job_id": protected_job_id,
            "job_state_sha256": state_hash,
            "endpoint_sha256": hashlib.sha256(expected["endpoint"].encode()).hexdigest(),
            "kernel_id_sha256": hashlib.sha256(expected["kernel_id"].encode()).hexdigest(),
            "assignment_absence_reads": 2, "exact_kernel_http_status": 404,
            "remote_runtime_mutated": False, "full_verified_success": False,
            "proof_created_unix": time.time(),
        }
        if path.exists():
            prior = json.loads(path.read_bytes())
            validate_absence_receipt(prior, name, protected_job_id, state_hash)
            if any(prior[key] != protected_receipt[key]
                   for key in protected_receipt if key != "proof_created_unix"):
                raise ValueError("durable_absence_receipt_identity_conflict")
            protected_receipt = prior
        else:
            atomic_json(path, protected_receipt)
        # Persist proof *before* removing the only local connection identity.
        protected_reply(name, protected_job_id, path, protected_receipt)
    if apply:
        with store._lock_exclusive() as stream:
            stream.seek(0)
            records = json.loads(stream.read())
            current = records.get(name) if isinstance(records, dict) else None
            if (not isinstance(current, dict)
                    or any(current.get(key) != item for key, item in expected.items())):
                raise ValueError("cached_identity_changed_during_absence_verification")
            if protected_job_id is None:
                assert_owned_idle(load(), name)
            elif assert_protected_loss_candidate(load(), name, protected_job_id) != state_hash:
                raise ValueError("protected_job_changed_before_cache_cas")
            updated = copy.deepcopy(records)
            del updated[name]
            store._write_data(stream, json.dumps(updated, ensure_ascii=False, indent=2))
    if protected_job_id is not None:
        return protected_reply(name, protected_job_id, path, protected_receipt)
    return {
        "session": name,
        "status": "retired_stale_local_registration" if apply else "verified_no_write",
        "assignment_absence_reads": 2,
        "exact_kernel_http_status": 404,
        "endpoint_sha256": hashlib.sha256(expected["endpoint"].encode()).hexdigest(),
        "remote_runtime_mutated": False,
    }


def recover_via_cli(name, state_path, *, command=None, protected_job_id=None):
    """Run only the dependency-bearing CLI interpreter; never expose credentials."""
    from experiments.runners.artifact_transport import _kernel_health_command

    if name not in OWNED:
        raise ValueError("session_not_in_factorial_campaign_allowlist")
    root = Path(__file__).resolve().parents[1]
    code = (
        "import json,logging,sys;from pathlib import Path;"
        "logging.disable(logging.CRITICAL);q=json.load(sys.stdin);"
        "root=Path(q['root']);sys.path[:0]=[str(root),str(root/'src')];"
        "from scripts.runtime_factorial_recovery_20261031 import retire_idle_registration;"
        "print(json.dumps(retire_idle_registration(q['name'],q['state'],apply=True,"
        "protected_job_id=q['protected_job_id'])))"
    )
    try:
        result = (command or subprocess.run)(
            [_kernel_health_command(name, 15)[0], "-c", code],
            input=json.dumps({"root": str(root), "name": name, "state": str(state_path),
                              "protected_job_id": protected_job_id}),
            capture_output=True, text=True, timeout=55, check=False,
        )
        if result.returncode != 0 or len(result.stdout or "") > 4096:
            raise ValueError("recovery_cli_verification_failed")
        payload = json.loads(result.stdout or "")
        common = {"session", "status", "remote_runtime_mutated"}
        extended = common | {
            "assignment_absence_reads", "exact_kernel_http_status", "endpoint_sha256"
        }
        if protected_job_id is not None:
            extended |= {"job_id", "absence_receipt", "absence_receipt_sha256"}
        if (not isinstance(payload, dict) or payload.get("session") != name
                or payload.get("remote_runtime_mutated") is not False
                or payload.get("status") not in {
                    "already_local_missing", "retired_stale_local_registration"
                }):
            raise ValueError("recovery_cli_reply_identity_invalid")
        if protected_job_id is not None and (
                payload.get("status") != "retired_stale_local_registration"
                or payload.get("job_id") != protected_job_id
                or not isinstance(payload.get("absence_receipt"), str)
                or payload["absence_receipt"] != str(receipt_path(
                    Path(state_path), name, protected_job_id))
                or not isinstance(payload.get("absence_receipt_sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", payload["absence_receipt_sha256"])):
            raise ValueError("protected_recovery_reply_receipt_invalid")
        if payload["status"] == "already_local_missing":
            if set(payload) != common:
                raise ValueError("recovery_cli_reply_fields_invalid")
        elif (set(payload) != extended
                or type(payload.get("assignment_absence_reads")) is not int
                or payload["assignment_absence_reads"] != 2
                or type(payload.get("exact_kernel_http_status")) is not int
                or payload["exact_kernel_http_status"] != 404
                or not isinstance(payload.get("endpoint_sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", payload["endpoint_sha256"])):
            raise ValueError("recovery_cli_reply_fields_invalid")
        return payload
    except Exception as exc:
        return {"session": name, "status": "preserved",
                "reason_code": "recovery_verification_" + type(exc).__name__,
                "remote_runtime_mutated": False}


class IdleRuntimeRecoveryMixin:
    """Place before CampaignSupervisor in the new controller's MRO only."""

    def release_known_failed_compute(self):
        """Release only the pinned collected c01 failure, preserving its failure.

        This is not lost-runtime recovery. The same idle GPU VM is retained,
        with a durable independent FULL-transport failure receipt before its
        protected-session flag is removed. Unknown failed outputs stay protected.
        """
        from experiments.runners.artifact_transport import probe_existing_kernel
        from experiments.runners.overnight_research import atomic_json, utc_now
        from scripts.reload_factorial_stream_at_idle_20261031 import (
            KNOWN_C01_JOB,
            known_c01_packaging_failure,
        )

        session, job_id = "jfactor1031-d", KNOWN_C01_JOB
        if (session not in self.plan["sessions"]
                or session not in self.state.get("owned_sessions", [])
                or self.state.get("protected_sessions", {}).get(session) != job_id
                or session in self.active or session in self.analysis_waiting):
            return
        row = self.state.get("jobs", {}).get(job_id, {})
        if (row.get("status") != "failed" or row.get("session") != session
                or not row.get("run_dir") or local_pid_alive(row.get("pid"))):
            return
        run = Path(row["run_dir"]).resolve()
        if not run.is_relative_to((self.root / "results/runs").resolve()):
            return
        def verified_idle():
            health = probe_existing_kernel(session, timeout=15)
            return (health.get("health_code") == "remote_idle"
                    and health.get("source") == "jupyter_rest"
                    and health.get("local_running") is False)

        if not verified_idle():
            return
        before = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        release_saved = False
        try:
            evidence = known_c01_packaging_failure(run, job_id)
            after = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if (not verified_idle() or local_pid_alive(row.get("pid"))
                    or after != before
                    or self.state["protected_sessions"].get(session) != job_id):
                return
            path = self.state_path.parent / "compute_failure_receipts" / "known_c01_2b.json"
            receipt = {
                "schema_version": 1, "session": session, "job_id": job_id,
                "job_state_sha256": before, "evidence": evidence,
                "at_utc": utc_now().isoformat(), "scientific_success": False,
                "GPU_reexecuted": False, "remote_runtime_mutated": False,
                "action": "release_only_collected_known_failed_compute_protection",
            }
            atomic_json(path, receipt)
            if json.loads(path.read_bytes()) != receipt:
                raise ValueError("known_compute_failure_receipt_readback_failed")
            # One last health/identity guard after the receipt's fsync.
            if (not verified_idle() or local_pid_alive(row.get("pid"))
                    or session in self.active or session in self.analysis_waiting
                    or self.state["protected_sessions"].get(session) != job_id):
                return
            self.state["protected_sessions"].pop(session)
            releases = self.state.setdefault("known_compute_failure_releases", {})
            releases[job_id] = {
                "receipt": str(path),
                "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "scientific_success": False, "original_status_preserved": "failed",
            }
            if self.save() is False:
                self.state["protected_sessions"][session] = job_id
                releases.pop(job_id, None)
                return
            release_saved = True
            self.event("known_collected_compute_failure_released_no_gpu_rerun",
                       session=session, job=job_id, evidence=releases[job_id])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            if not release_saved:
                self.state["protected_sessions"][session] = job_id
                self.state.get("known_compute_failure_releases", {}).pop(job_id, None)
            self.event("known_compute_failure_release_deferred", session=session, job=job_id,
                       error_class=type(error).__name__)

    def retire_proven_lost_protected(self):
        """Treat irretrievably lost output as missing, then free only its name.

        FULL local archives go to CPU auditing instead. No scientific result is
        inferred from the disappearance of a runtime or from a checkpoint.
        """
        from experiments.runners.artifact_transport import probe_existing_kernel
        from experiments.runners.overnight_research import AnalysisWaiting, utc_now

        for session, job_id in list(self.state.get("protected_sessions", {}).items()):
            if session not in OWNED or session not in self.plan["sessions"]:
                continue
            if session in self.active or session in self.analysis_waiting:
                continue
            row = self.state.get("jobs", {}).get(job_id)
            if (not isinstance(row, dict) or row.get("status") not in LOST_PROTECTED_STATUSES
                    or row.get("session") != session or local_pid_alive(row.get("pid"))):
                continue
            record = self.state.setdefault("protected_runtime_recovery", {}).setdefault(
                session, {"attempts": 0}
            )
            if record["attempts"] >= MAX_RECOVERY_ATTEMPTS:
                continue
            if time.time() < record.get("next_attempt_unix", 0):
                continue
            health = probe_existing_kernel(session, timeout=15)
            code = health.get("health_code")
            # The cache-missing path needs a durable *previous* full absence
            # proof. recover_via_cli refuses a missing cache without that proof.
            if code not in {"remote_kernel_missing", "local_session_missing"}:
                continue
            jobs = [job for job in self.plan["jobs"] if job["id"] == job_id]
            if len(jobs) != 1:
                continue
            job = jobs[0]
            local_full = None
            if row.get("run_dir") and job.get("analysis"):
                local_full = self.local_full_analysis_ready(Path(row["run_dir"]), job, row)
            if local_full is not None:
                self.queue_analysis(AnalysisWaiting(session, job, 0))
                self.event("lost_remote_local_full_preserved_for_cpu_audit",
                           session=session, job=job_id, proof=local_full)
                continue
            try:
                assert_protected_loss_candidate(self.state, session, job_id)
            except ValueError:
                continue
            record["attempts"] += 1
            record["next_attempt_unix"] = time.time() + 300
            if self.save() is False:
                continue
            result = recover_via_cli(session, self.state_path, protected_job_id=job_id)
            record["last_result"] = result
            if result.get("status") != "retired_stale_local_registration":
                self.event("protected_runtime_absence_unverified_preserved", **result)
                self.save()
                continue
            # A helper proof is bound to the exact persisted target job state.
            # A failed save is retried from its pre-CAS durable receipt on restart.
            row.update(
                status="failed", failure_kind="artifact_collection_runtime_lost",
                error="Remote runtime absent; FULL artifacts unavailable; result is missing",
                finished_at=utc_now().isoformat(), runtime_loss_evidence=result,
                full_verified_success=False, scientific_result_missing=True,
                old_compute_will_not_be_reexecuted=True,
            )
            self.state["protected_sessions"].pop(session, None)
            self.state.get("session_retry_at", {}).pop(session, None)
            if session in self.state.get("unavailable_sessions", []):
                self.state["unavailable_sessions"].remove(session)
            self.event("proven_lost_runtime_marked_missing_no_recompute",
                       session=session, job=job_id, evidence=result)
            if self.save() is False:
                return

    def retry_preserved_collections(self):
        self.release_known_failed_compute()
        self.retire_proven_lost_protected()
        return super().retry_preserved_collections()

    def recover(self):
        """Handle exact missing registrations before the legacy restart guard."""
        from experiments.runners.artifact_transport import probe_existing_kernel

        self.release_known_failed_compute()
        self.retire_proven_lost_protected()
        for session in list(self.state.get("owned_sessions", [])):
            if session not in OWNED or session not in self.plan["sessions"]:
                continue
            try:
                assert_owned_idle(self.state, session)
            except ValueError:
                continue
            if session in self.active or session in self.analysis_waiting:
                continue
            health = probe_existing_kernel(session, timeout=15)
            code = health.get("health_code")
            if code == "remote_kernel_missing":
                result = recover_via_cli(session, self.state_path)
                self.event("startup_scoped_idle_runtime_recovery", **result)
                if result.get("status") not in {
                    "already_local_missing", "retired_stale_local_registration"
                }:
                    continue
                code = "local_session_missing"
            if code == "local_session_missing":
                # No uncollected job and no local registration: release only
                # the cached ownership claim; reserve() persists any new one.
                self.state["owned_sessions"].remove(session)
                if session in self.state.get("unavailable_sessions", []):
                    self.state["unavailable_sessions"].remove(session)
                self.event("missing_idle_name_ready_for_fresh_reservation", session=session)
                if self.save() is False:
                    return
        return super().recover()

    def session_dispatchable(self, session):
        from experiments.runners.artifact_transport import probe_existing_kernel

        if session not in OWNED or session not in self.plan["sessions"]:
            raise ValueError("session_not_in_factorial_campaign_allowlist")
        if (session in self.active or session in self.analysis_waiting
                or session in self.state["protected_sessions"]):
            return False
        retry_at = self.state.get("session_retry_at", {}).get(session)
        if retry_at:
            from experiments.runners.overnight_research import parse_deadline, utc_now

            if utc_now() < parse_deadline(retry_at):
                return False
        if session in self.state.get("owned_sessions", []):
            health = probe_existing_kernel(session, timeout=15)
            if health.get("health_code") == "remote_kernel_missing":
                recovery = self.state.setdefault("idle_runtime_recovery", {}).setdefault(
                    session, {"attempts": 0}
                )
                if recovery["attempts"] >= MAX_RECOVERY_ATTEMPTS:
                    self.session_backoff(session, "bounded_idle_runtime_recovery_exhausted")
                    return False
                try:
                    assert_owned_idle(self.state, session)
                except ValueError:
                    self.session_backoff(session, "uncollected_or_protected_runtime_preserved")
                    return False
                recovery["attempts"] += 1
                recovery["last_attempt_unix"] = time.time()
                if self.save() is False:
                    return False
                result = recover_via_cli(session, self.state_path)
                recovery["last_result"] = result
                self.event("scoped_idle_runtime_recovery", **result)
                if self.save() is False:
                    return False
                if result["status"] not in {
                    "already_local_missing", "retired_stale_local_registration"
                }:
                    self.session_backoff(session, "idle_runtime_absence_not_proven")
                    return False
        return super().session_dispatchable(session)
