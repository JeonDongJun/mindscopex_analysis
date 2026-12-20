"""Exactly scoped auxiliary behavior-pilot queue, ending Nov 1 at 17:00 KST.

Only jread1031-a/b/c belong to this controller. Existing jfactor sessions and
all historical producers are out of scope. Every new batch reserves the same
64 inputs for all four models; actual allocation remains quota dependent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import types
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    Supervisor,
    atomic_json,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts.run_jlens_generalization_20261010 import BoundedSupervisor  # noqa: E402

OUTPUT = ROOT / "results/analysis/trap_readability_aux_20261031"
QUEUE = ROOT / "experiments/queues/trap_readability_aux_20261031.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/trap_readability_aux_20261031")
SNAPSHOT = OUTPUT / "state.json"
LEASE_FILE = OUTPUT / "lease.json"
MAIN_LEASE = ROOT / "results/analysis/factorial_mechanism_20261031/lease.json"
DEADLINE = datetime(2026, 11, 1, 8, tzinfo=UTC)
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
SESSIONS = ["jread1031-a", "jread1031-b", "jread1031-c"]
SLOT_GPU = {SESSIONS[0]: "T4", SESSIONS[1]: "G4", SESSIONS[2]: "G4"}
SMALL = "Qwen/Qwen3.5-2B"
PREPARER = "scripts.prepare_trap_readability_jobs_20261031"
REPORTER = "scripts.report_trap_readability_pilot_20261031"
JOURNAL = "pending_readability_batch_append"
SOURCE_PATHS = (
    "scripts/run_trap_readability_pilot_20261031.py",
    "scripts/prepare_trap_readability_pilot_20261031.py",
    "scripts/prepare_trap_readability_jobs_20261031.py",
    "scripts/report_trap_readability_pilot_20261031.py",
    "experiments/jobs/trap_readability_behavior_20261031.py",
    "scripts/runtime_factorial_recovery_20261031.py",
    "scripts/runtime_factorial_slots_20261031.py",
    "scripts/run_jlens_generalization_20261010.py",
    "experiments/runners/overnight_research.py",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_scope(plan):
    require(plan.get("sessions") == SESSIONS and plan.get("session_prefix") == "jread1031"
            and plan.get("adopt_sessions") == [], "Exact_three_auxiliary_names_no_adoption")
    require(parse_deadline(plan["deadline"]) == DEADLINE,
            "Auxiliary_deadline_cannot_extend_main_user_authorization")
    return plan


def source_guard(plan):
    require(plan.get("frozen_sources") and all(
        sha(ROOT / path) == expected for path, expected in plan["frozen_sources"].items()
    ), "Frozen_auxiliary_worker_builder_and_controller_sources_changed")


def ensure_cli_path():
    require(sys.platform.startswith("linux") and CLI_PYTHON.exists(), "Native_WSL_CLI_required")
    wanted = [str(CLI_PYTHON.parent), "/home/jdj98/.local/bin"]
    prefix = ":".join(wanted) + ":"
    current = os.environ.get("PATH", "")
    if not current.startswith(prefix):
        os.environ["PATH"] = ":".join(dict.fromkeys([*wanted, *current.split(":")]))
    require(shutil.which("colab") is not None, "Colab_CLI_must_resolve_before_process_launch")


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        require(read(path) == value, "Never_overwrite_frozen_auxiliary_lease_or_inputs")
    else:
        atomic_json(path, value)
    return path


def make_batch(index):
    result = importlib.import_module(PREPARER).make_batch(index, root=ROOT)
    jobs = copy.deepcopy(result["jobs"])
    for job in jobs:
        job.update(depends_on=[], min_remaining_seconds=1800,
                   requested_gpu="T4" if job["model_id"] == SMALL else "G4")
    require(len(jobs) == 8 and len({j["dataset_sha256"] for j in jobs}) == 1
            and len({j["model_id"] for j in jobs}) == 4
            and all(sorted(j["chunk"] for j in jobs if j["model_id"] == mid) == [1, 2]
                    for mid in {j["model_id"] for j in jobs}),
            "Two_disjoint_chunks_per_model_shared_64case_batch_required")
    batch = {k: result[k] for k in ("index", "cohort_path", "cohort_sha256", "cases", "chunks")}
    return batch, jobs


def prepare():
    now = utc_now()
    require(now < DEADLINE and DEADLINE - now <= timedelta(hours=48),
            "Authorized_future_deadline_within48h_required")
    require(MAIN_LEASE.is_file() and parse_deadline(read(MAIN_LEASE)["deadline"]) == DEADLINE,
            "Existing_main_user_lease_must_match_exact_auxiliary_end")
    require(not any(path.exists() for path in
                    (QUEUE, SNAPSHOT, LEASE_FILE, NATIVE / "state.json")),
            "Never_replace_auxiliary_campaign_or_renew_lease")
    pins = {path: sha(ROOT / path) for path in SOURCE_PATHS}
    batch, jobs = make_batch(0)
    lease = {"started_at_utc": now.isoformat(), "deadline": DEADLINE.isoformat(),
             "authorization": "user_20261031_until_Nov01_1700_KST_aux_behavior_pilot",
             "main_lease_sha256": sha(MAIN_LEASE), "renewal_requires_explicit_action": True}
    plan = {
        "deadline": DEADLINE.isoformat(), "started_at_utc": now.isoformat(),
        "session_prefix": "jread1031", "sessions": SESSIONS, "adopt_sessions": [],
        "cleanup_reserve_seconds": 180, "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 600, "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 60, "remote_health_probes": True,
        "frozen_sources": pins, "max_batches": 256, "batches": [batch], "jobs": jobs,
        "protocol": {
            "scope": "DISC_only_readability_and_capability_not_SAE_feature_proof",
            "generation": "native_BF16_greedy_OFF64_ON512_once_per_input_mode",
            "slot_GPU": SLOT_GPU, "same_input_bytes_across_four_models": True,
            "extension": "any_model_both_chunks_FULL_verified_then_fresh_shared_batch",
            "capacity_denial_is_not_scientific_failure": True,
            "missing_and_truncated_outputs_remain_explicit": True,
            "main_sessions_must_never_be_touched": True,
        },
    }
    check_scope(validate_plan(plan, ROOT))
    immutable_json(LEASE_FILE, lease)
    immutable_json(QUEUE, plan)
    immutable_json(OUTPUT / "protocol.json", plan)
    return {"status": "prepared_not_started", "jobs": 8, "sessions": SESSIONS,
            "deadline": DEADLINE.isoformat()}


def _load_scoped_recovery():
    # A private namespace prevents changing the main campaign's allowlist even
    # if both controllers are imported in one CPU test process.
    path = ROOT / "scripts/runtime_factorial_recovery_20261031.py"
    source = path.read_text(encoding="utf-8")
    old = 'OWNED = frozenset(f"jfactor1031-{letter}" for letter in "abcd")'
    require(source.count(old) == 1, "Exact_recovery_scope_adaptation_anchor_required")
    source = source.replace(old, 'OWNED = frozenset(f"jread1031-{letter}" for letter in "abc")')
    source = source.replace(
        "from scripts.runtime_factorial_recovery_20261031 import retire_idle_registration;",
        "from scripts.run_trap_readability_pilot_20261031 import retire_idle_registration;",
    )
    module = types.ModuleType("_readability_auxiliary_private_recovery")
    module.__file__ = __file__
    exec(compile(source, str(path), "exec"), module.__dict__)
    # Three exhausted collection attempts may leave a FAILED observation
    # protected. Only the same authenticated double-inventory/GET404 proof may
    # declare its artifacts lost; this never reruns its old GPU work.
    module.LOST_PROTECTED_STATUSES = frozenset({
        *module.LOST_PROTECTED_STATUSES, "failed",
    })
    return module


recovery = _load_scoped_recovery()
retire_idle_registration = recovery.retire_idle_registration


def _load_scoped_preallocation():
    path = ROOT / "scripts/runtime_factorial_slots_20261031.py"
    module = types.ModuleType("_readability_auxiliary_private_slots")
    module.__file__ = __file__
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    module.SLOT_MODELS = {session: None for session in SESSIONS}
    module.SLOT_GPU = dict(SLOT_GPU)

    def exact_job(session, job):
        require(session in SLOT_GPU and job.get("requested_gpu") == SLOT_GPU[session]
                and (job.get("model_id") == SMALL) is (session == SESSIONS[0]),
                "Exact_auxiliary_preallocation_slot_and_model_required")

    module.assert_slot_job = exact_job
    return module


preallocation = _load_scoped_preallocation()


def failed_compute_proof(run, job, session):
    """Authenticate collected failure, never mistake FULL transport for success."""
    run = Path(run).resolve()
    require(session in SESSIONS and run.is_relative_to((ROOT / "results/runs").resolve()),
            "Exact_owned_auxiliary_failure_run_required")
    collection, receipt, execution = (read(run / name) for name in (
        "collection_status.json", "collection_receipt.json", "exec_status.json"
    ))
    archive = run / "artifacts.zip"
    archive_sha = sha(archive)
    require(collection.get("status") == "collected"
            and collection.get("compute_status") == "failed_or_incomplete"
            and collection.get("failure_kind") == "remote_computation"
            and collection.get("session") == session
            and collection.get("scope") == "full"
            and collection.get("sha256") == archive_sha
            and collection.get("crc_verified") is True
            and collection.get("remote_sha256_verified") is True
            and receipt.get("scope") == "full"
            and receipt.get("archive_sha256") == archive_sha
            and receipt.get("archive_bytes") == archive.stat().st_size
            and receipt.get("remote_file_manifest_available") is True
            and receipt.get("not_collected_from_full_manifest") == []
            and execution.get("archive_sha256") == archive_sha
            and execution.get("done_marker_seen") is False
            and isinstance(execution.get("failure_codes"), list)
            and bool(execution["failure_codes"])
            and all(type(code) is int and code != 0 for code in execution["failure_codes"]),
            "FULL_remote_SHA_CRC_and_explicit_compute_failure_required")
    config_raw = (run / "config.toml").read_bytes()
    require(config_raw == (ROOT / job["config"]).read_bytes(), "Exact_submitted_job_config")
    config = tomllib.loads(config_raw.decode("utf-8-sig"))
    require(config["run"]["name"] == job["id"]
            and config["run"]["job"] == "trap_readability_behavior_20261031"
            and config["model"]["id"] == job["model_id"], "Exact_failed_pilot_job_identity")
    uploaded = read(run / "source_upload_receipt.json")
    require(uploaded.get("status") == "verified_complete_source_upload"
            and uploaded.get("source_sha256") == sha(run / "source.zip")
            and uploaded.get("source_size_bytes") == (run / "source.zip").stat().st_size,
            "Actual_failed_job_source_upload_proof_required")
    with zipfile.ZipFile(run / "source.zip") as zipped:
        require(zipped.testzip() is None and len(zipped.namelist()) == len(set(zipped.namelist()))
                and zipped.read("experiments/configs/" + job["id"] + ".toml") == config_raw,
                "CRC_valid_exact_submitted_failure_source_required")
        provenance = config["provenance"]
        path = provenance["job_source_path"]
        require(hashlib.sha256(zipped.read(path)).hexdigest() == provenance["job_source_sha256"]
                == sha(ROOT / path), "Pinned_actual_failed_worker_bytes_required")
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        require(zipped.testzip() is None and len(names) == len(set(names)),
                "Complete_unique_failed_archive_CRC_required")
        manifest_raw = zipped.read("artifact_manifest.json")
        manifest = json.loads(manifest_raw)
        code = manifest.get("job_returncode")
        require(manifest.get("run_name") == job["id"] and type(code) is int and code != 0,
                "Explicit_remote_job_nonzero_exit_required")
        require(manifest_raw == (run / "artifacts/artifact_manifest.json").read_bytes(),
                "Extracted_failure_manifest_must_match_remote_archive")
        members = set()
        for item in manifest["files"]:
            name = item["name"]
            path = Path(name)
            require(not path.is_absolute() and ".." not in path.parts and name not in members,
                    "Safe_unique_failed_archive_inventory_required")
            raw = zipped.read(name)
            require(raw == (run / "artifacts" / name).read_bytes()
                    and len(raw) == item["size"]
                    and hashlib.sha256(raw).hexdigest() == item["sha256"],
                    "All_failed_artifact_members_must_match_FULL_manifest")
            members.add(name)
        require(members | {"artifact_manifest.json"} == set(names),
                "No_unmanifested_failed_artifacts_allowed")
        if "progress.json" in members:
            progress = json.loads(zipped.read("progress.json"))
            require(progress.get("complete") is False
                    and (progress.get("failed") is True or progress.get("status") == "failed"),
                    "Progress_must_explicitly_attest_failed_incomplete_compute")
    return {"job_id": job["id"], "session": session, "archive_sha256": archive_sha,
            "FULL_transport_verified": True, "scientific_success": False,
            "old_GPU_observation_will_not_be_reexecuted": True}


class PilotSupervisor(recovery.IdleRuntimeRecoveryMixin, BoundedSupervisor):
    """Reuse transport, explicitly bypass every historical sealed-test producer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_producer = 0.0

    ensure_bound_transport = preallocation.FactorialModelSlotMixin.ensure_bound_transport
    transport_wait = preallocation.FactorialModelSlotMixin.transport_wait

    def capture_partial(self, active):
        require(active.session in SESSIONS, "Foreign_checkpoint_session_refused")
        directory = NATIVE / "checkpoints" / active.job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("progress.json", "summary.json", "timings.json"):
            pending = directory / (filename + ".pending")
            try:
                reply = self.command([
                    "colab", "download", "-s", active.session,
                    f"/content/mindscopex_artifacts/{active.job['id']}/{filename}", str(pending),
                ], timeout=4)
                if reply.returncode == 0:
                    read(pending)
                    pending.replace(directory / filename)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)

    def failed(self, active, reason, *, timed_out=False):
        # A lost launch stream or an unavailable health endpoint is not proof
        # that GPU computation stopped. Only the explicit timeout/deadline path
        # may terminate it; transport recovery never reruns that observation.
        if active.phase != "launch" or timed_out:
            return super().failed(active, reason, timed_out=timed_out)
        require(active.session in SESSIONS, "Foreign_failed_launch_session_refused")
        self.capture_partial(active)
        row = self.state["jobs"][active.job["id"]]
        prior = copy.deepcopy(row)
        protected = self.state["protected_sessions"].get(active.session)
        try:
            row["run_dir"] = str(self.locate_run(active))
        except (OSError, ValueError, RuntimeError):
            pass
        self.active.pop(active.session, None)
        row.update(status="awaiting_remote_completion", error=reason,
                   remote_wait_started_at=utc_now().isoformat(),
                   remote_poll_at=utc_now().isoformat(),
                   unknown_remote_compute_preserved=True)
        self.state["protected_sessions"][active.session] = active.job["id"]
        try:
            if self.save() is False:
                raise OSError("Launch_preservation_save_deferred")
        except (OSError, RuntimeError):
            row.clear()
            row.update(prior)
            self.active[active.session] = active
            if protected is None:
                self.state["protected_sessions"].pop(active.session, None)
            else:
                self.state["protected_sessions"][active.session] = protected
            self.event("pilot_launch_preservation_save_deferred_keep_gpu_untouched",
                       session=active.session, job=active.job["id"])
            return
        active.handle.close()
        self.event("pilot_launch_stream_lost_compute_preserved_no_reexecution",
                   session=active.session, job=active.job["id"])

    def retry_preserved_collections(self):
        self.release_collected_failures()
        self.retire_proven_lost_protected()
        for session, identifier in list(self.state["protected_sessions"].items()):
            require(session in SESSIONS, "Foreign_protected_session_refused")
            row = self.state["jobs"][identifier]
            if row.get("status") != "awaiting_remote_completion" or session in self.active:
                continue
            if utc_now() < parse_deadline(row["remote_poll_at"]):
                continue
            job = next(j for j in self.plan["jobs"] if j["id"] == identifier)
            pending = NATIVE / "checkpoints" / identifier / "completion.pending.json"
            pending.parent.mkdir(parents=True, exist_ok=True)
            try:
                reply = self.command([
                    "colab", "download", "-s", session,
                    f"/content/mindscopex_artifacts/{identifier}/progress.json", str(pending),
                ], timeout=5)
                status = read(pending).get("status", "") if reply.returncode == 0 else ""
                progress = read(pending) if reply.returncode == 0 else {}
                if (status == "failed" or status.startswith("completed")
                        or progress.get("complete") is True or progress.get("failed") is True):
                    row["status"] = "awaiting_collection"
                    self.collect(session, job)
                    continue
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
            row["remote_poll_at"] = (utc_now() + timedelta(seconds=60)).isoformat()
        Supervisor.retry_preserved_collections(self)

    def _release_failure(self, job, session, run, *, active=None):
        from experiments.runners.artifact_transport import probe_existing_kernel

        require(session in SESSIONS, "Exact_auxiliary_failure_session_required")
        row = self.state["jobs"][job["id"]]
        if session not in self.state.get("owned_sessions", []) or session in self.analysis_waiting:
            return False
        if row.get("session") != session:
            return False
        protected_id = self.state["protected_sessions"].get(session)
        if protected_id is not None and protected_id != job["id"]:
            return False
        if active is None and (session in self.active or recovery.local_pid_alive(row.get("pid"))):
            return False
        if active is None and (protected_id != job["id"] or row.get("status") != "failed"):
            return False
        if active is not None and active.process.poll() is None:
            return False
        if active is not None and self.active.get(session) is not active:
            return False

        def idle():
            health = probe_existing_kernel(session, timeout=10)
            return (health.get("health_code") == "remote_idle"
                    and health.get("source") == "jupyter_rest"
                    and health.get("local_running") is False)

        if not idle():
            return False
        proof = failed_compute_proof(run, job, session)
        before = digest(row)
        if not idle() or digest(row) != before:
            return False
        path = NATIVE / "compute_failure_receipts" / (job["id"] + ".json")
        evidence = {**proof, "job_state_sha256": before, "at_utc": utc_now().isoformat(),
                    "remote_runtime_mutated": False, "GPU_reexecuted": False}
        atomic_json(path, evidence)
        require(read(path) == evidence, "Failed_compute_release_receipt_readback_required")
        if not idle() or digest(row) != before:
            return False
        prior, protected = copy.deepcopy(row), self.state["protected_sessions"].get(session)
        row.update(status="failed", failure_kind="remote_computation", run_dir=str(run),
                   scientific_result_missing=True, full_verified_success=False,
                   error="Authenticated FULL transport of failed compute; not a scientific result",
                   failure_release_receipt=str(path), finished_at=utc_now().isoformat())
        if protected == job["id"]:
            self.state["protected_sessions"].pop(session)
        if active is not None:
            self.active.pop(session, None)
        try:
            if self.save() is False:
                raise OSError("Failed_compute_release_state_save_deferred")
        except (OSError, RuntimeError):
            row.clear()
            row.update(prior)
            if protected is not None:
                self.state["protected_sessions"][session] = protected
            if active is not None:
                self.active[session] = active
            raise
        if active is not None:
            active.handle.close()
        self.event("pilot_collected_compute_failure_released_no_recompute", **proof)
        return True

    def collection_failed(self, active, reason):
        try:
            run = self.locate_run(active)
            if self._release_failure(active.job, active.session, run, active=active):
                return
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile):
            pass
        return BoundedSupervisor.collection_failed(self, active, reason)

    def release_collected_failures(self):
        for session, job_id in list(self.state["protected_sessions"].items()):
            if session not in SESSIONS:
                continue
            row = self.state["jobs"][job_id]
            if row.get("status") != "failed" or not row.get("run_dir"):
                continue
            job = next(j for j in self.plan["jobs"] if j["id"] == job_id)
            try:
                self._release_failure(job, session, row["run_dir"])
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile):
                continue

    def recover(self):
        self.release_collected_failures()
        return super().recover()

    def ready_jobs(self):
        if (NATIVE / "stop_requested.json").exists():
            raise KeyboardInterrupt
        if time.monotonic() - self.last_producer >= 30:
            self.last_producer = time.monotonic()
            try:
                self.extend_batches()
                self.state.pop("producer_error", None)
            except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
                self.state["producer_error"] = type(exc).__name__ + ":" + str(exc)[:160]
                self.save()
        ready = Supervisor.ready_jobs(self)  # no historical FINAL_TEST extension
        if self.state.get(JOURNAL) is not None:
            ready = []
        accepted = []
        reviews = self.state.get("pilot_reviews", {})
        quarantined = self.state.get("pilot_quarantined_models", {})
        for job in ready:
            if job["model_id"] in quarantined:
                self.state["jobs"][job["id"]].update(
                    status="skipped_condition", failure_kind="pilot_model_quarantined",
                    scientific_result_missing=True,
                )
                continue
            prior = [j for j in self.plan["jobs"]
                     if j["model_id"] == job["model_id"]
                     and j["batch_index"] == job["batch_index"] - 1]
            if any(self.state["jobs"][j["id"]]["status"] not in TERMINAL
                   or j["id"] not in reviews for j in prior):
                continue
            accepted.append(job)
        self._pilot_ready_jobs = accepted
        return accepted

    def session_dispatchable(self, session):
        require(session in SLOT_GPU and session in self.plan["sessions"],
                "Exact_auxiliary_slot_required")
        ready = getattr(self, "_pilot_ready_jobs", [])
        index = next((i for i, job in enumerate(ready)
                      if job["requested_gpu"] == SLOT_GPU[session]), None)
        if index is None:
            return False
        if not super().session_dispatchable(session):
            return False
        if not self.ensure_bound_transport(session, ready[index]):
            return False
        ready.insert(0, ready.pop(index))
        return True

    def launch(self, session, job):
        require(session in SLOT_GPU and job["requested_gpu"] == SLOT_GPU[session]
                and (job["model_id"] == SMALL) is (session == SESSIONS[0]),
                "Exact_model_to_GPU_slot_binding_required")
        source_guard(self.plan)
        return super().launch(session, job)

    def extend_batches(self):
        if JOURNAL in self.state:
            return self.commit_batch()
        source_guard(self.plan)
        reporter = importlib.import_module(REPORTER)
        reviews = copy.deepcopy(self.state.get("pilot_reviews", {}))
        for job in self.plan["jobs"]:
            row = self.state["jobs"][job["id"]]
            old = reviews.get(job["id"])
            if row["status"] not in TERMINAL or old and old["status"] == row["status"]:
                continue
            receipt = {"status": row["status"], "verified": False,
                       "model_id": job["model_id"], "batch_index": job["batch_index"],
                       "chunk": job["chunk"], "dataset_sha256": job["dataset_sha256"]}
            if row["status"] == "succeeded":
                checked = reporter.audit_run(row["run_dir"], root=ROOT)
                require(checked.get("verified") is True and checked.get("FULL_verified") is True
                        and checked["model_id"] == job["model_id"]
                        and checked["batch_index"] == job["batch_index"]
                        and checked["chunk"] == job["chunk"]
                        and checked["cohort_sha256"] == job["dataset_sha256"],
                        "Exact_FULL_verified_pilot_chunk_required")
                receipt.update(verified=True, run_dir=row["run_dir"])
            reviews[job["id"]] = receipt
        streaks, quarantined = {}, {}
        for job in sorted(self.plan["jobs"], key=lambda j: (j["batch_index"], j["chunk"])):
            receipt = reviews.get(job["id"])
            if not receipt:
                continue
            mid = job["model_id"]
            if receipt["verified"]:
                streaks[mid] = 0
            elif receipt["status"] == "failed":
                streaks[mid] = streaks.get(mid, 0) + 1
                if streaks[mid] >= 2:
                    quarantined[mid] = {"last_failed_job_id": job["id"]}
        quarantined = {mid: value for mid, value in quarantined.items() if streaks[mid] >= 2}
        latest = self.plan["batches"][-1]["index"]
        models = {j["model_id"] for j in self.plan["jobs"]}
        complete = [mid for mid in models if all(
            reviews.get(j["id"], {}).get("verified") is True
            for j in self.plan["jobs"] if j["batch_index"] == latest and j["model_id"] == mid
        )]
        append = bool(complete) and latest + 1 < self.plan["max_batches"] and (
            self.stop_at - utc_now()
        ).total_seconds() >= 1800
        if reviews == self.state.get("pilot_reviews", {}) and not append:
            return
        # Persist the append intent before make_batch writes immutable assets.
        self.state[JOURNAL] = {
            "base_fingerprint": digest(self.plan), "base_plan": copy.deepcopy(self.plan),
            "reviews": reviews, "quarantined": quarantined, "append": append,
            "next_index": latest + 1, "target": None,
        }
        return self.commit_batch()

    def commit_batch(self):
        pending = self.state[JOURNAL]
        allowed = {pending["base_fingerprint"]}
        if pending["target"] is not None:
            allowed.add(digest(pending["target"]))
        require(digest(self.plan) in allowed, "Only_exact_auxiliary_append_can_resume")
        if self.save() is False:
            raise OSError("Pilot_append_journal_save_deferred")
        if pending["target"] is None:
            target = copy.deepcopy(pending["base_plan"])
            if pending["append"]:
                batch, jobs = make_batch(pending["next_index"])
                require(batch["cohort_sha256"] not in {
                    b["cohort_sha256"] for b in target["batches"]
                }, "No_identical_pilot_cohort_replay")
                target["batches"].append(batch)
                target["jobs"].extend(jobs)
            check_scope(validate_plan(target, ROOT))
            pending["target"] = target
            if self.save() is False:
                raise OSError("Pilot_materialized_journal_save_deferred")
        target = pending["target"]
        source_guard(target)
        if pending["append"]:
            atomic_json(QUEUE, target)
            self.merge_plan(target)
            if not self.persistence_ok:
                raise OSError("Pilot_append_merge_save_deferred")
        old = {key: copy.deepcopy(self.state[key]) for key in
               ("pilot_reviews", "pilot_quarantined_models") if key in self.state}
        self.state.update(pilot_reviews=pending["reviews"],
                          pilot_quarantined_models=pending["quarantined"])
        self.state.pop(JOURNAL)
        try:
            if self.save() is False:
                raise OSError("Pilot_append_final_save_deferred")
        except (OSError, RuntimeError):
            for key in ("pilot_reviews", "pilot_quarantined_models"):
                if key in old:
                    self.state[key] = old[key]
                else:
                    self.state.pop(key, None)
            self.state[JOURNAL] = pending
            raise
        self.event("readability_model_local_batch_reviewed", appended=pending["append"],
                   next_index=pending["next_index"])


def refresh_report():
    if not SNAPSHOT.exists():
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with StateLock(OUTPUT / "report.lock"):
        return _refresh_report_unlocked()


def _refresh_report_unlocked():
    reporter = importlib.import_module(REPORTER)
    state, plan = read(SNAPSHOT), read(QUEUE)
    summaries = []
    for batch in plan["batches"]:
        path = OUTPUT / f"b{batch['index']:03d}/summary.json"
        rows = {j["id"]: state["jobs"][j["id"]] for j in plan["jobs"]
                if j["batch_index"] == batch["index"]}
        fingerprint = digest(rows)
        saved = read(path) if path.exists() else {}
        if saved.get("state_fingerprint") != fingerprint:
            summary = reporter.summarize_batch(
                {"jobs": rows}, batch_index=batch["index"], root=ROOT
            )
            summary["state_fingerprint"] = fingerprint
            atomic_json(path, summary)
        else:
            summary = saved
        summaries.append({"index": batch["index"], "three_lines": summary["three_lines"]})
    atomic_json(OUTPUT / "batch_report.json", {
        "deadline": plan["deadline"], "updated_at_utc": utc_now().isoformat(),
        "batches": summaries, "scope": "DISC_only_not_feature_or_external_CRT_proof",
    })
    cards = "".join("<section><h2>배치 " + str(s["index"] + 1) + "</h2><p>"
                    + "<br>".join(html.escape(line) for line in s["three_lines"])
                    + "</p></section>" for s in reversed(summaries))
    document = "<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=60>" \
        "<title>가독성 행동 파일럿</title><style>body{font:17px sans-serif;max-width:1000px;" \
        "margin:40px auto;line-height:1.8}section{border-top:1px solid #ddd}</style>" \
        "<h1>가독성 행동 파일럿</h1><p>종료: 11월 1일 17:00 KST · DISC 개발 자료 · " \
        "SAE 특징·일반화 증거 아님. 미할당 모델은 미측정입니다.</p>" + cards
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pending = OUTPUT / ("index.html." + str(os.getpid()) + ".pending")
    pending.write_text(document, encoding="utf-8")
    pending.replace(OUTPUT / "index.html")
    return {"batches": len(summaries)}


def credential_watch():
    from scripts.refresh_colab_proxy_tokens import refresh_once

    while utc_now() < DEADLINE + timedelta(minutes=5):
        if (NATIVE / "stop_requested.json").exists():
            return
        try:
            refresh_once(SESSIONS, apply=True)
        except (OSError, ValueError, RuntimeError):
            pass
        time.sleep(60)


def launch():
    ensure_cli_path()
    plan = check_scope(validate_plan(read(QUEUE), ROOT))
    require(parse_deadline(read(LEASE_FILE)["deadline"]) == DEADLINE, "Exact_auxiliary_lease")
    source_guard(plan)
    signal.signal(signal.SIGTERM, lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "wrapper.lock"), (NATIVE / "credentials.log").open("a") as log:
        token = subprocess.Popen([str(CLI_PYTHON), __file__, "--credential-watch"], cwd=ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            with StateLock(NATIVE / "state.lock"):
                PilotSupervisor(QUEUE, NATIVE / "state.json", root=ROOT,
                                status_snapshot=SNAPSHOT).run()
        finally:
            token.terminate()
            try:
                token.wait(timeout=10)
            except subprocess.TimeoutExpired:
                token.kill()
                token.wait(timeout=10)
            refresh_report()


def owned_idle():
    from experiments.runners.artifact_transport import probe_existing_kernel

    state = read(SNAPSHOT) if SNAPSHOT.exists() else {}
    owned = state.get("owned_sessions", [])
    if not set(owned).issubset(SESSIONS):
        return False
    try:
        return all(probe_existing_kernel(name, timeout=10).get("health_code") in {
            "remote_idle", "remote_kernel_missing", "local_session_missing",
        } for name in owned)
    except (OSError, ValueError, RuntimeError):
        return False


def watch():
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "watchdog.lock"):
        for attempt in range(12):
            if utc_now() >= DEADLINE or (NATIVE / "stop_requested.json").exists():
                return
            if attempt:
                while utc_now() < DEADLINE and not (NATIVE / "stop_requested.json").exists():
                    if owned_idle():
                        break
                    time.sleep(30)
            if utc_now() >= DEADLINE or (NATIVE / "stop_requested.json").exists():
                return
            child = subprocess.Popen([str(CLI_PYTHON), __file__, "--launch"], cwd=ROOT)
            while child.poll() is None:
                if utc_now() >= DEADLINE or (NATIVE / "stop_requested.json").exists():
                    child.terminate()
                    child.wait(timeout=45)
                    return
                time.sleep(2)
            status = read(SNAPSHOT).get("supervisor_status") if SNAPSHOT.exists() else None
            if child.returncode == 0 and status in {"deadline", "interrupted", "queue_exhausted"}:
                return
            time.sleep(15)


def report_watch(*, deadline_only=False):
    while utc_now() < DEADLINE:
        if (NATIVE / "stop_requested.json").exists():
            return
        if not deadline_only:
            try:
                refresh_report()
            except (OSError, ValueError, KeyError, RuntimeError):
                pass
        time.sleep(min(30, max(0, (DEADLINE - utc_now()).total_seconds())))
    result = refresh_report()
    if deadline_only:
        atomic_json(OUTPUT / "deadline_report_receipt.json", {
            "deadline": DEADLINE.isoformat(), "finished_at_utc": utc_now().isoformat(),
            "report": result, "chat_push": False,
        })


def start():
    check_scope(validate_plan(read(QUEUE), ROOT))
    source_guard(read(QUEUE))
    require(utc_now() < DEADLINE and not (NATIVE / "stop_requested.json").exists(),
            "Stopped_or_expired_auxiliary_campaign_must_not_restart")
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "start.lock"):
        require(not (NATIVE / "launch_pid.json").exists(),
                "Auxiliary_start_is_not_a_resume_command")
        require(not (NATIVE / "stop_requested.json").exists() and utc_now() < DEADLINE,
                "Stopped_or_expired_auxiliary_campaign_must_not_restart")
        ensure_cli_path()
        pids = {}
        for name, mode in (("watchdog", "--watch"), ("report", "--report-watch"),
                           ("deadline_report", "--deadline-report")):
            with (NATIVE / (name + ".log")).open("a") as log:
                child = subprocess.Popen([str(CLI_PYTHON), __file__, mode], cwd=ROOT,
                                         stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            pids[name] = child.pid
        result = {"status": "started_local_supervision_not_GPU_completion", "pids": pids,
                  "sessions": SESSIONS, "deadline": DEADLINE.isoformat()}
        atomic_json(NATIVE / "launch_pid.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "start", "launch", "watch", "report-watch", "deadline-report",
                 "credential-watch", "stop"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
    elif args.start:
        result = start()
    elif args.launch:
        result = launch()
    elif args.watch:
        result = watch()
    elif args.credential_watch:
        result = credential_watch()
    elif args.stop:
        atomic_json(NATIVE / "stop_requested.json", {"requested_at_utc": utc_now().isoformat()})
        result = {"status": "auxiliary_stop_requested", "sessions": SESSIONS}
    else:
        result = report_watch(deadline_only=args.deadline_report)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
