"""Reload only the exact idle local controller; preserve GPU VMs and watchdog.

Three matching quiet observations, initial 2B evidence, and a 90-second allocator
cooldown are required. c00 must be FULL-audited; c01 may be the exact pinned
manifest-omission failure, never another failure or a scientific success.
No Colab allocate/stop/exec command is issued.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import signal
import sys
import time
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.artifact_transport import probe_existing_kernel  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    StateLock,
    atomic_json,
    parse_deadline,
    utc_now,
)
from scripts.reload_weekend_mechanism_at_idle_20261024 import (  # noqa: E402
    ProcessAPI,
    same_process,
    source_sha,
)

CLI_PYTHON = "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python"
SESSIONS = [f"jfactor1031-{suffix}" for suffix in "abcd"]
MODELS = ["35ba3b", "9b", "27b", "2b"]
SAFE_HEALTH = {"remote_idle", "local_session_missing", "remote_kernel_missing"}
KNOWN_C01_JOB = "research_20261031_factorial_c01_mechanism_discovery_2b"
KNOWN_C01_FILES = {
    "artifacts.zip": "2beb9aa811eb9e98b2e5f0dc47f97d463bbe51ca152a61f7774dcbad92bfc379",
    "source.zip": "97a8314d3aa59bdd19421005e6514f4f98b46bb62fcab0f42dbf4420d9517d5c",
    "config.toml": "634ad1c3581b96184780fb00f3d0b0fe1eb02a76e39c5c4e5d92e54ac9f1734e",
    "artifacts/job.log": "1a6326ab7e7c203b4b02fc909e65adffe53a98752b818442672996e00671b7a4",
}
MISSING_ASSET = "experiments/assets/multisize_sae_manifest_20261008.json"
FINAL = {
    "watchdog_reloaded_streaming_controller_verified", "user_stop_no_reload",
    "lease_less_than_30_minutes_no_reload", "pinned_source_changed_no_reload",
    "replacement_not_verified_requires_review",
}


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    native: Path = Path("/home/jdj98/mindscopex_supervision/factorial_mechanism_20261031")
    output: Path = ROOT / "results/analysis/factorial_mechanism_20261031"

    @property
    def controller(self):
        return self.root / "scripts/run_factorial_mechanism_20261031.py"

    @property
    def stream(self):
        return self.root / "scripts/model_local_factorial_stream_20261031.py"

    @property
    def queue(self):
        return self.root / "experiments/queues/factorial_mechanism_20261031.json"

    @property
    def lease(self):
        return self.output / "lease.json"

    @property
    def status(self):
        return self.output / "idle_stream_rollout_status.json"

    @property
    def proof(self):
        return self.output / "idle_stream_rollout_proof.json"


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def job_ids(plan):
    found = {}
    for job in plan.get("jobs", []):
        match = re.fullmatch(
            r"research_20261031_factorial_c(00|01)_mechanism_(?:discovery|confirmation)_"
            r"(2b|9b|27b|35ba3b)", job.get("id", ""),
        )
        if match is None or (int(match[1]), match[2]) in found:
            raise ValueError("initial_two_cycle_job_inventory_required")
        found[(int(match[1]), match[2])] = job["id"]
    if set(found) != {(index, model) for index in (0, 1) for model in MODELS}:
        raise ValueError("initial_two_cycle_job_inventory_required")
    return found


def quiet_state(state, ids, now):
    if (not isinstance(state, dict) or state.get("supervisor_status") != "running"
            or any(state.get(key) for key in (
                "active_sessions", "cpu_analysis_active_job_ids",
                "cpu_analysis_waiting_job_ids", "analysis_waiting", "pending_cycle_transition"))
            or set(state.get("owned_sessions", [])) != set(SESSIONS)
            or set(state.get("jobs", {})) != set(ids.values())):
        return False
    if state["jobs"][ids[(0, "2b")]].get("status") != "succeeded":
        return False
    if state["jobs"][ids[(1, "2b")]].get("status") not in {"succeeded", "failed"}:
        return False
    protected = state.get("protected_sessions", {})
    if protected:
        if (protected != {"jfactor1031-d": KNOWN_C01_JOB}
                or state["jobs"][ids[(1, "2b")]].get("status") != "failed"):
            return False
    for model, session in zip(MODELS[:3], SESSIONS[:3], strict=True):
        first = state["jobs"][ids[(0, model)]]
        second = state["jobs"][ids[(1, model)]]
        if (first.get("status") != "retry_wait"
                or first.get("failure_kind") != "allocation_capacity"
                or second.get("status") != "pending"):
            return False
        retry = state.get("session_retry_at", {}).get(session)
        if (not retry or parse_deadline(retry) <= now + timedelta(seconds=90)
                or not first.get("retry_at")
                or parse_deadline(first["retry_at"]) <= now + timedelta(seconds=90)):
            return False
    return True


def strict_boundary(paths, now):
    native, public, plan, lease = (
        read(paths.native / "state.json"), read(paths.output / "state.json"),
        read(paths.queue), read(paths.lease),
    )
    deadline = parse_deadline(lease["deadline"])
    if (plan.get("session_prefix") != "jfactor1031" or plan.get("sessions") != SESSIONS
            or plan.get("adopt_sessions", []) != []
            or plan.get("protocol", {}).get("model_local_streaming") is not True
            or [cycle.get("index") for cycle in plan.get("cycles", [])] != [0, 1]
            or parse_deadline(plan["deadline"]) != deadline):
        raise ValueError("strict_initial_stream_rollout_plan_required")
    ids = job_ids(plan)
    if not quiet_state(native, ids, now) or not quiet_state(public, ids, now):
        raise ValueError("initial_2B_done_and_all_local_work_quiet_required")
    selected = ("jobs", "owned_sessions", "active_sessions", "protected_sessions",
                "cpu_analysis_active_job_ids", "cpu_analysis_waiting_job_ids",
                "session_retry_at", "pending_cycle_transition")
    summary = {key: native.get(key) for key in selected}
    if summary != {key: public.get(key) for key in selected}:
        raise ValueError("native_public_quiet_snapshot_mismatch")
    return {"snapshot": summary, "plan": plan, "ids": ids,
            "fingerprint": digest({"state": summary, "plan": plan, "lease": lease}),
            "deadline": deadline}


def safe_health(probe):
    output = {}
    for session in SESSIONS:
        code = probe(session, timeout=10).get("health_code")
        output[session] = code if code in SAFE_HEALTH | {"remote_busy"} else "unverified"
    return output


def process_descriptors(paths, api, deadline):
    record = read(paths.native / "launch_pid.json")
    if record.get("sessions") != SESSIONS or parse_deadline(record["deadline"]) != deadline:
        raise ValueError("exact_campaign_process_record_required")
    pids = record["pids"]
    watchdog = pids["controller_watchdog"]
    if type(watchdog) is not int or watchdog <= 1:
        raise ValueError("exact_watchdog_PID_required")
    watch_argv = [CLI_PYTHON, str(paths.controller), "--watch"]
    if api.argv(watchdog) != watch_argv:
        raise ValueError("watchdog_exact_argv_required")
    watch_identity = api.identity(watchdog)
    launch_argv = [CLI_PYTHON, str(paths.controller), "--launch"]
    controllers = [pid for pid in api.children(watchdog)
                   if api.argv(pid) == launch_argv and api.identity(pid)["ppid"] == watchdog]
    if len(controllers) != 1:
        raise ValueError("one_exact_controller_child_required")
    controller = controllers[0]
    identity = api.identity(controller)
    credential_argv = [CLI_PYTHON, str(paths.controller), "--credential-watch"]
    credentials = []
    for pid in api.children(controller):
        child_identity = api.identity(pid)
        if api.argv(pid) != credential_argv or child_identity["ppid"] != controller:
            raise ValueError("live_launcher_auditor_or_unknown_child_preserved")
        credentials.append({"pid": pid, "identity": child_identity})
    return {"watchdog": watchdog, "watchdog_identity": watch_identity,
            "controller": controller, "controller_identity": identity,
            "watchdog_argv": watch_argv, "controller_argv": launch_argv,
            "credential_argv": credential_argv, "credentials": credentials,
            "record_sha256": source_sha(paths.native / "launch_pid.json")}


def known_c01_packaging_failure(run, job_id):
    """Verify only the one pinned failed observation; never promote its result."""
    if job_id != KNOWN_C01_JOB or any(source_sha(run / name) != expected
                                    for name, expected in KNOWN_C01_FILES.items()):
        raise ValueError("only_exact_pinned_c01_manifest_omission_failure_allowed")
    receipt, collection, execution = (read(run / name) for name in (
        "collection_receipt.json", "collection_status.json", "exec_status.json"))
    archive_sha = KNOWN_C01_FILES["artifacts.zip"]
    if (receipt.get("scope") != "full" or receipt.get("archive_sha256") != archive_sha
            or receipt.get("archive_bytes") != (run / "artifacts.zip").stat().st_size
            or receipt.get("remote_file_manifest_available") is not True
            or receipt.get("not_collected_from_full_manifest") != []
            or collection.get("status") != "collected"
            or collection.get("compute_status") != "failed_or_incomplete"
            or collection.get("scope") != "full" or collection.get("sha256") != archive_sha
            or collection.get("crc_verified") is not True
            or collection.get("remote_sha256_verified") is not True
            or execution.get("archive_sha256") != archive_sha
            or execution.get("done_marker_seen") is not False
            or execution.get("failure_codes") != [1]):
        raise ValueError("known_failure_FULL_transport_and_compute_failure_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (config.get("run", {}).get("name") != job_id
            or config["run"].get("job") != "lure_mechanism_factorial_v3_20261031"
            or config.get("model", {}).get("id") != "Qwen/Qwen3.5-2B"):
        raise ValueError("known_failure_exact_job_and_model_required")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or MISSING_ASSET in archive.namelist():
            raise ValueError("known_failure_exact_source_omission_and_crc_required")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("known_failure_archive_crc_required")
        manifest_raw = archive.read("artifact_manifest.json")
        manifest = json.loads(manifest_raw)
        if (manifest_raw != (run / "artifacts/artifact_manifest.json").read_bytes()
                or manifest.get("run_name") != job_id
                or manifest.get("job_returncode") != 1):
            raise ValueError("known_failure_remote_job_exit_one_required")
        for item in manifest["files"]:
            name = item["name"]
            raw = archive.read(name)
            if (raw != (run / "artifacts" / name).read_bytes()
                    or len(raw) != item["size"]
                    or hashlib.sha256(raw).hexdigest() != item["sha256"]):
                raise ValueError("known_failure_FULL_file_inventory_integrity_required")
        log = archive.read("job.log").decode("utf8")
        if ("FileNotFoundError" not in log
                or f"/content/mindscopex_analysis/{MISSING_ASSET}" not in log
                or archive.read("job.log") != (run / "artifacts/job.log").read_bytes()):
            raise ValueError("known_failure_exact_missing_asset_traceback_required")
        progress = json.loads(archive.read("progress.json"))
        if (archive.read("progress.json") != (run / "artifacts/progress.json").read_bytes()
                or progress.get("source_run_name") != job_id
                or progress.get("model_id") != "Qwen/Qwen3.5-2B"
                or progress.get("status") != "failed" or progress.get("complete") is not False
                or progress.get("logical_baseline_rows") != 324
                or progress.get("actual_generation_calls") != 471
                or not progress.get("failure", "").startswith("FileNotFoundError:")
                or MISSING_ASSET not in progress["failure"]):
            raise ValueError("known_failure_exact_partial_progress_not_completion_required")
    return {"job_id": job_id, "run_dir": str(run), "FULL_verified": False,
            "FULL_transport_verified": True, "scientific_success": False,
            "failure_kind": "pinned_thin_source_pack_missing_SAE_manifest",
            "archive_sha256": archive_sha, "old_GPU_observation_will_not_be_reexecuted": True}


def initial_2b_evidence(boundary, paths, cache, auditor):
    proofs = []
    for index in (0, 1):
        job_id = boundary["ids"][(index, "2b")]
        run = Path(boundary["snapshot"]["jobs"][job_id]["run_dir"]).resolve()
        if not run.is_relative_to((paths.root / "results/runs").resolve()):
            raise ValueError("initial_2B_run_must_be_inside_results_runs")
        names = ["artifacts.zip", "source.zip", "config.toml", "collection_receipt.json"]
        failed = boundary["snapshot"]["jobs"][job_id].get("status") == "failed"
        if failed:
            names += ["collection_status.json", "exec_status.json", "artifacts/job.log",
                      "artifacts/artifact_manifest.json"]
        signature = tuple((name, (run / name).stat().st_size, (run / name).stat().st_mtime_ns)
                          for name in names)
        key = (job_id, signature)
        if index == 1 and failed:
            from scripts.runtime_factorial_recovery_20261031 import local_pid_alive

            if local_pid_alive(boundary["snapshot"]["jobs"][job_id].get("pid")):
                raise ValueError("known_failed_collector_PID_must_no_longer_be_alive")
        if key not in cache:
            if index == 1 and failed:
                cache[key] = known_c01_packaging_failure(run, job_id)
                proofs.append(cache[key])
                continue
            result = auditor(run)
            if (any(result.get(field) is not True for field in (
                    "verified", "FULL_verified", "native_proof_verified"))
                    or result.get("model_id") != "Qwen/Qwen3.5-2B"):
                raise ValueError("initial_2B_fresh_FULL_audit_required")
            cache[key] = {"job_id": job_id, "run_dir": str(run), "FULL_verified": True,
                          "archive_sha256": source_sha(run / "artifacts.zip")}
        proofs.append(cache[key])
    return proofs


def stop_reason(paths, now):
    if (paths.native / "stop_requested.json").exists():
        return "user_stop_no_reload"
    if parse_deadline(read(paths.lease)["deadline"]) <= now + timedelta(minutes=30):
        return "lease_less_than_30_minutes_no_reload"
    return None


def replacement_status(paths, tracker, api, now):
    proof = tracker["committed"]
    descriptor = proof["processes"]
    watchdog = descriptor["watchdog"]
    if not same_process(api, watchdog, descriptor["watchdog_argv"],
                        descriptor["watchdog_identity"]):
        return {"status": "replacement_not_verified_requires_review"}
    candidates = []
    for pid in api.children(watchdog):
        if (pid != descriptor["controller"] and api.argv(pid) == descriptor["controller_argv"]
                and api.identity(pid)["ppid"] == watchdog
                and api.identity(pid)["start_ticks"]
                > descriptor["controller_identity"]["start_ticks"]):
            candidates.append(pid)
    if len(candidates) == 1:
        native = read(paths.native / "state.json")
        public = read(paths.output / "state.json")
        stream = native.get("model_local_stream", {})
        if (stream == public.get("model_local_stream")
                and stream.get("schema_version") == 1
                and stream.get("training_rule") == "inverse_relation_composition"
                and isinstance(stream.get("reviews"), dict)):
            return {"status": "watchdog_reloaded_streaming_controller_verified",
                    "replacement_controller_pid": candidates[0],
                    "old_controller_pid": descriptor["controller"],
                    "GPU_VMs_preserved": True, "watchdog_restart_budget_consumed": 1,
                    "lease_renewed": False, "remote_kernels_stopped": False}
    if (now - parse_deadline(proof["committed_at_utc"])).total_seconds() > 300:
        return {"status": "replacement_not_verified_requires_review"}
    return {"status": "waiting_for_existing_watchdog_replacement_no_more_signals"}


def rollout_step(controller_sha, stream_sha, *, tracker, paths=None, processes=None,
                 probe=None, auditor=None, now=utc_now, write=atomic_json, sleep=time.sleep):
    paths, api, probe = paths or Paths(), processes or ProcessAPI(), probe or probe_existing_kernel
    if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
           for value in (controller_sha, stream_sha)):
        raise ValueError("pinned_controller_and_stream_sha256_required")
    paused = killed = False
    descriptor = None
    try:
        reason = stop_reason(paths, now())
        if reason:
            return {"status": reason}
        if source_sha(paths.controller) != controller_sha or source_sha(paths.stream) != stream_sha:
            return {"status": "pinned_source_changed_no_reload"}
        if tracker.get("committed"):
            return replacement_status(paths, tracker, api, now())
        boundary = strict_boundary(paths, now())
        descriptor = process_descriptors(paths, api, boundary["deadline"])
        health = safe_health(probe)
        if any(code not in SAFE_HEALTH for code in health.values()):
            tracker.clear()
            return {"status": "waiting_for_verified_idle_or_missing_owned_kernels",
                    "health_codes": health}
        if auditor is None:
            reporter = importlib.import_module("scripts.report_factorial_mechanism_20261031")
            auditor = reporter.audit_run
        proofs = initial_2b_evidence(
            boundary, paths, tracker.setdefault("audit_cache", {}), auditor
        )
        fingerprint = digest({"boundary": boundary["fingerprint"], "processes": descriptor,
                              "health": health, "full_proofs": proofs})
        if tracker.get("fingerprint") != fingerprint:
            tracker.update(fingerprint=fingerprint, quiet_observations=1,
                           first_observed_at=now().isoformat())
            return {"status": "waiting_for_three_matching_quiet_observations",
                    "quiet_observations": 1}
        tracker["quiet_observations"] += 1
        if (tracker["quiet_observations"] < 3
                or (now() - parse_deadline(tracker["first_observed_at"])).total_seconds() < 10):
            return {"status": "waiting_for_three_matching_quiet_observations",
                    "quiet_observations": tracker["quiet_observations"]}
        # The old scheduler cannot append c02 here, and every large model is
        # still blocked at least 90 seconds. Recheck immediately before pause.
        if (strict_boundary(paths, now())["fingerprint"] != boundary["fingerprint"]
                or process_descriptors(paths, api, boundary["deadline"]) != descriptor):
            return {"status": "deferred_boundary_changed_before_pause"}
        api.send(descriptor["controller"], signal.SIGSTOP)
        paused = True
        for _ in range(20):
            if api.is_stopped(descriptor["controller"]):
                break
            sleep(0.01)
        else:
            return {"status": "deferred_actual_local_pause_not_verified"}
        after = strict_boundary(paths, now())
        if (after["fingerprint"] != boundary["fingerprint"]
                or process_descriptors(paths, api, boundary["deadline"]) != descriptor):
            return {"status": "deferred_boundary_or_children_changed_after_pause"}
        health = safe_health(probe)
        if any(code not in SAFE_HEALTH for code in health.values()):
            return {"status": "deferred_remote_became_busy_or_unverified_after_pause"}
        reason = stop_reason(paths, now())
        if reason:
            return {"status": reason}
        if source_sha(paths.controller) != controller_sha or source_sha(paths.stream) != stream_sha:
            return {"status": "pinned_source_changed_no_reload"}
        if strict_boundary(paths, now())["fingerprint"] != boundary["fingerprint"]:
            return {"status": "deferred_boundary_changed_before_commit"}
        if not same_process(api, descriptor["controller"], descriptor["controller_argv"],
                            descriptor["controller_identity"]):
            return {"status": "deferred_controller_identity_changed_before_commit"}
        proof = {"processes": descriptor, "health_codes": health, "initial_2B_evidence": proofs,
                 "controller_sha256": controller_sha, "stream_sha256": stream_sha,
                 "quiet_snapshot_sha256": fingerprint,
                 "quiet_observations": tracker["quiet_observations"],
                 "committed_at_utc": now().isoformat(), "remote_kernels_stopped": False,
                 "watchdog_signalled": False, "watchdog_restart_budget_consumed": 1,
                 "deadline_reporter_signalled": False, "report_watch_signalled": False,
                 "lease_renewed": False}
        write(paths.proof, proof)
        reason = stop_reason(paths, now())
        if reason:
            return {"status": reason}
        if (not same_process(api, descriptor["controller"], descriptor["controller_argv"],
                             descriptor["controller_identity"])
                or not same_process(api, descriptor["watchdog"], descriptor["watchdog_argv"],
                                    descriptor["watchdog_identity"])
                or descriptor["controller"] not in api.children(descriptor["watchdog"])
                or strict_boundary(paths, now())["fingerprint"] != boundary["fingerprint"]
                or source_sha(paths.controller) != controller_sha
                or source_sha(paths.stream) != stream_sha):
            return {"status": "deferred_process_or_boundary_changed_after_proof_write"}
        api.send(descriptor["controller"], signal.SIGKILL)
        killed = True
        tracker["committed"] = proof
        for child in descriptor["credentials"]:
            try:
                identity = api.identity(child["pid"])
                if (api.argv(child["pid"]) == descriptor["credential_argv"]
                        and identity["start_ticks"] == child["identity"]["start_ticks"]):
                    api.send(child["pid"], signal.SIGTERM)
            except (OSError, ValueError, KeyError):
                continue
        return {"status": "local_idle_controller_handed_to_existing_watchdog",
                "old_controller_pid": descriptor["controller"], "GPU_VMs_preserved": True,
                "watchdog_restart_budget_consumed": 1, "lease_renewed": False}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        if not tracker.get("committed"):
            tracker.pop("fingerprint", None)
            tracker.pop("quiet_observations", None)
        return {"status": "deferred_unverified_state_preserved",
                "error_class": type(error).__name__}
    finally:
        if (paused and not killed and descriptor is not None
                and same_process(api, descriptor["controller"], descriptor["controller_argv"],
                                 descriptor["controller_identity"])):
            api.send(descriptor["controller"], signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-controller-sha256", required=True)
    parser.add_argument("--expected-stream-sha256", required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        raise ValueError("native_WSL_process_identity_required")
    def interrupted(*_args):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupted)
    paths, tracker = Paths(), {}
    with StateLock(paths.native / "idle_stream_rollout.lock"):
        while True:
            result = rollout_step(args.expected_controller_sha256, args.expected_stream_sha256,
                                  tracker=tracker, paths=paths)
            atomic_json(paths.status, {**result, "checked_at_utc": utc_now().isoformat()})
            if result["status"] in FINAL:
                print(json.dumps(result), flush=True)
                return
            time.sleep(5)


if __name__ == "__main__":
    main()
