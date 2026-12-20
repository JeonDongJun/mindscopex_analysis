"""Release only a sealed, FULL-collected completed main-campaign G4 slot.

Default is read-only. --seal records the operator's finite catalogue promise;
--apply is additionally required for an exact CLI stop. No allocation, model
execution, controller signal, cache pruning, or campaign-state write occurs.
The controller does not consume a release fence: operators MUST NOT expand the
sealed upper bound or revive completed jobs during this lease.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    StateLock,
    atomic_json,
    parse_deadline,
    utc_now,
)
from scripts.refresh_colab_proxy_tokens import (  # noqa: E402
    RefreshCandidate,
    fetch_existing_assignments,
    probe_fresh_connection,
    value,
)
from scripts.reload_weekend_mechanism_at_idle_20261024 import ProcessAPI  # noqa: E402

DEADLINE = datetime(2026, 11, 1, 8, tzinfo=UTC)
SESSIONS = [f"jfactor1031-{letter}" for letter in "abcd"]
SLOTS = {
    "jfactor1031-a": "Qwen/Qwen3.5-35B-A3B",
    "jfactor1031-b": "Qwen/Qwen3.5-9B",
    "jfactor1031-c": "Qwen/Qwen3.5-27B",
}
MODELS = {*SLOTS.values(), "Qwen/Qwen3.5-2B"}
CLI = "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/colab"
PYTHON = str(Path(CLI).with_name("python"))
OUTPUT = ROOT / "results/runtime/completed_g4_release_20261031"
CAP = 12
JOURNALS = ("pending_cycle_transition", "pending_model_stream_transition")
SOURCE_PATHS = (
    "scripts/run_factorial_mechanism_20261031.py",
    "scripts/model_local_factorial_stream_20261031.py",
    "scripts/runtime_factorial_slots_20261031.py",
    "scripts/runtime_factorial_recovery_20261031.py",
    "scripts/report_factorial_mechanism_20261031.py",
    "scripts/prepare_factorial_mechanism_dataset_20261031.py",
    "experiments/jobs/lure_mechanism_factorial_v3_20261031.py",
    "scripts/run_weekend_mechanism_20261024.py",
    "scripts/report_weekend_mechanism_20261024.py",
    "scripts/run_lure_features_20261018.py",
    "scripts/run_jlens_followup_20261010.py",
    "scripts/run_jlens_generalization_20261010.py",
    "experiments/runners/overnight_research.py",
    "scripts/release_completed_factorial_g4_20261031.py",
)


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    native: Path = Path("/home/jdj98/mindscopex_supervision/factorial_mechanism_20261031")
    output: Path = OUTPUT

    @property
    def queue(self):
        return self.root / "experiments/queues/factorial_mechanism_20261031.json"

    @property
    def lease(self):
        return self.root / "results/analysis/factorial_mechanism_20261031/lease.json"

    @property
    def controller(self):
        return self.root / SOURCE_PATHS[0]

    @property
    def seal(self):
        return self.output / "catalogue_seal.json"

    @property
    def stop(self):
        return self.native / "stop_requested.json"


def read(path):
    return json.loads(Path(path).read_bytes())


def require(condition, code):
    if not condition:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def local(root, relative):
    require(isinstance(relative, str) and bool(relative), "relative_file_required")
    path = (root / relative).resolve()
    require(
        not Path(relative).is_absolute()
        and path.is_relative_to(root.resolve())
        and path.is_file()
        and not (root / relative).is_symlink(),
        "scoped_regular_file_required",
    )
    return path


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def core(plan):
    return {key: item for key, item in plan.items() if key not in {"cycles", "jobs"}}


def cycle_identity(cycle):
    return {key: item for key, item in cycle.items() if key not in {"status", "decision"}}


def catalogue(paths, *, now=utc_now):
    require(
        not paths.stop.exists() and now() < DEADLINE - timedelta(seconds=60),
        "user_stop_or_near_deadline_preserve",
    )
    plan, lease = read(paths.queue), read(paths.lease)
    require(
        plan.get("sessions") == SESSIONS
        and plan.get("session_prefix") == "jfactor1031"
        and plan.get("adopt_sessions") == []
        and type(plan.get("max_cycles")) is int
        and plan["max_cycles"] == CAP
        and parse_deadline(plan["deadline"]) == DEADLINE
        and parse_deadline(lease["deadline"]) == DEADLINE
        and plan.get("protocol", {}).get("model_local_streaming") is True,
        "exact_main_four_slot_finite_max12_stream_required",
    )
    cycles, jobs = plan.get("cycles", []), plan.get("jobs", [])
    indices = [c.get("index") for c in cycles]
    require(
        bool(cycles)
        and indices == list(range(len(cycles)))
        and len(cycles) <= CAP
        and len(jobs) == 4 * len(cycles)
        and len({j["id"] for j in jobs}) == len(jobs),
        "contiguous_at_most12_four_model_shared_cohorts_required",
    )
    cycle_pins, job_pins, files = {}, {}, {}

    def pin(path, expected=None):
        # Shared banks/manifests appear in every cohort. Hash each unique path
        # once per fresh snapshot, not once per job; never cache across polls.
        if path not in files:
            files[path] = sha(local(paths.root, path))
        require(
            expected is None or (valid_hash(expected) and files[path] == expected),
            "config_asset_or_source_bytes_must_match",
        )
        return files[path]

    for cycle in cycles:
        pin(cycle["dataset_path"], cycle["dataset_sha256"])
        cycle_pins[str(cycle["index"])] = digest(cycle_identity(cycle))
        subset = [j for j in jobs if j.get("cycle_index") == cycle["index"]]
        require(
            len(subset) == 4
            and {j.get("model_id") for j in subset} == MODELS
            and {j.get("dataset_sha256") for j in subset} == {cycle["dataset_sha256"]},
            "four_models_must_reserve_identical_cohort",
        )
    cohort_roots = {(paths.root / c["dataset_path"]).parent.parent for c in cycles}
    require(len(cohort_roots) == 1, "one_shared_cohort_catalogue_directory_required")
    for entry in next(iter(cohort_roots)).iterdir():
        match = re.fullmatch(r"c([0-9]{2,3})", entry.name)
        if match:
            require(
                not entry.is_symlink()
                and entry.is_dir()
                and int(match[1]) in indices
                and entry.name == f"c{int(match[1]):02d}",
                "staged_future_or_unknown_cohort_must_be_preserved",
            )
    for job in jobs:
        require(
            re.fullmatch(
                r"research_20261031_factorial_c[0-9]{2}_mechanism_"
                r"(?:discovery|confirmation)_(?:35ba3b|9b|27b|2b)",
                job["id"],
            )
            and job.get("phase") in {"mechanism_discovery", "mechanism_confirmation"},
            "exact_factorial_job_scope_required",
        )
        config_path = local(paths.root, job["config"])
        suffix = job["model_id"].removeprefix("Qwen/Qwen3.5-").lower().replace("-", "")
        require(
            job["id"] == f"research_20261031_factorial_c{job['cycle_index']:02d}_"
            f"{job['phase']}_{suffix}",
            "exact_job_name_model_cycle_binding_required",
        )
        config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
        require(
            config.get("run", {}).get("name") == job["id"]
            and config["run"].get("job") == "lure_mechanism_factorial_v3_20261031"
            and config.get("model", {}).get("id") == job["model_id"]
            and config.get("probe", {}).get("cycle_index") == job["cycle_index"]
            and config["probe"].get("phase") == job["phase"]
            and config["probe"].get("dataset_sha256") == job["dataset_sha256"],
            "config_exact_job_model_phase_cycle_and_dataset_required",
        )
        require(
            files.get(config["probe"]["dataset_path"]) == job["dataset_sha256"],
            "config_dataset_path_must_match_shared_cohort",
        )
        pin(job["config"])
        for key, item in config.get("probe", {}).items():
            if key.endswith("_path"):
                hash_key = key[:-5] + "_sha256"
                if hash_key in config["probe"]:
                    expected = config["probe"][hash_key]
                    pin(item, expected)
        for table in ("worker_contract_sources", "indirect_runtime_sources"):
            pins = config.get("provenance", {}).get(table)
            require(isinstance(pins, dict) and bool(pins), "config_source_contract_required")
            for path, expected in pins.items():
                pin(path, expected)
        require(
            config.get("provenance", {}).get("job_source_sha256")
            == pin("experiments/jobs/lure_mechanism_factorial_v3_20261031.py"),
            "frozen_uploaded_worker_source_required",
        )
        job_pins[job["id"]] = digest(job)
    for path in SOURCE_PATHS:
        pin(path)
    require(
        files["experiments/jobs/lure_mechanism_factorial_v3_20261031.py"]
        == plan.get("frozen_worker_sha256")
        and files["scripts/prepare_factorial_mechanism_dataset_20261031.py"]
        == plan.get("frozen_builder_sha256"),
        "plan_frozen_worker_builder_required",
    )
    for path, expected in plan.get("indirect_runtime_sources", {}).items():
        pin(path, expected)
    return plan, {
        "core_sha256": digest(core(plan)),
        "lease_sha256": sha(paths.lease),
        "job_pins": job_pins,
        "cycle_pins": cycle_pins,
        "files": files,
    }


def create_seal(paths, *, now=utc_now):
    _, pins = catalogue(paths, now=now)
    result = {
        "schema_version": 1,
        "deadline": DEADLINE.isoformat(),
        "max_cycles": CAP,
        "sessions": list(SLOTS),
        "created_at_utc": now().isoformat(),
        **pins,
        "operator_promise": "no_upper_bound_extension_or_completed_job_revival_this_lease",
        "future_changes_allowed": "append_new_shared_cohorts_below12_and_runtime_status_only",
        "controller_has_no_release_fence": True,
    }
    if paths.seal.exists():
        validate_seal(paths, pins, read(paths.seal))
        return {"status": "existing_immutable_seal_verified", "seal_sha256": sha(paths.seal)}
    atomic_json(paths.seal, result)
    require(read(paths.seal) == result, "seal_durable_readback_required")
    return {"status": "catalogue_sealed_no_GPU_action", "seal_sha256": sha(paths.seal)}


def validate_seal(paths, pins, seal):
    require(
        seal.get("schema_version") == 1
        and seal.get("max_cycles") == CAP
        and seal.get("sessions") == list(SLOTS)
        and parse_deadline(seal["deadline"]) == DEADLINE
        and seal.get("operator_promise")
        == "no_upper_bound_extension_or_completed_job_revival_this_lease"
        and seal.get("controller_has_no_release_fence") is True,
        "exact_operator_seal_required",
    )
    require(
        all(pins.get(key) == seal.get(key) for key in ("core_sha256", "lease_sha256")),
        "sealed_scope_protocol_or_lease_changed",
    )
    for table in ("job_pins", "cycle_pins", "files"):
        require(
            isinstance(seal.get(table), dict)
            and bool(seal[table])
            and all(pins[table].get(key) == expected for key, expected in seal[table].items()),
            "sealed_existing_job_config_dataset_or_source_changed",
        )


def alive(pid):
    if pid is None:
        return False
    if type(pid) is not int or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def controller_proof(paths, api):
    record = read(paths.native / "launch_pid.json")
    require(
        record.get("sessions") == SESSIONS and parse_deadline(record["deadline"]) == DEADLINE,
        "exact_controller_process_record_required",
    )
    watch = record["pids"]["controller_watchdog"]
    require(
        type(watch) is int
        and watch > 1
        and api.argv(watch) == [PYTHON, str(paths.controller), "--watch"],
        "exact_live_watchdog_required",
    )
    controllers = [
        pid
        for pid in api.children(watch)
        if api.argv(pid) == [PYTHON, str(paths.controller), "--launch"]
        and api.identity(pid)["ppid"] == watch
    ]
    require(len(controllers) == 1, "one_exact_live_controller_required")
    pid = controllers[0]
    return {
        "pid": pid,
        "identity": api.identity(pid),
        "watchdog": watch,
        "watchdog_identity": api.identity(watch),
    }


def no_target_processes(api, controller, session, jobs, *, live=alive):
    for row in jobs.values():
        for key in ("pid", "launcher_pid", "collector_pid", "analysis_pid"):
            require(not live(row.get(key)), "target_launcher_collector_or_auditor_still_alive")
        for row_history in row.get("history", []):
            require(not live(row_history.get("pid")), "target_historical_child_still_alive")
    pending, visited = list(api.children(controller)), set()
    while pending:
        pid = pending.pop()
        require(
            pid not in visited and len(visited) < 512, "bounded_controller_process_tree_required"
        )
        visited.add(pid)
        args = api.argv(pid)
        require(
            not any(item in args for item in [session, *jobs])
            and not any(any(job_id in arg for job_id in jobs) for arg in args),
            "target_session_process_descendant_still_alive",
        )
        pending.extend(api.children(pid))


def quiet_proof(session, paths, *, now=utc_now, api=None, live=alive):
    require(session in SLOTS, "only_exact_main_G4_slots_allowed")
    plan, pins = catalogue(paths, now=now)
    require(paths.seal.is_file(), "no_seal_report_only")
    validate_seal(paths, pins, read(paths.seal))
    require(len(plan["cycles"]) == CAP, "full_twelve_cohort_catalogue_not_yet_materialized")
    state = read(paths.native / "state.json")
    require(
        state.get("supervisor_status") == "running"
        and parse_deadline(state["deadline"]) == DEADLINE
        and state.get("session_prefix") == "jfactor1031"
        and session in state.get("owned_sessions", [])
        and set(state.get("owned_sessions", [])).issubset(SESSIONS)
        and all(state.get(key) is None for key in JOURNALS),
        "live_owned_controller_without_transition_required",
    )
    selected = [job for job in plan["jobs"] if job["model_id"] == SLOTS[session]]
    require(
        len(selected) == CAP and {j["cycle_index"] for j in selected} == set(range(CAP)),
        "exact_twelve_model_cohorts_required",
    )
    rows = {job["id"]: state["jobs"][job["id"]] for job in selected}
    require(
        set(state["jobs"]) == {job["id"] for job in plan["jobs"]}
        and session not in state.get("active_sessions", {})
        and session not in state.get("protected_sessions", {})
        and session not in state.get("analysis_waiting", {})
        and not set(rows) & set(state.get("cpu_analysis_active_job_ids", []))
        and not set(rows) & set(state.get("cpu_analysis_waiting_job_ids", []))
        and all(
            row.get("status") == "succeeded"
            and row.get("session") == session
            and row.get("fingerprint")
            == hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
            for job in selected
            for row in [rows[job["id"]]]
        ),
        "twelve_successes_with_no_target_active_CPU_or_protection_required",
    )
    ledger = state.get("model_local_stream", {})
    require(
        ledger.get("schema_version") == 1
        and ledger.get("training_rule") == "inverse_relation_composition",
        "strict_model_local_stream_ledger_required",
    )
    reviews = {job["id"]: ledger.get("reviews", {}).get(job["id"]) for job in selected}
    require(
        all(
            isinstance(item, dict)
            and item.get("verified") is True
            and item.get("result_missing") is False
            and item.get("scheduler_status") == "succeeded"
            and item.get("model_id") == job["model_id"]
            and item.get("dataset_sha256") == job["dataset_sha256"]
            and item.get("cycle_index") == job["cycle_index"]
            and item.get("phase") == job["phase"]
            and valid_hash(item.get("archive_sha256"))
            for job in selected
            for item in [reviews[job["id"]]]
        ),
        "all_twelve_strict_verified_stream_receipts_required",
    )
    api = api or ProcessAPI()
    controller = controller_proof(paths, api)
    no_target_processes(api, controller["pid"], session, rows, live=live)
    return {
        "plan": plan,
        "pins": pins,
        "jobs": selected,
        "rows": rows,
        "reviews": reviews,
        "controller": controller,
        "seal_sha256": sha(paths.seal),
    }


def audit_jobs(proof, paths, *, audit=None):
    if audit is None:
        audit = importlib.import_module("scripts.report_factorial_mechanism_20261031").audit_run
    result = {}
    for job in proof["jobs"]:
        row, review = proof["rows"][job["id"]], proof["reviews"][job["id"]]
        raw = Path(row["run_dir"])
        run = raw.resolve() if raw.is_absolute() else (paths.root / raw).resolve()
        require(
            run.is_relative_to((paths.root / "results/runs").resolve()) and not raw.is_symlink(),
            "collected_run_must_be_local_results_run",
        )
        checked = audit(str(run), root=paths.root)
        archive = sha(run / "artifacts.zip")
        require(
            all(
                checked.get(key) is True
                for key in ("verified", "FULL_verified", "native_proof_verified")
            )
            and checked.get("model_id") == job["model_id"]
            and checked.get("dataset_sha256") == job["dataset_sha256"]
            and checked.get("phase") == job["phase"]
            and checked.get("cycle_index") == job["cycle_index"]
            and checked.get("training_rule") == "inverse_relation_composition"
            and checked.get("archive_sha256") == review["archive_sha256"] == archive
            and checked.get("source_job_sha256")
            == proof["pins"]["files"]["experiments/jobs/lure_mechanism_factorial_v3_20261031.py"]
            and sha(run / "config.toml") == proof["pins"]["files"][job["config"]],
            "fresh_independent_FULL_native_source_dataset_audit_required",
        )
        collection, receipt, execution = (
            read(run / name)
            for name in ("collection_status.json", "collection_receipt.json", "exec_status.json")
        )
        require(
            collection.get("status") == "collected"
            and collection.get("scope") == "full"
            and collection.get("compute_status") == "validated_complete"
            and collection.get("session") == row["session"]
            and collection.get("sha256") == archive
            and collection.get("crc_verified") is True
            and collection.get("remote_sha256_verified") is True
            and receipt.get("scope") == "full"
            and receipt.get("archive_sha256") == archive
            and receipt.get("archive_bytes") == (run / "artifacts.zip").stat().st_size
            and receipt.get("remote_file_manifest_available") is True
            and receipt.get("not_collected_from_full_manifest") == []
            and execution.get("returncode") == 0
            and execution.get("failure_codes") == []
            and execution.get("done_marker_seen") is True
            and execution.get("archive_sha256") == archive,
            "FULL_CRC_remote_SHA_complete_compute_receipts_required",
        )
        native_path = run / "artifacts/native_proof.json"
        native = read(native_path)
        require(
            checked.get("artifact_sha256", {}).get("native_proof.json") == sha(native_path)
            and native.get("model_id") == job["model_id"]
            and native.get("head_dtype") in {"bfloat16", "torch.bfloat16"}
            and native.get("quantization_applied") is False
            and native.get("CPU_or_disk_offload") is False
            and isinstance(native.get("gpu"), list)
            and bool(native["gpu"])
            and all(
                "6000" in g.get("name", "") and g.get("total_memory_bytes", 0) > 0
                for g in native["gpu"]
            ),
            "actual_G4_native_BF16_proof_required",
        )
        filenames = {
            "artifacts.zip",
            "source.zip",
            "config.toml",
            "collection_status.json",
            "collection_receipt.json",
            "exec_status.json",
            "artifacts/native_proof.json",
        }
        filenames.update("artifacts/" + name for name in checked.get("artifact_sha256", {}))
        result[job["id"]] = {
            "run": str(run.relative_to(paths.root)),
            "files": {name: sha(run / name) for name in sorted(filenames)},
        }
    return result


def connection(cached, session):
    require(
        cached is not None
        and value(cached, "name") == session
        # Installed CLI uses Optional[str]: idle=None, busy='exec(...)'.
        and ("running" in cached if isinstance(cached, dict) else hasattr(cached, "running"))
        and (value(cached, "running") is False or value(cached, "running") is None)
        and all(
            isinstance(value(cached, key), str) and value(cached, key)
            for key in ("endpoint", "kernel_id", "url", "token")
        ),
        "same_owned_nonrunning_initialized_registration_required",
    )
    accelerator = value(cached, "accelerator")
    require(str(getattr(accelerator, "value", accelerator)).upper() == "G4", "G4_cache_only")
    keepalive = value(cached, "keep_alive_pid")
    require(type(keepalive) is int and keepalive > 1, "pinned_owned_keepalive_PID_required")
    return {
        "endpoint": value(cached, "endpoint"),
        "kernel_id": value(cached, "kernel_id"),
        "keep_alive_pid": keepalive,
    }


def keepalive_proof(session, identity, api):
    """CLI stop kills this cached PID: prove its exact owned daemon first."""
    pid = identity["keep_alive_pid"]
    args = api.argv(pid)
    require(
        args[:3] == [PYTHON, "-m", "colab_cli.cli"]
        and args[-3:] == ["keep-alive", identity["endpoint"], session],
        "exact_owned_keepalive_command_required",
    )
    options = args[3:-3]
    while options:
        option = options.pop(0)
        if option.startswith("--auth="):
            require(
                re.fullmatch(r"--auth=[a-z0-9_-]{1,40}", option) is not None,
                "known_keepalive_auth_option_required",
            )
        elif option == "--config":
            require(bool(options) and bool(options.pop(0)), "keepalive_config_option_required")
        else:
            raise ValueError("unknown_keepalive_process_option_preserved")
    observed = api.identity(pid)
    require(
        type(observed.get("start_ticks")) is int and observed["start_ticks"] > 0,
        "keepalive_start_identity_required",
    )
    return {"pid": pid, "identity": observed, "argv_sha256": digest(args)}


def fresh_idle(session, identity, cached, *, fetch, probe):
    assignments = list(fetch())
    matches = [item for item in assignments if value(item, "endpoint") == identity["endpoint"]]
    require(len(matches) == 1, "exact_endpoint_assignment_presence_required")
    assigned = matches[0]
    accelerator = value(assigned, "accelerator")
    require(str(getattr(accelerator, "value", accelerator)).upper() == "G4", "G4_assignment_only")
    fresh = value(assigned, "runtime_proxy_info")
    require(
        fresh is not None and value(fresh, "token") and value(fresh, "url"),
        "fresh_authenticated_proxy_credentials_required",
    )
    candidate = RefreshCandidate(
        session,
        identity["endpoint"],
        identity["kernel_id"],
        value(cached, "token"),
        value(cached, "url"),
        value(fresh, "token"),
        value(fresh, "url"),
    )
    health = probe(candidate)
    require(
        health.get("health_code") == "remote_idle"
        and health.get("http_status") == 200
        and health.get("kernel_matches") is True
        and health.get("execution_state") == "idle",
        "fresh_exact_kernel_must_be_idle",
    )


def unchanged_archives(audited, paths):
    return all(
        sha(local(paths.root, item["run"] + "/" + name)) == expected
        for item in audited.values()
        for name, expected in item["files"].items()
    )


def reconcile_attempt(session, path, *, fetch, now):
    prior = read(path)
    require(
        prior.get("session") == session
        and prior.get("model_id") == SLOTS[session]
        and prior.get("GPU") == "G4"
        and prior.get("stop_invocations") == 1
        and parse_deadline(prior["deadline"]) == DEADLINE
        and all(
            valid_hash(prior.get(key))
            for key in ("endpoint_sha256", "kernel_sha256", "seal_sha256")
        )
        and len(prior.get("audited_jobs", {})) == CAP
        and prior.get("status")
        in {
            "stop_intent_inflight_never_repeat",
            "stop_uncertain_assignment_still_present_no_repeat",
            "released_assignment_absence_verified",
        },
        "exact_durable_release_intent_required",
    )
    if prior.get("status") == "released_assignment_absence_verified":
        return {"session": session, "status": "already_released_no_repeat"}
    endpoints = [value(item, "endpoint") for item in list(fetch())]
    present = any(
        isinstance(endpoint, str)
        and hashlib.sha256(endpoint.encode()).hexdigest() == prior.get("endpoint_sha256")
        for endpoint in endpoints
    )
    prior.update(
        last_reconciled_utc=now().isoformat(),
        status=(
            "stop_uncertain_assignment_still_present_no_repeat"
            if present
            else "released_assignment_absence_verified"
        ),
    )
    atomic_json(path, prior)
    return {"session": session, "status": prior["status"], "stop_repeated": False}


def release_once(
    session,
    *,
    paths=None,
    apply=False,
    store=None,
    fetch=fetch_existing_assignments,
    probe=probe_fresh_connection,
    run=subprocess.run,
    now=utc_now,
    sleep=time.sleep,
    api=None,
    live=alive,
    audit=None,
    idle_interval=5,
):
    """Caller owns the sidecar lock. Every remote/process operation is injectable."""
    require(session in SLOTS, "only_exact_main_G4_slots_allowed")
    paths = paths or Paths()
    attempt = paths.output / "attempts" / f"{session}.json"
    intent_written = False
    stop_called = False
    try:
        require(
            not paths.stop.exists() and now() < DEADLINE - timedelta(seconds=60),
            "user_stop_or_near_deadline_preserve",
        )
        if attempt.exists():
            if not apply:
                return {"session": session, "status": "prior_attempt_report_only_no_repeat"}
            return reconcile_attempt(session, attempt, fetch=fetch, now=now)
        require(paths.seal.is_file(), "no_seal_report_only")
        proof = quiet_proof(session, paths, now=now, api=api, live=live)
        audited = audit_jobs(proof, paths, audit=audit)
        if store is None:
            from colab_cli.state import StateStore

            store = StateStore()
        identity = connection(store.get(session), session)
        process_api = api or ProcessAPI()
        keepalive = keepalive_proof(session, identity, process_api)
        for index in range(3):
            require(
                quiet_proof(session, paths, now=now, api=api, live=live) == proof,
                "catalogue_or_target_dispatch_state_changed",
            )
            cached = store.get(session)
            require(connection(cached, session) == identity, "owned_connection_changed")
            require(
                keepalive_proof(session, identity, process_api) == keepalive,
                "owned_keepalive_process_identity_changed",
            )
            fresh_idle(session, identity, cached, fetch=fetch, probe=probe)
            if index < 2:
                sleep(idle_interval)
        require(unchanged_archives(audited, paths), "audited_artifacts_changed_before_stop")
        require(
            quiet_proof(session, paths, now=now, api=api, live=live) == proof,
            "final_dispatch_state_changed",
        )
        if not apply:
            return {
                "session": session,
                "status": "eligible_dry_run_no_stop",
                "FULL_verified_completed_jobs": CAP,
                "GPU_action": False,
            }
        intent = {
            "session": session,
            "model_id": SLOTS[session],
            "GPU": "G4",
            "deadline": DEADLINE.isoformat(),
            "created_at_utc": now().isoformat(),
            "endpoint_sha256": hashlib.sha256(identity["endpoint"].encode()).hexdigest(),
            "kernel_sha256": hashlib.sha256(identity["kernel_id"].encode()).hexdigest(),
            "seal_sha256": proof["seal_sha256"],
            "catalogue": proof["pins"],
            "controller": proof["controller"],
            "keepalive": keepalive,
            "audited_jobs": audited,
            "stop_invocations": 1,
            "status": "stop_intent_inflight_never_repeat",
            "no_controller_release_fence_operator_seal_required": True,
        }
        atomic_json(attempt, intent)
        require(read(attempt) == intent, "release_intent_durable_readback_required")
        intent_written = True
        require(
            quiet_proof(session, paths, now=now, api=api, live=live) == proof
            and connection(store.get(session), session) == identity,
            "final_after_intent_dispatch_or_connection_changed",
        )
        fresh_idle(session, identity, store.get(session), fetch=fetch, probe=probe)
        require(
            quiet_proof(session, paths, now=now, api=api, live=live) == proof
            and connection(store.get(session), session) == identity,
            "last_moment_controller_or_connection_changed_no_stop",
        )
        require(
            keepalive_proof(session, identity, process_api) == keepalive,
            "last_moment_keepalive_identity_changed_no_stop",
        )
        require(
            not paths.stop.exists() and now() < DEADLINE - timedelta(seconds=60),
            "user_stop_or_near_deadline_preserve",
        )
        stop_called = True
        result = run(
            [CLI, "stop", "-s", session], capture_output=True, text=True, check=False, timeout=25
        )
        intent["stop_returncode"] = result.returncode
        atomic_json(attempt, intent)
        return reconcile_attempt(session, attempt, fetch=fetch, now=now)
    except Exception as error:
        code = str(error)
        safe_code = code if re.fullmatch(r"[A-Za-z0-9_]{1,160}", code) else type(error).__name__
        return {
            "session": session,
            "status": "preserved_or_uncertain_no_stop_retry",
            "reason": safe_code,
            "error_class": type(error).__name__,
            "durable_stop_intent_exists": intent_written or attempt.exists(),
            "GPU_stop_requested_this_call": stop_called,
            "GPU_action": stop_called,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal", action="store_true", help="Record immutable max12 operator promise"
    )
    parser.add_argument("--apply", action="store_true", help="Allow one exact completed G4 stop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true")
    parser.add_argument("--session", action="append", choices=list(SLOTS))
    args = parser.parse_args(argv)
    require(not (args.seal and (args.apply or args.watch)), "seal_is_separate_no_GPU_action")
    logging.disable(logging.CRITICAL)
    paths = Paths()
    with StateLock(paths.output / "sidecar.lock"):
        if args.seal:
            print(json.dumps(create_seal(paths)), flush=True)
            return
        while True:
            if paths.stop.exists() or utc_now() >= DEADLINE - timedelta(seconds=60):
                return
            results = [
                release_once(session, paths=paths, apply=args.apply)
                for session in (args.session or list(SLOTS))
            ]
            status = {
                "updated_at_utc": utc_now().isoformat(),
                "deadline": DEADLINE.isoformat(),
                "apply": args.apply,
                "sessions": results,
            }
            atomic_json(paths.output / "status.json", status)
            print(json.dumps(status), flush=True)
            if not args.watch:
                return
            time.sleep(
                min(30, max(0, (DEADLINE - timedelta(seconds=60) - utc_now()).total_seconds()))
            )


if __name__ == "__main__":
    main()
