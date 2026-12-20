"""Initialize only a proven owned freshly allocated kernel, once per endpoint.

No allocation, model loading, interruption, deletion or cache pruning occurs.
The sole remote action is nonce-tagged print plus CUDA device-name inspection.
Frozen experiment/controller files and their state are never edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import secrets
import subprocess
import sys
import time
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
from scripts.refresh_colab_proxy_tokens import fetch_existing_assignments, value  # noqa: E402

DEADLINE = datetime(2026, 11, 1, 8, tzinfo=UTC)
OWNED = tuple([f"jfactor1031-{letter}" for letter in "abcd"]
              + [f"jread1031-{letter}" for letter in "abc"])
CLI = "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/colab"
OUTPUT = ROOT / "results/runtime/owned_kernel_warmup_20261031"
PREFIX = "MINDSCOPEX_OWNED_KERNEL_WARMUP "
BLOCKING = {"running", "launching", "collecting", "analyzing", "analysis_waiting",
            "awaiting_collection", "awaiting_remote_completion"}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def pid_alive(pid):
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


def paths_for(session, *, root=ROOT, native_root=Path("/home/jdj98/mindscopex_supervision")):
    if session not in OWNED:
        raise ValueError("exact_owned_warmup_name_required")
    scope = ("factorial_mechanism_20261031" if session.startswith("jfactor")
             else "trap_readability_aux_20261031")
    return {"state": native_root / scope / "state.json",
            "stop": native_root / scope / "stop_requested.json",
            "lease": root / "results/analysis" / scope / "lease.json"}


def state_proof(session, paths, *, now=utc_now, live=pid_alive):
    if paths["stop"].exists() or now() >= DEADLINE - timedelta(seconds=60):
        raise ValueError("stopped_or_near_deadline_no_warmup")
    state = json.loads(paths["state"].read_bytes())
    lease = json.loads(paths["lease"].read_bytes())
    if (parse_deadline(lease["deadline"]) != DEADLINE
            or parse_deadline(state["deadline"]) != DEADLINE
            or session not in state.get("owned_sessions", [])
            or session in state.get("active_sessions", {})
            or session in state.get("protected_sessions", {})
            or session in state.get("analysis_waiting", {})):
        raise ValueError("exact_owned_inactive_unprotected_finite_session_required")
    request = state.get("transport_preallocations", {}).get(session, {})
    if (request.get("status") != "allocation_succeeded_awaiting_kernel"
            or request.get("requested_gpu") not in {"T4", "G4"}
            or type(request.get("request_count")) is not int or request["request_count"] < 1):
        raise ValueError("controller_successful_preallocation_receipt_required")
    rows = {key: row for key, row in state.get("jobs", {}).items()
            if row.get("session") == session}
    for key, row in rows.items():
        if (row.get("status") in BLOCKING or live(row.get("pid"))
                or key in state.get("cpu_analysis_active_job_ids", [])
                or key in state.get("cpu_analysis_waiting_job_ids", [])):
            raise ValueError("active_GPU_collector_or_CPU_process_must_be_preserved")
    binding = {"session": session, "request": request, "jobs": rows,
               "lease_sha256": sha(paths["lease"].read_bytes())}
    return {"requested_gpu": request["requested_gpu"],
            "state_sha256": sha(json.dumps(binding, sort_keys=True).encode())}


def connection_identity(cached, session):
    if (cached is None or value(cached, "name") != session or value(cached, "kernel_id")
            or value(cached, "running")
            or any(not isinstance(value(cached, key), str) or not value(cached, key)
                   for key in ("endpoint", "url", "token"))):
        raise ValueError("exact_cached_fresh_nonrunning_kernel_None_required")
    accelerator = value(cached, "accelerator")
    gpu = str(getattr(accelerator, "value", accelerator)).upper()
    if gpu not in {"G4", "T4"}:
        raise ValueError("owned_expected_GPU_registration_required")
    return {"endpoint": value(cached, "endpoint"), "gpu": gpu}


def matching_assignment(assignments, endpoint, gpu):
    if not isinstance(assignments, list):
        raise ValueError("authenticated_assignment_GET_list_required")
    matches = [item for item in assignments if value(item, "endpoint") == endpoint]
    if len(matches) != 1:
        raise ValueError("exact_allocated_endpoint_must_still_be_assigned")
    actual = value(matches[0], "accelerator")
    if str(getattr(actual, "value", actual)).upper() != gpu:
        raise ValueError("assigned_GPU_must_match_owned_preallocation")


def parse_nonce(stdout, nonce):
    rows = [line[len(PREFIX):] for line in (stdout or "").splitlines() if line.startswith(PREFIX)]
    if len(rows) != 1:
        raise ValueError("exact_single_nonce_response_required")
    row = json.loads(rows[0])
    allowed_gpu_characters = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ._()-"
    )
    if (not isinstance(row, dict) or set(row) != {"nonce", "cuda_available", "gpu"}
            or row.get("nonce") != nonce or row.get("cuda_available") is not True
            or not isinstance(row.get("gpu"), str) or not 1 <= len(row["gpu"]) <= 160
            or any(character not in allowed_gpu_characters for character in row["gpu"])):
        raise ValueError("nonce_and_finite_GPU_metadata_must_match")
    return {"cuda_available": True, "gpu": row["gpu"], "nonce_verified": True}


def warmup_once(session, *, output=OUTPUT, paths=None, store=None,
                fetch=fetch_existing_assignments, run=subprocess.run, now=utc_now,
                live=pid_alive, dry_run=False):
    """Caller holds the sidecar lock; every remote/process dependency is injectable."""
    if session not in OWNED:
        raise ValueError("exact_owned_warmup_name_required")
    paths = paths or paths_for(session)
    output = Path(output)
    attempt_path = None
    try:
        proof = state_proof(session, paths, now=now, live=live)
        if store is None:
            from colab_cli.state import StateStore

            store = StateStore()
        identity = connection_identity(store.get(session), session)
        if identity["gpu"] != proof["requested_gpu"]:
            raise ValueError("cached_GPU_must_match_controller_request")
        matching_assignment(list(fetch()), identity["endpoint"], identity["gpu"])
        endpoint_hash = sha(identity["endpoint"].encode())
        attempt_path = output / "attempts" / f"{session}-{endpoint_hash}.json"
        if attempt_path.exists():
            prior = json.loads(attempt_path.read_bytes())
            return {"session": session, "status": "prior_attempt_preserved_no_repeat",
                    "prior_status": prior.get("status"), "model_executed": False}
        if dry_run:
            return {"session": session, "status": "eligible_verified_no_write_no_exec",
                    "requested_gpu": identity["gpu"], "model_executed": False}
        nonce = secrets.token_hex(16)
        intent = {"session": session, "endpoint_sha256": endpoint_hash, "nonce": nonce,
                  "state_sha256": proof["state_sha256"], "requested_gpu": identity["gpu"],
                  "status": "warmup_request_inflight_no_repeat", "at_utc": now().isoformat(),
                  "model_executed": False, "runtime_allocated": False}
        atomic_json(attempt_path, intent)
        if json.loads(attempt_path.read_bytes()) != intent:
            raise ValueError("warmup_intent_readback_required")
        # A changed registration, new local work, user stop or allocation loss
        # cancels execution. A failed intent is never silently replayed.
        if (state_proof(session, paths, now=now, live=live) != proof
                or connection_identity(store.get(session), session) != identity):
            raise ValueError("owned_registration_or_dispatch_state_changed_before_exec")
        matching_assignment(list(fetch()), identity["endpoint"], identity["gpu"])
        code = (
            "import json,torch\n"
            f"print({PREFIX!r}+json.dumps({{'nonce':{nonce!r},"
            "'cuda_available':bool(torch.cuda.is_available()),"
            "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}),"
            "flush=True)\n"
        )
        result = run([CLI, "exec", "-s", session, "--timeout", "40"], input=code,
                     capture_output=True, text=True, check=False, timeout=55)
        if result.returncode != 0:
            raise ValueError("first_kernel_exec_failed_or_ambiguous_no_retry")
        metadata = parse_nonce(result.stdout, nonce)
        final = {**intent, **metadata, "status": "nonce_verified_first_kernel_initialized",
                 "finished_at_utc": now().isoformat(), "kernel_reprobe_required": True}
        atomic_json(attempt_path, final)
        return {key: value for key, value in final.items()
                if key not in {"nonce", "state_sha256", "endpoint_sha256"}}
    except Exception as error:
        result = {"session": session, "status": "preserved_no_model_execution",
                  "error_class": type(error).__name__, "model_executed": False,
                  "reason_code": str(error) if isinstance(error, ValueError)
                  and str(error).replace("_", "").isalnum() else "unverified_or_unavailable"}
        if attempt_path is not None and attempt_path.exists():
            original = json.loads(attempt_path.read_bytes())
            atomic_json(attempt_path, {**original, **result, "automatic_retry_forbidden": True})
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--session", action="append", choices=OWNED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        raise ValueError("native_WSL_CLI_state_required")
    logging.disable(logging.CRITICAL)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with StateLock(OUTPUT / "sidecar.lock"):
        while utc_now() < DEADLINE - timedelta(seconds=60):
            rows = [warmup_once(name, dry_run=args.dry_run) for name in (args.session or OWNED)]
            atomic_json(OUTPUT / "status.json", {"at_utc": utc_now().isoformat(), "sessions": rows})
            if args.once:
                print(json.dumps(rows), flush=True)
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
