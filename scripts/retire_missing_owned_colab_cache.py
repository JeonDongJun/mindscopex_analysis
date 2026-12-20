"""Retire only a stale exact-owned local connection; never stop a VM or execute a cell."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.refresh_colab_proxy_tokens import fetch_existing_assignments, value  # noqa: E402

OWNED = frozenset(("greedy1006-a", "greedy1006-b", "greedy1006-c"))


def idle_owned(state, name):
    if (name not in OWNED or name not in state.get("owned_sessions", [])
            or name in state.get("active_sessions", {})
            or name in state.get("protected_sessions", {})):
        raise ValueError("Exact_owned_idle_unprotected_connection_required")
    for row in state.get("jobs", {}).values():
        if row.get("session") == name and row.get("status") in {
            "running", "collecting", "analyzing", "awaiting_collection"
        }:
            raise ValueError("Active_or_uncollected_job_connection_must_be_preserved")


def missing_proof(record, first, second, health):
    if (not isinstance(record, dict) or record.get("name") not in OWNED
            or not record.get("endpoint") or not record.get("kernel_id")
            or record.get("running")):
        raise ValueError("Exact_nonrunning_cached_identity_required")
    for assignments in (first, second):
        if (not isinstance(assignments, list)
                or any(value(a, "endpoint") == record["endpoint"] for a in assignments)):
            raise ValueError("Two_successful_assignment_reads_must_confirm_endpoint_absent")
    if (health.get("source") != "jupyter_rest"
            or health.get("health_code") != "remote_kernel_missing"
            or type(health.get("http_status")) is not int
            or health["http_status"] != 404 or health.get("local_running") is not False):
        raise ValueError("Exact_cached_kernel_404_and_no_local_execution_required")


def remove_exact(records, name, expected):
    if records.get(name) != expected:
        raise ValueError("Connection_identity_or_credentials_changed_during_proof")
    result = copy.deepcopy(records)
    del result[name]
    return result


def retire(name, state_path, *, apply=False, store=None, fetch=None, probe=None):
    from colab_cli.state import StateStore

    from experiments.runners.artifact_transport import probe_existing_kernel

    state_path = Path(state_path)
    state = json.loads(state_path.read_bytes())
    idle_owned(state, name)
    store = store or StateStore()
    cached = store.get(name)
    if cached is None:
        return {"name": name, "status": "already_local_missing", "vm_mutated": False}
    # CLI's typed last_execution is a tuple; its raw JSON representation is a list.
    expected = cached.model_dump(mode="json") if hasattr(cached, "model_dump") else dict(cached)
    fetch = fetch or fetch_existing_assignments
    first = list(fetch())
    health = (probe or probe_existing_kernel)(name, timeout=10)
    second = list(fetch())
    missing_proof(expected, first, second, health)
    if apply:
        with store._lock_exclusive() as stream:
            # Raw dictionary preserves unknown fields and every unrelated VM.
            stream.seek(0)
            records = json.loads(stream.read())
            current = records.get(name)
            if current is None or any(current.get(k) != v for k, v in expected.items()):
                raise ValueError("Exact_cached_connection_CAS_changed")
            idle_owned(json.loads(state_path.read_bytes()), name)
            result = remove_exact(records, name, current)
            store._write_data(stream, json.dumps(result, ensure_ascii=False, indent=2))
    status = "retired_local_stale_reference" if apply else "verified_no_write"
    return {"name": name, "status": status,
            "assignment_absence_reads": 2, "exact_kernel_http_status": 404,
            "vm_mutated": False, "scientific_artifacts_mutated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=sorted(OWNED))
    parser.add_argument("--state", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    print(json.dumps(retire(args.name, args.state, apply=args.apply)))


if __name__ == "__main__":
    main()
