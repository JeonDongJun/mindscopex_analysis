"""Read-only scoped controller/progress/kernel inspection; no credentials printed."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SESSIONS = tuple("targeted1007-" + suffix for suffix in ("a", "b", "c"))
NATIVE = Path("/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json")


def snapshot(state, queue):
    if (
        state.get("session_prefix") != "targeted1007"
        or queue.get("session_prefix") != "targeted1007"
        or not set(state.get("owned_sessions", [])).issubset(SESSIONS)
        or queue.get("sessions") != list(SESSIONS)
        or queue.get("adopt_sessions") != []
    ):
        raise ValueError("Exact_owned_three_session_batch_required")
    active = []
    for session, name in state.get("active_sessions", {}).items():
        if session not in SESSIONS:
            raise ValueError("Foreign_active_session_rejected")
        record = state["jobs"][name]
        item = {
            "session": session, "job": name, "workflow_status": record["status"],
            "run_dir": record.get("run_dir"),
        }
        partial = record.get("partial_dir")
        if partial:
            path = Path(partial) / "progress.json"
            if path.is_file():
                value = json.loads(path.read_bytes())
                item["cached_progress"] = {
                    k: value.get(k) for k in ("stage", "completed", "total", "complete", "failed")
                }
                item["cached_progress"]["observed_file_mtime_utc"] = datetime.fromtimestamp(
                    path.stat().st_mtime, UTC
                ).isoformat()
                item["cached_progress"]["not_scientifically_completed_or_live_progress"] = True
        active.append(item)
    imported = set(state.get("imported_terminal_job_ids", []))
    own = {name: row for name, row in state["jobs"].items() if name not in imported}
    return {
        "utc": datetime.now(UTC).isoformat(),
        "controller_updated_at": state.get("updated_at"),
        "controller_status": state.get("supervisor_status"),
        "deadline": state.get("deadline"),
        "active": active,
        "protected_collection_sessions": state.get("protected_sessions", {}),
        "next_pending": [j["id"] for j in queue["jobs"]
                         if state["jobs"].get(j["id"], {}).get("status") == "pending"][:8],
        "own_workflow_counts": {
            status: sum(r["status"] == status for r in own.values())
            for status in sorted({r["status"] for r in own.values()})
        },
        "GPU_or_kernel_mutations": 0,
        "queue_and_state_writes": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=NATIVE)
    parser.add_argument("--probe-kernels", action="store_true")
    args = parser.parse_args()
    state = json.loads(args.state.read_bytes())
    queue = json.loads((ROOT / "experiments/queues/targeted_validation_20261007.json").read_bytes())
    result = snapshot(state, queue)
    if args.probe_kernels:
        from experiments.runners.artifact_transport import probe_existing_kernel

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {name: pool.submit(probe_existing_kernel, name, timeout=10)
                       for name in SESSIONS if name in state["owned_sessions"]}
            result["read_only_kernel_health"] = {name: task.result()
                                                for name, task in futures.items()}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
