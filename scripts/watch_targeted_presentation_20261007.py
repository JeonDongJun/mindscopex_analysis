"""Bounded read-only batch watch; regenerate local audited presentation exports.

Does not own, interrupt, start or assign Colab sessions. It never edits the
experiment queue/state and never counts an uncollected result as complete.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import parse_deadline, utc_now  # noqa: E402

PREFIX = "targeted1007"


def completed_signature(state):
    if state.get("session_prefix") != PREFIX:
        raise ValueError("Only_the_owned_targeted1007_batch_is_in_scope")
    imported = set(state.get("imported_terminal_job_ids", []))
    return tuple(
        sorted(
            (name, row["status"], row.get("run_dir"), row.get("fingerprint"))
            for name, row in state["jobs"].items()
            if name not in imported
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--until", required=True)
    parser.add_argument("--interval-seconds", type=int, default=60)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    deadline = parse_deadline(args.until)
    if not 30 <= args.interval_seconds <= 300:
        raise ValueError("Bounded_30_to_300_second_read_interval_required")
    previous = None
    while True:
        state = json.loads(args.state.read_bytes())
        signature = completed_signature(state)
        if signature != previous:
            if not args.watch:
                print(json.dumps({"status": "dry_run", "jobs": len(signature)}))
                return
            try:
                result = subprocess.run(
                    [sys.executable, "scripts/report_targeted_validation_20261007.py",
                     "--state", str(args.state)],
                    cwd=ROOT, capture_output=True, text=True, timeout=180,
                )
            except subprocess.TimeoutExpired:
                result = subprocess.CompletedProcess([], 124, "", "Local export timed out")
            # Report argv is local only; no CLI/API credentials are consumed here.
            print(json.dumps({
                "utc": datetime.now().astimezone().isoformat(),
                "status": "report_updated" if result.returncode == 0 else "report_failed",
                "returncode": result.returncode,
                "jobs": len(signature),
                "stdout": result.stdout[-1500:],
                "stderr": result.stderr[-2000:],
            }), flush=True)
            if result.returncode == 0:
                previous = signature
        if not args.watch or utc_now() >= deadline:
            break
        time.sleep(min(args.interval_seconds, max(0, (deadline - utc_now()).total_seconds())))


if __name__ == "__main__":
    main()
