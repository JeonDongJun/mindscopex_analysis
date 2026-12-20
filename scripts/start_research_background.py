"""Start the finite Colab supervisor and Notion observer detached in Linux/WSL."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import StateLock, atomic_json, parse_deadline, utc_now


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true", help="Do not publish to Notion")
    args = parser.parse_args()
    if os.name == "nt":
        parser.error("Run this launcher in the Colab-enabled WSL environment")
    plan_path, native_dir, output = (
        args.plan.resolve(),
        args.native_dir.resolve(),
        args.output.resolve(),
    )
    plan = json.loads(plan_path.read_text())
    if utc_now() >= parse_deadline(plan["deadline"]):
        parser.error("Deadline has already passed")
    if native_dir == ROOT or not native_dir.is_absolute():
        parser.error("Use an explicitly named native supervision directory")
    native_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    # WSL non-login launches do not inherit the interactive CLI installation path.
    environment = dict(os.environ)
    environment["PATH"] = str(Path.home() / ".local/bin") + os.pathsep + environment.get("PATH", "")
    record_path = native_dir / "processes.json"
    with StateLock(native_dir / "start.lock"):
        if record_path.exists():
            previous = json.loads(record_path.read_text())
            for key in ("supervisor_pid", "observer_pid"):
                pid = int(previous.get(key, 0))
                if pid > 1 and Path(f"/proc/{pid}").exists():
                    parser.error(f"A recorded {key} is already active: {pid}")
        commands = {
            "supervisor": [
                sys.executable,
                str(ROOT / "experiments/runners/overnight_research.py"),
                "--plan",
                str(plan_path),
                "--state",
                str(native_dir / "state.json"),
                "--status-snapshot",
                str(output / "state.json"),
                "--watchdog",
            ],
            "observer": [
                sys.executable,
                str(ROOT / "scripts/research_observer.py"),
                "--plan",
                str(plan_path),
                "--supervisor-state",
                str(native_dir / "state.json"),
                "--state",
                str(native_dir / "observer.json"),
                "--output",
                str(output),
            ],
        }
        record = {
            "plan": str(plan_path),
            "deadline": plan["deadline"],
            "native_dir": str(native_dir),
            "output": str(output),
            "local_only": args.local_only,
        }
        if args.local_only:
            commands["observer"].append("--local-only")
        for label, argv in commands.items():
            with (native_dir / f"{label}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    argv,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env=environment,
                )
            record[label + "_pid"] = process.pid
            atomic_json(record_path, record)
        print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
