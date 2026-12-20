"""CPU-only October 17 adapter around the frozen October 10 report auditor.

Scientific validation, source hashes and the GPU job name remain unchanged.
An isolated module instance accepts both owned run dates, resolves its own
state/output directories, and uses crash-releasing OS report locks. Nothing
in the old reporting directories or frozen scientific sources is modified.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "results/analysis/lure_transfer_20261017"
PRESENTATION = ROOT / "results/analysis/presentation/2026-10-17/lure_transfer"
STATE = OUTPUT / "state.json"
JOB = "jlens_followup_20261010"
FROZEN_WORKER_SHA256 = "f9ff6b1cf8c829a2a69411bf27931edaeb211490bba0d35dc045b2a0d26f70ef"
FROZEN_REPORTER_SHA256 = "ed448ca311327930f9d8ce659cde769a94f839261f8e4b4fad19af1047785b4d"
FROZEN_REPORTER = ROOT / "scripts/report_jlens_followup_20261010.py"
LEGACY_OUTPUT = ROOT / "results/analysis/jlens_followup_20261010"
LEGACY_PRESENTATION = ROOT / "results/analysis/presentation/2026-10-10/followup"
RUN_NAME = re.compile(
    r"research_(?:20261010|20261017)_jfollow_r([0-9]{2})_"
    r"(clean_screen|causal_screen|feature_scan|direction_transfer|lens_calibration)_"
    r"(2b|9b|27b|35ba3b)\Z"
)


def _load_frozen_reporter():
    if hashlib.sha256(FROZEN_REPORTER.read_bytes()).hexdigest() != FROZEN_REPORTER_SHA256:
        raise ValueError("Frozen_reporter_source_changed")
    spec = importlib.util.spec_from_file_location(
        "_lure_transfer_20261017_frozen_reporter", FROZEN_REPORTER
    )
    if spec is None or spec.loader is None:
        raise ImportError("Frozen_reporter_loader_unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_engine = _load_frozen_reporter()
_frozen_render_html = _engine.render_html


@contextlib.contextmanager
def derived_report_lock(destination, *, timeout_seconds=30):
    """Use OS locks, released on process exit even when a reporter is killed.

The file may persist as a harmless lock inode; existence does not imply a held
lock. Writers for this campaign use one execution OS (the WSL controller).
"""
    path = Path(destination) / ".lure-transfer-report.lock"
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        until = time.monotonic() + timeout_seconds
        if os.name == "nt":
            import msvcrt

            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

        while True:
            try:
                acquire()
                break
            except (BlockingIOError, OSError):
                if time.monotonic() >= until:
                    raise ValueError("Concurrent_derived_report_OS_lock_timeout") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            release()


def render_html(payload):
    """Change presentation labels only; all scientific tables are inherited."""
    return _frozen_render_html(payload).replace(
        "함정 특징 후속 실험 · 2026-10-10", "함정 특징 전이 실험 · 2026-10-17"
    ).replace("22시 마감 보고:", "실행 마감 보고:")


def configure():
    """Configure only this private engine, never the importable old reporter.

    Default arguments in the frozen save function captured its old output paths.
    Therefore this adapter's save_report explicitly passes BOTH destinations.
    Report deadlines are read from the new state, not a hard-coded date/hour.
    """
    if _engine.JOB != JOB or _engine.FROZEN_WORKER_SHA256 != FROZEN_WORKER_SHA256:
        raise ValueError("Frozen_scientific_job_and_worker_must_be_unchanged")
    _engine.OUTPUT = OUTPUT
    _engine.PRESENTATION = PRESENTATION
    _engine.RUN_NAME = RUN_NAME
    _engine.derived_report_lock = derived_report_lock
    _engine.render_html = render_html
    return _engine


def audit_run(run_dir, *, root=ROOT, seen=(), _memo=None):
    return configure().audit_run(run_dir, root=root, seen=seen, _memo=_memo)


def report(state_path=None, *, root=ROOT):
    payload = configure().report(state_path if state_path is not None else STATE, root=root)
    payload["report_adapter"] = {
        "name": "lure_transfer_20261017",
        "frozen_reporter_source_sha256": FROZEN_REPORTER_SHA256,
        "frozen_worker_source_sha256": FROZEN_WORKER_SHA256,
        "scientific_JOB_unchanged": True,
        "old_outputs_overwritten": False,
        "GPU_executed_by_reporter": False,
    }
    return payload


def _separate_output(path):
    resolved = Path(path).resolve()
    if any(
        resolved.is_relative_to(old.resolve())
        for old in (LEGACY_OUTPUT, LEGACY_PRESENTATION)
    ):
        raise ValueError("Old_report_output_directories_are_read_only_to_this_adapter")
    return Path(path)


def save_report(payload, output_root=None, *, presentation_root=None):
    output = _separate_output(OUTPUT if output_root is None else output_root)
    presentation = _separate_output(
        PRESENTATION if presentation_root is None else presentation_root
    )
    configure().save_report(payload, output, presentation_root=presentation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--audit-run")
    args = parser.parse_args(argv)
    if args.audit_run:
        checked = audit_run(args.audit_run)
        print(
            json.dumps(
                {k: v for k, v in checked.items() if k != "phase_ledgers"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if checked["FULL_verified"] and checked["native_proof_verified"] else 1
    payload = report(args.state)
    if args.save:
        save_report(payload, args.output_root)
    print(
        json.dumps(
            {"status": payload["status"], "five_line_summary": payload["five_line_summary"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


configure()

if __name__ == "__main__":
    sys.exit(main())
