"""Prepare, supervise and report one finite, owned common-input budget follow-up."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.run_opus_behavior_batch_20261007 import finish_owned  # noqa: E402

PLAN = ROOT / "experiments/queues/opus_common_budget_20261007.json"
OUTPUT = ROOT / "results/analysis/opus_common_budget_20261007"
SNAPSHOT = OUTPUT / "state.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/opus_common_budget_20261007")
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
CPU_PYTHON = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python")
SESSIONS = ["opusb1007-a", "opusb1007-b", "opusb1007-c"]
MODELS = {"2b": "2B", "9b": "9B", "27b": "27B", "35ba3b": "35B-A3B"}
JOB_PREFIX = "targeted_20261007_opus_common_on8192_"


def commands(plan, *, now=None):
    now = now or datetime.now(UTC)
    deadline = datetime.fromisoformat(plan["deadline"].replace("Z", "+00:00"))
    if deadline.tzinfo is None or not now < deadline <= now + timedelta(hours=4):
        raise ValueError("Finite_aware_deadline_within_four_hours_required")
    if (
        plan.get("sessions") != SESSIONS
        or plan.get("session_prefix") != "opusb1007"
        or plan.get("adopt_sessions") != []
        or plan.get("remote_health_probes") is not True
        or {job["id"] for job in plan.get("jobs", [])}
        != {JOB_PREFIX + key + "_v1" for key in MODELS}
        or len(plan["jobs"]) != 4
        or any(job.get("max_attempts") != 1 for job in plan["jobs"])
    ):
        raise ValueError("Only_four_once_compute_jobs_and_three_exact_new_sessions_allowed")
    return {
        "controller": [
            str(CLI_PYTHON),
            str(ROOT / "experiments/runners/overnight_research.py"),
            "--plan",
            str(PLAN),
            "--state",
            str(NATIVE / "state.json"),
            "--status-snapshot",
            str(SNAPSHOT),
            "--watchdog",
        ],
        "credentials": [
            str(CLI_PYTHON),
            str(ROOT / "scripts/refresh_colab_proxy_tokens.py"),
            "--sessions",
            *SESSIONS,
            "--apply",
            "--watch-until",
            (deadline + timedelta(minutes=10)).isoformat(),
            "--interval-seconds",
            "120",
            "--expiry-margin-seconds",
            "600",
        ],
        "report": [str(CPU_PYTHON), str(Path(__file__).resolve()), "--report"],
    }


def prepare(*, apply=False):
    from scripts.prepare_opus_common_budget_20261007 import build_inputs

    files, jobs, proposal = build_inputs()
    plan = {
        "deadline": (datetime.now(UTC) + timedelta(hours=3)).isoformat(),
        "session_prefix": "opusb1007",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "checkpoint_interval_seconds": 300,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "evaluation_role": "development",
        "decoding": "greedy",
        "batch_scope": "Fixed common six: separate ON8192; reuse original OFF64",
        "jobs": jobs,
    }
    commands(plan)
    if apply:
        if not sys.platform.startswith("linux"):
            raise ValueError("Apply_only_in_owned_Colab_enabled_WSL")
        if any(path.exists() for path in (PLAN, SNAPSHOT, NATIVE / "state.json")):
            raise ValueError("Never_overwrite_existing_batch")
        prior = json.loads(
            (ROOT / "results/analysis/opus_type_behavior_20261007/state.json").read_bytes()
        )
        if prior.get("supervisor_status") != "queue_exhausted" or any(
            prior.get(key)
            for key in (
                "active_sessions",
                "protected_sessions",
                "cpu_analysis_active_job_ids",
                "cpu_analysis_waiting_job_ids",
            )
        ):
            raise ValueError("Prior_owned_batch_must_be_idle")
        if build_inputs()[0] != files:
            raise ValueError("Source_changed_during_proposal")
        for relative, raw in files.items():
            path = ROOT / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Existing_frozen_input_changed")
        for relative, raw in files.items():
            path = ROOT / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(raw)
        validate_plan(plan)
        atomic_json(PLAN, plan)
    return {
        **proposal,
        "queue_writes": int(apply),
        "applied": apply,
        "sessions": SESSIONS,
        "deadline": plan["deadline"],
        "queue": str(PLAN),
        "old_state_or_artifact_writes": 0,
    }


def describe_row(model, case, row):
    return {
        "model": model,
        "case_id": row["case_id"],
        "family": case["family"],
        "condition": case["condition"],
        "question": case["prompt"],
        "correct_answer": case["correct_answer"],
        "lure_answer": case["lure_answer"],
        "OFF64_answer": case["source_OFF64"]["answer"],
        "OFF64_label": case["source_OFF64"]["answer_label"],
        "ON4096_answer": case["source_ON4096"]["answer"],
        "ON4096_label": case["source_ON4096"]["answer_label"],
        "source_kind": row["source_condition"],
        "ON8192_answer": row["answer"],
        "ON8192_label": row["answer_label"],
        "ON8192_tokens": row["output_tokens"],
        "elapsed_seconds": row["elapsed_seconds"],
        "followup_outcome": row["followup_outcome"],
        "prefix_comparison": json.dumps(row["prefix_comparison"], sort_keys=True),
    }


def report():
    from scripts.prepare_opus_common_budget_20261007 import audit_run, native

    plan = json.loads(PLAN.read_bytes())
    state = json.loads(SNAPSHOT.read_bytes()) if SNAPSHOT.exists() else {"jobs": {}}
    runs, rows = [], []
    for key, label in MODELS.items():
        identifier = JOB_PREFIX + key + "_v1"
        record = state.get("jobs", {}).get(identifier, {})
        entry = {
            "model": label,
            "job_id": identifier,
            "workflow_status": record.get("status", "not_started"),
            "scientific_status": "not_yet_verified",
        }
        if record.get("status") == "succeeded":
            try:
                run = Path(record["run_dir"]).resolve()
                if not run.is_relative_to(ROOT / "results/runs"):
                    raise ValueError("Run_outside_results")
                actual = audit_run(run)
                if (
                    not native.typed_equal(actual, json.loads((run / "analysis.json").read_bytes()))
                    or actual["run_name"] != identifier
                ):
                    raise ValueError("Fresh_CPU_audit_differs_from_saved_receipt")
                cases = {
                    c["case_id"]: c
                    for c in json.loads((run / "artifacts/cohort.json").read_bytes())["cases"]
                }
                own = json.loads((run / "artifacts/baselines.json").read_bytes())
                rows.extend(describe_row(label, cases[r["case_id"]], r) for r in own)
                entry.update(
                    scientific_status="fresh_CPU_verified_complete",
                    audit=actual,
                    run_dir=str(run.relative_to(ROOT)),
                    fresh_ON_generations=6,
                )
            except (ValueError, KeyError, OSError) as error:
                entry.update(scientific_status="audit_failed", error=str(error))
        else:
            entry["error"] = record.get("error")
        runs.append(entry)
    output = {
        "status": "complete_four_model_common_six" if len(rows) == 24 else "partial_or_pending",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "deadline": plan["deadline"],
        "verified_fresh_ON_generations": len(rows),
        "expected_fresh_ON_generations": 24,
        "new_OFF_generations": 0,
        "inputs_per_model": 6,
        "models": runs,
        "old45_results_changed": False,
        "combine_with_original45_accuracy_allowed": False,
        "limit": "Outcome-selected development follow-up, not an independent test or SAE evidence. "
        "Truncated originals require identical first4096; completed controls require "
        "identical whole outputs. Mismatches are noncomparable, never rescues.",
    }
    atomic_json(OUTPUT / "summary.json", output)
    atomic_json(OUTPUT / "rows.json", rows)
    if rows:
        with (OUTPUT / "rows.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    headers = [
        "model",
        "family",
        "condition",
        "OFF64_answer",
        "ON4096_label",
        "ON8192_answer",
        "ON8192_label",
        "followup_outcome",
    ]
    table = "<tr>" + "".join("<th>" + html.escape(k) + "</th>" for k in headers) + "</tr>"
    table += "".join(
        "<tr>" + "".join("<td>" + html.escape(str(r[k])) + "</td>" for k in headers) + "</tr>"
        for r in rows
    )
    body = (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<title>Opus 출력 한도 후속 실험</title>"
        "<style>body{font:16px system-ui;margin:32px}table{border-collapse:collapse}"
        "td,th{padding:8px;border:1px solid #ddd;text-align:left}</style>"
        "<h1>출력 한도 4096 → 8192</h1>"
        "<p>선후 공정·채무 방향 두 유형. 함정·대조·조건 변경 문항을 네 모델에 공통 적용.</p>"
        f"<p>검증 완료 {len(rows)}/24회 · OFF는 기존 결과 재사용 · SAE 개입 없음.</p>"
        "<p>잘린 출력은 앞 4096토큰, 완료 출력은 전체가 같아야 비교 가능. "
        "새 45문항의 원래 성적과 합산하지 않음.</p>"
        f"<table>{table}</table><h2>작업 상태</h2><pre>"
        + html.escape(json.dumps(runs, ensure_ascii=False, indent=2))
        + "</pre></html>"
    )
    (OUTPUT / "report.html").write_text(body, encoding="utf-8")
    return {
        "status": output["status"],
        "verified_fresh_ON_generations": len(rows),
        "report": str(OUTPUT / "report.html"),
    }


def run(*, dry_run=False):
    argv = commands(json.loads(PLAN.read_bytes()))
    if dry_run:
        return {"dry_run": True, "commands": argv, "GPU_or_API_calls": 0}
    if not sys.platform.startswith("linux") or not CLI_PYTHON.is_file():
        raise ValueError("Run_only_in_owned_Colab_enabled_WSL")
    import fcntl

    NATIVE.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        PATH="/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPYCACHEPREFIX=str(NATIVE / "cpu_pycache"),
    )
    controller = refresher = None
    with (NATIVE / "wrapper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            (NATIVE / "controller.log").open("a") as controller_log,
            (NATIVE / "credentials.log").open("a") as credential_log,
        ):
            try:
                controller = subprocess.Popen(
                    argv["controller"],
                    cwd=ROOT,
                    env=env,
                    stdout=controller_log,
                    stderr=subprocess.STDOUT,
                )
                refresher = subprocess.Popen(
                    argv["credentials"],
                    cwd=ROOT,
                    env=env,
                    stdout=credential_log,
                    stderr=subprocess.STDOUT,
                )
                print(
                    json.dumps(
                        {
                            "status": "finite_batch_started",
                            "sessions": SESSIONS,
                            "controller_pid": controller.pid,
                            "fresh_ON": 24,
                            "deadline": json.loads(PLAN.read_bytes())["deadline"],
                        }
                    ),
                    flush=True,
                )
                returncode = controller.wait()
            finally:
                finish_owned(controller)
                finish_owned(refresher)
        result = subprocess.run(argv["report"], cwd=ROOT, env=env, timeout=1200, check=False)
    return {
        "controller_returncode": returncode,
        "report_returncode": result.returncode,
        "report": str(OUTPUT / "report.html"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--report", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.apply and not args.prepare:
        parser.error("--apply requires --prepare")
    value = (
        prepare(apply=args.apply)
        if args.prepare
        else report()
        if args.report
        else run(dry_run=args.dry_run)
    )
    print(json.dumps(value, ensure_ascii=False))
