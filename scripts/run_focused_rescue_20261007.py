"""Finite append-only intervention queue, owned sessions and audited result tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import subprocess
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.run_opus_behavior_batch_20261007 import finish_owned  # noqa: E402

PLAN = ROOT / "experiments/queues/focused_rescue_20261007.json"
OUTPUT = ROOT / "results/analysis/focused_rescue_20261007"
SNAPSHOT = OUTPUT / "state.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/focused_rescue_20261007")
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
CPU_PYTHON = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python")
SESSIONS = ["fcr1007-a", "fcr1007-b", "fcr1007-c"]
PREFIXES = ("research_20261007_focused_route_phases_", "research_20261007_focus_precedence_")


def plan_for(jobs, *, now=None):
    now = now or datetime.now(UTC)
    return {
        "deadline": (now + timedelta(hours=4)).isoformat(),
        "session_prefix": "fcr1007",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "queue_extension_grace_seconds": 1800,
        "checkpoint_interval_seconds": 300,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "evaluation_role": "exploratory_development",
        "decoding": "greedy",
        "batch_scope": "Route fixed-bank timing and new OFF-only precedence candidate banks",
        "jobs": jobs,
    }


def validate_owned(plan, *, now=None):
    now = now or datetime.now(UTC)
    deadline = datetime.fromisoformat(plan["deadline"].replace("Z", "+00:00"))
    if deadline.tzinfo is None or not now < deadline <= now + timedelta(hours=4, minutes=1):
        raise ValueError("Finite_aware_owned_batch_deadline_required")
    if (
        plan.get("session_prefix") != "fcr1007"
        or plan.get("sessions") != SESSIONS
        or plan.get("adopt_sessions") != []
        or plan.get("remote_health_probes") is not True
    ):
        raise ValueError("Only_three_exact_owned_sessions_no_adoption")
    if not plan.get("jobs") or any(
        not entry["id"].startswith(PREFIXES) or entry.get("max_attempts") != 1
        for entry in plan["jobs"]
    ):
        raise ValueError("Only_once_compute_focused_protocol_jobs_allowed")
    if len({j["id"] for j in plan["jobs"]}) != len(plan["jobs"]):
        raise ValueError("Duplicate_job_forbidden")
    return deadline


def seal_inputs(files):
    for relative, raw in files.items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT / "experiments") or path.is_symlink():
            raise ValueError("Only_regular_explicit_experiment_inputs")
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Frozen_input_changed")
    for relative, raw in files.items():
        path = ROOT / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(raw)


def prepare(*, apply=False):
    from scripts.prepare_focused_route_phases_20261007 import build_inputs

    files, jobs, info = build_inputs()
    plan = plan_for(jobs)
    validate_owned(plan)
    if apply:
        if not sys.platform.startswith("linux"):
            raise ValueError("Apply_only_in_owned_WSL")
        if any(path.exists() for path in (PLAN, SNAPSHOT, NATIVE / "state.json")):
            raise ValueError("Never_replace_existing_batch")
        old = json.loads(
            (ROOT / "results/analysis/opus_common_budget_20261007/state.json").read_bytes()
        )
        if old.get("supervisor_status") != "queue_exhausted" or any(
            old.get(key)
            for key in (
                "active_sessions",
                "protected_sessions",
                "cpu_analysis_active_job_ids",
                "cpu_analysis_waiting_job_ids",
            )
        ):
            raise ValueError("Prior_owned_batch_must_be_complete")
        seal_inputs(files)
        validate_plan(plan)
        atomic_json(PLAN, plan)
    return {
        **info,
        "applied": apply,
        "new_jobs": jobs,
        "deadline": plan["deadline"],
        "queue": str(PLAN),
        "old_state_writes": 0,
    }


def append_files(files, additions, *, apply=False, close_queue=False, await_repair=False):
    if not sys.platform.startswith("linux") and apply:
        raise ValueError("Append_only_in_owned_WSL")
    before = PLAN.read_bytes()
    plan = json.loads(before)
    validate_owned(plan)
    by_id = {j["id"]: j for j in plan["jobs"]}
    new = []
    for entry in additions:
        if entry["id"] in by_id:
            if by_id[entry["id"]] != entry:
                raise ValueError("Existing_job_definition_changed")
        else:
            new.append(entry)
    proposed = {**plan, "jobs": [*plan["jobs"], *new]}
    if close_queue:
        proposed["queue_extension_grace_seconds"] = 0
    if await_repair:
        if close_queue or additions:
            raise ValueError("Repair_wait_cannot_change_jobs")
        state = json.loads(SNAPSHOT.read_bytes())
        failed_id = "research_20261007_focused_route_phases_0a398a54c687_all12_v1"
        if state.get("jobs", {}).get(failed_id, {}).get("status") != "failed":
            raise ValueError("Only_recorded_route_interface_failure_allows_repair_wait")
        proposed["queue_extension_grace_seconds"] = 900
    validate_owned(proposed)
    if apply:
        state = json.loads(SNAPSHOT.read_bytes()) if SNAPSHOT.exists() else {}
        if state.get("supervisor_status") not in (None, "running"):
            raise ValueError("Do_not_adopt_or_silently_restart_terminated_controller")
        seal_inputs(files)
        validate_plan(proposed)
        if PLAN.read_bytes() != before:
            raise ValueError("Queue_changed_during_append")
        atomic_json(PLAN, proposed)
    return {
        "applied": apply,
        "added_jobs": [j["id"] for j in new],
        "old_job_definitions_changed": False,
        "deadline_extended": False,
        "queue_closed_after_prespecified_jobs": close_queue,
        "awaiting_recorded_interface_repair": await_repair,
    }


def sealed_precedence_inputs(proposal_path):
    """Reuse already CPU-built inputs, verifying bytes instead of repeating the fit."""
    expected = ROOT / "experiments/plans/focused_precedence_rescue_20261007.json"
    if Path(proposal_path).resolve() != expected.resolve() or expected.is_symlink():
        raise ValueError("Only_exact_owned_precedence_proposal")
    proposal = json.loads(expected.read_bytes())
    if (
        proposal.get("status") != "sealed_OFF_only_Opus_precedence_proposal"
        or proposal.get("layers") != [47, 55, 63]
        or proposal.get("proposals") != 3
        or proposal.get("planned_conditions") != 63
        or proposal.get("waiting_layers") != []
        or proposal.get("GPU_calls") != 0
        or proposal.get("queue_writes") != 0
        or proposal.get("reasoning_success_required") is not False
        or proposal.get("CF_used_for_fit") is not False
    ):
        raise ValueError("Complete_frozen_three_layer_OFF_only_proposal_required")
    jobs = proposal["new_jobs"]
    if len(jobs) != 3 or [job["layer_zero_based"] for job in jobs] != [47, 55, 63]:
        raise ValueError("Exactly_three_prespecified_layers")
    expected_files = set()
    for job in jobs:
        if (
            not job["id"].startswith(PREFIXES[1])
            or job.get("expected_condition_slots") != 21
            or job.get("expected_unique_inputs") != 3
            or job.get("max_attempts") != 1
            or job["config"] != f"experiments/configs/{job['id']}.toml"
        ):
            raise ValueError("Frozen_precedence_job_inventory_changed")
        expected_files.update(
            [job["config"], *(f"experiments/assets/{job['id']}.{ext}" for ext in ("json", "pt"))]
        )
    if set(proposal["proposed_files"]) != expected_files:
        raise ValueError("Exactly_nine_sealed_precedence_inputs")
    files = {}
    for relative, receipt in proposal["proposed_files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT / "experiments") or (ROOT / relative).is_symlink():
            raise ValueError("Sealed_file_outside_experiments")
        raw = path.read_bytes()
        if len(raw) != receipt["bytes"] or hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError("Sealed_precedence_input_hash_changed")
        files[relative] = raw
    for job in jobs:
        config = tomllib.loads(files[job["config"]].decode("utf-8"))
        if (
            config["run"]
            != {"name": job["id"], "job": "targeted_opus_precedence_off_causal_20261007"}
            or config["probe"]["layer_zero_based"] != job["layer_zero_based"]
            or config["generation"]["do_sample"] is not False
            or config["generation"]["enable_thinking"] is not False
            or config["generation"]["max_new_tokens"] != 64
        ):
            raise ValueError("Sealed_config_no_longer_matches_proposal")
        provenance = config["provenance"]
        for stem in ("cohort", "anchor", "job_source", "builder_source", "scanner_source"):
            relative = provenance[f"{stem}_path"]
            path = (ROOT / relative).resolve()
            if not path.is_relative_to(ROOT) or (ROOT / relative).is_symlink():
                raise ValueError("Frozen_source_outside_repository")
            raw = files[relative] if relative in files else path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != provenance[f"{stem}_sha256"]:
                raise ValueError("Frozen_precedence_source_hash_changed")
    return files, jobs


def sealed_route_repair_inputs(proposal_path):
    expected = ROOT / "experiments/plans/focused_route_phases_v2_20261007.json"
    if Path(proposal_path).resolve() != expected.resolve() or expected.is_symlink():
        raise ValueError("Only_exact_owned_route_repair_proposal")
    proposal = json.loads(expected.read_bytes())
    failed_id = "research_20261007_focused_route_phases_0a398a54c687_all12_v1"
    state = json.loads(SNAPSHOT.read_bytes())
    if (
        proposal.get("status") != "sealed_route_phases_v2_interface_repair"
        or proposal.get("proposals") != 1
        or proposal.get("planned_conditions") != 120
        or proposal.get("GPU_calls") != 0
        or proposal.get("queue_writes") != 0
        or proposal.get("science_recipe_unchanged") is not True
        or proposal.get("supersedes_failed_job") != failed_id
        or state.get("jobs", {}).get(failed_id, {}).get("status") != "failed"
    ):
        raise ValueError("Only_explicit_interface_repair_of_preserved_failure")
    jobs = proposal["new_jobs"]
    if len(jobs) != 1:
        raise ValueError("Only_one_route_interface_repair_job")
    job = jobs[0]
    if (
        not job["id"].startswith(PREFIXES[0])
        or not job["id"].endswith("_all12_v2")
        or job.get("expected_condition_slots") != 120
        or job.get("expected_unique_inputs") != 12
        or job.get("layer_zero_based") != 55
        or job.get("max_attempts") != 1
        or job["config"] != f"experiments/configs/{job['id']}.toml"
    ):
        raise ValueError("Route_repair_inventory_changed")
    paths = {job["config"], *(f"experiments/assets/{job['id']}.{ext}" for ext in ("json", "pt"))}
    if set(proposal["proposed_files"]) != paths:
        raise ValueError("Exactly_three_route_repair_inputs")
    files = {}
    for relative, receipt in proposal["proposed_files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT / "experiments") or (ROOT / relative).is_symlink():
            raise ValueError("Route_repair_path_outside_experiments")
        raw = path.read_bytes()
        if len(raw) != receipt["bytes"] or hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError("Sealed_route_repair_input_hash_changed")
        files[relative] = raw
    config = tomllib.loads(files[job["config"]].decode("utf-8"))
    if config["run"] != {"name": job["id"], "job": "focused_route_phases_v2_20261007"}:
        raise ValueError("Exact_route_repair_config_required")
    original_config_path = ROOT / state["jobs"][failed_id]["config"]
    original_config = tomllib.loads(original_config_path.read_text(encoding="utf-8"))
    if any(config[key] != original_config[key] for key in ("model", "generation", "causal")):
        raise ValueError("Route_repair_changed_model_generation_or_intervention_recipe")
    original_asset = json.loads((ROOT / original_config["provenance"]["cohort_path"]).read_bytes())
    repaired_asset = json.loads(files[config["provenance"]["cohort_path"]])
    for key in (
        "bank",
        "cases",
        "phases",
        "expected_condition_slots",
        "original_protocol_asset",
        "source_asset",
        "bank_authority",
    ):
        if repaired_asset.get(key) != original_asset.get(key):
            raise ValueError("Route_repair_changed_frozen_data_or_bank")
    provenance = config["provenance"]
    for stem in ("cohort", "anchor", "job_source", "builder_source"):
        relative = provenance[f"{stem}_path"]
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or (ROOT / relative).is_symlink():
            raise ValueError("Route_repair_source_outside_repository")
        raw = files[relative] if relative in files else path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != provenance[f"{stem}_sha256"]:
            raise ValueError("Frozen_route_repair_source_hash_changed")
    return files, jobs


def report():
    plan = json.loads(PLAN.read_bytes())
    state = json.loads(SNAPSHOT.read_bytes()) if SNAPSHOT.exists() else {"jobs": {}}
    runs, rows = [], []
    for entry in plan["jobs"]:
        record = state.get("jobs", {}).get(entry["id"], {})
        item = {
            "job_id": entry["id"],
            "workflow_status": record.get("status", "not_started"),
            "scientific_status": "not_yet_verified",
            "error": record.get("error"),
        }
        if record.get("status") == "succeeded":
            try:
                run = Path(record["run_dir"]).resolve()
                if not run.is_relative_to(ROOT / "results/runs"):
                    raise ValueError("Run_outside_results")
                if entry["id"].startswith(PREFIXES[0]):
                    from experiments.jobs.focused_route_phases_20261007 import base

                    if entry["id"].endswith("_all12_v2"):
                        from scripts.prepare_focused_route_phases_v2_20261007 import audit_run
                    else:
                        from scripts.prepare_focused_route_phases_20261007 import audit_run

                    fresh = audit_run(run)
                    typed = base.typed_equal
                else:
                    from scripts.prepare_opus_precedence_off_causal_20261007 import (
                        audit_run,
                        typed_equal,
                    )

                    fresh = audit_run(run)
                    typed = typed_equal
                if not typed(fresh, json.loads((run / "analysis.json").read_bytes())):
                    raise ValueError("Saved_scientific_receipt_differs_from_fresh_CPU_audit")
                own = json.loads((run / "artifacts/response_ledger.json").read_bytes())
                baseline = {r["case_id"]: r for r in own if r["arm"] == "baseline"}
                for row in own:
                    before = baseline[row["case_id"]]
                    valid = row.get("valid_complete_answer") is True
                    corrected = (
                        before.get("valid_complete_answer") is True
                        and before["answer_label"] in ("lure", "other")
                        and valid
                        and row["answer_label"] == "correct"
                    )
                    damaged = before["answer_label"] == "correct" and not (
                        valid and row["answer_label"] == "correct"
                    )
                    rows.append(
                        {
                            "job": entry["id"],
                            "layer_zero_based": entry.get("layer_zero_based", 55),
                            "case_id": row["case_id"],
                            "condition": row["condition"],
                            "arm": row["arm"],
                            "correct_answer": row["correct_answer"],
                            "before": before["answer"],
                            "before_label": before["answer_label"],
                            "before_valid": before.get("valid_complete_answer") is True,
                            "after": row["answer"],
                            "after_label": row["answer_label"],
                            "after_valid": valid,
                            "corrected": corrected,
                            "damaged": damaged,
                            "generation_calls": row["generation_calls"],
                        }
                    )
                item.update(
                    scientific_status="fresh_CPU_verified_complete",
                    audit=fresh,
                    run_dir=str(run.relative_to(ROOT)),
                )
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                item.update(scientific_status="audit_failed", error=str(error))
        runs.append(item)
    comparisons = {}
    for row in rows:
        key = (row["job"], row["arm"])
        group = comparisons.setdefault(
            key,
            {
                "job": row["job"],
                "layer_zero_based": row["layer_zero_based"],
                "condition": row["arm"],
                "condition_slots": 0,
                "actual_generation_calls": 0,
                "initially_wrong": 0,
                "corrected": 0,
                "initially_correct": 0,
                "damaged": 0,
                "invalid_or_incomplete_after": 0,
            },
        )
        group["condition_slots"] += 1
        group["actual_generation_calls"] += row["generation_calls"]
        group["initially_wrong"] += row["before_valid"] and row["before_label"] in ("lure", "other")
        group["corrected"] += row["corrected"]
        group["initially_correct"] += row["before_valid"] and row["before_label"] == "correct"
        group["damaged"] += row["damaged"]
        group["invalid_or_incomplete_after"] += not row["after_valid"]
    superseded_failure = "research_20261007_focused_route_phases_0a398a54c687_all12_v1"
    replacement_verified = any(
        r["job_id"].endswith("_all12_v2")
        and r["scientific_status"] == "fresh_CPU_verified_complete"
        for r in runs
    )
    for item in runs:
        if (
            replacement_verified
            and item["job_id"] == superseded_failure
            and item["workflow_status"] == "failed"
        ):
            item["superseded_interface_failure_preserved"] = True
    required_runs = [r for r in runs if not r.get("superseded_interface_failure_preserved")]
    complete = required_runs and all(
        r["scientific_status"] == "fresh_CPU_verified_complete" for r in required_runs
    )
    summary = {
        "status": (
            "complete_with_preserved_interface_failure"
            if complete and replacement_verified
            else "complete"
            if complete
            else "partial_or_pending"
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "deadline": plan["deadline"],
        "verified_conditions": len(rows),
        "runs": runs,
        "comparisons": list(comparisons.values()),
        "actual_generation_calls": sum(row["generation_calls"] for row in rows),
        "same_family_exploratory_not_independent_test": True,
        "old_results_or_eligibility_modified": False,
    }
    atomic_json(OUTPUT / "summary.json", summary)
    atomic_json(OUTPUT / "rows.json", rows)
    if rows:
        with (OUTPUT / "rows.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fields = [
        "layer_zero_based",
        "case_id",
        "condition",
        "arm",
        "arm",
        "correct_answer",
        "before",
        "after",
        "corrected",
        "damaged",
    ]
    table = "<tr>" + "".join("<th>" + html.escape(k) + "</th>" for k in fields) + "</tr>"
    table += "".join(
        "<tr>" + "".join("<td>" + html.escape(str(r[k])) + "</td>" for k in fields) + "</tr>"
        for r in rows
    )
    comparison_fields = [
        "layer_zero_based",
        "condition",
        "initially_wrong",
        "corrected",
        "initially_correct",
        "damaged",
        "invalid_or_incomplete_after",
    ]
    labels = [
        "층 (0부터)",
        "개입 조건",
        "원래 오답",
        "정답으로 교정",
        "원래 정답",
        "정답 손상",
        "미완료·형식 오류",
    ]
    comparison_table = "<tr>" + "".join(f"<th>{label}</th>" for label in labels) + "</tr>"
    comparison_table += "".join(
        "<tr>"
        + "".join("<td>" + html.escape(str(group[field])) + "</td>" for field in comparison_fields)
        + "</tr>"
        for group in comparisons.values()
    )
    body = (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<title>개입으로 교정되는 문제 탐색</title><style>"
        "body{font:16px system-ui;margin:32px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ddd;padding:8px}</style>"
        "<h1>개입으로 교정되는 문제 탐색</h1>"
        "<p>경로 12문항: 같은 특징 24개, 생성 중 개입과 출력 전부터 개입 비교.</p>"
        "<p>작업 순서: 풀이 OFF 오답·대조 정답을 바탕으로 층별 새 후보 탐색. "
        "풀이 ON 검증 통과나 일반화 성공으로 표시하지 않음.</p>"
        "<p>새 개입은 27B·풀이 OFF·greedy·출력 최대 64토큰. "
        "다른 크기의 모델은 기존 행동 결과와 비교.</p>"
        f"<p>검증 완료 {len(rows)}조건. 개입 전후 실제 답·교정·정답 손상 모두 보존.</p>"
        "<p>숫자는 조건별 문항 수입니다. 같은 문항을 여러 조건에서 시험했으므로 "
        "합계는 서로 다른 문항 수가 아닙니다. 무작위 개입은 특징 24개 개입과 비교하며, "
        "8개 개입의 우월성을 검증하는 대조군은 아닙니다.</p>"
        f"<h2>조건별 교정과 손상</h2><table>{comparison_table}</table>"
        f"<h2>문항별 실제 답</h2><table>{table}</table>"
        "<details><summary>작업 상태와 검증 기록</summary><pre>"
        + html.escape(json.dumps(runs, ensure_ascii=False, indent=2))
        + "</pre></details></html>"
    )
    (OUTPUT / "report.html").write_text(body, encoding="utf-8")
    return {
        "status": summary["status"],
        "verified_conditions": len(rows),
        "report": str(OUTPUT / "report.html"),
    }


def commands(plan, *, now=None):
    deadline = validate_owned(plan, now=now)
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


def run(*, dry_run=False):
    plan = json.loads(PLAN.read_bytes())
    argv = commands(plan)
    if dry_run:
        return {"dry_run": True, "commands": argv, "GPU_calls": 0}
    if not sys.platform.startswith("linux") or not CLI_PYTHON.is_file():
        raise ValueError("Owned_Colab_enabled_WSL_required")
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
                            "status": "finite_focused_batch_started",
                            "sessions": SESSIONS,
                            "deadline": plan["deadline"],
                            "controller_pid": controller.pid,
                        }
                    ),
                    flush=True,
                )
                code = controller.wait()
            finally:
                finish_owned(controller)
                finish_owned(refresher)
        result = subprocess.run(argv["report"], cwd=ROOT, env=env, timeout=2400, check=False)
    return {
        "controller_returncode": code,
        "report_returncode": result.returncode,
        "report": str(OUTPUT / "report.html"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--append-precedence", action="store_true")
    group.add_argument("--append-proposal", type=Path)
    group.add_argument("--append-route-repair", type=Path)
    group.add_argument("--await-route-repair", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.apply and not (
        args.prepare
        or args.append_precedence
        or args.append_proposal
        or args.append_route_repair
        or args.await_route_repair
    ):
        parser.error("--apply requires a prepare or append action")
    if args.await_route_repair:
        result = append_files({}, [], apply=args.apply, await_repair=True)
    elif args.append_route_repair:
        files, jobs = sealed_route_repair_inputs(args.append_route_repair)
        result = append_files(files, jobs, apply=args.apply, close_queue=True)
    elif args.append_proposal:
        files, jobs = sealed_precedence_inputs(args.append_proposal)
        result = append_files(files, jobs, apply=args.apply, close_queue=True)
    elif args.append_precedence:
        from scripts.prepare_opus_precedence_off_causal_20261007 import build_inputs

        files, jobs, info = build_inputs()
        if info.get("layers") != [47, 55, 63] or info.get("proposals") != 3:
            raise ValueError("All_three_prespecified_precedence_layers_required")
        result = append_files(files, jobs, apply=args.apply)
    else:
        result = (
            prepare(apply=args.apply)
            if args.prepare
            else report()
            if args.report
            else run(dry_run=args.dry_run)
        )
    print(json.dumps(result, ensure_ascii=False))
