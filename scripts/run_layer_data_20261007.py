"""Finite owned layer/data batch and FULL-audited, scope-separated presentation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib
import io
import json
import math
import os
import subprocess
import sys
import tomllib
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts.run_opus_behavior_batch_20261007 import finish_owned  # noqa: E402

PLAN = ROOT / "experiments/queues/layer_data_20261007.json"
OUTPUT = ROOT / "results/analysis/layer_data_20261007"
SNAPSHOT = OUTPUT / "state.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/layer_data_20261007")
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
CPU_PYTHON = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python")
SESSIONS = ["ldx1007-a", "ldx1007-b", "ldx1007-c"]
LAYERS = [0, 7, 15, 23, 31, 39, 47, 55, 63]
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B"]
PREFIX = "research_20261007_layer_data_"
HELPER = "scripts.prepare_layer_data_causal_screen_20261007"
AUDIT_STATUS = "verified_FULL_native_layer_data_screen"
LIMIT = (
    "개발용 층·문항 탐색이며 최적층이나 보편적 함정 특징을 입증하지 않습니다. "
    "새72입력은6문항군×4설정×함정·대조·전제변경이며72독립 메커니즘이 아닙니다. "
    "보류 설정도 같은 문항군의 숫자 변형이며 새로운 독립 문항군 평가가 아닙니다. "
    "clean은 작성 조건이지 모델 정답 보장이 아닙니다. "
    "clean에trap 상태를 넣는 역방향 진단은 일반 steering 손상과 분리합니다. "
    "63층 직접 readout은 출력 근접 양성 대조이며 최적 특징층 순위에 쓰지 않습니다. "
    "별칭·비활성·미완료·잘림·형식 오류와 정답 손상을 전체 분모에 보존합니다."
)


def helper():
    return importlib.import_module(HELPER)


def typed_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(typed_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(typed_equal(a, b) for a, b in zip(left, right))
    return left == right


def plan_for(jobs, *, now=None):
    now = now or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Aware_batch_start_required")
    return {
        "started_at_utc": now.astimezone(UTC).isoformat(),
        "deadline": (now + timedelta(hours=6)).isoformat(),
        "session_prefix": "ldx1007",
        "sessions": list(SESSIONS),
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "checkpoint_interval_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "evaluation_role": "posthoc_development_layer_data_screen",
        "decoding": "greedy",
        "planned_models": list(MODELS),
        "prespecified_layers_zero_based": list(LAYERS),
        "batch_scope": "same100_OFF_once_four_models_27B_only_native_layer_grid",
        "jobs": json.loads(json.dumps(jobs)),
    }


def validate_owned(plan, *, now=None, allow_expired=False):
    now = now or datetime.now(UTC)
    start = datetime.fromisoformat(plan["started_at_utc"].replace("Z", "+00:00"))
    deadline = datetime.fromisoformat(plan["deadline"].replace("Z", "+00:00"))
    if (
        any(v.tzinfo is None or v.utcoffset() is None for v in (start, deadline, now))
        or deadline - start != timedelta(hours=6)
        or start > now + timedelta(seconds=60)
        or not allow_expired
        and not now < deadline <= now + timedelta(hours=6)
    ):
        raise ValueError("Finite_aware_six_hour_deadline_required")
    exact = {
        "session_prefix": "ldx1007",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "checkpoint_interval_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "planned_models": MODELS,
        "prespecified_layers_zero_based": LAYERS,
    }
    if any(not typed_equal(plan.get(k), v) for k, v in exact.items()):
        raise ValueError("Exact_owned_sessions_and_finite_safety_policy_required")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != 4:
        raise ValueError("Exactly_four_once_compute_jobs_required")
    if len({j["id"] for j in jobs}) != 4 or {j.get("model_id") for j in jobs} != set(MODELS):
        raise ValueError("Unique_same_data_four_model_inventory_required")
    for entry in jobs:
        if (
            not entry["id"].startswith(PREFIX)
            or not typed_equal(entry.get("max_attempts"), 1)
            or not typed_equal(entry.get("collection_timeout_seconds"), 600)
            or not typed_equal(entry.get("max_collection_attempts"), 3)
            or entry.get("depends_on", []) != []
        ):
            raise ValueError("Exact_one_attempt_FULL_collection_jobs_required")
    return deadline


def input_path(relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Canonical_relative_experiment_path_required")
    rel = Path(relative)
    path = (ROOT / rel).resolve()
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not path.is_relative_to(ROOT.resolve() / "experiments")
        or any(
            p.is_symlink() for p in [ROOT / rel, *(ROOT / rel).parents] if p.is_relative_to(ROOT)
        )
    ):
        raise ValueError("Only_regular_explicit_experiment_inputs")
    return path


def check_inputs(files, jobs):
    if not isinstance(files, dict) or len(files) != 8:
        raise ValueError("Four_protocol_assets_and_four_configs_required")
    for relative, raw in files.items():
        path = input_path(relative)
        if not isinstance(raw, bytes) or path.suffix not in {".json", ".toml"}:
            raise ValueError("Immutable_byte_input_required")
        if path.exists() and (not path.is_file() or path.read_bytes() != raw):
            raise ValueError("Existing_input_must_remain_byte_exact")
    if sum(p.endswith(".toml") for p in files) != 4:
        raise ValueError("Exactly_four_configs_required")
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode("utf-8"))
        if config["run"]["name"] != entry["id"] or config["model"]["id"] != entry["model_id"]:
            raise ValueError("Helper_job_and_config_identity_changed")


def seal_inputs(files):
    # All conflicts are checked before the first new file is created.
    for relative, raw in files.items():
        path = input_path(relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing_input_must_remain_byte_exact")
    for relative, raw in files.items():
        path = input_path(relative)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)


def prepare(*, apply=False, now=None):
    files, jobs, info = helper().build_inputs(root=ROOT)
    plan = plan_for(jobs, now=now)
    validate_owned(plan, now=now)
    check_inputs(files, jobs)
    if apply:
        if not sys.platform.startswith("linux"):
            raise ValueError("Apply_only_in_owned_WSL")
        import fcntl

        NATIVE.mkdir(parents=True, exist_ok=True)
        with (NATIVE / "wrapper.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any(p.exists() for p in (PLAN, SNAPSHOT, NATIVE / "state.json")):
                raise ValueError("Never_replace_existing_batch_queue_or_state")
            seal_inputs(files)
            validate_plan(plan, root=ROOT)
            if any(p.exists() for p in (PLAN, SNAPSHOT, NATIVE / "state.json")):
                raise ValueError("Batch_appeared_during_prepare")
            atomic_json(PLAN, plan)
    return {
        **info,
        "applied": apply,
        "new_jobs": jobs,
        "deadline": plan["deadline"],
        "queue": str(PLAN),
        "old_state_writes": 0,
        "GPU_or_API_calls": 0,
        "proposed_files": {
            p: {"sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for p, v in files.items()
        },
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


def scoped_rows(proof, model_id):
    """Interpret only the current helper's explicitly scoped, fully audited ledger."""
    rows, attempts = proof["rows"], proof["attempts"]
    if not isinstance(rows, list) or not isinstance(attempts, list):
        raise ValueError("Typed_rows_and_attempt_inventory_required")
    lookup, baselines = {}, {}
    scopes = {
        "baseline_behavior",
        "forward_steering",
        "reverse_clean_donor_sensitivity",
        "direct_readout_control",
    }
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("model_id") != model_id
            or row.get("diagnostic_scope") not in scopes
            or type(row.get("generation_calls")) is not int
            or row["generation_calls"] not in {0, 1}
            or type(row.get("valid_complete_answer")) is not bool
            or type(row.get("hit_max_tokens")) is not bool
        ):
            raise ValueError("Audited_row_scope_and_typed_generation_accounting_required")
        elapsed = row.get("elapsed_seconds")
        if type(elapsed) not in {int, float} or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Finite_nonnegative_actual_generation_timing_required")
        key = row["condition_key"]
        if not isinstance(key, str) or key in lookup:
            raise ValueError("Unique_condition_key_required")
        lookup[key] = row
        if row["arm"] == "baseline":
            if (
                row["diagnostic_scope"] != "baseline_behavior"
                or row["layer_zero_based"] is not None
                or row["unit_id"] is not None
                or row["generation_calls"] != 1
                or row.get("alias_of") is not None
                or row["case_id"] in baselines
            ):
                raise ValueError("Exactly_once_unaliased_baseline_inventory_required")
            baselines[row["case_id"]] = row
        elif (
            type(row["layer_zero_based"]) is not int
            or row["layer_zero_based"] not in LAYERS
            or not isinstance(row["unit_id"], str)
            or row["diagnostic_scope"] == "baseline_behavior"
            or row["layer_zero_based"] == 63
            and row["diagnostic_scope"] == "forward_steering"
        ):
            raise ValueError("Own_prespecified_layer_and_nonforward_63_scope_required")
    if len(baselines) != 100:
        raise ValueError("Exactly100_actual_baselines_per_model_required")
    expected_slots = 2890 if model_id == MODELS[2] else 100
    if len(attempts) != expected_slots:
        raise ValueError("Prespecified_full_slot_denominator_required")
    attempt_keys = [a["key"] for a in attempts]
    if len(set(attempt_keys)) != expected_slots or not set(lookup).issubset(attempt_keys):
        raise ValueError("Unique_full_attempt_matrix_required")
    result = []
    for row in rows:
        before = baselines[row["case_id"]]
        valid = row["valid_complete_answer"]
        correct = valid and row["answer_label"] == "correct"
        before_correct = before["valid_complete_answer"] and before["answer_label"] == "correct"
        before_wrong = before["valid_complete_answer"] and before["answer_label"] in {
            "lure",
            "other",
        }
        alias = row.get("alias_of")
        if (
            alias is not None
            and (not isinstance(alias, str) or row["generation_calls"] != 0)
            or alias is None
            and row["generation_calls"] != 1
        ):
            raise ValueError("Actual_generation_vs_alias_accounting_changed")
        if alias is not None and (
            alias not in lookup
            or lookup[alias]["generation_calls"] != 1
            or lookup[alias]["case_id"] != row["case_id"]
        ):
            raise ValueError("Alias_must_resolve_actual_generation_for_same_recipient")
        result.append(
            {
                "model_id": model_id,
                "case_id": row["case_id"],
                "condition_key": row["condition_key"],
                "unit_id": row["unit_id"],
                "layer_zero_based": row["layer_zero_based"],
                "layer_role": "direct_readout_control"
                if row["layer_zero_based"] == 63
                else "residual_sensitivity_site"
                if row["layer_zero_based"] is not None
                else "baseline",
                "diagnostic_scope": row["diagnostic_scope"],
                "arm": row["arm"],
                "condition": row["condition"],
                "primary_type": row["primary_type"],
                "split": row["split"],
                "correct_answer": row["correct_answer"],
                "before": before["answer"] if before["valid_complete_answer"] else None,
                "before_label": before["answer_label"],
                "before_valid": before["valid_complete_answer"],
                "after": row["answer"] if valid else None,
                "after_label": row["answer_label"],
                "after_valid": valid,
                "initially_wrong": before_wrong,
                "initially_correct": before_correct,
                "correct_after": correct,
                "corrected": before_wrong and correct,
                "damaged": before_correct and not correct,
                "truncated": row["hit_max_tokens"],
                "invalid_not_truncated": not valid and not row["hit_max_tokens"],
                "generation_calls": row["generation_calls"],
                "alias_of": alias,
                "elapsed_seconds": row["elapsed_seconds"],
            }
        )
    return result, attempts


def aggregate(rows, attempts_by_job):
    groups = {}
    for row in rows:
        keys = (
            "job_id",
            "model_id",
            "diagnostic_scope",
            "unit_id",
            "layer_zero_based",
            "layer_role",
            "arm",
            "condition",
            "primary_type",
            "split",
        )
        key = tuple(row[k] for k in keys)
        own = groups.setdefault(
            key,
            {
                **dict(zip(keys, key)),
                "available_slots": 0,
                "actual_generation_calls": 0,
                "aliases": 0,
                "initially_wrong": 0,
                "corrected": 0,
                "initially_correct": 0,
                "damaged": 0,
                "correct_after": 0,
                "truncated": 0,
                "invalid_not_truncated": 0,
            },
        )
        own["available_slots"] += 1
        own["actual_generation_calls"] += row["generation_calls"]
        own["aliases"] += row["alias_of"] is not None
        for field in (
            "initially_wrong",
            "corrected",
            "initially_correct",
            "damaged",
            "correct_after",
            "truncated",
            "invalid_not_truncated",
        ):
            own[field] += row[field]
    # Preserve full authority accounting; unavailable slots are not silently scored as outputs.
    slots = {job: len(attempts) for job, attempts in attempts_by_job.items()}
    available = defaultdict(int)
    for row in rows:
        available[row["job_id"]] += 1
    return list(groups.values()), {
        job: {
            "planned_slots": n,
            "available_slots": available[job],
            "unavailable_slots": n - available[job],
        }
        for job, n in slots.items()
    }


def timing_statistics(values):
    """Actual-call only timing; p90 uses the prespecified nearest-rank convention."""
    ordered = sorted(values)
    count = len(ordered)
    return {
        "actual_generation_calls": count,
        "sum_seconds": math.fsum(ordered),
        "median_seconds": (
            ordered[count // 2]
            if count % 2
            else (ordered[count // 2 - 1] + ordered[count // 2]) / 2
        )
        if count
        else None,
        "p90_seconds": ordered[math.ceil(count * 0.9) - 1] if count else None,
        "p90_method": "nearest_rank",
        "alias_times_excluded": True,
    }


def timing_rows(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["generation_calls"] != 1:
            continue
        phase = "baseline" if row["arm"] == "baseline" else "intervention"
        buckets[row["model_id"], phase, "all", None, None].append(row["elapsed_seconds"])
        if phase == "intervention":
            buckets[
                row["model_id"], phase, row["diagnostic_scope"], row["layer_zero_based"], row["arm"]
            ].append(row["elapsed_seconds"])
    return [
        {
            "model_id": key[0],
            "phase": key[1],
            "diagnostic_scope": key[2],
            "layer_zero_based": key[3],
            "arm": key[4],
            **timing_statistics(values),
        }
        for key, values in buckets.items()
    ]


def select_examples(metadata):
    """One fixed source example per fresh family; not selected using model answers."""
    selected, families = [], set()
    for case in metadata:
        if (
            case.get("source_scope") == "fresh_same_structure_parameter_variation"
            and case["condition"] == "trap"
            and case["semantic_group"] not in families
        ):
            families.add(case["semantic_group"])
            selected.append(case)
    seen = {c["case_id"] for c in selected}
    selected.extend(c for c in metadata[:10] if c["case_id"] not in seen)
    return [
        {k: c[k] for k in ("case_id", "condition", "primary_type", "question", "correct_answer")}
        for c in selected
    ]


def collect_report(plan, state, *, fresh=True, auditor=None):
    validate_owned(plan, allow_expired=True)
    runs, rows, inventories, examples = [], [], {}, []
    for entry in plan["jobs"]:
        record = state.get("jobs", {}).get(entry["id"], {})
        item = {
            "job_id": entry["id"],
            "model_id": entry["model_id"],
            "workflow_status": record.get("status", "not_started"),
            "scientific_status": "not_yet_verified",
            "available": False,
        }
        runs.append(item)
        if record.get("status") != "succeeded":
            continue
        try:
            if record.get("fingerprint") != fingerprint(entry):
                raise ValueError("Queue_state_fingerprint_changed")
            run_dir = Path(record["run_dir"]).resolve()
            if not run_dir.is_relative_to(ROOT.resolve() / "results/runs") or run_dir.is_symlink():
                raise ValueError("Exact_local_results_run_required")
            config = input_path(entry["config"])
            if config.read_bytes() != (run_dir / "config.toml").read_bytes():
                raise ValueError("Returned_and_submitted_config_differ")
            saved = json.loads((run_dir / "analysis.json").read_bytes())
            if saved.get("status") != AUDIT_STATUS:
                raise ValueError("Original_complete_scientific_receipt_required")
            if fresh:
                proof = (auditor or helper().audit_run)(run_dir, root=ROOT)
                if not typed_equal(proof, saved):
                    raise ValueError("Saved_receipt_differs_from_fresh_FULL_audit")
            else:
                proof = saved
            if proof.get("status") != AUDIT_STATUS:
                raise ValueError("Full_native_scientific_audit_required")
            own, attempts = scoped_rows(proof, entry["model_id"])
            small = {}
            for name in ("progress.json", "runtime.json", "case_metadata.json"):
                raw = (run_dir / "artifacts" / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != proof["file_sha256"][name]:
                    raise ValueError("Small_report_artifact_changed_after_audit")
                small[name] = json.loads(raw)
            progress = small["progress.json"]
            elapsed = small["runtime.json"].get("elapsed_seconds")
            if (
                type(elapsed) not in {int, float}
                or not math.isfinite(elapsed)
                or elapsed < 0
                or not typed_equal(elapsed, proof.get("elapsed_seconds"))
            ):
                raise ValueError("Saved_total_runtime_elapsed_must_be_finite_nonnegative")
            new_examples = []
            if not examples:
                new_examples = select_examples(small["case_metadata.json"])
            rows.extend({"job_id": entry["id"], **r} for r in own)
            inventories[entry["id"]] = attempts
            item.update(
                available=True,
                scientific_status="fresh_FULL_scientific_audit_passed"
                if fresh
                else "cached_controller_audit_display_only",
                archive_sha256=proof["archive_sha256"],
                analysis_sha256=hashlib.sha256(
                    (run_dir / "analysis.json").read_bytes()
                ).hexdigest(),
                audit=proof
                if fresh
                else {
                    k: proof[k]
                    for k in (
                        "status",
                        "archive_sha256",
                        "attempt_counts",
                        "layer_effect_counts",
                        "summary",
                    )
                },
                run_directory=run_dir.relative_to(ROOT).as_posix(),
                total_runtime_elapsed_seconds=elapsed,
                total_runtime_elapsed_source="artifacts/runtime.json.elapsed_seconds",
                progress_elapsed_seconds=progress.get("elapsed_seconds"),
                runtime_elapsed_includes_model_load_if_driver_clock_started_before_load=True,
            )
            examples.extend(new_examples)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            item.update(
                scientific_status="fresh_audit_failed" if fresh else "cached_receipt_unusable",
                error_class=type(error).__name__,
            )
    groups, counts = aggregate(rows, inventories)
    complete = fresh and len(runs) == 4 and all(r["available"] for r in runs)
    return {
        "status": "complete_fresh_FULL_verified" if complete else "partial_or_pending",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "deadline": plan["deadline"],
        "final_fresh_scientific_verification": complete,
        "fresh_tensor_audit_requested": fresh,
        "fresh_tensor_audit_performed": fresh and any(r["available"] for r in runs),
        "cached_controller_summary_display_only": not fresh,
        "runs": runs,
        "rows": rows,
        "comparisons": groups,
        "attempt_counts": counts,
        "attempt_inventory": inventories,
        "planned_jobs": 4,
        "planned_baselines_per_model": 100,
        "planned_condition_slots": {m: 2890 if m == MODELS[2] else 100 for m in MODELS},
        "planned_total_condition_slots": 3190,
        "prespecified_27B_unique_grid_recipients": 36,
        "prespecified_27B_grid_question_recipients": 34,
        "prespecified_27B_numeric_controls": 2,
        "numeric_controls_repeat_across_14_units_not_independent_questions": True,
        "actual_generation_calls": sum(r["generation_calls"] for r in rows),
        "aliases": sum(r["alias_of"] is not None for r in rows),
        "examples": examples,
        "timing": timing_rows(rows),
        "forward_steering_comparisons": [
            g
            for g in groups
            if g["diagnostic_scope"] == "forward_steering" and g["layer_zero_based"] != 63
        ],
        "reverse_clean_donor_comparisons": [
            g for g in groups if g["diagnostic_scope"] == "reverse_clean_donor_sensitivity"
        ],
        "direct_readout_comparisons": [g for g in groups if g["layer_zero_based"] == 63],
        "independent_final_test": False,
        "optimal_layer_claim": False,
        "old_scientific_sources_or_state_modified": False,
        "model_generation_calls_by_reporter": 0,
        "interpretation_limit": LIMIT,
    }


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def render_report(data):
    def esc(value):
        return html.escape(str(value))

    fields = (
        "model_id",
        "unit_id",
        "layer_zero_based",
        "arm",
        "condition",
        "split",
        "available_slots",
        "actual_generation_calls",
        "aliases",
        "initially_wrong",
        "corrected",
        "initially_correct",
        "damaged",
        "truncated",
        "invalid_not_truncated",
    )
    labels = (
        "모델",
        "문항군",
        "층",
        "개입",
        "조건",
        "분할",
        "확보 조건",
        "실제 생성",
        "별칭",
        "원래 오답",
        "교정",
        "원래 정답",
        "손상",
        "잘림",
        "형식 오류",
    )

    def table(groups):
        header = "<tr>" + "".join(f"<th>{esc(k)}</th>" for k in labels) + "</tr>"
        body = "".join(
            "<tr>" + "".join(f"<td>{esc(r[k])}</td>" for k in fields) + "</tr>" for r in groups
        )
        return "<table>" + header + body + "</table>"

    statuses = "".join(
        f"<li>{esc(r['model_id'])}: {esc(r['workflow_status'])} · "
        f"{esc(r['scientific_status'])}</li>"
        for r in data["runs"]
    )
    samples = "".join(
        f"<section class='bubble'><small>{esc(q['case_id'])}</small><p>"
        f"{esc(q['question'])}</p><span>정답 {esc(q['correct_answer'])}</span></section>"
        for q in data["examples"]
    )
    denominator = "".join(
        f"<li>{esc(r['model_id'])}: 사전 조건 "
        f"{data['planned_condition_slots'][r['model_id']]} · "
        f"전체 실행시간 {esc(r.get('total_runtime_elapsed_seconds'))}초</li>"
        for r in data["runs"]
    )
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'><title>층·데이터 실험</title>"
        "<style>body{font:15px/1.6 system-ui;margin:24px;color:#26364a}"
        "table{border-collapse:collapse}"
        "td,th{border:1px solid #ddd;padding:6px}.bubble{background:#eef3f8;padding:16px;"
        "margin:12px 0;border-radius:12px}small{color:#647388}</style><h1>층·데이터 실험</h1>"
        f"<p>{esc(data['status'])} · 실제 생성 {data['actual_generation_calls']} · "
        f"별칭 {data['aliases']}. 미확보는 실패나0점이 아닙니다.</p><p>{esc(LIMIT)}</p>"
        "<p>각 모델100문항 OFF64·greedy1회. 27B만 사전고정9층 개입. "
        "전체3190조건(27B2890·다른 모델각100). 27B의 고유 개입 대상은36문항이며 "
        "숫자 대조2개가14문항군에 반복됩니다. 표의 합계는 조건 슬롯이며 "
        "독립 문항 수가 아닙니다.</p><ul>" + statuses + "</ul><ul>" + denominator + "</ul>"
        "<h2>모델별 기본 행동</h2>"
        + table([g for g in data["comparisons"] if g["diagnostic_scope"] == "baseline_behavior"])
        + "<h2>정방향 steering · CF·숫자 정상 대조 포함</h2>"
        + table(data["forward_steering_comparisons"])
        + "<h2>역방향 clean 상태 민감도 · 일반 steering 손상에 미합산</h2>"
        + table(data["reverse_clean_donor_comparisons"])
        + "<h2>63층 직접 readout 양성 대조 · 최적 특징층 비교 아님</h2>"
        + table(data["direct_readout_comparisons"])
        + "<h2>문항 원문 예시</h2>"
        + samples
        + "<p><a href='summary.json'>감사·전체 분모 JSON</a> · "
        "<a href='rows.csv'>실제 출력 CSV</a> · "
        "<a href='comparisons.csv'>조건별 비교 CSV</a> · "
        "<a href='timing.csv'>기본·개입 시간 median/p90/합계 CSV(별칭 제외)</a></p></html>"
    ).encode("utf-8")


def report(*, fresh=True):
    plan = json.loads(PLAN.read_bytes())
    state = json.loads(SNAPSHOT.read_bytes()) if SNAPSHOT.is_file() else {"jobs": {}}
    data = collect_report(plan, state, fresh=fresh)
    directory = OUTPUT if fresh else OUTPUT / "preview"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "summary.json", data)
    atomic_json(directory / "rows.json", data["rows"])
    for name, raw in (
        ("rows.csv", csv_bytes(data["rows"])),
        ("comparisons.csv", csv_bytes(data["comparisons"])),
        ("timing.csv", csv_bytes(data["timing"])),
        ("report.html", render_report(data)),
    ):
        (directory / name).write_bytes(raw)
    return {
        "status": data["status"],
        "report": str(directory / "report.html"),
        "actual_generation_calls": data["actual_generation_calls"],
        "aliases": data["aliases"],
        "final_fresh_scientific_verification": data["final_fresh_scientific_verification"],
    }


def run(*, dry_run=False):
    plan = json.loads(PLAN.read_bytes())
    argv = commands(plan)
    if dry_run:
        return {"dry_run": True, "commands": argv, "GPU_or_API_calls": 0}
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
            (NATIVE / "controller.log").open("a") as log,
            (NATIVE / "credentials.log").open("a") as cred_log,
        ):
            try:
                controller = subprocess.Popen(
                    argv["controller"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                refresher = subprocess.Popen(
                    argv["credentials"],
                    cwd=ROOT,
                    env=env,
                    stdout=cred_log,
                    stderr=subprocess.STDOUT,
                )
                print(
                    json.dumps(
                        {
                            "status": "finite_layer_data_batch_started",
                            "sessions": SESSIONS,
                            "deadline": plan["deadline"],
                            "controller_pid": controller.pid,
                        }
                    ),
                    flush=True,
                )
                timeout = max(1, (validate_owned(plan) - datetime.now(UTC)).total_seconds()) + 600
                try:
                    code = controller.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    # The final report may be partial, never promoted to complete.
                    code = 124
            finally:
                # Only the two Popen children created above, never a remote session or foreign PID.
                finish_owned(controller)
                finish_owned(refresher)
        result = subprocess.run(argv["report"], cwd=ROOT, env=env, timeout=3600, check=False)
    return {
        "controller_returncode": code,
        "report_returncode": result.returncode,
        "report": str(OUTPUT / "report.html"),
        "final_report_requires_fresh_FULL_audit": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--preview-report", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.apply and not args.prepare:
        parser.error("--apply requires --prepare")
    if args.dry_run and (args.apply or args.report or args.preview_report):
        parser.error("--dry-run cannot write or report")
    result = (
        prepare(apply=args.apply)
        if args.prepare
        else report(fresh=not args.preview_report)
        if args.report or args.preview_report
        else run(dry_run=args.dry_run)
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
