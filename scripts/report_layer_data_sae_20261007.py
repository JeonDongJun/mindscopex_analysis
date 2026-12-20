"""Fail-closed, FULL-rechecked SAE intervention results for presentation use."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json, fingerprint  # noqa: E402
from scripts import run_layer_data_sae_20261007 as batch  # noqa: E402
from scripts.run_layer_data_20261007 import (  # noqa: E402
    csv_bytes,
    select_examples,
    timing_statistics,
    typed_equal,
)

OUTPUT = ROOT / "results/analysis/layer_data_sae_20261007"
PRESENTATION = ROOT / "results/analysis/presentation/layer_data_sae_20261007"
AUDITOR = "scripts.audit_layer_data_sae_intervention_20261007"
AUDIT_STATUS = "verified_FULL_native_layer_data_sae_intervention"
ARMS = {"baseline", "identity", "K8", "K24", "RD_19101", "RD_19102", "RD_19103"}
LIMIT = (
    "개발 문항으로 고른 특징 묶음을 100문항 전체에 동일하게 적용한 탐색 실험입니다. "
    "특징 선택에는 기존 개발용 문항과 DISC의 함정·대조만 사용합니다. "
    "전제 변경(CF)·숫자 대조·HELD는 특징 선택에 사용하지 않습니다. "
    "HELD는 같은 문제 구조의 숫자 변형이며 새로운 유형 검증이 아닙니다. "
    "47·55층 결과와 63층 출력 직전 대조는 분리합니다. "
    "무작위 방향 RD3는 각 문항의 K24 개입 크기에만 맞췄습니다. "
    "K8과 RD3의 우열을 같은 크기 비교로 해석하지 않습니다. "
    "이번 분석은 추론 없는 OFF64·greedy이며 추론 모드의 해결 가능성을 검증하지 않습니다. "
    "9개 실험에서 반복한 기본 행동은 같은 100문항이며 900개 독립 문항이 아닙니다."
)


def finite_seconds(value):
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError("Finite_nonnegative_seconds_required")
    return value


def row_key(row):
    return row["case_id"] + ":" + row["arm"]


def scoped_rows(proof, entry):
    """Normalize raw native ledgers without treating invalid baselines as wrong."""
    rows, attempts = proof["rows"], proof["attempts"]
    if not isinstance(rows, list) or not isinstance(attempts, list):
        raise ValueError("Typed_response_and_attempt_ledgers_required")
    if proof.get("bank_group") != entry["bank_group"]:
        raise ValueError("Exact_own_bank_group_required")
    if not typed_equal(proof.get("layer_zero_based"), entry["layer_zero_based"]):
        raise ValueError("Exact_own_layer_required")
    lookup, baselines, planned = {}, {}, {}
    for attempt in attempts:
        key = row_key(attempt)
        if (
            attempt["arm"] not in ARMS
            or key in planned
            or attempt.get("status") not in {"completed", "aliased", "unavailable"}
        ):
            raise ValueError("Complete_unique_native_attempt_matrix_required")
        planned[key] = attempt
    arm_cases = defaultdict(set)
    for attempt in attempts:
        arm_cases[attempt["arm"]].add(attempt["case_id"])
    expected_arms = ARMS if "K8" in arm_cases else ARMS - {"K8"}
    if set(arm_cases) != expected_arms or len(arm_cases["baseline"]) != 100:
        raise ValueError("Every_canonical_arm_exactly100_prespecified_inputs_required")
    if any(cases != arm_cases["baseline"] for cases in arm_cases.values()):
        raise ValueError("All_arms_must_keep_same100_case_denominator")
    if len(attempts) != 100 * len(expected_arms):
        raise ValueError("Prespecified_complete_condition_denominator_required")
    for row in rows:
        key = row_key(row)
        if (
            key != row.get("condition_key")
            or key in lookup
            or key not in planned
            or row.get("model_id") != entry["model_id"]
            or not typed_equal(row.get("layer_zero_based"), entry["layer_zero_based"])
            or type(row.get("valid_complete_answer")) is not bool
            or type(row.get("hit_max_tokens")) is not bool
            or type(row.get("generation_calls")) is not int
            or row["generation_calls"] not in {0, 1}
        ):
            raise ValueError("Exact_typed_own_native_row_required")
        finite_seconds(row["elapsed_seconds"])
        if row["condition"] not in {"trap", "clean", "counterfactual", "numeric_control"}:
            raise ValueError("Known_question_condition_required")
        if row["split"] not in {"DISC", "HELD_SAME_FAMILY", "exploratory_probe", "numeric_control"}:
            raise ValueError("Explicit_development_or_samefamily_split_required")
        lookup[key] = row
        if row["arm"] == "baseline":
            if row["generation_calls"] != 1 or row.get("alias_of_condition_key") is not None:
                raise ValueError("Exactly_once_actual_unaliased_baseline_required")
            baselines[row["case_id"]] = row
    if set(baselines) != arm_cases["baseline"]:
        raise ValueError("Exactly100_available_baseline_rows_required")
    expected_available = {key for key, a in planned.items() if a["status"] != "unavailable"}
    if set(lookup) != expected_available:
        raise ValueError("Attempt_and_actual_response_inventory_must_match")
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
        alias = row.get("alias_of_condition_key")
        attempt = planned[row_key(row)]
        if (
            alias is None and (row["generation_calls"] != 1 or attempt["status"] != "completed")
        ) or (
            alias is not None
            and (
                not isinstance(alias, str)
                or row["generation_calls"] != 0
                or attempt["status"] != "aliased"
            )
        ):
            raise ValueError("Actual_calls_and_alias_attempts_must_agree")
        if alias is not None:
            parent = lookup.get(alias)
            if (
                parent is None
                or parent["generation_calls"] != 1
                or parent["case_id"] != row["case_id"]
                or not typed_equal(parent["layer_zero_based"], row["layer_zero_based"])
            ):
                raise ValueError("Alias_must_resolve_actual_same_case_layer_generation")
        geometry = row.get("control_geometry", {})
        if not isinstance(geometry, dict):
            raise ValueError("Physical_control_geometry_dictionary_required")
        scope = (
            "baseline_behavior"
            if row["arm"] == "baseline"
            else "direct_readout_control"
            if row["layer_zero_based"] == 63
            else "upstream_SAE"
        )
        result.append(
            {
                "job_id": entry["id"],
                "model_id": entry["model_id"],
                "bank_group": entry["bank_group"],
                "layer_zero_based": row["layer_zero_based"],
                "diagnostic_scope": scope,
                "case_id": row["case_id"],
                "pair_id": row.get("pair_id"),
                "condition_key": row["condition_key"],
                "arm": row["arm"],
                "condition": row["condition"],
                "primary_type": row["primary_type"],
                "semantic_group": row.get("semantic_group"),
                "split": row["split"],
                "correct_answer": row["correct_answer"],
                "lure_answer": row["lure_answer"],
                "before": before["answer"] if before["valid_complete_answer"] else None,
                "before_label": before["answer_label"],
                "before_valid": before["valid_complete_answer"],
                "after": row["answer"] if valid else None,
                "after_label": row["answer_label"],
                "after_valid": valid,
                "initially_wrong": before_wrong,
                "initially_correct": before_correct,
                "baseline_invalid": not before["valid_complete_answer"],
                "correct_after": correct,
                "corrected": before_wrong and correct,
                "damaged": before_correct and not correct,
                "truncated": row["hit_max_tokens"],
                "invalid_not_truncated": not valid and not row["hit_max_tokens"],
                "generation_calls": row["generation_calls"],
                "alias_of": alias,
                "elapsed_seconds": row["elapsed_seconds"],
                "inactive_physical_edit": row["arm"] != "baseline"
                and geometry.get("actual_l2") == 0,
                "actual_edit_l2": geometry.get("actual_l2", row.get("actual_edit_l2")),
                "active_features": len(geometry.get("active_features", [])),
                "requested_width_aliases": geometry.get("requested_width_aliases", []),
                "RD_norm_reference_arm": geometry.get("target_arm"),
            }
        )
    return result, attempts


def aggregate(rows, attempts_by_job):
    keys = (
        "job_id",
        "model_id",
        "bank_group",
        "layer_zero_based",
        "diagnostic_scope",
        "arm",
        "condition",
        "primary_type",
        "split",
    )
    groups = {}
    flags = (
        "initially_wrong",
        "initially_correct",
        "baseline_invalid",
        "correct_after",
        "corrected",
        "damaged",
        "truncated",
        "invalid_not_truncated",
        "inactive_physical_edit",
    )
    for row in rows:
        key = tuple(row[k] for k in keys)
        group = groups.setdefault(
            key,
            {
                **dict(zip(keys, key)),
                "available_slots": 0,
                "actual_generation_calls": 0,
                "aliases": 0,
                **dict.fromkeys(flags, 0),
            },
        )
        group["available_slots"] += 1
        group["actual_generation_calls"] += row["generation_calls"]
        group["aliases"] += row["alias_of"] is not None
        for field in flags:
            group[field] += row[field]
    counts = {}
    for job, attempts in attempts_by_job.items():
        own = [r for r in rows if r["job_id"] == job]
        by_arm = {}
        for arm in sorted({a["arm"] for a in attempts}):
            values = [r for r in own if r["arm"] == arm]
            by_arm[arm] = {
                "planned_slots": 100,
                "available_slots": len(values),
                "unavailable_slots": 100 - len(values),
                "actual_generation_calls": sum(r["generation_calls"] for r in values),
                "aliases": sum(r["alias_of"] is not None for r in values),
            }
        counts[job] = {
            "planned_slots": len(attempts),
            "available_slots": len(own),
            "unavailable_slots": len(attempts) - len(own),
            "by_arm": by_arm,
        }
    return list(groups.values()), counts


def arm_totals(rows, counts):
    result = []
    for job, inventory in counts.items():
        for arm, denominator in inventory["by_arm"].items():
            own = [r for r in rows if r["job_id"] == job and r["arm"] == arm]
            if not own:
                continue
            result.append(
                {
                    **{
                        k: own[0][k]
                        for k in (
                            "job_id",
                            "model_id",
                            "bank_group",
                            "layer_zero_based",
                            "diagnostic_scope",
                        )
                    },
                    "arm": arm,
                    **denominator,
                    **{
                        key: sum(r[key] for r in own)
                        for key in (
                            "initially_wrong",
                            "initially_correct",
                            "baseline_invalid",
                            "corrected",
                            "damaged",
                            "correct_after",
                            "truncated",
                            "invalid_not_truncated",
                            "inactive_physical_edit",
                        )
                    },
                    "same100_questions": True,
                }
            )
    return result


def timing_rows(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["generation_calls"] == 1:
            buckets[row["job_id"], row["bank_group"], row["layer_zero_based"], row["arm"]].append(
                row["elapsed_seconds"]
            )
    return [
        {
            "job_id": k[0],
            "bank_group": k[1],
            "layer_zero_based": k[2],
            "arm": k[3],
            **timing_statistics(v),
        }
        for k, v in buckets.items()
    ]


def auditor():
    return importlib.import_module(AUDITOR).audit_run


def collect_report(plan, state, *, fresh=True, audit=None):
    batch.validate_owned(plan, allow_expired=True)
    runs, rows, inventories, examples = [], [], {}, []
    for entry in plan["jobs"]:
        record = state.get("jobs", {}).get(entry["id"], {})
        item = {
            "job_id": entry["id"],
            "model_id": entry["model_id"],
            "bank_group": entry["bank_group"],
            "layer_zero_based": entry["layer_zero_based"],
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
            run = Path(record["run_dir"]).resolve()
            if not run.is_relative_to(ROOT.resolve() / "results/runs") or run.is_symlink():
                raise ValueError("Exact_local_results_run_required")
            config = batch.input_path(entry["config"])
            if config.read_bytes() != (run / "config.toml").read_bytes():
                raise ValueError("Submitted_and_returned_config_differ")
            saved = json.loads((run / "analysis.json").read_bytes())
            if saved.get("status") != AUDIT_STATUS:
                raise ValueError("Original_COMPLETE_SAE_scientific_receipt_required")
            proof = (audit or auditor())(run, root=ROOT) if fresh else saved
            if proof.get("status") != AUDIT_STATUS or (fresh and not typed_equal(proof, saved)):
                raise ValueError("Saved_receipt_must_match_fresh_FULL_audit")
            for key, expected in {
                "technical_completed": True,
                "causal_protocol_gate": True,
                "OFF_only_feature_fit": True,
                "CF_or_HELD_or_numeric_used_for_fit": False,
                "source_named_weight_snapshot_available": True,
                "reasoning_solvability_verified": False,
            }.items():
                if not typed_equal(proof.get(key), expected):
                    raise ValueError("Exact_OFF_only_own_layer_SAE_protocol_required")
            own, attempts = scoped_rows(proof, entry)
            small = {}
            for name in ("progress.json", "case_metadata.json"):
                raw = (run / "artifacts" / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != proof["file_sha256"][name]:
                    raise ValueError("Presentation_artifact_changed_after_audit")
                small[name] = json.loads(raw)
            elapsed = finite_seconds(small["progress.json"]["elapsed_seconds"])
            if not typed_equal(elapsed, proof["elapsed_seconds"]):
                raise ValueError("Final_progress_elapsed_must_match_receipt")
            new_examples = select_examples(small["case_metadata.json"]) if not examples else []
            rows.extend(own)
            inventories[entry["id"]] = attempts
            item.update(
                available=True,
                scientific_status="fresh_FULL_scientific_audit_passed"
                if fresh
                else "cached_audit_display_only",
                archive_sha256=proof["archive_sha256"],
                analysis_sha256=hashlib.sha256((run / "analysis.json").read_bytes()).hexdigest(),
                run_directory=run.relative_to(ROOT).as_posix(),
                audit=proof
                if fresh
                else {
                    k: proof[k]
                    for k in (
                        "status",
                        "archive_sha256",
                        "summary",
                        "bank_group",
                        "layer_zero_based",
                    )
                },
                total_runtime_elapsed_seconds=elapsed,
                total_runtime_elapsed_source="artifacts/progress.json.elapsed_seconds",
            )
            examples.extend(new_examples)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            item.update(
                scientific_status="fresh_audit_failed" if fresh else "cached_receipt_unusable",
                error_class=type(error).__name__,
            )
    groups, counts = aggregate(rows, inventories)
    complete = fresh and len(runs) == 9 and all(r["available"] for r in runs)
    totals = arm_totals(rows, counts)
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
        "arm_totals": totals,
        "attempt_counts": counts,
        "attempt_inventory": inventories,
        "planned_jobs": 9,
        "planned_unique_questions": 100,
        "planned_baselines_per_job": 100,
        "source_baseline_correct": 82,
        "source_baseline_total": 100,
        "source_baseline_is_context_not_substitute_for_new_run_baseline": True,
        "same_questions_repeated_across_jobs_not_independent_samples": True,
        "actual_generation_calls": sum(r["generation_calls"] for r in rows),
        "aliases": sum(r["alias_of"] is not None for r in rows),
        "examples": examples,
        "timing": timing_rows(rows),
        "upstream_comparisons": [g for g in groups if g["diagnostic_scope"] == "upstream_SAE"],
        "direct_readout_comparisons": [
            g for g in groups if g["diagnostic_scope"] == "direct_readout_control"
        ],
        "independent_final_test": False,
        "optimal_layer_claim": False,
        "reasoning_solvability_verified": False,
        "RD_norm_reference_arm": "K24",
        "model_generation_calls_by_reporter": 0,
        "old_scientific_sources_or_state_modified": False,
        "interpretation_limit": LIMIT,
    }


def render_report(data):
    def esc(value):
        return html.escape(str(value))

    def table(groups, *, detailed=False):
        columns = ["bank_group", "layer_zero_based", "arm"]
        if detailed:
            columns.extend(["condition", "primary_type", "split"])
        columns.extend(
            [
                "available_slots",
                "actual_generation_calls",
                "aliases",
                "initially_wrong",
                "corrected",
                "initially_correct",
                "damaged",
                "correct_after",
                "truncated",
                "invalid_not_truncated",
                "inactive_physical_edit",
            ]
        )
        labels = {
            "bank_group": "특징 묶음",
            "layer_zero_based": "층(0부터)",
            "arm": "개입",
            "condition": "문항 조건",
            "primary_type": "유형",
            "split": "분할",
            "available_slots": "확보 조건",
            "actual_generation_calls": "실제 생성",
            "aliases": "별칭",
            "initially_wrong": "원래 오답",
            "corrected": "교정",
            "initially_correct": "원래 정답",
            "damaged": "손상",
            "correct_after": "개입 후 정답",
            "truncated": "잘림",
            "invalid_not_truncated": "형식 오류",
            "inactive_physical_edit": "변화 없음",
        }
        return (
            "<table><thead><tr>"
            + "".join(f"<th>{esc(labels[c])}</th>" for c in columns)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{esc(g[c])}</td>" for c in columns) + "</tr>" for g in groups
            )
            + "</tbody></table>"
        )

    statuses = "".join(
        f"<li>L{r['layer_zero_based']} · {esc(r['bank_group'])}: "
        f"{esc(r['workflow_status'])} · {esc(r['scientific_status'])}</li>"
        for r in data["runs"]
    )
    samples = "".join(
        f"<section class='bubble'><small>{esc(q['case_id'])}</small>"
        f"<p>{esc(q['question'])}</p><span>정답 {esc(q['correct_answer'])}</span></section>"
        for q in data["examples"]
    )
    total = data["arm_totals"]
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'><title>SAE 특징 억제 실험</title>"
        "<style>body{font:15px/1.6 system-ui;margin:24px;color:#26364a}"
        "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:6px}"
        ".scroll{overflow:auto}.bubble{background:#eef3f8;padding:16px;margin:12px 0;"
        "border-radius:12px}small{color:#647388}</style>"
        "<h1>SAE 특징 억제 실험</h1>"
        f"<p>{esc(data['status'])} · 실제 생성 {data['actual_generation_calls']} · "
        f"별칭 {data['aliases']}</p>"
        "<p>Qwen3.5-27B · 동일 100문항 · 추론 없음 · 최대 64토큰 · greedy 1회. "
        "기준 실험은 82/100 정답. 각 새 실행의 실제 baseline과 개입 출력을 비교합니다. "
        "K8/K24 · 강도 1.25 · RD3 대조.</p>"
        f"<p>{esc(LIMIT)}</p><ul>{statuses}</ul>"
        "<h2>47·55층 · 전체 100문항 비교</h2><div class='scroll'>"
        + table([g for g in total if g["diagnostic_scope"] == "upstream_SAE"])
        + "</div>"
        + "<h2>함정·대조·전제 변경·숫자 대조 / DISC·HELD 분리</h2><div class='scroll'>"
        + table(data["upstream_comparisons"], detailed=True)
        + "</div>"
        + "<h2>63층 · 출력 직전 진단 대조</h2><div class='scroll'>"
        + table([g for g in total if g["diagnostic_scope"] == "direct_readout_control"])
        + "</div>"
        + "<h2>기본 행동 · 같은 100문항의 재검증</h2><div class='scroll'>"
        + table([g for g in total if g["arm"] == "baseline"])
        + "</div>"
        + "<p>표의 교정은 유효한 오답→정답, 손상은 원래 정답→오답·잘림·형식 실패입니다. "
        "미확보는 실패 답변으로 계산하지 않습니다. 세 무작위 방향은 독립 문항이 아닙니다. "
        "짧은 K8/K24 특징 목록이 같으면 실행을 합치고 requested_width_aliases에 기록합니다.</p>"
        + "<h2>문항 원문 예시</h2>"
        + samples
        + "<p><a href='summary.json'>FULL 감사·전체 분모 JSON</a> · "
        "<a href='rows.csv'>문항별 출력</a> · <a href='comparisons.csv'>조건·분할별 비교</a> · "
        "<a href='arm_totals.csv'>개입별 100문항 합계</a> · "
        "<a href='timing.csv'>생성 시간(별칭 제외)</a></p></html>"
    ).encode("utf-8")


def report(*, fresh=True):
    plan = json.loads(batch.PLAN.read_bytes())
    state = json.loads(batch.SNAPSHOT.read_bytes()) if batch.SNAPSHOT.is_file() else {"jobs": {}}
    data = collect_report(plan, state, fresh=fresh)
    directory = OUTPUT if fresh else OUTPUT / "preview"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "summary.json", data)
    atomic_json(directory / "rows.json", data["rows"])
    files = {
        "rows.csv": csv_bytes(data["rows"]),
        "comparisons.csv": csv_bytes(data["comparisons"]),
        "arm_totals.csv": csv_bytes(data["arm_totals"]),
        "timing.csv": csv_bytes(data["timing"]),
        "report.html": render_report(data),
    }
    for name, raw in files.items():
        (directory / name).write_bytes(raw)
    if fresh and data["final_fresh_scientific_verification"]:
        PRESENTATION.mkdir(parents=True, exist_ok=True)
        small = {k: v for k, v in data.items() if k not in {"rows", "attempt_inventory", "runs"}}
        small["runs"] = [{k: v for k, v in r.items() if k != "audit"} for r in data["runs"]]
        atomic_json(PRESENTATION / "summary.json", small)
        for name, raw in files.items():
            (PRESENTATION / name).write_bytes(raw)
    return {
        "status": data["status"],
        "report": str(directory / "report.html"),
        "actual_generation_calls": data["actual_generation_calls"],
        "aliases": data["aliases"],
        "final_fresh_scientific_verification": data["final_fresh_scientific_verification"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args(argv)
    if args.save:
        result = report(fresh=not args.preview)
    else:
        plan = json.loads(batch.PLAN.read_bytes())
        state = (
            json.loads(batch.SNAPSHOT.read_bytes()) if batch.SNAPSHOT.is_file() else {"jobs": {}}
        )
        result = collect_report(plan, state, fresh=not args.preview)
        result = {k: v for k, v in result.items() if k not in {"rows", "attempt_inventory", "runs"}}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
