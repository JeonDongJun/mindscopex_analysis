"""FULL-rechecked, model-separated exploratory Base-SAE transfer report."""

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
from scripts import run_multisize_sae_transfer_20261008 as batch  # noqa: E402
from scripts.run_layer_data_20261007 import (  # noqa: E402
    csv_bytes,
    select_examples,
    timing_statistics,
    typed_equal,
)

OUTPUT = ROOT / "results/analysis/multisize_sae_transfer_20261008"
PRESENTATION = ROOT / "results/analysis/presentation/multisize_sae_transfer_20261008"
AUDITOR = "scripts.audit_multisize_sae_transfer_20261008"
AUDIT_STATUS = "verified_FULL_multisize_Base_SAE_transfer"
ARMS = {"baseline", "identity", "K8", "K24", "RD_19101", "RD_19102", "RD_19103"}
ALPHAS = [0.5, 1.25]
SOURCE_CORRECT = {"Qwen/Qwen3.5-2B": 24, "Qwen/Qwen3.5-9B": 58, "Qwen/Qwen3.5-35B-A3B": 69}
LIMIT = (
    "각 모델에 같은 100문항을 넣고, 해당 모델의 층에서 고른 특징을 억제합니다. "
    "이번 SAE는 Base 모델에서 학습됐고 실험 모델은 후학습 모델이므로 탐색적 이전 실험입니다. "
    "27B의 모델 일치 SAE 실험과 같은 조건으로 묶지 않습니다. "
    "기존 개발용·DISC 함정/대조 중 조건을 만족한 전제 유형만 특징 선정에 사용합니다. "
    "2B는 새 DISC에서 적격 쌍이 없어 기존 운송 사례 한 쌍만 특징 선정 후보입니다. "
    "CF·HELD·숫자 대조는 특징 선정에 쓰지 않습니다. HELD는 같은 구조의 숫자 변형입니다. "
    "교정뿐 아니라 원래 정답의 손상도 셉니다. SAE 적합도나 특징 선정 조건이 부족하면 "
    "해당 층의 개입은 미실행으로 남기며 오답으로 세지 않습니다. "
    "모델별 마지막 층은 출력 직전 진단 대조이며 최적 층 후보로 순위를 매기지 않습니다. "
    "무작위 방향 3개는 각 문항·층·강도의 K24 개입 크기에만 맞췄습니다. "
    "K8과 무작위 방향 비교는 같은 크기 비교가 아닙니다. "
    "추론 없는 최대 64토큰·greedy 1회이며 추론 모드의 해결 가능성을 검증하지 않습니다."
)


def finite_seconds(value):
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError("Finite_nonnegative_seconds_required")
    return value


def condition_key(case_id, layer, arm, alpha):
    if arm == "baseline":
        if layer is not None or alpha is not None:
            raise ValueError("Baseline_has_no_intervention_site_or_strength")
        return case_id + ":baseline"
    if type(layer) is not int:
        raise ValueError("Exact_integer_own_layer_required")
    if arm == "identity":
        if alpha is not None:
            raise ValueError("Identity_has_no_suppression_strength")
        return f"{case_id}|L{layer:02}|identity"
    if arm not in ARMS - {"baseline", "identity"} or not any(typed_equal(alpha, a) for a in ALPHAS):
        raise ValueError("Prespecified_arm_and_numeric_strength_required")
    return f"{case_id}|L{layer:02}|a{alpha:g}|{arm}"


def scoped_rows(proof, entry):
    """Keep every planned slot; unavailable is neither an incorrect answer nor harm."""
    if proof.get("model_id") != entry["model_id"] or not typed_equal(
        proof.get("layers_zero_based"), entry["layers_zero_based"]
    ):
        raise ValueError("Exact_own_model_and_sites_required")
    rows, attempts = proof["rows"], proof["attempts"]
    if not isinstance(rows, list) or not isinstance(attempts, list):
        raise ValueError("Typed_response_and_attempt_ledgers_required")
    planned, lookup, baselines = {}, {}, {}
    for attempt in attempts:
        key = condition_key(
            attempt["case_id"],
            attempt.get("layer_zero_based"),
            attempt["arm"],
            attempt.get("alpha"),
        )
        if (
            key != attempt.get("condition_key")
            or key in planned
            or attempt.get("status") not in {"completed", "aliased", "unavailable"}
        ):
            raise ValueError("Complete_unique_native_attempt_matrix_required")
        if (
            attempt["arm"] != "baseline"
            and attempt["layer_zero_based"] not in entry["layers_zero_based"]
        ):
            raise ValueError("Own_prespecified_site_required")
        planned[key] = attempt
    if len(planned) != 3400:
        raise ValueError("Every_model_requires_exact3400_planned_slots")
    for row in rows:
        key = condition_key(
            row["case_id"], row.get("layer_zero_based"), row["arm"], row.get("alpha")
        )
        if (
            key != row.get("condition_key")
            or key in lookup
            or key not in planned
            or row.get("model_id") != entry["model_id"]
            or type(row.get("valid_complete_answer")) is not bool
            or type(row.get("hit_max_tokens")) is not bool
            or type(row.get("generation_calls")) is not int
            or row["generation_calls"] not in {0, 1}
        ):
            raise ValueError("Exact_typed_own_native_row_required")
        finite_seconds(row["elapsed_seconds"])
        lookup[key] = row
        if row["arm"] == "baseline":
            if row["generation_calls"] != 1 or row.get("alias_of_condition_key") is not None:
                raise ValueError("Exactly_once_actual_unaliased_baseline_required")
            baselines[row["case_id"]] = row
    if len(baselines) != 100:
        raise ValueError("Exactly100_available_baseline_rows_required")
    expected = set()
    for cid in baselines:
        expected.add(condition_key(cid, None, "baseline", None))
        for layer in entry["layers_zero_based"]:
            expected.add(condition_key(cid, layer, "identity", None))
            for alpha in ALPHAS:
                for arm in ARMS - {"baseline", "identity"}:
                    expected.add(condition_key(cid, layer, arm, alpha))
    if set(planned) != expected or set(lookup) != {
        k for k, v in planned.items() if v["status"] != "unavailable"
    }:
        raise ValueError("Every_arm_keeps_identical100_case_denominator")
    result = []
    for key, attempt in planned.items():
        before = baselines[attempt["case_id"]]
        row = lookup.get(key)
        if before["condition"] not in {
            "trap",
            "clean",
            "counterfactual",
            "numeric_control",
        } or before["split"] not in {
            "DISC",
            "HELD_SAME_FAMILY",
            "exploratory_probe",
            "numeric_control",
        }:
            raise ValueError("Explicit_question_condition_and_data_split_required")
        if row is not None:
            for field in ("case_id", "arm", "layer_zero_based", "alpha"):
                if not typed_equal(row.get(field), attempt.get(field)):
                    raise ValueError("Attempt_and_response_condition_must_match")
            for field in ("condition", "primary_type", "split", "correct_answer", "lure_answer"):
                if not typed_equal(row.get(field), before.get(field)):
                    raise ValueError("Same_case_metadata_required_across_interventions")
            alias = row.get("alias_of_condition_key")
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
                ):
                    raise ValueError("Alias_must_resolve_actual_same_case_generation")
        else:
            alias = None
            if attempt["arm"] in {"baseline", "identity"}:
                raise ValueError("Baseline_and_identity_must_have_actual_output")
        geometry = row.get("control_geometry", {}) if row else {}
        if not isinstance(geometry, dict):
            raise ValueError("Physical_control_geometry_dictionary_required")
        available = row is not None
        valid = row["valid_complete_answer"] if available else None
        correct = valid and row["answer_label"] == "correct" if available else None
        before_correct = before["valid_complete_answer"] and before["answer_label"] == "correct"
        before_wrong = before["valid_complete_answer"] and before["answer_label"] in {
            "lure",
            "other",
        }
        layer = attempt.get("layer_zero_based")
        scope = (
            "baseline_behavior"
            if attempt["arm"] == "baseline"
            else "direct_readout_control"
            if layer == entry["layers_zero_based"][-1]
            else "upstream_Base_SAE_transfer"
        )
        result.append(
            {
                "job_id": entry["id"],
                "model_id": entry["model_id"],
                "model_key": entry.get("model_key"),
                "layer_zero_based": layer,
                "diagnostic_scope": scope,
                "case_id": before["case_id"],
                "pair_id": before.get("pair_id"),
                "condition_key": key,
                "arm": attempt["arm"],
                "alpha": attempt.get("alpha"),
                "width": int(attempt["arm"][1:]) if attempt["arm"] in {"K8", "K24"} else None,
                "condition": before["condition"],
                "primary_type": before["primary_type"],
                "semantic_group": before.get("semantic_group"),
                "split": before["split"],
                "correct_answer": before["correct_answer"],
                "lure_answer": before["lure_answer"],
                "before": before["answer"] if before["valid_complete_answer"] else None,
                "before_label": before["answer_label"],
                "before_valid": before["valid_complete_answer"],
                "after": row["answer"] if valid else None,
                "after_label": row["answer_label"] if available else None,
                "after_valid": valid,
                "available": available,
                "attempt_status": attempt["status"],
                "unavailable_reason": attempt.get("unavailable_reason", attempt.get("reason"))
                if not available
                else None,
                "initially_wrong": before_wrong,
                "initially_correct": before_correct,
                "baseline_invalid": not before["valid_complete_answer"],
                "correct_after": correct,
                "corrected": before_wrong and correct if available else None,
                "damaged": before_correct and not correct if available else None,
                "truncated": row["hit_max_tokens"] if available else None,
                "invalid_not_truncated": not valid and not row["hit_max_tokens"]
                if available
                else None,
                "generation_calls": row["generation_calls"] if available else 0,
                "alias_of": alias,
                "elapsed_seconds": row["elapsed_seconds"] if available else None,
                "inactive_physical_edit": available
                and attempt["arm"] != "baseline"
                and geometry.get("actual_l2") == 0,
                "actual_edit_l2": geometry.get(
                    "actual_l2", row.get("actual_edit_l2") if available else None
                ),
                "active_features": len(geometry.get("active_features", [])),
                "requested_width_aliases": geometry.get("requested_width_aliases", []),
                "RD_norm_reference_arm": geometry.get("target_arm"),
            }
        )
    return result, attempts


FLAGS = (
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


def aggregate(rows, *, detailed=True):
    keys = [
        "job_id",
        "model_id",
        "model_key",
        "layer_zero_based",
        "diagnostic_scope",
        "arm",
        "alpha",
        "width",
    ]
    if detailed:
        keys += ["condition", "primary_type", "semantic_group", "split"]
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        group = groups.setdefault(
            key,
            {
                **dict(zip(keys, key)),
                "planned_slots": 0,
                "available_slots": 0,
                "unavailable_slots": 0,
                "actual_generation_calls": 0,
                "aliases": 0,
                **dict.fromkeys(FLAGS, 0),
            },
        )
        group["planned_slots"] += 1
        group["available_slots"] += row["available"]
        group["unavailable_slots"] += not row["available"]
        group["actual_generation_calls"] += row["generation_calls"]
        group["aliases"] += row["alias_of"] is not None
        if row["available"]:
            for flag in FLAGS:
                group[flag] += bool(row[flag])
    return list(groups.values())


def rd_comparisons(totals, *, detailed=False):
    """Only K24 shares the matched physical norm; no K8 superiority calculation."""
    result = []
    matching = ["job_id", "layer_zero_based", "alpha"]
    scope = ["job_id", "model_id", "layer_zero_based", "diagnostic_scope", "alpha"]
    if detailed:
        matching += ["condition", "primary_type", "semantic_group", "split"]
        scope += ["condition", "primary_type", "semantic_group", "split"]
    for k24 in (r for r in totals if r["arm"] == "K24"):
        rd = [
            r
            for r in totals
            if r["arm"].startswith("RD_") and all(typed_equal(r[k], k24[k]) for k in matching)
        ]
        if len(rd) != 3:
            raise ValueError("Three_prespecified_RD_conditions_required_per_K24_strength")
        denominator = k24["planned_slots"]
        all_available = k24["available_slots"] == denominator and all(
            r["planned_slots"] == denominator and r["available_slots"] == denominator for r in rd
        )
        result.append(
            {
                **{k: k24[k] for k in scope},
                "norm_reference_arm": "K24",
                "planned_slots_each_arm": denominator,
                "all_planned_available_each_arm": all_available,
                "all100_available_each_arm": all_available and denominator == 100,
                "K24_corrected": k24["corrected"] if all_available else None,
                "K24_damaged": k24["damaged"] if all_available else None,
                "RD_corrected_min": min(r["corrected"] for r in rd) if all_available else None,
                "RD_corrected_max": max(r["corrected"] for r in rd) if all_available else None,
                "RD_damaged_min": min(r["damaged"] for r in rd) if all_available else None,
                "RD_damaged_max": max(r["damaged"] for r in rd) if all_available else None,
            }
        )
    return result


def timing_rows(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["generation_calls"] == 1:
            buckets[row["model_id"], row["layer_zero_based"], row["arm"], row["alpha"]].append(
                row["elapsed_seconds"]
            )
    return [
        {
            "model_id": k[0],
            "layer_zero_based": k[1],
            "arm": k[2],
            "alpha": k[3],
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
            "model_key": entry.get("model_key"),
            "layers_zero_based": entry["layers_zero_based"],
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
            if batch.input_path(entry["config"]).read_bytes() != (run / "config.toml").read_bytes():
                raise ValueError("Submitted_and_returned_config_differ")
            saved = json.loads((run / "analysis.json").read_bytes())
            if saved.get("status") != AUDIT_STATUS:
                raise ValueError("Original_COMPLETE_transfer_scientific_receipt_required")
            proof = (audit or auditor())(run, root=ROOT) if fresh else saved
            if proof.get("status") != AUDIT_STATUS or (fresh and not typed_equal(proof, saved)):
                raise ValueError("Saved_receipt_must_match_fresh_FULL_audit")
            for key, expected in {
                "technical_completed": True,
                "causal_protocol_gate": True,
                "source_named_weight_snapshot_available": True,
                "CF_or_HELD_or_numeric_used_for_fit": False,
                "reasoning_solvability_verified": False,
            }.items():
                if not typed_equal(proof.get(key), expected):
                    raise ValueError("Exact_own_model_OFF_only_transfer_protocol_required")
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
                total_runtime_elapsed_seconds=elapsed,
                total_runtime_elapsed_source="artifacts/progress.json.elapsed_seconds",
                audit=proof
                if fresh
                else {k: proof[k] for k in ("status", "archive_sha256", "summary")},
            )
            examples.extend(new_examples)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            item.update(
                scientific_status="fresh_audit_failed" if fresh else "cached_receipt_unusable",
                error_class=type(error).__name__,
            )
    groups, totals = aggregate(rows), aggregate(rows, detailed=False)
    complete = fresh and len(runs) == 3 and all(r["available"] for r in runs)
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
        "RD_K24_comparisons": rd_comparisons(totals),
        "RD_K24_condition_comparisons": rd_comparisons(groups, detailed=True),
        "attempt_inventory": inventories,
        "planned_jobs": 3,
        "planned_slots_per_model": 3400,
        "planned_slots_total": 10200,
        "planned_unique_questions": 100,
        "planned_baselines_per_model": 100,
        "source_baseline_correct_context_only": SOURCE_CORRECT,
        "source_baseline_is_context_not_substitute_for_new_run_baseline": True,
        "same_questions_repeated_across_models_and_sites_not_independent_samples": True,
        "actual_generation_calls": sum(r["generation_calls"] for r in rows),
        "aliases": sum(r["alias_of"] is not None for r in rows),
        "unavailable_slots": sum(not r["available"] for r in rows),
        "examples": examples,
        "timing": timing_rows(rows),
        "upstream_comparisons": [
            g for g in groups if g["diagnostic_scope"] == "upstream_Base_SAE_transfer"
        ],
        "direct_readout_comparisons": [
            g for g in groups if g["diagnostic_scope"] == "direct_readout_control"
        ],
        "independent_final_test": False,
        "optimal_layer_claim": False,
        "reasoning_solvability_verified": False,
        "base_to_posttrained_transfer": True,
        "exact_SAE_training_match": False,
        "27B_reference_replayed_here": False,
        "27B_reference_path": "results/analysis/presentation/layer_data_sae_20261007",
        "RD_norm_reference_arm": "K24_each_site_each_alpha",
        "model_generation_calls_by_reporter": 0,
        "old_scientific_sources_or_state_modified": False,
        "interpretation_limit": LIMIT,
    }


def render_report(data):
    def esc(value):
        return html.escape(str(value))

    def table(groups, detailed=False):
        columns = ["model_key", "layer_zero_based", "arm", "alpha"]
        if detailed:
            columns += ["condition", "primary_type", "semantic_group", "split"]
        columns += [
            "planned_slots",
            "available_slots",
            "unavailable_slots",
            "initially_wrong",
            "corrected",
            "initially_correct",
            "damaged",
            "correct_after",
            "truncated",
            "invalid_not_truncated",
            "inactive_physical_edit",
        ]
        labels = {
            "model_key": "모델",
            "layer_zero_based": "층(0부터)",
            "arm": "개입",
            "alpha": "강도",
            "condition": "조건",
            "primary_type": "유형",
            "semantic_group": "문제 구조",
            "split": "분할",
            "planned_slots": "예정",
            "available_slots": "확보",
            "unavailable_slots": "미실행",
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
        f"<li>{esc(r['model_key'])}: {esc(r['workflow_status'])} · "
        f"{esc(r['scientific_status'])}</li>"
        for r in data["runs"]
    )
    samples = "".join(
        f"<section class='bubble'><small>{esc(q['case_id'])}</small>"
        f"<p>{esc(q['question'])}</p><span>정답 {esc(q['correct_answer'])}</span></section>"
        for q in data["examples"]
    )
    total = data["arm_totals"]
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<title>모델 크기별 SAE 억제 실험</title>"
        "<style>body{font:15px/1.6 system-ui;margin:24px;color:#26364a}"
        "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:6px}"
        ".scroll{overflow:auto}.bubble{background:#eef3f8;padding:16px;margin:12px 0;"
        "border-radius:12px}small{color:#647388}</style>"
        "<h1>모델 크기별 SAE 특징 억제 실험</h1>"
        f"<p>{esc(data['status'])} · 실제 생성 {data['actual_generation_calls']} · "
        f"별칭 {data['aliases']} · 미실행 {data['unavailable_slots']}</p>"
        "<p>Qwen3.5-2B·9B·35B-A3B · 같은 100문항 · 추론 없음 · 최대 64토큰 · greedy 1회. "
        "각 모델의 3개 층 · 특징 최대 8/24개 · 강도 0.5/1.25 · 무작위 방향 3개. "
        "기준 행동은 새 실행에서 다시 확인합니다. "
        "기존 기준 정답 24/100·58/100·69/100은 참고입니다.</p>"
        f"<p>{esc(LIMIT)}</p><ul>{statuses}</ul>"
        "<h2>상류 층 · 모델별 전체 100문항</h2><div class='scroll'>"
        + table([g for g in total if g["diagnostic_scope"] == "upstream_Base_SAE_transfer"])
        + "</div>"
        "<h2>함정·대조·전제 변경·숫자 대조 / 구조·분할별 비교</h2><div class='scroll'>"
        + table(data["upstream_comparisons"], True)
        + "</div>"
        "<h2>모델별 마지막 층 · 출력 직전 진단 대조</h2><div class='scroll'>"
        + table([g for g in total if g["diagnostic_scope"] == "direct_readout_control"])
        + "</div>"
        "<h2>기본 행동 · 모델별 같은 100문항</h2><div class='scroll'>"
        + table([g for g in total if g["arm"] == "baseline"])
        + "</div>"
        "<p>교정: 유효한 오답→정답. 손상: 원래 정답→오답·잘림·형식 실패. "
        "미실행 조건은 성공/실패로 계산하지 않습니다. "
        "특징 수가 부족해 K8/K24가 같으면 별칭으로 보존합니다. "
        "SAE 학습 모델 불일치 때문에 실패를 ‘함정 특징이 없다’는 결론으로 해석할 수 없습니다.</p>"
        "<h2>문항 원문 예시</h2>"
        + samples
        + "<p><a href='summary.json'>FULL 검증·전체 분모 JSON</a> · "
        "<a href='rows.csv'>문항별 출력·미실행</a> · "
        "<a href='comparisons.csv'>조건·분할별 비교</a> · "
        "<a href='arm_totals.csv'>개입별 합계</a> · "
        "<a href='RD_K24_comparisons.csv'>같은 강도 K24/RD 범위</a> · "
        "<a href='RD_K24_condition_comparisons.csv'>조건별 K24/RD 범위</a> · "
        "<a href='timing.csv'>실제 생성 시간</a></p></html>"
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
        "RD_K24_comparisons.csv": csv_bytes(data["RD_K24_comparisons"]),
        "RD_K24_condition_comparisons.csv": csv_bytes(data["RD_K24_condition_comparisons"]),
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
        "unavailable_slots": data["unavailable_slots"],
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
        data = collect_report(plan, state, fresh=not args.preview)
        result = {k: v for k, v in data.items() if k not in {"rows", "attempt_inventory", "runs"}}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
