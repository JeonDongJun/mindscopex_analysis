"""Presentation JSON/TSV only from an independently FULL-audited diagnostic.

No GPU, model/SAE download, queue write or change to an existing report. A plain
invocation prints JSON; --output-dir explicitly saves two immutable new files.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import audit_targeted_sae_local_jacobian_20261007 as auditor  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

FULL_STATUS = "verified_FULL_bounded_native_local_Jacobian_diagnostic"


def presentation_data(audit, asset, diagnostics):
    if audit.get("status") != FULL_STATUS or audit.get("technical_completed") is not True:
        raise ValueError("Complete_independent_FULL_local_diagnostic_audit_required")
    cases = asset["cases"]
    if len(cases) != 2 or [row["case_id"] for row in diagnostics] != [
        case["case_id"] for case in cases
    ]:
        raise ValueError("Both_prespecified_case_denominators_required")
    available = [r for r in diagnostics if r["status"] == "local_diagnostic_available"]
    unavailable = [r for r in diagnostics if r["status"] != "local_diagnostic_available"]
    if (
        len(available) != audit["n_available_diagnostics"]
        or len(unavailable) != audit["n_unavailable_diagnostics"]
    ):
        raise ValueError("Audited_available_and_unavailable_denominators_changed")
    case_rows, edit_rows, feature_rows = [], [], []
    for case, row in zip(cases, diagnostics, strict=True):
        source = asset["source_OFF_rows"][case["case_id"]]
        case_rows.append(
            {
                "case_id": case["case_id"],
                "condition": case["condition"],
                "condition_ko": "함정 문항" if case["condition"] == "trap" else "대조 문항",
                "question_verbatim": case["question"],
                "prompt_verbatim": case["prompt"],
                "correct_answer": case["correct_answer"],
                "designated_foil": case["lure_answer"],
                "observed_OFF_answer": source["answer"],
                "observed_OFF_answer_label": source["answer_label"],
                "diagnostic_status": row["status"],
                "available": row in available,
                "diagnostic_status_ko": "미분·원본 재현 확인 통과"
                if row in available
                else "분석 제외 · 원본 재현 또는 미분 경로 확인 필요",
                "native_baseline_generations": row.get("baseline_generation_calls", 0),
                "probe_forward_calls": row.get("probe_forward_calls", 0),
                "backward_calls": row.get("backward_calls", 0),
                "endpoint": row.get("endpoint"),
            }
        )
        if row not in available:
            continue
        for feature in row["attribution"]["features"]:
            feature_rows.append({"case_id": case["case_id"], **feature})
        for record in row["finite_edits"]:
            bank = row["attribution"]["physical_banks"][record["arm"]]
            for sign, label in (("plus", "후보 억제 방향"), ("minus", "반대 방향")):
                actual = record[sign + "_actual_logit_gap_change"]
                predicted = record[sign + "_actual_delta_linear_prediction"]
                actual_l2 = record[sign + "_actual_l2"]
                sign_comparable = actual_l2 > 0 and actual != 0 and predicted != 0
                edit_rows.append(
                    {
                        "case_id": case["case_id"],
                        "condition": case["condition"],
                        "bank": record["arm"],
                        "step": record["step"],
                        "direction": sign,
                        "direction_ko": label,
                        "active_removed_features_in_full_bank": len(bank["active_features"]),
                        "actual_state_changed": actual_l2 > 0,
                        "quantized_state_noop": actual_l2 == 0,
                        "raw_first_token_gap_change": actual,
                        "wrong_first_token_gap_decreased": actual < 0,
                        "wrong_first_token_gap_increased": actual > 0,
                        "raw_first_token_gap_unchanged": actual == 0,
                        "linear_prediction_using_actual_BF16_delta": predicted,
                        "sign_comparable": sign_comparable,
                        "sign_agrees_when_comparable": record[sign + "_sign_agrees"]
                        if sign_comparable
                        else None,
                        "two_sided_BF16_pair_noop": record["quantized_both_noop"],
                    }
                )
    comparable = [r for r in edit_rows if r["sign_comparable"]]
    counts = {
        "inputs_total": 2,
        "available_inputs": len(available),
        "unavailable_inputs": len(unavailable),
        "finite_edits_total": len(edit_rows),
        "actual_state_changed_edits": sum(r["actual_state_changed"] for r in edit_rows),
        "quantized_state_noop_edits": sum(r["quantized_state_noop"] for r in edit_rows),
        "wrong_first_token_gap_decreased_edits": sum(
            r["wrong_first_token_gap_decreased"] for r in edit_rows
        ),
        "raw_first_token_gap_unchanged_edits": sum(
            r["raw_first_token_gap_unchanged"] for r in edit_rows
        ),
        "sign_comparable_edits": len(comparable),
        "sign_agreement_edits": sum(r["sign_agrees_when_comparable"] for r in comparable),
    }
    headline = f"2문항 중 분석 가능 {len(available)}개 · 분석 제외 {len(unavailable)}개"
    if comparable:
        sign_summary = (
            f"상태·점수가 움직인 검사 {len(comparable)}회 중 "
            f"미분 예측과 같은 방향 {counts['sign_agreement_edits']}회"
        )
    else:
        sign_summary = "미분 예측과 실제 변화의 방향을 비교할 수 있는 검사 없음"
    return {
        "schema_version": 1,
        "role": "FULL_audited_local_diagnostic_presentation_export",
        "source_run_name": audit["run_name"],
        "source_archive_sha256": audit["archive_sha256"],
        "FULL_verified": True,
        "CPU_audit_adapter_corrected": True,
        "original_model_execution_repeated": False,
        "headline": headline,
        "slide_title": "SAE 후보 방향의 국소 민감도",
        "slide_subtitle": "후보 특징을 줄이면 오답 쪽 첫 숫자 점수도 내려가는가?",
        "slide_bullets": [
            headline,
            "같은 추론 상태·출력층 점수 확인 후 미분",
            "관측 오답 10 대 정답 7 · 가정한 함정답 3과 구분",
            sign_summary,
        ],
        "endpoint_explanation": {
            "observed_wrong_whole_answer": asset["observed_wrong_answer"],
            "correct_whole_answer": cases[0]["correct_answer"],
            "designated_foil": cases[0]["lure_answer"],
            "actual_metric": "observed_wrong_first_token_logit_minus_gold_first_token_logit",
            "plain_language": "10 전체가 아닌 첫 숫자 토큰의 점수 비교. "
            "10이 1·0으로 나뉘면 1만 비교.",
            "first_digit_example_is_explanatory_not_a_new_tokenizer_measurement": True,
            "token_ids_come_from_the_actual_audited_endpoint": True,
            "whole_answer_probability_measured": False,
        },
        "counts": counts,
        "case_rows": case_rows,
        "finite_edit_rows": edit_rows,
        "feature_rows_appendix_only_not_reranked": feature_rows,
        "presentation_limits": [
            "발견에 쓴 같은 한 쌍의 2문항 · 독립 검증 결과 아님",
            "작은 상태 편집 검사 횟수 · 서로 다른 문제 수나 정확도 아님",
            "BF16 반올림으로 상태가 그대로면 변화 근거로 세지 않음",
            "상태가 움직여도 출력 점수가 0만큼 변하면 부호 일치 근거로 세지 않음",
            "미분 값은 BF16 계산의 연속 확장 · 실제 작은 편집 결과와 별도 확인",
            "학습된 J-Lens의 신뢰도 평가·완전한 회로·정답 전환 증명 아님",
            "특징 번호·강도 재선택 없이 고정 K8/K24 후보 방향만 확인",
        ],
    }


def export_run(run_dir, *, root=ROOT, plan=None, state=None, output_dir=None):
    root = Path(root).resolve()
    run = auditor.planner.repository_run(run_dir, root)
    audit = auditor.audit_run(run, root=root, plan=plan, state=state)
    asset = json.loads((run / "artifacts/original_cohort.json").read_bytes())
    rows = json.loads((run / "artifacts/diagnostics.json").read_bytes())
    # Recheck the exported files after the FULL audit, avoiding a stale summary.
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    by_name = {entry["name"]: entry["sha256"] for entry in manifest["files"]}
    for name in ("original_cohort.json", "diagnostics.json"):
        if auditor.scanner.file_sha(run / "artifacts" / name) != by_name[name]:
            raise ValueError("Audited_presentation_source_changed_before_export")
    data = presentation_data(audit, asset, rows)
    outputs = {}
    if output_dir is not None:
        directory = Path(output_dir)
        directory = (directory if directory.is_absolute() else root / directory).resolve()
        if not directory.is_relative_to(root / "results/analysis/presentation"):
            raise ValueError("Dedicated_presentation_analysis_output_required")
        prefix = "local_jacobian_" + audit["run_name"] + "_" + audit["archive_sha256"][:12]
        raw_json = auditor.frozen.encoded(data)
        stream = io.StringIO(newline="")
        fields = (
            list(data["finite_edit_rows"][0])
            if data["finite_edit_rows"]
            else [
                "case_id",
                "condition",
                "bank",
                "step",
                "direction",
                "actual_state_changed",
                "raw_first_token_gap_change",
                "sign_comparable",
                "sign_agrees_when_comparable",
            ]
        )
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(data["finite_edit_rows"])
        outputs = {
            prefix + ".json": raw_json,
            prefix + "_finite_edits.tsv": stream.getvalue().encode(),
        }
        for name, raw in outputs.items():
            save_fixed(directory / name, raw)
    return data, [str(Path(output_dir) / name) for name in outputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    data, paths = export_run(args.run_dir, plan=plan, state=state, output_dir=args.output_dir)
    print(json.dumps({"data": data, "saved_paths": paths}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
