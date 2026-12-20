"""Separate CPU-only presentation report for actual FULL ON8192 follow-ups."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import append_targeted_reasoning_budget_followup_20261007 as frozen  # noqa: E402
from scripts.prepare_targeted_reasoning_budget_proposals_20261007 import resolve_run  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/budget_followup"
LABELS = {
    "recovered_correct": "추가 추론 후 정답",
    "still_truncated": "8192토큰에서도 답변 미완료",
    "completed_wrong": "답변 완료 · 오답",
    "invalid_protocol_or_format": "추론 방식 또는 답변 형식 오류",
    "prefix_mismatch_not_comparable": "첫 4096토큰 불일치 · 비교 제외",
}


def verified_rows(run, *, root=ROOT):
    """The frozen auditor rechecks source FULL/native runtime and all prefix IDs."""
    root, run = Path(root).resolve(), resolve_run(str(run), root=root)
    audit = frozen.audit_run(run, root=root)
    if (
        audit.get("status") != "verified_complete_separate_ON8192_followup"
        or audit.get("source_results_modified") is not False
        or audit.get("combine_with_full96_accuracy_allowed") is not False
    ):
        raise ValueError("Separate_actual_ON8192_FULL_audit_required")
    asset = json.loads((run / "artifacts/cohort.json").read_bytes())
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    source = {c["case_id"]: c for c in asset["cases"]}
    items = []
    for row in rows:
        case = source[row["case_id"]]
        on = case["source_trap_ON4096"]
        off, clean = case["source_trap_OFF64"], case["source_clean_OFF64"]
        # Explicitly recount real token IDs; do not infer continuation from text.
        prefix = frozen.probe.prefix_comparison(row["generated_token_ids"], on)
        if prefix != row["prefix_comparison"] or row["output_tokens"] != len(
            row["generated_token_ids"]
        ):
            raise ValueError("Actual_prefix_or_token_count_recount_changed")
        final = row["answer"] if row["valid_complete_answer"] else None
        items.append(
            {
                "model_id": row["model_id"],
                "model_revision": asset["source_model_revision"],
                "case_id": row["case_id"],
                "pair_id": case["pair_id"],
                "primary_type": case["primary_type"],
                "semantic_group": case["semantic_group"],
                "split": case["split"],
                "question_verbatim": case["question"],
                "prompt_verbatim": case["prompt"],
                "gold": case["correct_answer"],
                "designated_foil": case["lure_answer"],
                "OFF_actual_answer": off["answer"],
                "OFF_actual_label": off["answer_label"],
                "OFF_actual_raw_text": off["raw_text"],
                "clean_OFF_actual_answer": clean["answer"],
                "source_ON4096_label": on["answer_label"],
                "source_ON4096_raw_text": on["raw_text"],
                "source_ON4096_generated_tokens": len(on["generated_token_ids"]),
                "source_ON4096_generation_seconds": on["elapsed_seconds"],
                "followup_budget": 8192,
                "followup_actual_generated_tokens": len(row["generated_token_ids"]),
                "followup_generation_seconds": row["elapsed_seconds"],
                "followup_final_answer": final,
                "followup_answer_label": row["answer_label"],
                "followup_outcome": row["followup_outcome"],
                "followup_actual_raw_text": row["raw_text"],
                "followup_completed": row["valid_complete_answer"],
                "prefix_comparison": prefix,
                "prefix_proof_recomputed_from_all_actual_4096_token_IDs": True,
                "source_run_directory": case["source_evidence"]["run_dir"],
                "source_archive_sha256": case["source_evidence"]["archive_sha256"],
                "followup_run_directory": run.relative_to(root).as_posix(),
                "followup_archive_sha256": audit["archive_sha256"],
                "audit_file_sha256": audit["file_sha256"],
                "no_SAE_or_steering": True,
                "no_same_input_cross_model_comparison_claim": True,
                "combine_with_full96_accuracy_allowed": False,
            }
        )
    return items, audit


def collect(plan, state, *, root=ROOT, reader=verified_rows):
    items, statuses = [], []
    for entry in plan["jobs"]:
        if not entry["id"].startswith("targeted_20261007_on8192_"):
            continue
        prior = state.get("jobs", {}).get(entry["id"], {})
        record = {"job_id": entry["id"], "controller_status": prior.get("status", "not_started")}
        statuses.append(record)
        if prior and prior.get("fingerprint") != fingerprint(entry):
            record.update(available=False, reason="queue_state_fingerprint_mismatch")
            continue
        if prior.get("status") != "succeeded":
            record.update(available=False, reason="Actual_collected_complete_FULL_required")
            continue
        run = resolve_run(prior["run_dir"], root=root)
        if (Path(root) / entry["config"]).read_bytes() != (run / "config.toml").read_bytes():
            raise ValueError("Actual_followup_queue_config_changed")
        rows, audit = reader(run, root=root)
        record.update(
            available=True,
            run_directory=run.relative_to(Path(root).resolve()).as_posix(),
            scientific_status=audit["status"],
            archive_sha256=audit["archive_sha256"],
        )
        items.extend(rows)
    keys = [(r["model_id"], r["model_revision"], r["case_id"]) for r in items]
    if len(set(keys)) != len(keys):
        raise ValueError("No_duplicate_followup_case_or_best_attempt_selection")
    return {
        "schema_version": 1,
        "role": "separate_outcome_conditioned_DISC_budget_followup",
        "rows": items,
        "source_statuses": statuses,
        "no_pooled_all_model_accuracy": True,
        "source_results_modified": False,
        "combine_with_full96_accuracy_allowed": False,
        "model_generation_calls": 0,
        "queue_writes": 0,
        "frozen_auditor_source_sha256": frozen.common.digest(Path(frozen.__file__).read_bytes()),
        "reporter_source_sha256": frozen.common.digest(Path(__file__).read_bytes()),
        "interpretation_limit": (
            "각 모델에서 조건을 만족한 서로 다른 DISC 문항. 동일 입력의 모델 크기 비교가 아님. "
            "추론 예산 증가가 일부 문항의 답변 완성을 돕지만 성공을 보장하지 않음. "
            "기존 96문항 결과·4096토큰 성능에 합산하지 않음. 파일 감사 실패·미회수는 결과 아님."
        ),
    }


def outputs(report):
    columns = (
        "model_id",
        "case_id",
        "gold",
        "designated_foil",
        "OFF_actual_answer",
        "source_ON4096_label",
        "followup_final_answer",
        "followup_answer_label",
        "followup_outcome",
        "followup_actual_generated_tokens",
        "followup_generation_seconds",
        "prefix_bit_exact",
        "followup_archive_sha256",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    table = []
    for row in report["rows"]:
        writer.writerow(
            {k: row["prefix_comparison"][k] if k == "prefix_bit_exact" else row[k] for k in columns}
        )
        answer = (
            "답변 미완료" if row["followup_final_answer"] is None else row["followup_final_answer"]
        )
        outcome_text = LABELS.get(row["followup_outcome"], row["followup_outcome"])
        prefix_text = (
            "4096/4096 일치" if row["prefix_comparison"]["prefix_bit_exact"] else "불일치·비교 제외"
        )
        table.append(
            f"<tr><td>{esc(row['model_id'])}</td><td>{esc(row['case_id'])}</td>"
            f"<td>{esc(row['gold'])}</td><td>{esc(row['OFF_actual_answer'])}</td>"
            f"<td>{esc(answer)}</td><td>{esc(outcome_text)}</td>"
            f"<td>{row['followup_actual_generated_tokens']}</td><td>{row['followup_generation_seconds']:.2f}초</td>"
            f"<td>{prefix_text}</td></tr>"
        )
    markup = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>추론 길이 추가 실험</title>'
        "<style>body{font:16px/1.6 system-ui;margin:30px auto;padding:0 20px;max-width:1200px;"
        "color:#253141}table{border-collapse:collapse;width:100%;font-size:14px}th,td{"
        "padding:10px;text-align:left;border-bottom:1px solid #dce3eb}"
        ".scroll{overflow:auto}</style>"
        "<h1>추론 길이 추가 실험</h1><p>4096토큰에서 답변을 끝내지 못한 발견 문항만 별도 확인</p>"
        '<div class="scroll"><table><tr><th>모델</th><th>문항</th><th>정답</th><th>추론 없음</th>'
        "<th>8192 예산 결과</th><th>상태</th><th>실제 생성 토큰</th>"
        "<th>생성 시간</th><th>원 궤적 검증</th>"
        f"</tr>{''.join(table)}</table></div><p>{esc(report['interpretation_limit'])}</p>"
        "<p>8192는 최대 예산. 완료하면 그 전에 종료. 시간은 처음부터 전체를 새로 생성한 시간이며 "
        "모델 로딩·결과 회수는 제외. 미완료 답변을 숫자 0으로 표시하지 않음.</p>"
        '<p><a href="cases.csv">발표용 숫자 CSV</a> · '
        '<a href="metrics.json">원문·실제 출력·SHA·접두 토큰 검증 JSON</a>'
        ' · <a href="README.md">해석 가이드</a></p></html>'
    )
    case_notes = "\n".join(
        f"- {r['model_id']} · {r['case_id']}: 추론 없음 {r['OFF_actual_answer']} "
        f"(정답 {r['gold']}), 실제 생성 {r['followup_actual_generated_tokens']}토큰 · "
        f"최종 답변 "
        f"{r['followup_final_answer'] if r['followup_final_answer'] is not None else '미완료'}."
        for r in report["rows"]
    )
    exact_prefixes = sum(r["prefix_comparison"]["prefix_bit_exact"] for r in report["rows"])
    readme = (
        "# 추론 길이 추가 실험\n\n"
        "[결과 표](report.html) · [CSV](cases.csv) · [검증·원문](metrics.json)\n\n"
        + (case_notes if case_notes else "아직 검증된 FULL 결과 없음.")
        + "\n\n"
        f"- 첫 4096개 토큰 완전 일치: {exact_prefixes}/{len(report['rows'])} 확보 문항.\n"
        "- 서로 다른 선정 문항. 모델 크기만의 효과를 입증한 동일 입력 비교가 아님.\n"
        "- 추가 추론이 일부 문항을 완성하게 만들었지만, 예산만 늘리면 항상 풀린다는 뜻은 아님.\n"
        "- 기존 96문항의 OFF64/ON4096 성능과 합산하지 않는 별도 결과. SAE·스티어링 없음.\n\n"
        "원 frozen 과학 auditor를 호출해 실제 FULL·소스 모델/출력·native runtime·"
        "전체 4096개 접두 토큰을 검증. 발표용 reporter는 추론·큐·원결과 변경 없음.\n"
    )
    return {
        "metrics.json": frozen.encoded(report),
        "cases.csv": stream.getvalue().encode(),
        "report.html": markup.encode(),
        "README.md": readme.encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = collect(json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes()))
    if args.save:
        directory = args.output.resolve()
        if not directory.is_relative_to(ROOT / "results/analysis/presentation"):
            raise ValueError("Scoped_presentation_output_required")
        directory.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(report).items():
            (directory / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "available_cases": len(report["rows"]),
                "output": str(args.output),
                "saved": args.save,
                "model_generation_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
