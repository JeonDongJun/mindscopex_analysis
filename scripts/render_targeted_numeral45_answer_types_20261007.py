"""Display saved normal8 answers without conflating completed format errors with truncation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "results/analysis/presentation/2026-10-07/numeral45_fixed_bank_causal"
OUTPUT = "answer_types_report.html"
RECEIPT = "answer_types_report_receipt.json"
INPUT_PINS = {
    "answer_types.csv": "f3a8fe54e6b78c3ff418ca4ac5ac698f7bbffe828cf20240e293da3645fbdb73",
    "metrics.json": "9abdf07abca705bdc8394856ad1daa47951114a31acf979299750618c3fb6446",
    "report_manifest.json": "b5d1b56c6f9ced87a565a9b78874895176a3a0e428c827ab417f8a05d2c7039e",
    "normal_feature_activations/feature_table.csv": (
        "72cf605e967241e1be5d97180031b80b2c7d4a56a1edc9a3e526af72d2cd6b23"
    ),
}
LABELS = {
    "complete_numeric_wrong": "숫자 오답",
    "single_number_requirement_violation_math_value_present": "형식 위반",
    "complete_numeric_correct": "정답 유지",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def validate(rows, metrics, features):
    cases = metrics["cases"]
    if (
        len(rows) != 8
        or [r["case_id"] for r in rows] != [c["case_id"] for c in cases]
        or len({r["case_id"] for r in rows}) != 8
        or metrics["counts"]
        != dict(
            planned_logical_conditions=48,
            available_conditions=48,
            unique_inputs=8,
            actual_generations=48,
            exact_physical_aliases=0,
            unavailable_conditions=0,
        )
        or metrics.get("fresh_scientific_audit_performed") is not True
        or metrics["scientific_proof"].get("causal_protocol_gate") is not True
    ):
        raise ValueError("Exactly_eight_existing_FULL_science_inputs_48_actual_required")
    for row, case in zip(rows, cases, strict=True):
        after, before = case["outputs"]["fixed_bank"], case["outputs"]["baseline"]
        if (
            row["question"] != case["prompt_verbatim"]
            or row["gold"] != case["correct_answer"]
            or row["baseline_answer"] != before["actual_final_answer"]
            or before["correct"] is not True
            or after["available"] is not True
            or row["K8_raw_text"] != after["raw_text"]
            or row["ended_with_eos"] != "true"
            or not row["K8_raw_text"].endswith("<|im_end|>")
        ):
            raise ValueError("Actual_completed_raw_answers_must_match_original_metrics")
        kind = row["K8_scoring_category"]
        if kind not in LABELS:
            raise ValueError("Only_explicit_numeric_format_or_correct_categories")
        if kind == "single_number_requirement_violation_math_value_present":
            if (
                after["valid_complete_answer"] is not False
                or after["actual_final_answer"] is not None
                or not row["K8_raw_text"].removesuffix("<|im_end|>").endswith("= " + row["gold"])
            ):
                raise ValueError("Completed_math_expression_is_not_missing_or_truncated")
        elif after["valid_complete_answer"] is not True or after["correct"] != (
            kind == "complete_numeric_correct"
        ):
            raise ValueError("Numeric_wrong_and_preserved_correct_must_match_original_scoring")
    if Counter(r["K8_scoring_category"] for r in rows) != {
        "complete_numeric_wrong": 2,
        "single_number_requirement_violation_math_value_present": 2,
        "complete_numeric_correct": 4,
    }:
        raise ValueError("Two_numeric_wrong_two_format_four_correct_required")
    if [
        (g["first_decimal_digit"], g["baseline_correct"], g["K8_correct"], g["RD3_correct"])
        for g in metrics["groups"]
    ] != [("4", 4, 0, 12), ("5", 4, 4, 12)]:
        raise ValueError("All4_and5_groups_and_RD24_must_match_existing_metrics")
    if len(features) != 64:
        raise ValueError("Existing_eight_by_eight_feature_records_required")
    for row in rows:
        found = [f for f in features if f["case_id"] == row["case_id"]]
        if len(found) != 8 or any(f["after_available"] != "True" for f in found):
            raise ValueError("Feature_blank_cells_must_not_be_missing_recipients")
        if row["K8_scoring_category"] == "single_number_requirement_violation_math_value_present":
            if any(f["after_answer"] != "" for f in found):
                raise ValueError("Two_format_rows_have_null_numeric_score_not_uncollected_output")


def document(rows):
    esc = html.escape
    table, bubbles = [], []
    for row in rows:
        answer = row["K8_raw_text"].removesuffix("<|im_end|>")
        kind, label = row["K8_scoring_category"], LABELS[row["K8_scoring_category"]]
        klass = (
            "format" if "violation" in kind else "wrong" if kind.endswith("wrong") else "correct"
        )
        table.append(
            "<tr>"
            + "".join(
                "<td>" + esc(value) + "</td>"
                for value in (row["question"], row["gold"], row["baseline_answer"], answer, label)
            )
            + "</tr>"
        )
        note = (
            "계산값은 정답 · 숫자 하나만 출력하라는 규칙 위반 · EOS 정상 종료"
            if klass == "format"
            else "숫자 자체가 정답과 다름 · EOS 정상 종료"
            if klass == "wrong"
            else "정답 유지 · EOS 정상 종료"
        )
        bubbles.append(
            '<article class="bubble '
            + klass
            + '"><small>'
            + label
            + "</small><h3>"
            + esc(row["question"])
            + "</h3><p>정답 <b>"
            + esc(row["gold"])
            + "</b> · 기본 <b>"
            + esc(row["baseline_answer"])
            + "</b></p><p>특징 억제 → "
            + "<strong>"
            + esc(answer)
            + "</strong></p><small>"
            + note
            + "</small></article>"
        )
    return (
        '<!doctype html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>정상 산술 · 숫자 오답과 형식 위반</title><style>"
        'body{font:16px/1.6 "Malgun Gothic",system-ui,sans-serif;color:#26364a;margin:0}'
        "main{max-width:1040px;margin:auto;padding:30px 22px}h1{font-size:29px}"
        ".cards,.examples{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}"
        ".card,.bubble{padding:16px 20px;border:1px solid #d8e1ea;border-radius:16px;"
        "background:#f6f8fb}.card b{font-size:25px;display:block}"
        ".wrong{border-left:4px solid #b95555}"
        ".format{border-left:4px solid #b18935}.correct{border-left:4px solid #558c78}"
        "small{color:#59697a}h3{font-size:18px;margin:8px 0}.bubble strong{font-size:21px}"
        "table{border-collapse:collapse;width:100%;margin:24px 0}td,th{padding:10px;"
        "border-bottom:1px solid #d8e1ea;text-align:left}.note{background:#fff8e9;"
        "padding:16px;border-radius:12px}a{color:#235b85}@media(max-width:680px)"
        "{.cards,.examples{grid-template-columns:1fr}}@media print{.bubble{break-inside:avoid}}"
        "</style></head><body><main><small>27B · 고정 63층 특징 8개 · 강도 1.25</small>"
        "<h1>정상 산술 · 숫자 오답과 형식 위반</h1><p>8문항 · 48조건/실제 생성 48회 · "
        '동일 개입 재사용 0 · 미확보 0</p><section class="cards">'
        '<div class="card wrong">숫자 오답<b>2건</b>4 → 2 · 49 → 249</div>'
        '<div class="card format">단일 숫자 형식 위반<b>2건</b>40·41 대신 올바른 수식을 출력</div>'
        '<div class="card correct">정답 5그룹<b>4/4 유지</b>5 · 50 · 51 · 59</div>'
        '<div class="card correct">같은 크기 임의 방향 대조<b>24/24 정답</b>8문항 × 3방향 · '
        '독립 문항 24개가 아님</div></section><p class="note">'
        "두 수식은 <b>출력이 잘린 것이 아닙니다.</b> EOS로 정상 종료했고 정답 값을 담았습니다. "
        "다만 요청한 ‘숫자 하나만’ 규칙 위반입니다. 원 활성표의 두 after_answer 빈칸도 "
        "<b>after_available=True</b>인 확보된 결과이며, 단일 숫자 채점값이 null인 것이지 "
        "미회수가 아닙니다.</p><table><thead><tr><th>실제 문제</th><th>정답</th>"
        "<th>기본</th><th>특징 억제 후 실제 답</th><th>분류</th></tr></thead><tbody>"
        + "".join(table)
        + '</tbody></table><h2>문제와 실제 답</h2><section class="examples">'
        + "".join(bubbles)
        + "</section><h2>해석 범위</h2><p>기본·identity는 8/8 정답, "
        "개입 후 단일 숫자 기준은 4/8입니다. 정상 정답 4도 손상돼, 이 묶음을 보편적인 "
        "함정 특징으로 부르기보다 숫자 출력 편향 가능성을 검토해야 합니다.</p>"
        "<p>단일 덧셈 계열의 사후 진단. 4/5그룹은 피연산자·정답 값도 함께 달라집니다. "
        "63층은 마지막 블록이며 개별 피처의 원인·초기 사고 회로를 증명한 결과가 아닙니다.</p>"
        '<p><a href="answer_types.csv">실제 원문 답 CSV</a> · '
        '<a href="metrics.json">과학 검증 근거</a> · '
        '<a href="normal_feature_activations/feature_table.csv">피처 활성표</a> · '
        '<a href="report.html">원 리포트(기존 표기 보존)</a> · '
        '<a href="answer_types_report_receipt.json">파생뷰 SHA 기록</a></p>'
        "<small>저장된 검증 결과의 표시만 변경. 기존 HTML·manifest·SCI·JSON·TSV 수정 없음. "
        "새 모델 생성·SAE 계산·큐·상태 변경 없음.</small></main></body></html>"
    )


def save(*, root=ROOT):
    folder = Path(root).resolve() / FOLDER
    raw = {name: (folder / name).read_bytes() for name in INPUT_PINS}
    if any(sha(data) != INPUT_PINS[name] for name, data in raw.items()):
        raise ValueError("Exact_original_answer_CSV_metrics_manifest_and_feature_bytes_required")
    rows, metrics = csv_rows(raw["answer_types.csv"]), json.loads(raw["metrics.json"])
    validate(rows, metrics, csv_rows(raw["normal_feature_activations/feature_table.csv"]))
    rendered = document(rows).encode("utf8")
    (folder / OUTPUT).write_bytes(rendered)
    preserved = all(sha((folder / name).read_bytes()) == pin for name, pin in INPUT_PINS.items())
    if not preserved:
        raise ValueError("Original_source_changed_during_derived_view_write")
    receipt = dict(
        status="derived_answer_type_view_existing_science_reused",
        source_reader_sha256=sha(Path(__file__).read_bytes()),
        input_sha256=INPUT_PINS,
        output_file=OUTPUT,
        output_sha256=sha(rendered),
        original_files_preserved=True,
        original_report_manifest_sha256_before=INPUT_PINS["report_manifest.json"],
        original_report_manifest_sha256_after=sha((folder / "report_manifest.json").read_bytes()),
        original_FULL_archive_sha256=metrics["scientific_proof"]["archive_sha256"],
        actual_unique_inputs=8,
        planned_logical_conditions=48,
        actual_generations=48,
        numeric_wrong=2,
        completed_single_number_format_violations=2,
        digit5_preserved=4,
        RD_correct_conditions=24,
        missing_inputs=0,
        scientific_audit_performed=False,
        SAE_loaded=False,
        model_generation_calls=0,
        queue_writes=0,
        state_writes=0,
    )
    (folder / RECEIPT).write_bytes(
        (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()
    )
    return receipt


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(save(), ensure_ascii=False))
