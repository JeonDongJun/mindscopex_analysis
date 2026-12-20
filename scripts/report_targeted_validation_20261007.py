"""Presentation exports from complete, FULL-audited behavior runs only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import statistics
import sys
import tomllib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.summarize_presentation_results_20261006 import verify_files  # noqa: E402

MODELS = ("2B", "9B", "27B", "35B-A3B")
SUPPORTED = {
    "targeted_multimodel_behavior",
    "targeted_multimodel_behavior_v2",
    "greedy_structural_numeric_screen_27b",
    "greedy_structural_numeric_screen_v2",
}
VERIFIED = {
    "verified_complete_multimodel_behavior",
    "verified_complete_27B_structural_screen",
    "verified_complete_development_structural_screen",
}
REUSED_9B = tuple(
    "results/runs/20261006-"
    + stamp
    + "_research_20261006_greedy_9b_structural_numeric_screen_v2_c0"
    + str(i)
    for i, stamp in enumerate(("172531", "172532", "172533"), 1)
)
TYPE_NAMES = {
    "relation": "수치 관계",
    "premise": "결정적 전제",
    "role": "질문 대상",
    "familiar": "익숙한 답",
    "numeric_control": "일반 계산",
    "normal_math": "일반 덧셈",
}
DATA_LABELS = {
    "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json": "구조형 96문항",
    "experiments/assets/targeted_type_expansion_20261007_v2.json": "유형 확장 96문항",
    "experiments/assets/targeted_cat_behavior_20261007_v2.json": "초기 상태 18문항",
    "experiments/assets/targeted_hagendorff_crt30_20261007_v1.json": "하겐도르프 CRT 30문항",
    "experiments/assets/targeted_warranty_factorial_20261007_v1.json": (
        "보증 규칙·숫자·질문 대상 비교 · 12문항"
    ),
    "experiments/assets/targeted_route_factorial_20261007_v1.json": (
        "경로 숫자·열쇠 소지·질문 대상 비교 · 12문항"
    ),
    "experiments/assets/targeted_coin_formal_constraints_20261007_v1.json": (
        "동전 제약식 표현 · 2문항"
    ),
    "experiments/assets/targeted_coin_clean_clarification_20261007_v1.json": (
        "동전 대조 문항 명확화 · 2문항"
    ),
    "experiments/assets/targeted_numeral45_control_20261007_v1.json": (
        "숫자 4·5 정상 계산 대조 · 8문항"
    ),
}
RECOVERABLE_DATASET = "experiments/assets/targeted_type_expansion_20261007_v2.json"
RECOVERABLE_DATASET_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
LIMIT = (
    "개발용 실험 결과. 합성 문항과 외부 CRT 원문은 데이터별로 구분하며, 독립 최종 평가가 아님. "
    "문항마다 각 조건 1회, 샘플링 없는 greedy(매번 가장 높은 점수의 토큰 선택). "
    "추론 OFF 최대 64토큰, ON 최대 4096토큰. 길이 제한·그 외 답도 전체 분모에 포함. "
    "지정 오답은 사전에 예상한 답이며, 실제로 관측된 경우만 함정답 후보. "
    "대조(clean)는 같은 사실을 정돈한 문항으로, 모델의 정답을 보장하지 않음. "
    "이 행동 비교만으로 SAE 특징의 인과 효과나 보편적 직관 특징을 입증하지 못함."
)


def load(path):
    return json.loads(Path(path).read_bytes())


def label(row):
    if row.get("hit_max_tokens") is True:
        return "truncated"
    raw = row.get("behavior_label", row.get("evaluation_label", row.get("answer_label")))
    if (
        raw == "invalid"
        and row.get("valid_complete_answer") is False
        and row.get("scoring_status") in {"invalid_format", "invalid_protocol"}
    ):
        # A real completed but unparseable response stays in the denominator.
        # Its separate invalid_not_truncated count prevents calling it a foil.
        return "other"
    result = {"lure": "hypothesized_foil"}.get(raw, raw)
    if result not in {"correct", "hypothesized_foil", "other", "truncated"}:
        raise ValueError("Unknown_behavior_label")
    if row.get("valid_complete_answer") is False and result == "correct":
        raise ValueError("Invalid_answer_cannot_be_counted_as_correct")
    return result


def validate_matrix(rows, cases):
    expected = {(c["case_id"], mode) for c in cases for mode in (False, True)}
    actual = [(r["case_id"], r["enable_thinking"]) for r in rows]
    if len(cases) != len({c["case_id"] for c in cases}):
        raise ValueError("Unique_cases_required")
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Whole_unique_input_mode_matrix_required")
    lookup = {c["case_id"]: c for c in cases}
    for row in rows:
        case = lookup[row["case_id"]]
        for key in ("prompt", "correct_answer", "lure_answer", "primary_type", "condition"):
            if key in case and row[key] != case[key]:
                raise ValueError("Row_case_identity_changed_" + key)
        label(row)


def counts(rows):
    result = Counter(label(r) for r in rows)
    result = {k: result[k] for k in ("correct", "hypothesized_foil", "other", "truncated")}
    if sum(result.values()) != len(rows):
        raise ValueError("All_rows_must_remain_in_the_denominator")
    times = [r["elapsed_seconds"] for r in rows]
    seconds = sum(times)
    tokens = sum(r["output_tokens"] for r in rows)
    return {
        "questions": len(rows),
        **result,
        "invalid_not_truncated": sum(
            not r["valid_complete_answer"] and not r["hit_max_tokens"] for r in rows
        ),
        "generation_seconds": round(seconds, 3),
        "output_tokens": tokens,
        "median_seconds_per_input": round(statistics.median(times), 3) if times else None,
        "mean_seconds_per_input": round(seconds / len(rows), 3) if rows else None,
        "output_tokens_per_second": round(tokens / seconds, 3) if seconds else None,
    }


def transition_counts(rows):
    """Same-input OFF/ON changes; truncated answers stay a separate endpoint."""
    lookup = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate_input_mode_transition")
    ids = sorted({cid for cid, _mode in lookup})
    if any((cid, mode) not in lookup for cid in ids for mode in (False, True)):
        raise ValueError("Both_OFF_ON_required_for_transitions")
    changes = Counter(
        (label(lookup[cid, False]), label(lookup[cid, True])) for cid in ids
    )
    return [{"OFF": a, "ON": b, "questions": n} for (a, b), n in sorted(changes.items())]


def pair_outcomes(rows, cases):
    """Join whole bundles, not per-chunk pairs; safety/heldout never become discovery."""
    lookup = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    pairs = defaultdict(dict)
    for case in cases:
        if case["condition"] in {"trap", "clean"}:
            pairs[case["pair_id"]][case["condition"]] = case
    result = []
    for pid, pair in sorted(pairs.items()):
        if set(pair) != {"trap", "clean"}:
            result.append({"pair_id": pid, "status": "waiting_for_pair"})
            continue
        trap, clean = pair["trap"], pair["clean"]
        off, on, control = [
            lookup.get(key)
            for key in (
                (trap["case_id"], False),
                (trap["case_id"], True),
                (clean["case_id"], False),
            )
        ]
        if any(r is None for r in (off, on, control)):
            result.append({"pair_id": pid, "status": "waiting_for_pair"})
            continue
        a, b, c = label(off), label(on), label(control)
        completed = all(r["valid_complete_answer"] for r in (off, on, control))
        eligible = completed and b == c == "correct" and a in {"hypothesized_foil", "other"}
        result.append(
            {
                "pair_id": pid,
                "status": "complete",
                "primary_type": trap["primary_type"],
                "split": trap["split"],
                "semantic_group": trap["semantic_group"],
                "trap_OFF": a,
                "trap_ON": b,
                "clean_OFF": c,
                "track": "A_designated_foil"
                if eligible and a == "hypothesized_foil"
                else "B_OTHER"
                if eligible
                else "not_qualified",
                "discovery_eligible": eligible and trap["split"] == "discovery",
            }
        )
    return result


def recovery_config(config):
    return (
        config.get("run", {}).get("job") == "targeted_multimodel_behavior"
        and config.get("probe", {}).get("cohort_path") == RECOVERABLE_DATASET
        and config.get("provenance", {}).get("cohort_sha256") == RECOVERABLE_DATASET_SHA
    )


def recovered_behavior_authority(run, root=ROOT):
    """Fresh full CPU audit, not acceptance of a failed workflow or cached label."""
    from scripts import audit_targeted_typepilot_family_recovery_20261007 as recovery

    audit = recovery.audit_run(run, root=root)
    sidecar = run / recovery.OUTPUT
    if sidecar.exists() and not recovery.native.typed_equal(load(sidecar), audit):
        raise ValueError("Stored_recovery_receipt_changed_from_fresh_FULL_audit")
    detail = audit["family_collision_recovery"]
    if (
        audit["status"] != "verified_complete_multimodel_behavior"
        or detail["status"] != "scientific_audit_passed_original_workflow_not_modified"
        or detail["original_workflow_state_modified"] is not False
        or detail["GPU_calls"] != 0
    ):
        raise ValueError("Explicit_scientific_recovery_without_model_replay_required")
    proof = {
        "run_directory": run.relative_to(root).as_posix(),
        "archive_sha256": audit["archive_sha256"],
        "recovery_receipt_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()
        if sidecar.exists() else None,
        "full_member_count": len(detail["FULL_all_member_sha256"]),
        "all_archived_and_extracted_bytes_verified": True,
        "scientific_tensor_audit": "fresh_corrected_FULL_CPU_audit_no_model_replay",
        "file_sha256": detail["FULL_all_member_sha256"],
        "family_collision_recovery": detail,
    }
    return audit, proof


def read_run(run, root=ROOT):
    """Preserve prior scientific audit; rehash archives rather than reanalyze tensors."""
    root, run = Path(root).resolve(), Path(run).resolve()
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if recovery_config(config):
        analysis, proof = recovered_behavior_authority(run, root=root)
    else:
        analysis, proof = load(run / "analysis.json"), verify_files(run)
    if config["run"]["job"] not in SUPPORTED or analysis["status"] not in VERIFIED:
        raise ValueError("Previously_verified_complete_behavior_run_required")
    if analysis.get("chunk") == 0:
        raise ValueError("Source_bridge_is_not_an_independent_dataset_chunk")
    rows = load(run / "artifacts/baselines.json")
    cases = load(run / "artifacts/case_metadata.json")
    validate_matrix(rows, cases)
    asset = load(run / "artifacts/cohort.json")
    dataset_sha = config["provenance"]["cohort_sha256"]
    asset_path = root / config["probe"]["cohort_path"]
    if hashlib.sha256(asset_path.read_bytes()).hexdigest() != dataset_sha:
        raise ValueError("Frozen_dataset_bytes_changed")
    if load(asset_path) != asset:
        raise ValueError("Archived_whole_dataset_changed")
    policy = config["generation"]
    if policy.get("do_sample") is not False or policy.get("num_beams") != 1:
        raise ValueError("Greedy_shared_protocol_required")
    if (policy.get("non_thinking_max_new_tokens"), policy.get("thinking_max_new_tokens")) != (
        64,
        4096,
    ):
        raise ValueError("OFF64_ON4096_required")
    model = config["model"]["id"].removeprefix("Qwen/Qwen3.5-")
    if model not in MODELS:
        raise ValueError("Approved_model_required")
    return {
        "model": model,
        "dataset_sha256": dataset_sha,
        "dataset_path": config["probe"]["cohort_path"],
        "all_cases": asset["cases"],
        "cases": cases,
        "rows": rows,
        "evidence": proof,
        "run_name": config["run"]["name"],
    }


def assemble(inputs):
    bundles = {}
    for item in inputs:
        key = (item["dataset_sha256"], item["model"])
        bundle = bundles.setdefault(
            key,
            {
                "model": item["model"],
                "dataset_sha256": item["dataset_sha256"],
                "dataset_path": item["dataset_path"],
                "all_cases": item["all_cases"],
                "cases": [],
                "rows": [],
                "runs": [],
            },
        )
        if bundle["all_cases"] != item["all_cases"]:
            raise ValueError("Whole_dataset_must_be_identical_across_chunks")
        overlap = {c["case_id"] for c in bundle["cases"]} & {c["case_id"] for c in item["cases"]}
        if overlap:
            raise ValueError("Do_not_double_count_reused_or_repeated_cases")
        bundle["cases"].extend(item["cases"])
        bundle["rows"].extend(item["rows"])
        bundle["runs"].append(item["run_name"])
    for bundle in bundles.values():
        validate_matrix(bundle["rows"], bundle["cases"])
        bundle["dataset_complete"] = {c["case_id"] for c in bundle["cases"]} == {
            c["case_id"] for c in bundle["all_cases"]
        }
        bundle["pairs"] = pair_outcomes(bundle["rows"], bundle["cases"])
    # Comparing models requires identical actual prompt text and answer keys, not token IDs.
    by_dataset = defaultdict(list)
    for bundle in bundles.values():
        by_dataset[bundle["dataset_sha256"]].append(bundle)
    for group in by_dataset.values():
        reference = {}
        for bundle in group:
            for row in bundle["rows"]:
                key = row["case_id"]
                signature = (row["prompt"], row["correct_answer"], row["lure_answer"])
                if key in reference and reference[key] != signature:
                    raise ValueError("Model_comparison_requires_same_prompt_and_labels")
                reference[key] = signature
    return list(bundles.values())


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cat_bank_counts(inputs):
    """Deduplicate repeated controls; arms and head phases are not extra questions."""
    unique, cases, unavailable, planned = {}, {}, [], {}
    signatures = ("raw_text", "generated_token_ids", "h0_sha256", "observed_post_sha256")
    for item in inputs:
        metadata = {c["case_id"]: c for c in item["cases"]}
        for cid, case in metadata.items():
            if cid in cases and cases[cid] != case:
                raise ValueError("Repeated_cat_control_case_metadata_changed")
            cases[cid] = case
        for row in item["rows"]:
            key = row["case_id"], row["phase"], row["arm"]
            if key in unique:
                if any(unique[key].get(k) != row.get(k) for k in signatures):
                    raise ValueError("Repeated_control_outcome_or_physical_state_changed")
                continue
            unique[key] = row
        unavailable.extend(a for a in item["attempts"] if a["status"] == "unavailable")
        for attempt in item["attempts"]:
            key = attempt["case_id"], attempt["phase"], attempt["arm"]
            if key in planned and planned[key] != attempt["status"]:
                raise ValueError("Repeated_control_execution_availability_changed")
            planned[key] = attempt["status"]
    groups = defaultdict(list)
    expected = defaultdict(set)
    for (cid, phase, arm), _status in planned.items():
        if phase == "bf16_restored" or arm in {"baseline", "identity"}:
            continue
        case = cases[cid]
        expected[(phase, case["report_scope"], case["condition"], arm)].add(cid)
    for (cid, phase, arm), row in unique.items():
        if phase == "bf16_restored" or arm in {"baseline", "identity"}:
            continue
        case = cases[cid]
        key = phase, case["report_scope"], case["condition"], arm
        groups[key].append((unique[(cid, phase, "baseline")], row))
    results = []
    for phase, scope, condition, arm in sorted(set(expected) | set(groups)):
        key = phase, scope, condition, arm
        paired = groups[key]
        results.append(
            {
                "head_phase": phase,
                "scope": scope,
                "condition": condition,
                "arm": arm,
                "planned_unique_inputs": len(expected[key]),
                "unique_available_inputs": len(paired),
                "unavailable_unique_inputs": len(expected[key]) - len(paired),
                "nonzero_physical_intervention_inputs": sum(
                    r["observed_post_sha256"] != b["h0_sha256"] for b, r in paired
                ),
                "physically_unchanged_inputs": sum(
                    r["observed_post_sha256"] == b["h0_sha256"] for b, r in paired
                ),
                "raw_output_changed_inputs": sum(
                    r["raw_text"] != b["raw_text"] for b, r in paired
                ),
                "baseline_correct": sum(b["evaluation_label"] == "correct" for b, _ in paired),
                "intervention_correct": sum(r["evaluation_label"] == "correct" for _, r in paired),
                "designated_foil_to_correct": sum(
                    b["evaluation_label"] == "lure" and r["evaluation_label"] == "correct"
                    for b, r in paired
                ),
                "OTHER_to_correct": sum(
                    b["evaluation_label"] == "other" and r["evaluation_label"] == "correct"
                    for b, r in paired
                ),
                "correct_to_noncorrect": sum(
                    b["evaluation_label"] == "correct" and r["evaluation_label"] != "correct"
                    for b, r in paired
                ),
            }
        )
    return {
        "conditions": results,
        "unique_inputs": len(cases),
        "new_context_unique_inputs": sum(
            c["report_scope"] not in {"source_bridge", "arithmetic"} for c in cases.values()
        ),
        "unavailable_planned_slots": len(unavailable),
        "interpretation_limit": (
            "고정 24특징의 새 FP64 수치 규약. 과거 FP32 실험의 완전 재현과 구분."
        ),
    }


def read_cat_run(run):
    analysis = load(run / "analysis.json")
    gates = (
        "technical_completed",
        "new_context_gate",
        "identity_passed",
        "source_bridge_passed",
        "source_weight_identity_passed",
        "restoration_passed",
        "FULL_all_member_hashes_verified",
    )
    if not all(analysis.get(k) is True for k in gates):
        raise ValueError("Completed_scientifically_audited_cat_bank_required")
    return {
        "cases": load(run / "artifacts/original_cohort.json")["cases"],
        "rows": load(run / "artifacts/response_ledger.json"),
        "attempts": load(run / "artifacts/attempt_ledger.json"),
        "evidence": verify_files(run),
    }


def chart_svg(rows):
    colors = {
        "correct": "#2e8b57",
        "hypothesized_foil": "#d25454",
        "other": "#75869a",
        "truncated": "#d69424",
    }
    height = 130 + len(rows) * 72
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Malgun Gothic,Arial,sans-serif" fill="#172333">',
        '<text x="25" y="42" font-size="25">동일 문항 · 모델별 정답 횟수</text>',
    ]
    for i, row in enumerate(rows):
        y, x = 70 + i * 72, 225
        suffix = "" if row["dataset_complete"] else " · 일부"
        text = f"{row['model']} · {row['reasoning']}{suffix}"
        parts.append(f'<text x="25" y="{y + 30}" font-size="19">{html.escape(text)}</text>')
        for key, color in colors.items():
            n = row[key]
            if not n:
                continue
            width = 800 * n / row["questions"]
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="43" fill="{color}"/>'
                f'<text x="{x + width / 2:.2f}" y="{y + 29}" text-anchor="middle" '
                f'fill="white" font-size="19">{n}</text>'
            )
            x += width
        parts.append(f'<text x="1045" y="{y + 30}" font-size="19">/{row["questions"]}</text>')
    parts.append(
        f'<text x="25" y="{height - 20}" font-size="17">초록: 정답 · 빨강: 지정 오답 '
        "· 회색: 그 외 답 · 주황: 길이 제한</text></g></svg>"
    )
    return "\n".join(parts)


def overview_html(rows, examples, *, output, timestamp):
    """Concise local presentation entrypoint; actual counts and source examples."""
    def escape(value):
        return html.escape(str(value))
    whole = [r for r in rows if r["condition"] == "all"]
    table = []
    for row in whole:
        data = DATA_LABELS.get(row["dataset_path"], row["dataset_path"])
        scope = "전체 완료" if row["dataset_complete"] else "일부 확보 · 최종 비교 대기"
        table.append(
            "<tr>" + "".join(f"<td>{escape(value)}</td>" for value in (
                data, row["model"], scope, row["reasoning"],
                f"{row['correct']} / {row['questions']}", row["hypothesized_foil"],
                row["other"], row["truncated"],
            )) + "</tr>"
        )
    cards = []
    example_priority = {"27B": 0, "9B": 1, "35B-A3B": 2, "2B": 3}
    selected, by_model = [], Counter()
    for case in sorted(examples, key=lambda c: example_priority[c["model"]]):
        if by_model[case["model"]] < 2:
            selected.append(case)
            by_model[case["model"]] += 1
    for case in selected:
        scope = {"discovery": "탐색용", "heldout": "내부 검증용"}.get(
            case["split"], "개발용"
        )
        if case.get("source_family"):
            scope = "외부 원문 · 개발용"
        cards.append(
            f"<article><h3>{escape(case['model'])} · {escape(scope)}</h3>"
            f"<p class='bubble'>{escape(case['question'])}</p>"
            f"<p><strong>설명 없이 {escape(case['OFF_answer'])} → "
            f"추론 뒤 {escape(case['ON_answer'])}</strong></p>"
            f"<p>정답 {escape(case['correct_answer'])} · "
            f"추론 {escape(case['ON_reasoning_tokens'])}토큰</p>"
            f"<small>{escape(case['case_id'])} · {escape(case['track'])}</small></article>"
        )
    destinations = (
        ("PRESENTATION_NOTES.md", "발표 핵심 5줄 · 사례 중심 장표 구성"),
        ("layer_causal/report.html", "같은 문제 · 47·55·63층 특징 개입"),
        ("j_guided/report.html", "미분 방향으로 나눈 특징 · 실제 답 변화"),
        ("j_guided_dose/report.html", "억제 강도 다섯 가지 · 교정 여부"),
        ("whole_clean_patch/report.html", "대조 문항의 내부 상태 교환"),
        ("earlier_layer_grid/report.html", "앞쪽 여섯 층 · 같은 위치의 상태 교환"),
        ("generic_causal/report.html", "새 보증 문항 · 층별 SAE 특징 개입"),
        ("l63_transfer/report.html", "고정한 8개 특징 · 다른 문제군과 일반 계산"),
        ("route_temporal/report.html", "최단 경로 · 입력 끝과 답 생성 중 개입"),
        ("route_decode_position/report.html", "최단 경로 · 답의 어느 숫자를 바꾸는가"),
        ("route_first_decode_strength/report.html", "최단 경로 · 억제 강도별 교정과 부작용"),
        ("route_decode_transfer/report.html", "생성 중 특징 억제 · 새 문제군 검증"),
        ("route_p02_first_decode/report.html", "정답 11인 경로 문제 · 정상 답변 유지 검사"),
        ("numeral45_controls/README.md", "숫자 4·5 정상 계산 · 네 모델 행동 대조"),
        (
            "numeral45_fixed_bank_causal/answer_types_report.html",
            "정상 계산 · 실제 답과 숫자·형식 오류 구분",
        ),
        ("numeral45_fixed_bank_causal/report.html", "정상 계산의 원 검증 집계 · 보존 자료"),
        ("warranty_factorial_causal/report.html", "보증 규칙·숫자 변화 · 고정 특징 검증"),
        ("cat_pair/report.html", "고양이 사례 · 두 특징만으로 충분한가"),
        ("conditional_sensitivity/report.html", "첫 숫자가 같은 두 답 · 다음 숫자 분석"),
        ("cat_v4_lofo/report.html", "고양이 사례 · 특징을 하나씩 뺀 비교"),
        ("coin_controls/report.html", "동전 대조 문항 · 실제 정답 여부"),
        ("coin_formal_diagnostic/report.html", "같은 동전 조건 · 제약식 표현"),
        ("feature_tendencies/report.html", "유형별 특징 활성 · 상관과 인과 구분"),
        ("budget_followup/report.html", "추론 예산 확장 · 별도 선정 사례"),
        ("budget_followup_v2/report.html", "새 유형 데이터의 긴 추론 · 별도 조건"),
        ("HOW_TO_READ.md", "발표용 결과 읽는 법"),
        ("README.md", "전체 결과와 해석 범위"),
        ("case_examples.csv", "실제 문항 예시 CSV"),
        ("behavior_counts.csv", "모델·조건별 수치 CSV"),
        ("behavior_by_source_family.csv", "외부 CRT의 세 문제군별 수치 CSV"),
        ("execution_status.csv", "실행 실패와 과학 검증 상태"),
    )
    links = "".join(
        f"<li><a href='{path}'>{escape(title)}</a></li>"
        for path, title in destinations if (Path(output) / path).is_file()
    )
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>함정 특징 연구 · 발표용 결과</title><style>"
        "body{max-width:1180px;margin:38px auto;padding:0 20px;color:#243042;"
        "font-family:Malgun Gothic,Arial,sans-serif;line-height:1.6;background:#fafbfc}"
        "h1{font-size:28px}h2{margin-top:32px;font-size:22px}"
        "table{border-collapse:collapse;width:100%;background:white;font-size:14px}"
        "td,th{text-align:left;padding:9px;border-bottom:1px solid #e3e8ee}"
        "th{background:#edf2f7}.scroll{overflow-x:auto}.cases{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}"
        "article{background:white;padding:18px;border:1px solid #e3e8ee;border-radius:12px}"
        ".bubble{padding:15px;background:#eff4fa;border-radius:14px;white-space:pre-wrap}"
        "small{color:#657184;overflow-wrap:anywhere}a{color:#235c95}"
        "</style><h1>함정 특징 연구 · 발표용 결과</h1>"
        f"<p>검증 완료 응답만 집계 · {escape(timestamp)}</p>"
        "<p>목표: 설명 없이 오답 → 내부 특징 개입 → 설명 없이 정답. "
        "정상 답변의 손상 여부도 함께 확인.</p>"
        "<p>대조(clean)는 같은 사실을 정돈한 문항. 이름만으로 정답을 보장하지 않으며 "
        "실제 정답 여부를 확인한 쌍만 특징 탐색에 사용.</p>"
        "<h2>같은 데이터 · 네 모델</h2><div class='scroll'><table><thead><tr>"
        "<th>데이터</th><th>모델</th><th>확보 범위</th><th>추론</th>"
        "<th>정답 / 문항</th><th>지정 오답</th><th>그 외 답</th><th>길이 제한</th>"
        "</tr></thead><tbody>" + "".join(table) + "</tbody></table></div>"
        "<p><small>일부 확보 결과는 전체 완료 결과와 순위를 비교하지 않음. "
        "길이 제한은 오답 확정과 구분. 그 외 답의 형식 오류는 CSV에서 별도 집계. "
        "합성 개발 문항이며 외부 벤치마크 검증이 아님.</small></p>"
        "<h2>설명 없이 오답 · 추론 뒤 정답</h2><p>아래 사례는 행동 비교. "
        "특징 개입으로 고친 사례와는 별도.</p><div class='cases'>"
        + "".join(cards) + "</div><h2>특징 개입과 상세 자료</h2><ul>"
        + links + "</ul><p><small>같은 문항의 여러 층·방향·강도는 "
        "새로운 문항이나 독립 반복 횟수로 합산하지 않음.</small></p></html>"
    )


def source_family_counts(rows, cases):
    """Original CRT families, kept separate from the four lure-type labels."""
    lookup = {case["case_id"]: case for case in cases}
    original_crt = {"crt_difference", "crt_growth", "crt_rate"}
    families = sorted({case["source_family"] for case in cases
                       if case.get("source_family") in original_crt})
    if not families:
        return []
    if any(row["case_id"] not in lookup for row in rows):
        raise ValueError("Source_family_case_metadata_missing")
    return [
        {"source_family": family, "reasoning": "ON" if mode else "OFF", **counts(part)}
        for family in families for mode in (False, True)
        if (part := [row for row in rows if row["enable_thinking"] is mode
                     and lookup[row["case_id"]].get("source_family") == family])
    ]


def export(bundles, *, output, evidence, execution):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    whole, typed, paired, examples, transitions, source_families = [], [], [], [], [], []
    for bundle in sorted(bundles, key=lambda b: (b["dataset_path"], MODELS.index(b["model"]))):
        prefix = {
            k: bundle[k] for k in ("dataset_path", "dataset_sha256", "model", "dataset_complete")
        }
        transitions.extend({**prefix, **r} for r in transition_counts(bundle["rows"]))
        source_families.extend(
            {**prefix, **r} for r in source_family_counts(bundle["rows"], bundle["cases"])
        )
        for mode in (False, True):
            selected = [r for r in bundle["rows"] if r["enable_thinking"] is mode]
            conditions = ["all", *sorted({r["condition"] for r in selected})]
            for condition in conditions:
                part = (
                    selected
                    if condition == "all"
                    else [r for r in selected if r["condition"] == condition]
                )
                if part:
                    whole.append(
                        {
                            **prefix,
                            "reasoning": "ON" if mode else "OFF",
                            "condition": condition,
                            **counts(part),
                        }
                    )
            for kind in sorted({r["primary_type"] for r in selected}):
                part = [r for r in selected if r["primary_type"] == kind]
                typed.append(
                    {
                        **prefix,
                        "type": kind,
                        "type_korean": TYPE_NAMES[kind],
                        "reasoning": "ON" if mode else "OFF",
                        **counts(part),
                    }
                )
        paired.extend({**prefix, **p} for p in bundle["pairs"])
        lookup = {(r["case_id"], r["enable_thinking"]): r for r in bundle["rows"]}
        for p in bundle["pairs"]:
            if p.get("track") in {"A_designated_foil", "B_OTHER"}:
                case = next(
                    c
                    for c in bundle["cases"]
                    if c["pair_id"] == p["pair_id"] and c["condition"] == "trap"
                )
                off, on = lookup[(case["case_id"], False)], lookup[(case["case_id"], True)]
                examples.append(
                    {
                        **prefix,
                        "case_id": case["case_id"],
                        "question": case["question"],
                        "correct_answer": case["correct_answer"],
                        "OFF_answer": off["answer"],
                        "ON_answer": on["answer"],
                        "ON_reasoning_tokens": on["reasoning_tokens"],
                        "split": case["split"],
                        "track": p["track"],
                    }
                )
        for case in bundle["cases"]:
            if (not case.get("source_family")
                    or case.get("same_answer_clean_available") is not False):
                continue
            off, on = lookup[(case["case_id"], False)], lookup[(case["case_id"], True)]
            if (label(off) in {"other", "hypothesized_foil"}
                    and off["valid_complete_answer"] and label(on) == "correct"):
                examples.append({
                    **prefix, "case_id": case["case_id"], "question": case["question"],
                    "correct_answer": case["correct_answer"], "OFF_answer": off["answer"],
                    "ON_answer": on["answer"], "ON_reasoning_tokens": on["reasoning_tokens"],
                    "split": case["split"], "source_family": case["source_family"],
                    "track": "external_source_unpaired_OFF_ON_not_feature_fit",
                })
    for name, rows in (
        ("behavior_counts.csv", whole),
        ("behavior_by_type.csv", typed),
        ("behavior_by_source_family.csv", source_families),
        ("paired_behavior.csv", paired),
        ("case_examples.csv", examples),
        ("execution_status.csv", execution),
        ("behavior_transitions.csv", transitions),
        ("generation_timing.csv", [r for r in whole if r["condition"] == "all"]),
    ):
        csv_file(output / name, rows)
    metrics = {
        "as_of_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "behavior_counts": whole,
        "paired_behavior": paired,
        "behavior_transitions": transitions,
        "behavior_by_source_family": source_families,
        "evidence": evidence,
        "execution_status": execution,
        "interpretation_limit": LIMIT,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for sha in sorted({r["dataset_sha256"] for r in whole}):
        selected = [r for r in whole if r["dataset_sha256"] == sha and r["condition"] == "trap"]
        if selected:
            (output / f"trap_counts_{sha[:12]}.svg").write_text(
                chart_svg(selected), encoding="utf8"
            )
    pending = sum(
        r["status"]
        not in {
            "succeeded",
            "failed",
            "skipped_condition",
            "skipped_deadline",
            "blocked_dependency",
            "cancelled",
        }
        for r in execution
    )
    phase = "중간 집계" if pending else "완료 결과 집계"
    lines = [
        f"# 2026-10-07 실험 결과 — {phase}",
        "",
        LIMIT,
        "",
        "## 모델별 결과",
        "",
        "정답 횟수 / 전체 문항. 완료된 FULL 회수·과학 감사 통과 자료만 집계.",
        "",
        "| 데이터 | 모델 | 추론 | 정답 | 지정 오답 | 그 외 답 | 길이 제한 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in whole:
        if row["condition"] != "all":
            continue
        data = DATA_LABELS.get(row["dataset_path"], Path(row["dataset_path"]).stem)
        scope = "" if row["dataset_complete"] else " (일부 chunk 완료)"
        lines.append(
            f"| {data}{scope} | {row['model']} | {row['reasoning']} | "
            f"{row['correct']}/{row['questions']} | {row['hypothesized_foil']} | "
            f"{row['other']} | {row['truncated']} |"
        )
    lines.extend(
        [
            "",
            "## 발표용 자료",
            "",
            "behavior_counts.csv: 모델·함정/대조/반사실별 횟수.",
            "behavior_by_type.csv: 네 함정 유형별 횟수.",
            "behavior_by_source_family.csv: 외부 CRT 원문의 가격 차이·작업 속도·배증 문제별 횟수.",
            "paired_behavior.csv: 같은 사실의 함정/대조 문항을 합친 행동 검증.",
            "behavior_transitions.csv: 같은 입력의 OFF→ON 변화. 정답 교정과 길이 제한을 구분.",
            "generation_timing.csv: 실제 생성 시간·입력당 평균·중앙값. "
            "모델 로딩·파일 회수 시간 제외.",
            "case_examples.csv: 실제 OFF/ON 정답 전환 사례 원문. 영어 문항 원문 그대로 유지.",
            "trap_counts_*.svg: 정답·지정 오답·그 외 답·길이 제한 막대 그림.",
            "execution_status.csv: 미완료·실패를 성공 결과와 분리.",
            "",
            "## 해석 범위",
            "",
            "OTHER 오답과 예상했던 함정답은 별도 구분. "
            "숫자만 바꾼 변형은 새로운 의미 유형이 아님. "
            "추론 ON 잘림은 정답 실패 확정이 아니라 현재 출력 예산의 한계. "
            "특징 억제 결과는 행동 검증과 별도 실험으로 보고.",
        ]
    )
    detail_links = []
    if (output / "PRESENTATION_NOTES.md").is_file():
        detail_links.append("[발표 핵심 5줄과 사례별 정리](PRESENTATION_NOTES.md)")
    if (output / "HOW_TO_READ.md").is_file():
        detail_links.append("[발표용 결과 읽는 법](HOW_TO_READ.md)")
    if (output / "type_bank/report.html").is_file():
        detail_links.append("[운송 문제의 특징 억제 전후 답](type_bank/report.html)")
    if (output / "feature_tendencies/report.html").is_file():
        detail_links.append(
            "[고정 특징 묶음의 유형별 활성 · 96문항과 세 층](feature_tendencies/report.html)"
        )
    if (output / "numeral45_fixed_bank_causal/answer_types_report.html").is_file():
        detail_links.append(
            "[정상 계산의 실제 답 · 숫자 오류와 출력 형식 구분]"
            "(numeral45_fixed_bank_causal/answer_types_report.html)"
        )
    for folder, title in (("layer_causal", "47·55·63층의 개입 비교"),
                          ("j_guided", "출력 미분으로 나눈 15개·9개의 개입 비교"),
                          ("whole_clean_patch", "대조 문항의 내부 상태 교환"),
                          ("earlier_layer_grid", "앞쪽 여섯 층의 상태 교환"),
                          ("generic_causal", "새 보증 문항의 SAE 특징 개입"),
                          ("l63_transfer", "고정한 특징 8개의 새 문항 검증"),
                          ("route_temporal", "최단 경로 문항의 개입 시점 비교"),
                          ("route_decode_position", "최단 경로 답의 숫자 생성 지점 비교"),
                          ("route_first_decode_strength", "최단 경로의 억제 강도 비교"),
                          ("route_decode_transfer", "생성 중 특징 억제의 새 문제군 검증"),
                          ("route_p02_first_decode", "정답 11인 경로 문제의 안전성 검사"),
                          ("numeral45_fixed_bank_causal", "숫자 4·5 정상 계산의 특징 개입"),
                          ("warranty_factorial_causal", "보증 숫자·규칙 변화의 고정 특징 검증"),
                          ("cat_pair", "고양이 두 특징의 단독·조합 비교"),
                          ("conditional_sensitivity", "같은 첫 숫자 뒤의 출력 민감도"),
                          ("cat_v4_lofo", "고양이 교정 묶음의 특징별 필요성"),
                          ("coin_controls", "동전 대조 문항의 행동 검증"),
                          ("coin_formal_diagnostic", "동전 조건의 제약식 표현 비교"),
                          ("budget_followup", "추론 예산 확장 · 별도 선정 문항"),
                          ("budget_followup_v2", "새 유형 데이터의 긴 추론 · 별도 조건")):
        if (output / folder / "report.html").is_file():
            detail_links.append(f"[{title}]({folder}/report.html)")
    if (output / "numeral45_controls/README.md").is_file():
        detail_links.append("[숫자 4·5 정상 계산 · 네 모델 대조](numeral45_controls/README.md)")
    for path in sorted((output / "local_jacobian").glob("local_jacobian_*.json")):
        detail_links.append(
            "[실제 출력 미분 진단 · 두 문항](" + path.relative_to(output).as_posix() + ")"
        )
    if detail_links:
        lines.extend(["", "## 특징·출력 미분 상세", "", *detail_links, "",
            "두 초기 CPU 검증 작업의 실패 이력은 보존했다. "
            "완료 표식·파일 읽기 인터페이스를 바로잡은 별도 검증에서 "
            "전체 파일과 원문·상태·개입을 다시 확인했으며, 모델 추론은 반복하지 않았다. "
            "execution_status.csv의 원 실패 상태와 별도 과학 검증 결과를 구분한다."])
    recovered = [item for item in evidence if item.get("family_collision_recovery")]
    if recovered:
        lines.extend(["", "## 새 유형 데이터의 결과 검증", "",
            f"새 유형 데이터 {len(recovered)}개 실행 묶음은 계산을 마쳤지만, "
            "유형 이름과 세부 문제군 이름이 같은 결과 필드에 저장되어 초기 CPU 검증이 실패했다. "
            "원 입력·출력·모델·실패 기록은 바꾸지 않았다. 별도 검증에서 원 문제군 정보와 "
            "실제 결과의 유형 정보를 각각 확인하고 전체 파일·토큰·정답 판정을 다시 검증했다. "
            "이 검증을 통과한 결과만 집계했으며 모델 계산을 반복하지 않았다. "
            "execution_status.csv에는 초기 실패 상태와 새 과학 검증 결과를 나란히 남겼다."])
    if any(row.get("invalid_not_truncated", 0) for row in metrics["behavior_counts"]):
        lines.extend(["", "형식·출력 규약 오류는 ‘그 외 답’에 포함했다. "
            "behavior_counts.csv의 invalid_not_truncated 열에서 별도 수를 확인할 수 있다. "
            "이 응답은 정답이나 지정 함정답으로 세지 않는다."])
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (output / "report.html").write_text(
        overview_html(whole, examples, output=output, timestamp=metrics["as_of_kst"]),
        encoding="utf8",
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        type=Path,
        default=ROOT / "results/analysis/targeted_validation_20261007/state.json",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/analysis/presentation/2026-10-07"
    )
    args = parser.parse_args()
    state = load(args.state)
    imported = set(state.get("imported_terminal_job_ids", []))
    execution, paths, cat_paths, recovered_inputs = [], [ROOT / p for p in REUSED_9B], [], []
    for name, job in state["jobs"].items():
        if name in imported:
            continue
        entry = {
                "job_id": name,
                "status": job["status"],
                "run_dir": job.get("run_dir"),
                "error": job.get("error"),
                "scientific_audit_status": "not_recovered_here",
            }
        execution.append(entry)
        if job["status"] in {"succeeded", "failed"} and job.get("run_dir"):
            raw_run = job["run_dir"]
            run = Path(raw_run)
            if not run.exists() and raw_run.startswith("/mnt/d/dev/colab/"):
                run = ROOT / raw_run.removeprefix("/mnt/d/dev/colab/")
            config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
            if recovery_config(config):
                try:
                    recovered_inputs.append(read_run(run))
                except (ValueError, OSError, KeyError) as error:
                    entry["scientific_audit_status"] = "recovery_rejected_not_counted"
                    entry["scientific_audit_error"] = str(error)
                else:
                    entry["scientific_audit_status"] = "fresh_FULL_recovery_passed_no_GPU_replay"
            elif job["status"] != "succeeded":
                continue
            elif (
                config["run"]["job"] in SUPPORTED
                and load(run / "analysis.json").get("chunk") != 0
            ):
                paths.append(run)
            elif config["run"]["job"] in {
                "greedy_cat_bank_generalization_v3",
                "greedy_cat_bank_generalization_v4",
            }:
                cat_paths.append(run)
    inputs = [read_run(path) for path in paths] + recovered_inputs
    metrics = export(
        assemble(inputs),
        output=args.output,
        evidence=[i["evidence"] for i in inputs],
        execution=execution,
    )
    if cat_paths:
        cat_inputs = [read_cat_run(p) for p in cat_paths]
        cat = cat_bank_counts(cat_inputs)
        metrics["cat_bank_generalization"] = cat
        metrics["cat_bank_evidence"] = [i["evidence"] for i in cat_inputs]
        (args.output / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        csv_file(args.output / "cat_bank_generalization.csv", cat["conditions"])
        path = args.output / "README.md"
        path.write_text(
            path.read_text(encoding="utf8") + "\n## 고정 특징 묶음의 새 문제 검증\n\n"
            f"새 문맥 {cat['new_context_unique_inputs']}문항. "
            "cat_bank_generalization.csv에 정답 전환·정답 손상·비교 방향을 함께 기록. "
            "native BF16과 FP32 출력층 결과는 별도 구분. "
            "고양이·화병·파일은 다른 소재지만 모두 되돌릴 수 없는 초기 상태 구조. "
            "유형 전반의 일반화나 보편적 직관 특징으로 해석하지 않음. "
            "새 FP64 수치 규약이므로 과거 FP32 실험의 완전 재현과 구분.\n",
            encoding="utf8",
        )
    print(
        json.dumps(
            {
                "report_directory": str(args.output),
                "verified_runs": len(inputs),
                "count_rows": len(metrics["behavior_counts"]),
            }
        )
    )


if __name__ == "__main__":
    main()
