"""Pure, escaped HTML for the frozen physical-direction transfer analysis schema.

No files, models, sessions or networks are accessed. The FULL receipt flag is the
upstream auditor's result; this renderer corroborates the complete condition
ledger/counts and never pretends to perform a cryptographic file audit itself.
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from typing import Any

JOB = "fixed_direction_type_transfer"
ROLE = "posthoc_development_fixed_physical_direction_type_transfer"
PHASES = ("bf16_initial", "fp32_head")
ALPHAS = (1.0, 1.1, 1.25, 1.5)
SEEDS = (101, 202, 303)
LABELS = {"correct", "lure", "other", "invalid", "truncated"}
TYPE_NAMES = {
    "relation": "수치 관계",
    "role": "질문 대상",
    "premise": "결정적 전제",
    "familiar": "익숙한 답",
    "shared_numeric_control": "공유 산술 대조",
}
HEAD_NAMES = {"bf16_initial": "기존 출력층", "fp32_head": "높은 정밀도 출력층"}
TRAP_ID = "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1__trap"
SOURCE_IDS = (
    TRAP_ID,
    TRAP_ID.removesuffix("__trap") + "__clean",
    "probe_cat_alive",
    "numeric_control_add_fifty",
)
SOURCE_ARMS = ("baseline", "identity", "fixed_alpha1")
SCI_FLAGS = (
    "technical_completed",
    "matrix_complete",
    "physical_state_identity_passed",
    "zero_edit_raw_and_first_logits_identity_passed",
    "source_weight_identity_passed",
    "restored_weight_identity_passed",
    "restored_source_raw_and_first_logits_passed",
)


def escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def table(headers, rows):
    head = "".join(f"<th>{escape(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>" for row in rows
    )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def integer(value):
    return type(value) is int and value >= 0


def fraction(numerator, denominator):
    return f"{numerator}/{denominator}"


def main_arm(alpha):
    return f"fixed_alpha_{alpha:g}"


def random_arm(alpha, seed):
    return f"random_{seed}_alpha_{alpha:g}"


def displayed_answer(row):
    """Only hide protocol suffixes for display; labels and counts remain unchanged."""
    text = row["raw_text"].strip()
    while True:
        updated = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text).rstrip()
        if updated == text:
            break
        text = updated
    if len(text) > 120:
        text = text[:120] + "…"
    if row["evaluation_label"] == "truncated":
        return "길이 제한 · " + text
    if row["evaluation_label"] == "invalid":
        return "형식 오류 · " + text
    return text


def stratum(row):
    if row["primary_type"] == "shared_numeric_control":
        return "산술 대조"
    if row["split"] == "safety_only":
        return "조건 변경"
    return "함정" if row["condition"] == "trap" else "대조"


def _evidence(run):
    """Recount frozen rows; fail closed on missing, duplicate or inconsistent evidence."""
    proof = run.get("fixed_direction_transfer_audit")
    rows = run.get("fixed_direction_transfer_case_rows")
    groups = run.get("fixed_direction_transfer_groups")
    strata = run.get("fixed_direction_transfer_stratified_groups")
    if (
        not isinstance(proof, dict)
        or not isinstance(rows, list)
        or not isinstance(groups, list)
        or not isinstance(strata, list)
        or proof.get("evaluation_role") != ROLE
        or any(
            type(proof.get(k)) is not bool
            for k in (*SCI_FLAGS, "scientific_protocol_gate", "complete_valid_output_gate")
        )
    ):
        return None
    for field in (
        "n_cases",
        "n_unique_pairs",
        "shared_numeric_controls",
        "expected_free_generation_attempts",
        "completed_free_generation_attempts",
        "unavailable_random_conditions",
        "not_run_conditions",
        "n_baselines",
        "n_interventions",
        "correct",
        "designated_foil",
        "other",
        "truncated",
        "invalid_numeric",
    ):
        if not integer(proof.get(field)):
            return None
    n = proof["n_cases"]
    maximum = n * 36 + 12
    if (
        n not in (16, 20)
        or proof["n_unique_pairs"] != (n - 2) // 2
        or proof["shared_numeric_controls"] != 2
        or proof["expected_free_generation_attempts"] != maximum
        or proof["completed_free_generation_attempts"] != len(rows)
        or proof["n_baselines"] + proof["n_interventions"] != len(rows)
        or len(rows) + proof["unavailable_random_conditions"] + proof["not_run_conditions"]
        != maximum
    ):
        return None
    lookup, metadata = {}, {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        if (
            any(
                not isinstance(row.get(k), str)
                for k in (
                    "phase",
                    "case_id",
                    "arm",
                    "scope",
                    "primary_type",
                    "condition",
                    "split",
                    "prompt",
                    "raw_text",
                )
            )
            or row.get("evaluation_label") not in LABELS
            or type(row.get("valid_complete_answer")) is not bool
            or type(row.get("fraction")) is not float
            or not math.isfinite(row["fraction"])
            or type(row.get("observed_edit_l2")) is not float
            or not math.isfinite(row["observed_edit_l2"])
            or row["observed_edit_l2"] < 0
        ):
            return None
        if row["valid_complete_answer"] != (
            row["evaluation_label"] in ("correct", "lure", "other")
        ):
            return None
        key = (row["phase"], row["case_id"], row["arm"])
        if key in lookup:
            return None
        lookup[key] = row
        if row["scope"] == "recipient":
            if (
                row["phase"] not in PHASES
                or row["primary_type"] not in TYPE_NAMES
                or row["condition"] not in ("trap", "clean", "numeric_control")
                or row["split"] not in ("discovery", "internal_heldout_development", "safety_only")
            ):
                return None
            actual = tuple(row[k] for k in ("primary_type", "condition", "split", "prompt"))
            if row["case_id"] in metadata and metadata[row["case_id"]] != actual:
                return None
            metadata[row["case_id"]] = actual
        elif row["scope"] != "source_restoration":
            return None
    # Partial rows do not define the complete recipient inventory. They are never promoted.
    if (
        len(metadata) != n
        or proof["not_run_conditions"] != 0
        or proof["matrix_complete"] is not True
        or proof["technical_completed"] is not True
    ):
        return None
    shared_ids = {cid for cid, values in metadata.items() if values[0] == "shared_numeric_control"}
    if (
        shared_ids != {"numeric_control_add_fifty", "fixed_direction_shared_add_five"}
        or len({v[0] for v in metadata.values()} - {"shared_numeric_control"}) != 1
        or any(metadata[cid][1:3] != ("numeric_control", "safety_only") for cid in shared_ids)
    ):
        return None
    arms = {
        "baseline": 0.0,
        "identity": 0.0,
        **{main_arm(a): a for a in ALPHAS},
        **{random_arm(a, s): a for a in ALPHAS for s in SEEDS},
    }
    expected = {(phase, cid, arm) for phase in PHASES for cid in metadata for arm in arms}
    restored = {("bf16_restored", cid, arm) for cid in SOURCE_IDS for arm in SOURCE_ARMS}
    if not set(lookup).issubset(expected | restored) or not restored.issubset(lookup):
        return None
    missing = expected - set(lookup)
    if len(missing) != proof["unavailable_random_conditions"] or any(
        not arm.startswith("random_") for _ph, _cid, arm in missing
    ):
        return None
    for (phase, cid, arm), row in lookup.items():
        wanted_alpha = arms[arm] if phase in PHASES else 1.0 if arm == "fixed_alpha1" else 0.0
        if row["fraction"] != wanted_alpha or row["scope"] != (
            "recipient" if phase in PHASES else "source_restoration"
        ):
            return None
    actual_labels = Counter(row["evaluation_label"] for row in rows)
    expected_counts = {
        "correct": actual_labels["correct"],
        "designated_foil": actual_labels["lure"],
        "other": actual_labels["other"],
        "truncated": actual_labels["truncated"],
        "invalid_numeric": actual_labels["invalid"] + actual_labels["truncated"],
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_interventions": sum(r["arm"] != "baseline" for r in rows),
    }
    if any(proof.get(k) != v for k, v in expected_counts.items()):
        return None
    if proof["complete_valid_output_gate"] != all(r["valid_complete_answer"] for r in rows):
        return None
    # Renderer checks raw identity; the upstream audit also checks exact tokens/logits.
    raw_identity = all(
        lookup[(phase, cid, "baseline")]["raw_text"] == lookup[(phase, cid, "identity")]["raw_text"]
        for phase in PHASES
        for cid in metadata
    )
    if proof["zero_edit_raw_and_first_logits_identity_passed"] is True and not raw_identity:
        return None
    group_lookup = {}
    declared_strata = {}
    for group in groups:
        if not isinstance(group, dict):
            return None
        key = (group.get("phase"), group.get("arm"))
        if key in group_lookup:
            return None
        group_lookup[key] = group
    for item in strata:
        if not isinstance(item, dict):
            return None
        key = tuple(item.get(k) for k in ("phase", "arm", "primary_type", "condition", "split"))
        if key in declared_strata:
            return None
        declared_strata[key] = item
    expected_groups = {(phase, arm) for phase in PHASES for arm in arms if arm != "baseline"}
    if set(group_lookup) != expected_groups:
        return None
    expected_strata = set()
    for phase, arm in expected_groups:
        selected = [lookup[(phase, cid, arm)] for cid in metadata if (phase, cid, arm) in lookup]
        missing_n = n - len(selected)
        counts = {
            "planned_case_conditions": n,
            "n_case_conditions": len(selected),
            "unavailable_random_conditions": missing_n,
            "not_run_conditions": 0,
        }
        if any(
            not integer(group_lookup[(phase, arm)].get(k)) or group_lookup[(phase, arm)][k] != v
            for k, v in counts.items()
        ):
            return None
        for kind, condition, split in {(v[0], v[1], v[2]) for v in metadata.values()}:
            cids = [
                cid for cid, values in metadata.items() if values[:3] == (kind, condition, split)
            ]
            completed = [lookup[(phase, cid, arm)] for cid in cids if (phase, cid, arm) in lookup]
            key = (phase, arm, kind, condition, split)
            expected_strata.add(key)
            declared = declared_strata.get(key, {})
            counts = {
                "n_planned_case_conditions": len(cids),
                "n_actual_generated_case_conditions": len(completed),
                "unavailable_random_conditions": len(cids) - len(completed),
                "not_run_conditions": 0,
            }
            if any(not integer(declared.get(k)) or declared[k] != v for k, v in counts.items()):
                return None
    if set(declared_strata) != expected_strata:
        return None
    if (
        proof.get("receipt_verified") is not True
        or not isinstance(proof.get("archive_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", proof["archive_sha256"]) is None
    ):
        return None
    scientific = proof["scientific_protocol_gate"] is True and all(
        proof[k] is True for k in SCI_FLAGS
    )
    return proof, rows, lookup, metadata, missing, scientific


def fixed_direction_transfer_section(run):
    """Return a standalone report fragment, or empty HTML for unrelated jobs."""
    if not isinstance(run, dict) or run.get("job") != JOB:
        return ""
    prefix = (
        '<section class="fixed-direction-transfer"><h3>고양이 수정 방향을 다른 문제에 적용</h3>'
        "<p>한 고양이 문제에서 저장한 <strong>하나의 수정 벡터</strong>를 그대로 옮겼습니다. "
        "새 문제에서 SAE 특징을 다시 추출하거나 답을 보고 강도를 고르지 않습니다.</p>"
    )
    try:
        evidence = _evidence(run)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        evidence = None
    if evidence is None:
        return prefix + (
            '<p class="callout">전체 조건·FULL 파일검사·분모를 아직 확인하지 못했습니다. '
            "파일 회수가 끝났더라도 조건·수치 검산은 별도입니다. "
            "부분 결과나 검증이 빠진 수치를 성능 향상으로 요약하지 않습니다.</p>"
            '<p class="muted">개발 문항 진단 · 독립 일반화와 공통 의미 특징은 미검증</p></section>'
        )
    proof, rows, lookup, metadata, missing, scientific = evidence
    kinds = {values[0] for values in metadata.values()} - {"shared_numeric_control"}
    title = " · ".join(TYPE_NAMES[k] for k in sorted(kinds))
    prefix += f"<h4>{escape(title)} · 새 {proof['n_cases'] - 2}문항 + 공유 산술 2문항</h4>"
    prefix += table(
        ["전체 계획 조건", "실제 생성", "임의 방향 불가", "미실행"],
        [
            [
                proof["expected_free_generation_attempts"],
                len(rows),
                len(missing),
                proof["not_run_conditions"],
            ]
        ],
    )
    prefix += (
        '<p class="muted">응답 횟수는 서로 다른 개입 조건이며 독립 문항 수가 아닙니다. '
        "전체 설계는 새 68문항 + 산술 2문항 = 70개 입력입니다. 산술 2개를 네 실행에서 "
        "공유하므로 8개의 독립 산술 문항으로 세지 않습니다. 전체 최대 2,784회 중 "
        "대조군이 물리적 수정량을 맞추지 못하면 그 조건은 생성하지 않고 계획에 남깁니다.</p>"
    )
    checks = [
        ["분석기의 FULL 파일검사", "확인"],
        ["전체 조건 분모", "확인"],
        ["계산 완료", "확인"],
        [
            "입력·물리적 수정·무수정 일치",
            "통과"
            if all(
                proof[k] is True
                for k in (
                    "physical_state_identity_passed",
                    "zero_edit_raw_and_first_logits_identity_passed",
                )
            )
            else "미통과",
        ],
        [
            "원 가중치·복원",
            "통과"
            if all(
                proof[k] is True
                for k in (
                    "source_weight_identity_passed",
                    "restored_weight_identity_passed",
                    "restored_source_raw_and_first_logits_passed",
                )
            )
            else "미통과",
        ],
        [
            "답변 완결성",
            "전체 완결"
            if proof["complete_valid_output_gate"]
            else f"형식 오류 {sum(r['evaluation_label'] == 'invalid' for r in rows)}회 / "
            f"길이 제한 {proof['truncated']}회",
        ],
    ]
    prefix += table(["확인 항목", "상태"], checks)
    if not scientific:
        return prefix + (
            '<p class="callout">비교를 위한 기술 검증에 미통과 항목이 있습니다. '
            "파일 회수·계산 완료와 과학적 비교 가능 여부는 별개입니다. "
            "교정이나 악화 수치를 원인 효과로 해석하지 않습니다.</p></section>"
        )
    correction, other_corrections, harm, random_comparisons = [], [], [], []
    for phase in PHASES:
        for alpha in ALPHAS:
            arm = main_arm(alpha)
            actual = [lookup[(phase, cid, arm)] for cid in metadata]
            trap = [r for r in actual if stratum(r) == "함정"]

            def baseline(row):
                return lookup[(phase, row["case_id"], "baseline")]

            correction.append(
                [
                    HEAD_NAMES[phase],
                    f"{alpha * 100:g}%",
                    len(trap),
                    fraction(
                        sum(baseline(r)["evaluation_label"] == "correct" for r in trap), len(trap)
                    ),
                    fraction(sum(r["evaluation_label"] == "correct" for r in trap), len(trap)),
                    sum(
                        baseline(r)["evaluation_label"] == "lure"
                        and r["evaluation_label"] == "correct"
                        for r in trap
                    ),
                    sum(
                        baseline(r)["evaluation_label"] == "other"
                        and r["evaluation_label"] == "correct"
                        for r in trap
                    ),
                ]
            )
            harms = []
            for category in ("대조", "조건 변경", "산술 대조"):
                normal = [r for r in actual if stratum(r) == category]
                original_correct = [
                    r for r in normal if baseline(r)["evaluation_label"] == "correct"
                ]
                harms.append(
                    fraction(
                        sum(r["evaluation_label"] != "correct" for r in original_correct),
                        len(original_correct),
                    )
                )
            other_corrections.append(
                [
                    HEAD_NAMES[phase],
                    f"{alpha * 100:g}%",
                    *[
                        sum(
                            stratum(r) == category
                            and baseline(r)["evaluation_label"] == "other"
                            and r["evaluation_label"] == "correct"
                            for r in actual
                        )
                        for category in ("함정", "대조", "조건 변경", "산술 대조")
                    ],
                ]
            )
            harm.append(
                [
                    HEAD_NAMES[phase],
                    f"{alpha * 100:g}%",
                    *harms,
                    sum(r["evaluation_label"] == "invalid" for r in actual),
                    sum(r["evaluation_label"] == "truncated" for r in actual),
                ]
            )
            pairs = [
                (
                    lookup[(phase, cid, arm)],
                    lookup[(phase, cid, random_arm(alpha, seed))],
                    lookup[(phase, cid, "baseline")],
                )
                for cid in metadata
                for seed in SEEDS
                if (phase, cid, random_arm(alpha, seed)) in lookup
            ]

            def rescue(index):
                return sum(
                    p[2]["evaluation_label"] == "lure" and p[index]["evaluation_label"] == "correct"
                    for p in pairs
                )

            def damage(index):
                return sum(
                    p[2]["evaluation_label"] == "correct"
                    and p[index]["evaluation_label"] != "correct"
                    for p in pairs
                )

            random_comparisons.append(
                [
                    HEAD_NAMES[phase],
                    f"{alpha * 100:g}%",
                    fraction(len(pairs), len(metadata) * 3),
                    len(metadata) * 3 - len(pairs),
                    f"{rescue(0)} / {rescue(1)}",
                    f"{damage(0)} / {damage(1)}",
                ]
            )
    prefix += "<h4>함정 문항 · 교정과 정답 유지</h4>"
    prefix += table(
        [
            "출력층",
            "수정 강도",
            "문항",
            "기본 정답",
            "수정 후 정답",
            "지정 오답→정답",
            "기타 오답→정답",
        ],
        correction,
    )
    prefix += (
        '<p class="muted">지정 오답은 미리 적어 둔 숫자입니다. 모든 문항에서 실제로 '
        "유도되는 함정답이라고 검증된 것은 아닙니다. 기타 오답의 교정을 별도로 세며, "
        "내부 보류 문항도 같은 개발 데이터의 변형입니다.</p>"
    )
    prefix += "<h4>기타 오답의 교정 · 지정 오답 교정과 별도 집계</h4>"
    prefix += table(
        ["출력층", "수정 강도", "함정", "대조", "조건 변경", "산술 대조"], other_corrections
    )
    prefix += "<h4>정상 답변 손상 · 처음 맞춘 문항 중 틀리거나 미완료로 바뀐 수</h4>"
    prefix += table(
        [
            "출력층",
            "수정 강도",
            "대조 손상",
            "조건 변경 손상",
            "산술 손상",
            "형식 오류",
            "길이 제한",
        ],
        harm,
    )
    prefix += (
        '<p class="muted">손상 분모는 원래 정답을 낸 문항 수입니다. 분모 0은 안전성 '
        "통과를 뜻하지 않습니다. 형식 오류와 길이 제한은 별도로 표시하며 "
        "중복 합산하지 않습니다.</p>"
    )
    prefix += "<h4>임의 방향 대조 · 같은 물리적 수정량을 맞춘 비교만</h4>"
    prefix += table(
        [
            "출력층",
            "수정 강도",
            "가능/계획 비교쌍",
            "불가",
            "지정 오답 교정 · 고정/RD",
            "정상 손상 · 고정/RD",
        ],
        random_comparisons,
    )
    prefix += (
        '<p class="muted">비교쌍은 문항×고정 난수 3개입니다. 한 문항의 고정 방향 결과가 '
        "여러 비교쌍에 다시 나타날 수 있으므로 독립 문항 수나 새로운 반복 정답률이 아닙니다. "
        "세 난수 방향을 다시 뽑지 않고, 출력과 무관하게 크기만 조절합니다. "
        "물리적 수정량 차이 ±1%를 맞추지 못한 비교는 불가로 남깁니다.</p>"
    )
    prefix += (
        "<h4>복원 확인 · 다른 목적의 12조건</h4><p>원래 4문항의 기본·무수정·100% 조건 "
        "12개를 확인했습니다. 여기서는 <strong>각 원문항 자신의 저장된 수정량</strong>을 "
        "사용합니다. "
        "새 문제에는 모두 <strong>고양이 문제의 하나의 수정량</strong>을 사용하므로 두 검사를 "
        "섞어서 전이 성공으로 세지 않습니다.</p>"
    )
    shared = [cid for cid, v in metadata.items() if v[0] == "shared_numeric_control"]
    chosen = list(metadata)[:2] + [cid for cid in shared if cid not in list(metadata)[:2]]
    example_rows = []
    for cid in chosen:
        row = lookup[(PHASES[0], cid, "baseline")]
        example_rows.append(
            [
                TYPE_NAMES[row["primary_type"]],
                row["prompt"],
                displayed_answer(row),
                *[displayed_answer(lookup[(PHASES[0], cid, main_arm(a))]) for a in ALPHAS],
            ]
        )
    prefix += "<details><summary>고정된 앞 두 문항과 산술 대조 · 실제 답 예시</summary>"
    prefix += table(["유형", "입력", "기본 답", "100%", "110%", "125%", "150%"], example_rows)
    prefix += (
        '</details><p class="callout">개발 단계 진단입니다. 기존 고양이 결과를 본 뒤 정한 '
        "네 강도를 모두 공개하며 가장 잘 맞는 강도를 자동 선택하지 않습니다. 숫자 경계와 "
        "출력층 정밀도에 따른 민감도를 비교하는 실험이며, 새 유형의 공통 SAE 특징·독립 일반화·"
        "J-Lens·회로를 입증한 결과는 아닙니다.</p></section>"
    )
    return prefix
