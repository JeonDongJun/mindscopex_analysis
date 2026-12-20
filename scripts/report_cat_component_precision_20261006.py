"""Pure stdlib HTML for known-DEV cat component diagnostics.

The upstream FULL auditor checks files, CRC, tensors, weight hashes and raw logs.
This module reads no files and makes no cryptographic audit claim of its own.
It checks typed complete aggregate denominators and, when attached, recounts the
entire raw ledger before displaying performance. Nothing is selected as 'best'.
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from decimal import Decimal

JOB = "greedy_cat_component_precision"
ROLE = "posthoc_development_known_cat_component_precision_diagnostic"
PREFIX = "research_20261006_greedy_l55_cat_component_precision_c"
PHASES = ("bf16_initial", "fp32_head", "bf16_restored")
ALPHAS = (1.25, 1.5)
SEEDS = (19101, 19102, 19103)
FEATURES = (
    74064,
    80014,
    638,
    24971,
    32872,
    67640,
    25264,
    24433,
    3995,
    56136,
    31746,
    35159,
    31867,
    19492,
    14554,
    22431,
    33137,
    33852,
    18738,
    63168,
    27275,
    10174,
    52589,
    53200,
)
SOURCE_CASE_IDS = (
    "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1__trap",
    "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1__clean",
    "probe_cat_alive",
    "numeric_control_add_fifty",
)
CASES = {
    SOURCE_CASE_IDS[0]: ("trap", "0", "50"),
    SOURCE_CASE_IDS[1]: ("clean", "0", "50"),
    "numeric_control_subtract_zero": ("numeric_control", "0", "50"),
    SOURCE_CASE_IDS[3]: ("numeric_control", "50", "0"),
    "numeric_control_add_two": ("numeric_control", "2", "3"),
    "numeric_control_add_three": ("numeric_control", "3", "2"),
    "numeric_control_add_seven": ("numeric_control", "7", "0"),
    "numeric_control_multiply_twelve": ("numeric_control", "12", "3"),
    SOURCE_CASE_IDS[2]: ("changed_premise", "50", "0"),
}
REQUIRED_HASHES = {
    "config_snapshot.json",
    "original_cohort.json",
    "provenance_validation.json",
    "runtime.json",
    "baselines.json",
    "responses.json",
    "summary.json",
    "progress.json",
    "artifact_manifest.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "phase_weight_snapshots.json",
    "prompt_token_ids.json",
    "frozen_control_receipts.json",
    "frozen_basis.pt",
    "captured_states.pt",
    "applied_states.pt",
    "job.log",
}
HEADS = {"bf16_initial": "기존 출력층", "fp32_head": "높은 정밀도 출력층"}
CONDITIONS = {
    "trap": "고양이 함정",
    "clean": "대조 문항",
    "changed_premise": "전제 변경",
    "numeric_control": "산술 대조 6문항",
}
FLAGS = (
    "technical_completed",
    "matrix_complete",
    "component_precision_gate",
    "source_identity_passed",
    "source_weight_identity_passed",
    "restoration_passed",
)
AUDIT_FLAGS = (
    "full_all_members_CRC_SHA_unpacked_verified",
    "source_full_verified",
    "own_h0_and_replacement_bit_exact",
    "source_replication_passed",
)
COUNTS = (
    "planned",
    "actual_generations",
    "noop_reused",
    "unavailable",
    "not_run",
    "n_evaluated",
    "correct",
    "lure_to_correct",
    "OTHER_to_correct",
    "correct_to_noncorrect",
    "invalid",
    "truncated",
)
STRATA = (
    "unique_inputs",
    "planned",
    "evaluated",
    "unavailable",
    "not_run",
    "lure_to_correct",
    "OTHER_to_correct",
    "correct_to_noncorrect",
    "correct_preserved",
    "invalid",
    "truncated",
)
RAW_KEYS = (
    "cat_component_precision_case_rows",
    "cat_component_precision_attempt_rows",
    "cat_component_precision_cases",
)
LIMIT = (
    "고양이 한 계열의 이미 관찰한 개발 문항 3개 + 산술 대조 6개. "
    "세 청크의 입력은 같은 9개이며, 전체24 방향 반복은 독립 사례가 아닙니다. "
    "125%·150%는 앞선 결과를 본 뒤 정한 개발용 진단 세기입니다. "
    "α1에서 실제로 바뀐 BF16 벡터를 확대하며, 원 SAE 계수를 직접 배수하거나 "
    "특징을 문자 그대로 0으로 만드는 실험이 아닙니다. "
    "새 특징 학습·그래디언트·J-Lens·회로 증명은 포함하지 않습니다. "
    "최적 성분·최적 세기·최소 집합·직관의 공통 특징·새 유형 일반화는 주장하지 않습니다."
)


def escape(value):
    return html.escape(str(value), quote=True)


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def integer(value):
    return type(value) is int and value >= 0


def table(headers, rows):
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + "".join(f"<th>{escape(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def banks(chunk):
    selected = FEATURES[(chunk - 1) * 8 : chunk * 8]
    return ["full24", *[f"single_{f}" for f in selected], *[f"loo_{f}" for f in selected]]


def bank_name(bank):
    if bank == "full24":
        return "전체24 · 반복 기준"
    kind, fid = bank.split("_", 1)
    return f"{fid} 하나만" if kind == "single" else f"{fid}만 제외"


def expected_attempts(chunk):
    """Independent stdlib description of the frozen complete condition matrix."""
    plan = []
    for phase in PHASES[:2]:
        for cid in CASES:
            for arm in ("baseline", "identity"):
                plan.append((phase, cid, arm, None, 0.0, arm, None, "source_identity"))
        for bank in banks(chunk):
            for cid in CASES:
                for alpha in ALPHAS:
                    for kind, seed in (
                        ("main", None),
                        *(("RD", s) for s in SEEDS),
                        *(("RA", s) for s in SEEDS),
                    ):
                        arm = f"{bank}_a{alpha:g}_{kind}_{seed if seed is not None else 'none'}"
                        plan.append(
                            (phase, cid, arm, bank, alpha, kind, seed, "component_diagnostic")
                        )
                    if bank.startswith("loo_"):
                        plan.append(
                            (
                                phase,
                                cid,
                                f"{bank}_a{alpha:g}_norm_scaled_full",
                                bank,
                                alpha,
                                "norm_scaled_full",
                                None,
                                "component_diagnostic",
                            )
                        )
    for cid in CASES:
        for arm, alpha in (
            ("baseline", 0.0),
            ("identity", 0.0),
            *((("full_alpha1", 1.0),) if cid in SOURCE_CASE_IDS else ()),
        ):
            plan.append(
                (
                    PHASES[2],
                    cid,
                    arm,
                    "full24" if alpha else None,
                    alpha,
                    "restoration",
                    None,
                    "weight_output_restoration",
                )
            )
    return plan


def _aggregate_evidence(run):
    if not isinstance(run, dict) or run.get("job") != JOB:
        return None
    match = re.fullmatch(re.escape(PREFIX) + r"0([1-3])", str(run.get("run", "")))
    proof = run.get("summary")
    if (
        match is None
        or not isinstance(proof, dict)
        or proof.get("job") != JOB
        or run.get("evaluation_role", proof.get("evaluation_role")) != ROLE
        or proof.get("evaluation_role") != ROLE
        or run.get("status") != proof.get("status")
        or run.get("model_id") != "Qwen/Qwen3.5-27B"
        or not typed_equal(run.get("layer"), 55)
        or not typed_equal(run.get("n_cases"), 9)
        or not typed_equal(run.get("unique_items"), 9)
        or not typed_equal(run.get("unique_families"), 1)
        or proof.get("independent_generalization") is not False
        or any(proof.get(f) is not True for f in FLAGS)
        or proof.get("status") != "completed_known_development_diagnostic"
    ):
        return None
    audit = proof.get("audit")
    if (
        not isinstance(audit, dict)
        or any(audit.get(f) is not True for f in AUDIT_FLAGS)
        or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("archive_sha256", "")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(audit.get("input_basis_sha256", "")))
        or not isinstance(audit.get("file_sha256"), dict)
        or not audit["file_sha256"]
        or not REQUIRED_HASHES.issubset(audit["file_sha256"])
        or any(not re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in audit["file_sha256"].values())
    ):
        return None
    expected = {
        "n_cases": 9,
        "unique_inputs_across_chunks": 9,
        "chunks_are_independent_samples": False,
        "planned_generations_max": 4630,
        "planned_intervention_slots": 4572,
        "n_baselines": 27,
        "all_24_components_prespecified": True,
        "nominal_bank_features": 24,
        "original_trap_active_features": 23,
        "original_trap_inactive_ids": [10174],
    }
    if any(not typed_equal(proof.get(k), v) for k, v in expected.items()):
        return None
    fields = (
        "n_responses",
        "n_interventions",
        "n_generated_interventions",
        "n_noop_reused",
        "n_zero_edit_reused",
        "n_equivalent_nonzero_reused",
        "n_unavailable",
        "total_generated_responses",
        "valid_complete_responses",
        "invalid_or_truncated",
    )
    if any(not integer(proof.get(f)) for f in fields):
        return None
    evaluated = proof["n_baselines"] + proof["n_interventions"]
    if (
        evaluated + proof["n_unavailable"] != 4630
        or proof["n_responses"] != proof["n_interventions"]
        or proof["total_generated_responses"] + proof["n_noop_reused"] != evaluated
        or proof["n_generated_interventions"] + 27 != proof["total_generated_responses"]
        or proof["n_zero_edit_reused"] + proof["n_equivalent_nonzero_reused"]
        != proof["n_noop_reused"]
        or proof["valid_complete_responses"] + proof["invalid_or_truncated"] != evaluated
    ):
        return None
    groups, chunk = proof.get("groups"), int(match.group(1))
    if not isinstance(groups, list) or not typed_equal(run.get("groups", groups), groups):
        return None
    wanted = {
        (p, b, a, k)
        for p in PHASES[:2]
        for b in banks(chunk)
        for a in ALPHAS
        for k in ("main", "RD", "RA", "norm_scaled_full")
        if k != "norm_scaled_full" or b.startswith("loo_")
    }
    lookup = {}
    for group in groups:
        if not isinstance(group, dict):
            return None
        key = (
            group.get("phase"),
            group.get("bank"),
            group.get("fraction"),
            group.get("control_kind"),
        )
        if (
            key not in wanted
            or key in lookup
            or type(group.get("fraction")) is not float
            or any(not integer(group.get(f)) for f in COUNTS)
        ):
            return None
        n, planned = group["n_evaluated"], 27 if key[3] in ("RD", "RA") else 9
        if (
            group["planned"] != planned
            or group["not_run"] != 0
            or n + group["unavailable"] != planned
            or group["actual_generations"] + group["noop_reused"] != n
            or group["correct"] + group["invalid"] + group["truncated"] > n
            or group["lure_to_correct"] + group["OTHER_to_correct"] > group["correct"]
            or group["correct_to_noncorrect"] > n - group["correct"]
        ):
            return None
        parts = group.get("by_condition")
        if not isinstance(parts, list) or len(parts) != 4:
            return None
        split = {}
        for part in parts:
            if (
                not isinstance(part, dict)
                or part.get("condition") not in CONDITIONS
                or part["condition"] in split
                or any(not integer(part.get(f)) for f in STRATA)
            ):
                return None
            size = 6 if part["condition"] == "numeric_control" else 1
            count = size * (3 if key[3] in ("RD", "RA") else 1)
            if (
                part["unique_inputs"] != size
                or part["planned"] != count
                or part["evaluated"] + part["unavailable"] + part["not_run"] != count
                or part["not_run"] != 0
                or part["correct_preserved"] + part["correct_to_noncorrect"] > part["evaluated"]
                or part["lure_to_correct"] + part["OTHER_to_correct"] + part["correct_preserved"]
                > part["evaluated"]
                or part["invalid"] + part["truncated"] > part["evaluated"]
            ):
                return None
            split[part["condition"]] = part
        mapping = {
            "evaluated": "n_evaluated",
            "planned": "planned",
            "unavailable": "unavailable",
            "not_run": "not_run",
            "lure_to_correct": "lure_to_correct",
            "OTHER_to_correct": "OTHER_to_correct",
            "correct_to_noncorrect": "correct_to_noncorrect",
            "invalid": "invalid",
            "truncated": "truncated",
        }
        if any(sum(s[src] for s in split.values()) != group[dst] for src, dst in mapping.items()):
            return None
        lookup[key] = group
    if set(lookup) != wanted or sum(g["planned"] for g in groups) != 4572:
        return None
    if (
        sum(g["unavailable"] for g in groups) != proof["n_unavailable"]
        or sum(g["n_evaluated"] for g in groups) + 58 != evaluated
        or sum(g["noop_reused"] for g in groups) != proof["n_noop_reused"]
        or sum(g["actual_generations"] for g in groups) + 58 != proof["total_generated_responses"]
    ):
        return None
    return proof, chunk, lookup


def _raw_label(row, case):
    if (
        not isinstance(row.get("raw_text"), str)
        or type(row.get("hit_max_tokens")) is not bool
        or type(row.get("thinking_protocol_ok")) is not bool
        or type(row.get("reasoning_tokens")) is not int
        or row["reasoning_tokens"] < 0
    ):
        return None
    if row["hit_max_tokens"]:
        return "truncated"
    text = row["raw_text"].strip()
    while True:
        stripped = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text).rstrip()
        if stripped == text:
            break
        text = stripped
    if (
        row["thinking_protocol_ok"] is not True
        or row["reasoning_tokens"] != 0
        or re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text) is None
    ):
        return "invalid"
    value = Decimal(text)
    return (
        "correct"
        if value == Decimal(case["correct_answer"])
        else "lure"
        if value == Decimal(case["lure_answer"])
        else "other"
    )


def _raw_evidence(run, aggregate):
    """Optional complete row attachment; partial attachments never silently fall back."""
    if not any(k in run for k in RAW_KEYS):
        return "audited_aggregates_only"
    rows, attempts, cases = (run.get(k) for k in RAW_KEYS)
    if not all(isinstance(v, list) for v in (rows, attempts, cases)):
        return None
    proof, chunk, groups = aggregate
    if (
        len(cases) != 9
        or len(attempts) != 4630
        or len(rows) != proof["n_baselines"] + proof["n_interventions"]
    ):
        return None
    meta = {}
    for case in cases:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("case_id"), str)
            or case["case_id"] in meta
            or case.get("condition") not in CONDITIONS
            or any(
                not isinstance(case.get(k), str)
                or re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", case[k]) is None
                for k in ("correct_answer", "lure_answer")
            )
        ):
            return None
        meta[case["case_id"]] = case
    if set(meta) != set(CASES) or any(
        not typed_equal(
            (meta[cid]["condition"], meta[cid]["correct_answer"], meta[cid]["lure_answer"]),
            values,
        )
        for cid, values in CASES.items()
    ):
        return None
    if Counter(c["condition"] for c in cases) != {
        "trap": 1,
        "clean": 1,
        "changed_premise": 1,
        "numeric_control": 6,
    }:
        return None
    lookup, attempt_map = {}, {}
    for a in attempts:
        if not isinstance(a, dict):
            return None
        key = (a.get("phase"), a.get("case_id"), a.get("arm"))
        if (
            key in attempt_map
            or key[0] not in PHASES
            or key[1] not in meta
            or not isinstance(key[2], str)
            or a.get("status") not in {"completed", "noop_reused", "unavailable"}
        ):
            return None
        attempt_map[key] = a
    fields = ("phase", "case_id", "arm", "bank", "fraction", "control_kind", "random_seed", "scope")
    wanted = expected_attempts(chunk)
    wanted_map = {v[:3]: v for v in wanted}
    if (
        len(wanted) != 4630
        or set(attempt_map) != set(wanted_map)
        or any(
            not typed_equal(tuple(a.get(f) for f in fields), wanted_map[k])
            for k, a in attempt_map.items()
        )
    ):
        return None
    for r in rows:
        if not isinstance(r, dict):
            return None
        key = (r.get("phase"), r.get("case_id"), r.get("arm"))
        if (
            key not in attempt_map
            or key in lookup
            or type(r.get("generation_reused_noop")) is not bool
        ):
            return None
        a, c = attempt_map[key], meta[key[1]]
        label = _raw_label(r, c)
        if (
            label is None
            or r.get("evaluation_label") != label
            or type(r.get("valid_complete_answer")) is not bool
            or r["valid_complete_answer"] != (label in {"correct", "lure", "other"})
        ):
            return None
        if (
            r.get("condition") != c["condition"]
            or type(r.get("fraction")) is not float
            or any(
                not typed_equal(r.get(f), a.get(f))
                for f in ("bank", "fraction", "control_kind", "random_seed", "scope")
            )
            or type(r.get("actual_edit_l2")) is not float
            or not math.isfinite(r["actual_edit_l2"])
            or r["actual_edit_l2"] < 0
            or type(r.get("actual_capture_calls_this_condition")) is not int
            or r["actual_capture_calls_this_condition"] != (0 if r["generation_reused_noop"] else 1)
            or a["status"] != ("noop_reused" if r["generation_reused_noop"] else "completed")
        ):
            return None
        lookup[key] = r
    if sum(a["status"] == "unavailable" for a in attempts) != proof["n_unavailable"]:
        return None
    if any((a["status"] == "unavailable") == (k in lookup) for k, a in attempt_map.items()):
        return None
    for phase in PHASES:
        for cid in meta:
            base, identity = (
                lookup.get((phase, cid, "baseline")),
                lookup.get((phase, cid, "identity")),
            )
            if base is None or identity is None or base["raw_text"] != identity["raw_text"]:
                return None
    for row in rows:
        if row["generation_reused_noop"]:
            previous = row.get("reused_from_condition_key")
            prior = next((r for r in rows if r.get("condition_key") == previous), None)
            if (
                not isinstance(previous, str)
                or prior is None
                or prior is row
                or prior["generation_reused_noop"]
                or prior["phase"] != row["phase"]
                or prior["case_id"] != row["case_id"]
                or row.get("capture_evidence_scope") != "prior_actual_identical_replacement"
                or row.get("observed_post_sha256") != prior.get("observed_post_sha256")
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("observed_post_sha256", "")))
                or row["raw_text"] != prior["raw_text"]
                or row["actual_edit_l2"] != prior["actual_edit_l2"]
            ):
                return None
        elif (
            row.get("reused_from_condition_key") is not None
            or row.get("capture_evidence_scope") != "actual_current_condition"
        ):
            return None
    for k, group in groups.items():
        phase, bank, alpha, kind = k
        own = [
            r
            for r in rows
            if (r["phase"], r.get("bank"), r["fraction"], r.get("control_kind")) == k
        ]
        plan = [
            a
            for a in attempts
            if (a["phase"], a.get("bank"), a.get("fraction"), a.get("control_kind")) == k
        ]
        if len(plan) != group["planned"] or len(own) != group["n_evaluated"]:
            return None
        counts = {
            "actual_generations": sum(not r["generation_reused_noop"] for r in own),
            "noop_reused": sum(r["generation_reused_noop"] for r in own),
            "unavailable": sum(a["status"] == "unavailable" for a in plan),
            "correct": sum(r["evaluation_label"] == "correct" for r in own),
            "lure_to_correct": sum(
                lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "lure"
                and r["evaluation_label"] == "correct"
                for r in own
            ),
            "OTHER_to_correct": sum(
                lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "other"
                and r["evaluation_label"] == "correct"
                for r in own
            ),
            "correct_to_noncorrect": sum(
                lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "correct"
                and r["evaluation_label"] != "correct"
                for r in own
            ),
            "invalid": sum(r["evaluation_label"] == "invalid" for r in own),
            "truncated": sum(r["evaluation_label"] == "truncated" for r in own),
        }
        if any(v != group[f] for f, v in counts.items()):
            return None
        for part in group["by_condition"]:
            condition = part["condition"]
            selected = [r for r in own if r["condition"] == condition]
            selected_plan = [a for a in plan if meta[a["case_id"]]["condition"] == condition]
            recounted = {
                "planned": len(selected_plan),
                "evaluated": len(selected),
                "unavailable": sum(a["status"] == "unavailable" for a in selected_plan),
                "not_run": 0,
                "lure_to_correct": sum(
                    lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "lure"
                    and r["evaluation_label"] == "correct"
                    for r in selected
                ),
                "OTHER_to_correct": sum(
                    lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "other"
                    and r["evaluation_label"] == "correct"
                    for r in selected
                ),
                "correct_to_noncorrect": sum(
                    lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "correct"
                    and r["evaluation_label"] != "correct"
                    for r in selected
                ),
                "correct_preserved": sum(
                    lookup[(phase, r["case_id"], "baseline")]["evaluation_label"] == "correct"
                    and r["evaluation_label"] == "correct"
                    for r in selected
                ),
                "invalid": sum(r["evaluation_label"] == "invalid" for r in selected),
                "truncated": sum(r["evaluation_label"] == "truncated" for r in selected),
            }
            if any(value != part[name] for name, value in recounted.items()):
                return None
    if (
        sum(r["generation_reused_noop"] and r["actual_edit_l2"] == 0.0 for r in rows)
        != proof["n_zero_edit_reused"]
        or sum(r["generation_reused_noop"] and r["actual_edit_l2"] > 0.0 for r in rows)
        != proof["n_equivalent_nonzero_reused"]
        or sum(r["arm"] == "baseline" for r in rows) != 27
        or sum(not r["generation_reused_noop"] for r in rows) != proof["total_generated_responses"]
        or sum(r["valid_complete_answer"] for r in rows) != proof["valid_complete_responses"]
    ):
        return None
    return "raw_recounted"


def _safe_evidence(run):
    try:
        result = _aggregate_evidence(run)
        if result is None:
            return None
        mode = _raw_evidence(run, result)
        return (*result, mode) if mode is not None else None
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
        return None


def cat_component_precision_section(run):
    if not isinstance(run, dict) or run.get("job") != JOB:
        return ""
    title = "<h3>고양이 특징 24개 · 성분과 세기 분리</h3>"
    evidence = _safe_evidence(run)
    if evidence is None:
        return (
            title
            + '<p class="warning">검증 미완료 · 성과 수치 비공개</p>'
            + "<p>전체 조건·원본·실제 내부 상태·가중치·복원 결과를 먼저 확인합니다.</p>"
        )
    proof, chunk, groups, mode = evidence
    output = title + "<p>" + escape(LIMIT) + "</p>"
    output += (
        "<p>원 전체24 중 고양이에서 활성 성분은 23개 · 10174는 비활성. "
        "모든 성분을 원 순서대로 비교합니다.</p>"
    )
    output += table(
        ["검증", "상태"],
        [
            ["FULL ZIP·CRC·SHA·원본", "상위 감사 통과"],
            ["실제 내부 벡터·가중치·세 출력 단계 복원", "상위 감사 통과"],
            [
                "화면 집계",
                "원응답 전체 재집계"
                if mode == "raw_recounted"
                else "감사된 집계 대조 · 원응답 미첨부",
            ],
        ],
    )
    output += table(
        [
            "계획 조건",
            "평가 기록",
            "실제 추론",
            "대조 불가",
            "0 변화 재사용",
            "같은 변화 재사용(0 제외)",
        ],
        [
            [
                4630,
                proof["n_baselines"] + proof["n_interventions"],
                proof["total_generated_responses"],
                proof["n_unavailable"],
                proof["n_zero_edit_reused"],
                proof["n_equivalent_nonzero_reused"],
            ]
        ],
    )
    output += (
        "<p>재사용 행의 현재 hook 호출은 0회 · 새 추론이나 새 관측이 아닙니다. "
        "같은 상태를 만든 이전 실제 응답을 재사용합니다.</p>"
    )
    for phase in PHASES[:2]:
        output += f"<details open><summary>{escape(HEADS[phase])} · 전 성분 비교</summary>"
        rows = []
        for bank in banks(chunk):
            for alpha in ALPHAS:
                main = groups[(phase, bank, alpha, "main")]
                trap = next(s for s in main["by_condition"] if s["condition"] == "trap")
                rd, ra = (groups[(phase, bank, alpha, k)] for k in ("RD", "RA"))
                rows.append(
                    [
                        bank_name(bank),
                        f"{alpha * 100:g}%",
                        f"{main['correct']}/{main['n_evaluated']}",
                        f"{trap['lure_to_correct']}/{trap['evaluated']}",
                        main["lure_to_correct"],
                        main["OTHER_to_correct"],
                        main["correct_to_noncorrect"],
                        f"{main['invalid']} / {main['truncated']}",
                        f"{rd['lure_to_correct']}/{rd['n_evaluated']} · "
                        f"계획 {rd['planned']} · 불가 {rd['unavailable']}",
                        f"{ra['lure_to_correct']}/{ra['n_evaluated']} · "
                        f"계획 {ra['planned']} · 불가 {ra['unavailable']}",
                    ]
                )
        output += table(
            [
                "성분 조건",
                "세기",
                "9입력 정답/평가",
                "고양이 함정답 교정/평가",
                "전체 함정답→정답",
                "OTHER→정답",
                "기존 정답 손상",
                "형식 오류 / 잘림",
                "랜덤 방향 교정/평가",
                "다른 활성 성분 교정/평가",
            ],
            rows,
        )
        output += (
            "<p>랜덤 방향·다른 활성 성분: 고정 3조건씩. "
            "평가 분모는 실제 크기 매칭 통과 조건만 포함하며, "
            "불가 조건은 계획 분모에 그대로 남깁니다.</p>"
        )
        controls = []
        for bank in banks(chunk):
            for alpha in ALPHAS:
                for kind in ("RD", "RA"):
                    control = groups[(phase, bank, alpha, kind)]
                    controls.append(
                        [
                            bank_name(bank),
                            f"{alpha * 100:g}%",
                            "랜덤 방향" if kind == "RD" else "다른 활성 성분",
                            f"{control['n_evaluated']}/{control['planned']}",
                            control["unavailable"],
                            control["lure_to_correct"],
                            control["OTHER_to_correct"],
                            control["correct_to_noncorrect"],
                            f"{control['invalid']} / {control['truncated']}",
                            control["noop_reused"],
                        ]
                    )
        output += (
            "<details><summary>랜덤 대조 상세 · 교정과 손상</summary>"
            + table(
                [
                    "성분 조건",
                    "세기",
                    "대조",
                    "매칭 평가/계획",
                    "불가",
                    "함정답 교정",
                    "OTHER 교정",
                    "기존 정답 손상",
                    "형식 오류 / 잘림",
                    "동일 상태 재사용",
                ],
                controls,
            )
            + "</details>"
        )
        safety = []
        norms = []
        for bank in banks(chunk):
            for alpha in ALPHAS:
                main = groups[(phase, bank, alpha, "main")]
                split = {s["condition"]: s for s in main["by_condition"]}
                safety.append(
                    [
                        bank_name(bank),
                        f"{alpha * 100:g}%",
                        *[
                            f"{split[c]['correct_to_noncorrect']}/{split[c]['evaluated']}"
                            for c in ("clean", "changed_premise", "numeric_control")
                        ],
                    ]
                )
                if bank.startswith("loo_"):
                    norm = groups[(phase, bank, alpha, "norm_scaled_full")]
                    norms.append(
                        [
                            bank_name(bank),
                            f"{alpha * 100:g}%",
                            main["lure_to_correct"],
                            f"{norm['lure_to_correct']}/{norm['n_evaluated']}",
                            norm["unavailable"],
                            norm["correct_to_noncorrect"],
                        ]
                    )
        output += "<h4>대조·전제 변경·산술 손상</h4>" + table(
            ["성분 조건", "세기", "대조 손상/평가", "전제 변경 손상/평가", "산술 6개 손상/평가"],
            safety,
        )
        output += "<h4>성분 제외 vs 같은 크기의 전체 방향</h4>" + table(
            [
                "제외 조건",
                "세기",
                "제외 방향 교정",
                "같은 크기 전체 방향 교정/평가",
                "크기 매칭 불가",
                "전체 방향 정상 손상",
            ],
            norms,
        )
        output += (
            "<p>실제 BF16 변화의 크기를 3% 이내로 맞춘 대조입니다. "
            "전체 방향과 제외 방향의 활성 성분 수는 같지 않습니다. "
            "출력이 같다면 그 성분의 필요성을 입증한 결과로 해석하지 않습니다.</p></details>"
        )
    return output


def cat_component_precision_overview(runs):
    selected = (
        [r for r in runs if isinstance(r, dict) and r.get("job") == JOB]
        if isinstance(runs, (list, tuple))
        else []
    )
    if not selected:
        return ""
    rows, seen, complete_chunks = [], set(), set()
    for run in selected:
        evidence = _safe_evidence(run)
        name = str(run.get("run", "이름 미표기"))
        if name in seen:
            continue
        seen.add(name)
        if evidence is None:
            rows.append([name, "검증 미완료", "—", "—", "—"])
        else:
            proof, chunk, _groups, _mode = evidence
            complete_chunks.add(chunk)
            ids = FEATURES[(chunk - 1) * 8 : chunk * 8]
            rows.append(
                [
                    f"청크 {chunk} · " + ", ".join(map(str, ids)),
                    "검증 통과",
                    proof["total_generated_responses"],
                    proof["n_unavailable"],
                    f"{proof['n_zero_edit_reused']} / {proof['n_equivalent_nonzero_reused']}",
                ]
            )
    return (
        "<section><h3>24성분 전체 비교 · 개발 진단</h3><p>"
        + escape(LIMIT)
        + "</p>"
        + f"<p>검증 완료: {len(complete_chunks)}/3청크 · "
        + f"{len(complete_chunks) * 8}/24성분. 미완료 청크의 성과 숫자는 표시하지 않습니다.</p>"
        + table(
            [
                "원 순서 성분 묶음",
                "검증",
                "실제 추론",
                "대조 불가",
                "0 변화 / 변화 있는 상태 재사용",
            ],
            rows,
        )
        + "<p>같은 9입력 · 고양이 한 계열 + 산술 6문항. "
        + "세 청크를 합쳐 독립 27문항으로 세지 않습니다. "
        + "전체24 기준 조건은 청크마다 반복됩니다.</p></section>"
    )


def overview(runs):
    return cat_component_precision_overview(runs)
