"""Pure HTML for upstream FULL-verified structural screening analyses.

No files, tensors, network or model are accessed here. The upstream auditor
checks archive bytes and source fidelity; this module recounts the typed
analysis schema and never claims to reperform its cryptographic audit.
"""

from __future__ import annotations

import html
import re
from collections import Counter, defaultdict

JOB = "greedy_structural_numeric_screen_v2"
PREFIX = "research_20261006_greedy_9b_structural_numeric_screen_v2_c"
ROLE = "posthoc_development_structural_numeric_behavior_screen"
STATUS = "verified_complete_development_structural_screen"
TEMPLATES = (
    "equal_distance_speed",
    "unequal_volume_concentration",
    "unordered_representatives",
    "goal_object_transport",
    "goal_print_compatibility",
    "goal_caption_prerequisite",
    "role_directed_destination",
    "role_actor_interval",
    "role_versions",
    "familiar_bridge_capacity",
    "familiar_square_scope",
    "familiar_lockers",
)
HELDOUT = (
    "equal_distance_speed",
    "goal_print_compatibility",
    "role_versions",
    "familiar_lockers",
)
TYPES = {
    "relation": "수치 관계",
    "premise": "필수 조건",
    "role": "질문 대상",
    "familiar": "익숙한 답",
}
FAMILIES = {
    "equal_distance_speed": "왕복 평균 속도",
    "unequal_volume_concentration": "양이 다른 혼합물",
    "unordered_representatives": "순서 없는 대표 선발",
    "goal_object_transport": "차와 사람의 이동",
    "goal_print_compatibility": "용지 크기와 코팅 가능 여부",
    "goal_caption_prerequisite": "선행 작업이 필요한 출력",
    "role_directed_destination": "이동 방향과 도착 대상",
    "role_actor_interval": "누구의 활동 시간인가",
    "role_versions": "어느 버전의 수량인가",
    "familiar_bridge_capacity": "다리 이동 인원 제한",
    "familiar_square_scope": "요청한 크기의 정사각형",
    "familiar_lockers": "중간에 끝나는 사물함 조작",
}
LABELS = {
    "correct": "정답",
    "hypothesized_foil": "지정 오답",
    "other": "다른 오답",
    "invalid": "형식·프로토콜 오류",
    "truncated": "길이 제한",
}
SPLITS = {
    "discovery": "발견용",
    "internal_heldout_development": "문항군 전체 보류",
    "safety_only": "조건 변경",
}
SPLIT_RECIPE = {
    "unit": "whole_semantic_template_group_including_both_parameter_rows",
    "heldout_templates": list(HELDOUT),
    "counterfactual_split": "safety_only",
    "candidate_selection_split": "discovery",
    "internal_heldout_is_external_final_test": False,
    "parameter_variants_are_independent_families": False,
    "heldout_and_safety_feature_selection_allowed": False,
}
REQUIRED_HASHES = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "runtime.json",
    "model_proof.json",
    "baselines.json",
    "responses.json",
    "progress.json",
    "summary.json",
    "prompt_token_ids.json",
    "artifact_manifest.json",
)


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def require(value):
    if not value:
        raise ValueError("Incomplete_or_inconsistent_structural_screen_evidence")


def integer(value):
    return type(value) is int and value >= 0


def digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def family_metadata(template):
    index = TEMPLATES.index(template)
    kind = tuple(TYPES)[index // 3]
    split = "internal_heldout_development" if template in HELDOUT else "discovery"
    scope = "goal_affordance_numeric_adaptation" if kind == "premise" else "crt_numeric"
    return kind, split, scope


def expected_groups(templates):
    planned, families = Counter(), defaultdict(set)
    for template in templates:
        kind, split, scope = family_metadata(template)
        for own_split in (split, "safety_only"):
            for mode in (False, True):
                key = scope, kind, own_split, mode
                planned[key] += 4
                families[key].add(template)
    return planned, families


def validate_analysis(run):
    """Recount only a completed v2 FULL-auditor output, never partial results."""
    require(type(run) is dict)
    chunk = run.get("chunk")
    require(type(chunk) is int and chunk in (1, 2, 3))
    require(run.get("job") == JOB and run.get("status") == STATUS)
    require(run.get("evaluation_role") == ROLE and run.get("run_name") == PREFIX + f"{chunk:02}")
    require(
        all(
            digest(run.get(k)) for k in ("archive_sha256", "source_zip_sha256", "off_states_sha256")
        )
    )
    hashes = run.get("file_sha256")
    require(type(hashes) is dict and all(digest(hashes.get(k)) for k in REQUIRED_HASHES))
    for field in (
        "feature_selection_allowed",
        "causal_interpretation_allowed",
        "independent_final_test",
        "source_foils_validated_at_freeze",
        "feature_selection_performed",
    ):
        require(run.get(field) is False)
    proof = run.get("model_proof")
    require(type(proof) is dict and proof.get("weights_revision_established") is True)
    require(
        proof.get("source_package_verified") is True and proof.get("head_dtype") == "torch.bfloat16"
    )
    require(proof.get("model_training") is False and proof.get("all_parameters_frozen") is True)
    summary = run.get("summary")
    require(type(summary) is dict and typed_equal(summary, run.get("behavior_summary")))
    fixed = {
        "job": JOB,
        "evaluation_role": ROLE,
        "status": "completed_development_structural_screen",
        "n_cases": 32,
        "n_baselines": 64,
        "n_responses": 0,
        "planned_generations": 64,
        "total_generated_responses": 64,
        "all_conditions_complete": True,
        "candidate_selection_split": "discovery",
        "split_recipe": SPLIT_RECIPE,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
    }
    require(all(typed_equal(summary.get(k), v) for k, v in fixed.items()))
    templates = TEMPLATES[(chunk - 1) * 4 : chunk * 4]
    planned, families = expected_groups(templates)
    groups, pairs = summary.get("groups"), summary.get("paired_behavior")
    require(type(groups) is list and type(pairs) is list)
    require(typed_equal(run.get("groups"), groups))
    lookup = {}
    for group in groups:
        require(type(group) is dict and type(group.get("enable_thinking")) is bool)
        key = tuple(
            group.get(k) for k in ("source_scope", "primary_type", "split", "enable_thinking")
        )
        require(key in planned and key not in lookup)
        require(
            all(
                integer(group.get(k))
                for k in ("planned_responses", "n_responses", "n_semantic_groups")
            )
        )
        require(group["n_responses"] == group["planned_responses"] == planned[key])
        require(group["n_semantic_groups"] == len(families[key]))
        labels = group.get("labels")
        require(type(labels) is dict and set(labels) <= set(LABELS))
        require(all(integer(n) for n in labels.values()) and sum(labels.values()) == planned[key])
        lookup[key] = group
    require(set(lookup) == set(planned) and sum(g["n_responses"] for g in groups) == 64)
    expected_pairs = {
        f"structural_{template}_{index:02}": template for template in templates for index in (1, 2)
    }
    seen, paired_labels = set(), defaultdict(Counter)
    for pair in pairs:
        require(type(pair) is dict and pair.get("pair_id") in expected_pairs)
        pid = pair["pair_id"]
        require(pid not in seen)
        seen.add(pid)
        template = expected_pairs[pid]
        kind, split, scope = family_metadata(template)
        require(
            all(
                typed_equal(pair.get(k), v)
                for k, v in {
                    "semantic_group": template,
                    "primary_type": kind,
                    "split": split,
                    "source_scope": scope,
                }.items()
            )
        )
        labels = pair.get("labels")
        require(
            type(labels) is list and len(labels) == 4 and all(label in LABELS for label in labels)
        )
        strict = labels[:3] == ["hypothesized_foil", "correct", "correct"]
        relaxed = labels[:3] == ["other", "correct", "correct"]
        require(
            all(
                typed_equal(pair.get(k), v)
                for k, v in {
                    "strict_behavior_gate_matches": strict,
                    "OTHER_behavior_gate_matches": relaxed,
                    "qualified_development_pair": strict and split == "discovery",
                    "loose_OTHER_development_pair": relaxed and split == "discovery",
                }.items()
            )
        )
        paired_labels[scope, kind, split, False].update(labels[:2])
        paired_labels[scope, kind, split, True].update(labels[2:])
    require(seen == set(expected_pairs))
    for key, labels in paired_labels.items():
        require(lookup[key]["labels"] == dict(labels))
    truncated = sum(g["labels"].get("truncated", 0) for g in groups)
    invalid = truncated + sum(g["labels"].get("invalid", 0) for g in groups)
    strict = sum(p["qualified_development_pair"] for p in pairs)
    relaxed = sum(p["loose_OTHER_development_pair"] for p in pairs)
    require(
        all(
            typed_equal(summary.get(k), v)
            for k, v in {
                "truncated": truncated,
                "invalid_numeric": invalid,
                "qualified_development_pairs": strict,
                "loose_OTHER_development_pairs": relaxed,
            }.items()
        )
    )
    require(
        typed_equal(
            run.get("counts"),
            {
                "cases": 32,
                "semantic_groups": 4,
                "templates": 4,
                "baselines": 64,
                "generated_responses": 64,
                "interventions": 0,
                "truncated": truncated,
                "invalid_numeric": invalid,
            },
        )
    )
    require(
        typed_equal(
            run.get("signals"),
            {
                "behavior_discovery_qualified_pairs": strict,
                "behavior_discovery_loose_OTHER_pairs": relaxed,
                "reasoning_truncated_cases": sum(
                    g["labels"].get("truncated", 0) for g in groups if g["enable_thinking"]
                ),
                "feature_candidates": 0,
                "causal_rescues": 0,
            },
        )
    )
    return {
        "chunk": chunk,
        "templates": templates,
        "groups": groups,
        "pairs": pairs,
        "strict": strict,
        "OTHER": relaxed,
        "truncated": truncated,
        "invalid_numeric": invalid,
    }


def escape(value):
    return html.escape(str(value), quote=True)


def table(headers, rows):
    head = "".join(f"<th>{escape(v)}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return (
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def rendered_data(data):
    groups, pairs = data["groups"], data["pairs"]
    content = "<h3>네 유형 · 새 숫자 문항의 행동 확인</h3>"
    content += (
        "<p>같은 사실과 답을 묻는 함정·대조 문항, 답이 달라지는 조건 변경 문항을 구분했습니다. "
        "각 입력을 추론 OFF·ON으로 한 번씩 풉니다.</p>"
    )
    totals = []
    for kind, title in TYPES.items():
        own = [g for g in groups if g["primary_type"] == kind]
        if not own:
            continue
        row = [title]
        for mode in (False, True):
            selected = [g for g in own if g["enable_thinking"] is mode]
            total = sum(g["n_responses"] for g in selected)
            row.extend(
                [
                    f"{sum(g['labels'].get('correct', 0) for g in selected)}/{total}",
                    sum(g["labels"].get("hypothesized_foil", 0) for g in selected),
                    sum(g["labels"].get("truncated", 0) for g in selected),
                    sum(g["labels"].get("invalid", 0) for g in selected),
                ]
            )
        candidates = [p for p in pairs if p["primary_type"] == kind and p["split"] == "discovery"]
        strict = [p for p in candidates if p["qualified_development_pair"]]
        loose = [p for p in candidates if p["loose_OTHER_development_pair"]]
        row.extend(
            [
                f"{len(strict)}/{len(candidates)}",
                len({p["semantic_group"] for p in strict}),
                f"{len(loose)}/{len(candidates)}",
                len({p["semantic_group"] for p in loose}),
            ]
        )
        totals.append(row)
    content += table(
        [
            "유형",
            "OFF 정답",
            "OFF 지정 오답",
            "OFF 잘림",
            "OFF 형식 오류",
            "ON 정답",
            "ON 지정 오답",
            "ON 잘림",
            "ON 형식 오류",
            "지정 오답 발견 쌍",
            "지지 문항군",
            "OTHER 발견 쌍",
            "OTHER 지지 문항군",
        ],
        totals,
    )
    content += (
        '<p class="muted">정답 수에는 함정·대조·조건 변경 문항이 모두 포함됩니다. '
        "잘림과 형식 오류도 분모에서 빼지 않습니다.</p>"
    )
    scope_rows = []
    for scope in ("crt_numeric", "goal_affordance_numeric_adaptation"):
        own = [g for g in groups if g["source_scope"] == scope]
        if own:
            scope_rows.append(
                [
                    "숫자 추론·익숙한 문제 구조"
                    if scope == "crt_numeric"
                    else "세차장 동기와 연결된 필수 조건",
                    *[
                        f"{sum(g['labels'].get('correct', 0) for g in own
                               if g['enable_thinking'] is mode)}/"
                        f"{sum(g['n_responses'] for g in own if g['enable_thinking'] is mode)}"
                        for mode in (False, True)
                    ],
                ]
            )
    content += table(["출처 범위", "OFF 정답", "ON 정답"], scope_rows)
    content += table(
        ["문항군", "사용 범위", "함정 OFF", "대조 OFF", "함정 ON", "대조 ON"],
        [
            [FAMILIES[p["semantic_group"]], SPLITS[p["split"]], *[LABELS[x] for x in p["labels"]]]
            for p in pairs
        ],
    )
    content += (
        '<p class="callout">지정 오답 후보: 함정 OFF 지정 오답 · 대조 OFF 정답 · 함정 ON 정답. '
        "OTHER 후보는 지정 오답이 아닌 다른 오답으로, 별도 집계합니다. "
        "둘 다 행동 후보일 뿐, 특징 발견이나 개입 효과의 증거는 아닙니다.</p>"
        '<p class="muted">새 합성 개발 자료입니다. '
        "12개 문항 틀을 12개의 독립 사고 메커니즘이나 검증된 CRT 벤치마크로 보지 않습니다. "
        "숫자 변형 두 개는 같은 문항군으로 셉니다. "
        "네 문항군 전체를 내부 보류했지만 독립 최종 평가 자료는 아닙니다. "
        "특징 선택·정답 개선 인과 주장·최적 문항 선택은 수행하지 않았습니다.</p>"
    )
    return content


def structural_numeric_section(run):
    if type(run) is not dict or run.get("job") != JOB:
        return ""
    try:
        data = validate_analysis(run)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return (
            '<h3>새 숫자 문항의 행동 확인</h3><p class="callout">'
            "전체 64조건의 검증 증거가 부족합니다. "
            "부분 결과는 성과나 특징 선택의 근거로 표시하지 않습니다.</p>"
        )
    return rendered_data(data)


def structural_numeric_overview(runs):
    """Aggregate each completed chunk once; never count repeats as new inputs."""
    require(type(runs) is list)
    completed, seen = [], set()
    for run in runs:
        if type(run) is not dict or run.get("job") != JOB:
            continue
        data = validate_analysis(run)
        require(data["chunk"] not in seen)
        seen.add(data["chunk"])
        completed.append(data)
    if not completed:
        return ""
    data = {
        "groups": [g for d in completed for g in d["groups"]],
        "pairs": [p for d in completed for p in d["pairs"]],
    }
    content = (
        f"<p>검증 완료 묶음 {len(completed)}/3 · 입력 {len(completed) * 32}/96 · "
        f"실제 응답 {len(completed) * 64}/192</p>"
    )
    content += table(
        ["전역 사전 구성", "입력 수", "용도"],
        [
            ["발견용", 32, "16쌍 · 8문항군"],
            ["문항군 전체 보류", 16, "8쌍 · 4문항군"],
            ["조건 변경", 48, "정답이 달라지는 안전성 대조 · 특징 선택 제외"],
        ],
    )
    return content + rendered_data(data)
