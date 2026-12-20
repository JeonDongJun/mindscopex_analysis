"""Pure HTML for verified cached-SAE DEVELOPMENT causal ledgers.

The caller supplies ``cached_type_causal_evidence`` with frozen_source,
selection, baselines, identity and responses. No files or network are read.
The upstream FULL auditor verifies archive bytes and physical tensors; this
renderer validates its proof schema and independently recounts the full ledger.
"""

from __future__ import annotations

import html
import math
import re
from collections import defaultdict
from decimal import Decimal
from typing import Any

JOB = "sae_cached_type_causal"
ROLE = "development_frozen_positive_sae_causal_probe"
LAYERS = (15, 23, 27, 31)
FRACTIONS = (0.5, 1.0)
SEEDS = (9701, 9702, 9703)
TYPES = {
    "relation": "수치 관계",
    "role": "질문 대상",
    "premise": "결정적 전제",
    "familiar": "익숙한 답",
    "numeric_control": "기본 계산",
}
ARMS = {
    "feature_suppress": "후보 특징 억제",
    "random_direction": "랜덤 방향",
    "random_active": "다른 활성 특징",
}
LABELS = {
    "correct": "정답",
    "lure": "지정 오답",
    "other": "OTHER",
    "invalid": "형식·프로토콜 오류",
    "truncated": "길이 제한",
}
SPLITS = {
    "discovery": "발견 문항(DEV)",
    "internal_heldout_development": "내부 보류 문항(DEV)",
    "safety_only": "안전성 대조",
}
REQUIRED_HASHES = (
    "config_snapshot.json",
    "frozen_source.json",
    "selection.json",
    "baselines.json",
    "identity.json",
    "responses.json",
    "summary.json",
    "model_proof.json",
    "runtime.json",
    "progress.json",
    "sparse_activations.json",
    "arithmetic_sae_provenance.json",
    "provenance_validation.json",
    "artifact_manifest.json",
)
PROOF_FIELDS = (
    "revision",
    "config_sha256",
    "source_package_proof",
    "weight_manifest",
    "head_dtype",
    "head_shape",
    "attn_implementation_actual",
)


def escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(typed_equal(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def integer(value):
    return type(value) is int and value >= 0


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def require(condition):
    if not condition:
        raise ValueError("Incomplete_or_inconsistent_cached_causal_evidence")


def table(headers, rows):
    head = "".join(f"<th>{escape(v)}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def output_number(raw):
    require(isinstance(raw, str))
    text = raw.strip()
    while True:
        updated = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text).strip()
        if updated == text:
            break
        text = updated
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text):
        return Decimal(text)
    return None


def validate_response(row, case):
    require(isinstance(row, dict))
    for key in (
        "case_id",
        "prompt",
        "question",
        "correct_answer",
        "lure_answer",
        "primary_type",
        "condition",
        "semantic_group",
        "split",
        "pair_id",
    ):
        require(typed_equal(row.get(key), case[key]))
    require(row.get("enable_thinking") is False)
    require(type(row.get("seed")) is int and row["seed"] == 42)
    require(row.get("model_id") == "Qwen/Qwen3.5-9B")
    policy = row.get("effective_generation_policy")
    require(
        typed_equal(
            policy,
            {
                "mode": "greedy",
                "do_sample": False,
                "num_beams": 1,
                "seed": 42,
                "max_new_tokens": 64,
                "enable_thinking": False,
                "use_cache": True,
                "max_retries": 0,
                "sampling_parameters_applied": False,
                "head_dtype": "torch.bfloat16",
            },
        )
    )
    for key in ("prompt_token_ids", "generated_token_ids", "eos_token_ids"):
        require(isinstance(row.get(key), list) and bool(row[key]))
        require(all(type(value) is int and value >= 0 for value in row[key]))
    generated, eos = row["generated_token_ids"], row["eos_token_ids"]
    require(len(generated) <= 64 and len(eos) == len(set(eos)))
    require(not any(token in eos for token in generated[:-1]))
    ended = generated[-1] in eos
    truncated = len(generated) == 64 and not ended
    require(row.get("ended_with_eos") is ended and row.get("hit_max_tokens") is truncated)
    require(type(row.get("thinking_protocol_ok")) is bool)
    require(type(row.get("reasoning_tokens")) is int and row["reasoning_tokens"] == 0)
    number = output_number(row.get("raw_text"))
    if truncated:
        label, status = "truncated", "truncated"
    elif not row["thinking_protocol_ok"]:
        label, status = "invalid", "invalid_protocol"
    elif number is None:
        label, status = "invalid", "invalid_format"
    else:
        label = (
            "correct"
            if number == Decimal(case["correct_answer"])
            else "lure"
            if number == Decimal(case["lure_answer"])
            else "other"
        )
        status = "completed"
    require(row.get("answer_label") == label and row.get("evaluation_label") == label)
    require(row.get("scoring_status") == status)
    require(row.get("valid_complete_answer") is (status == "completed"))
    return label


def is_correct(row):
    return row["valid_complete_answer"] and row["answer_label"] == "correct"


def group_summaries(baselines, rows):
    prior, groups = {r["case_id"]: r for r in baselines}, defaultdict(list)
    fields = ("bank_id", "fraction", "arm", "target_type", "condition", "split")
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    result = []
    for key, group in groups.items():
        available = [r for r in group if r["status"] in ("generated", "noop_reused")]
        before = sum(is_correct(prior[r["case_id"]]) for r in available)
        after = sum(is_correct(r) for r in available)
        result.append(
            dict(zip(fields, key, strict=True))
            | {
                "planned": len(group),
                "available": len(available),
                "unavailable": sum(r["status"] == "unavailable" for r in group),
                "generated": sum(r["status"] == "generated" for r in group),
                "noop_reused": sum(r["status"] == "noop_reused" for r in group),
                "before_correct": before,
                "after_correct": after,
                "correct_gain": after - before,
                "designated_foil_to_correct": sum(
                    prior[r["case_id"]]["valid_complete_answer"]
                    and prior[r["case_id"]]["answer_label"] == "lure"
                    and is_correct(r)
                    for r in available
                ),
                "OTHER_to_correct": sum(
                    prior[r["case_id"]]["valid_complete_answer"]
                    and prior[r["case_id"]]["answer_label"] == "other"
                    and is_correct(r)
                    for r in available
                ),
                "previously_correct_harmed_including_invalid": sum(
                    is_correct(prior[r["case_id"]]) and not is_correct(r) for r in available
                ),
                "truncated": sum(r["hit_max_tokens"] for r in available),
                "invalid_not_truncated": sum(
                    not r["valid_complete_answer"] and not r["hit_max_tokens"] for r in available
                ),
                "unique_case_ids": sorted({r["case_id"] for r in group}),
                "unique_semantic_groups": sorted(
                    {prior[r["case_id"]]["semantic_group"] for r in group}
                ),
            }
        )
    return result


def paired_controls(baselines, rows):
    prior = {r["case_id"]: r for r in baselines}
    main = {
        (r["bank_id"], r["case_id"], r["fraction"]): r
        for r in rows
        if r["arm"] == "feature_suppress"
    }
    result = []
    for bank, fraction in sorted({(r["bank_id"], r["fraction"]) for r in rows}):
        own = [r for key, r in main.items() if key[0] == bank and key[2] == fraction]
        for arm in ("random_direction", "random_active"):
            slots = [
                r for r in rows if (r["bank_id"], r["fraction"], r["arm"]) == (bank, fraction, arm)
            ]
            active = [
                r for r in slots if main[(bank, r["case_id"], fraction)]["status"] == "generated"
            ]
            matched = [
                r for r in active if r["status"] == "generated" and r["control"]["matched"] is True
            ]
            item = {
                "bank_id": bank,
                "fraction": fraction,
                "control_arm": arm,
                "planned_main_case_arms": len(own),
                "active_main_case_arms": sum(r["status"] == "generated" for r in own),
                "noop_main_case_arms": sum(r["status"] == "noop_reused" for r in own),
                "planned_control_slots": len(slots),
                "active_control_slots": len(active),
                "active_matched_control_slots": len(matched),
                "active_unavailable_control_slots": sum(
                    r["status"] == "unavailable" for r in active
                ),
                "matched_unique_case_ids": sorted({r["case_id"] for r in matched}),
                "random_draws_are_independent_questions": False,
            }
            for title, label in (("designated_foil", "lure"), ("OTHER", "other")):
                item[title + "_baseline_opportunity_slots"] = sum(
                    prior[r["case_id"]]["valid_complete_answer"]
                    and prior[r["case_id"]]["answer_label"] == label
                    for r in matched
                )
                for kind in ("main", "control"):
                    item[kind + "_" + title + "_rescue_matched_slots"] = sum(
                        prior[r["case_id"]]["valid_complete_answer"]
                        and prior[r["case_id"]]["answer_label"] == label
                        and is_correct(
                            main[(bank, r["case_id"], fraction)] if kind == "main" else r
                        )
                        for r in matched
                    )
            for kind in ("main", "control"):
                item[kind + "_normal_harm_matched_slots"] = sum(
                    is_correct(prior[r["case_id"]])
                    and not is_correct(
                        main[(bank, r["case_id"], fraction)] if kind == "main" else r
                    )
                    for r in matched
                )
            result.append(item)
    return result


def _evidence(run):
    require(run.get("technical_audit") == "passed" and digest(run.get("archive_sha256")))
    require(run.get("status") == "completed_development_causal_probe")
    require(run.get("evaluation_role") == ROLE)
    require(type(run.get("layer")) is int and run["layer"] in LAYERS)
    require(run.get("feature_selection_split") == "discovery")
    require(run.get("independent_final_test") is False)
    require(run.get("scientific_sae_trust_established") is False)
    hashes = run.get("file_sha256")
    require(isinstance(hashes, dict) and all(digest(hashes.get(k)) for k in REQUIRED_HASHES))
    evidence = run.get("cached_type_causal_evidence")
    require(isinstance(evidence, dict))
    frozen, selection = evidence["frozen_source"], evidence["selection"]
    require(typed_equal(frozen["selection"], selection))
    require(frozen.get("source_fidelity_gate") is True)
    require(frozen.get("feature_selection_split") == "discovery")
    require(frozen.get("independent_final_test") is False)
    require(frozen.get("whole_reconstruction_quality_threshold", "missing") is None)
    require(
        frozen.get("evaluation_role") == ROLE and typed_equal(frozen.get("layer"), run["layer"])
    )
    from mindscopex_analysis.pinned_qwen35_9b import validate_model_proof

    validate_model_proof(run["model_proof"])
    validate_model_proof(frozen["source_model_proof"])
    require(
        all(
            typed_equal(run["model_proof"][k], frozen["source_model_proof"][k])
            for k in PROOF_FIELDS
        )
    )
    cases, banks = frozen["cases"], selection["banks"]
    require(isinstance(cases, list) and len(cases) == 74)
    require(len({c["case_id"] for c in cases}) == 74)
    require(typed_equal(frozen.get("n_cases"), 74))
    require(typed_equal(frozen.get("n_cached_baselines"), 68))
    source = frozen.get("source_provenance")
    require(isinstance(source, dict))
    for field in (
        "preflight_archive_sha256",
        "preflight_config_sha256",
        "preflight_source_zip_sha256",
        "preflight_receipt_sha256",
    ):
        require(digest(source.get(field)))
    behavior = frozen.get("behavior_rows")
    require(isinstance(behavior, list) and len(behavior) == 136)
    behaviors = {}
    for row in behavior:
        require(isinstance(row, dict) and type(row.get("enable_thinking")) is bool)
        require(type(row.get("seed")) is int and row["seed"] == 42)
        require(type(row.get("valid_complete_answer")) is bool)
        key = (row["case_id"], row["enable_thinking"])
        require(key not in behaviors)
        behaviors[key] = row
    require(set(behaviors) == {(c["case_id"], mode) for c in cases[:68] for mode in (False, True)})
    eligible = defaultdict(list)
    pair_sides = defaultdict(dict)
    for case in cases[:68]:
        pair_sides[case["pair_id"]][case["condition"]] = case
    for sides in pair_sides.values():
        require(set(sides) == {"trap", "clean"})
        trap, clean = sides["trap"], sides["clean"]
        require(
            all(
                typed_equal(trap[k], clean[k])
                for k in ("split", "semantic_group", "primary_type", "correct_answer")
            )
        )
        off, on = (behaviors[(trap["case_id"], mode)] for mode in (False, True))
        normal = behaviors[(clean["case_id"], False)]
        if (
            trap["split"] == "discovery"
            and trap["pair_role"] == "candidate_primary"
            and off["valid_complete_answer"]
            and is_correct(normal)
            and is_correct(on)
        ):
            gate = (
                "strict_foil_observed"
                if off["behavior_label"] == "hypothesized_foil"
                else "relaxed_OTHER"
                if off["behavior_label"] == "other"
                else None
            )
            if gate:
                eligible[(trap["primary_type"], gate)].append(trap)
    require(isinstance(banks, list) and bool(banks))
    require(len({b["bank_id"] for b in banks}) == len(banks))
    require(typed_equal(selection.get("layer"), run["layer"]))
    seen_sets = set()
    for bank in banks:
        ids, members = bank["ordered_feature_ids"], bank["members"]
        groups = bank["eligible_semantic_groups"]
        require(bank["source_type"] in TYPES and bank["source_type"] != "numeric_control")
        require(bank["behavior_gate"] in ("strict_foil_observed", "relaxed_OTHER"))
        require(bank["fit_split"] == "discovery" and bank["independent_final_test"] is False)
        require(bank["heldout_or_safety_used_for_ranking"] is False)
        require(typed_equal(bank["layer"], run["layer"]))
        require(isinstance(ids, list) and ids and len(set(ids)) == len(ids))
        require(all(type(f) is int and 0 <= f < 65536 for f in ids))
        require(integer(bank["actual_width"]) and bank["actual_width"] == len(ids))
        requested = bank["requested_widths"]
        require(isinstance(requested, list) and requested and len(set(requested)) == len(requested))
        require(all(type(width) is int and width in (6, 12) for width in requested))
        require(integer(bank["n_eligible_features"]) and bank["n_eligible_features"] >= len(ids))
        require(all(len(ids) == min(width, bank["n_eligible_features"]) for width in requested))
        require(isinstance(groups, list) and groups and groups == sorted(set(groups)))
        qualified = eligible[(bank["source_type"], bank["behavior_gate"])]
        require(bank["eligible_pair_ids"] == [c["pair_id"] for c in qualified])
        require(groups == sorted({c["semantic_group"] for c in qualified}))
        support = 2 if len(groups) >= 2 else 1
        require(
            type(bank["minimum_group_support"]) is int and bank["minimum_group_support"] == support
        )
        require(
            bank["scope"] == ("provisional_type_common" if support == 2 else "family_exploratory")
        )
        require(len(members) == len(ids) and [m["feature_id"] for m in members] == ids)
        for member in members:
            require(
                integer(member["positive_group_support"])
                and support <= member["positive_group_support"] <= len(groups)
            )
            require(isinstance(member.get("group_contrasts"), dict))
            require(set(member["group_contrasts"]) == set(groups))
            require(
                all(
                    type(v) in (int, float) and math.isfinite(v)
                    for v in member["group_contrasts"].values()
                )
            )
            require(
                member["positive_group_support"]
                == sum(v > 0 for v in member["group_contrasts"].values())
            )
            for field in ("mean_group_contrast", "decoder_norm", "selection_score"):
                value = member[field]
                require(type(value) in (int, float) and math.isfinite(value) and value > 0)
            require(
                member["selection_score"] == member["mean_group_contrast"] * member["decoder_norm"]
            )
        key = (bank["source_type"], bank["behavior_gate"], tuple(ids))
        require(key not in seen_sets)
        seen_sets.add(key)
    baseline, identity, rows = (evidence[k] for k in ("baselines", "identity", "responses"))
    require(len(baseline) == len(identity) == 74)
    require([r["case_id"] for r in baseline] == [c["case_id"] for c in cases])
    require(typed_equal(baseline[:68], frozen["cached_baselines"]))
    lookup, by_case = {r["case_id"]: r for r in baseline}, {c["case_id"]: c for c in cases}
    require(len({r["case_id"] for r in identity}) == 74)
    for case, row in zip(cases, baseline, strict=True):
        require(case["primary_type"] in TYPES and case["split"] in SPLITS)
        require(case["condition"] in ("trap", "clean", "numeric_control"))
        validate_response(row, case)
    require(
        all(
            c["primary_type"] == "numeric_control" and c["split"] == "safety_only"
            for c in cases[68:]
        )
    )
    for row in identity:
        cid = row["case_id"]
        require(cid in by_case and row.get("identity_exact") is True)
        validate_response(row, by_case[cid])
        require(row["raw_text"] == lookup[cid]["raw_text"])
        require(typed_equal(row["generated_token_ids"], lookup[cid]["generated_token_ids"]))
        require(typed_equal(row["prompt_token_ids"], lookup[cid]["prompt_token_ids"]))
    expected = {
        (b["bank_id"], c["case_id"], fraction, arm, seed)
        for b in banks
        for c in cases
        for fraction in FRACTIONS
        for arm, seed in [("feature_suppress", None)]
        + [(a, s) for a in ("random_direction", "random_active") for s in SEEDS]
    }
    observed = set()
    bank_lookup = {b["bank_id"]: b for b in banks}
    for row in rows:
        key = tuple(row[k] for k in ("bank_id", "case_id", "fraction", "arm", "control_seed"))
        require(type(row["fraction"]) is float and key in expected and key not in observed)
        require(row["control_seed"] is None or type(row["control_seed"]) is int)
        observed.add(key)
        cid, bank = row["case_id"], bank_lookup[row["bank_id"]]
        require(row.get("status") in ("generated", "noop_reused", "unavailable"))
        for field, value in {
            "target_type": by_case[cid]["primary_type"],
            "condition": by_case[cid]["condition"],
            "split": by_case[cid]["split"],
            "source_type": bank["source_type"],
            "behavior_gate": bank["behavior_gate"],
            "generation_seed": 42,
            "layer": run["layer"],
            "evaluation_role": ROLE,
        }.items():
            require(typed_equal(row.get(field), value))
        require(
            isinstance(row.get("control"), dict) and type(row["control"].get("matched")) is bool
        )
        if row["status"] == "unavailable":
            require(row["arm"] != "feature_suppress" and row["control"]["matched"] is False)
            require(row.get("generation_reused_noop") is False)
            continue
        validate_response(row, by_case[cid])
        require(typed_equal(row["prompt_token_ids"], lookup[cid]["prompt_token_ids"]))
        require(row.get("generation_reused_noop") is (row["status"] == "noop_reused"))
        if row["status"] == "noop_reused":
            require(row["raw_text"] == lookup[cid]["raw_text"])
            require(typed_equal(row["generated_token_ids"], lookup[cid]["generated_token_ids"]))
        elif row["arm"] != "feature_suppress":
            require(row["control"]["matched"] is True)
            if row["arm"] == "random_active":
                require(row["control"].get("count_matched") is True)
    require(observed == expected)
    groups, paired = group_summaries(baseline, rows), paired_controls(baseline, rows)
    summary = run["summary"]
    require(typed_equal(summary, run["descriptive_summary"]))
    require(typed_equal(run["groups"], groups) and typed_equal(summary["groups"], groups))
    require(typed_equal(summary["paired_active_controls"], paired))
    generated = sum(r["status"] == "generated" for r in rows)
    noops = sum(r["status"] == "noop_reused" for r in rows)
    unavailable = sum(r["status"] == "unavailable" for r in rows)
    fields = {
        "job": JOB,
        "layer": run["layer"],
        "evaluation_role": ROLE,
        "status": "completed_development_causal_probe",
        "n_cases": 74,
        "n_baselines": 74,
        "n_cached_baselines": 68,
        "n_generated_baselines": 6,
        "n_identity": 74,
        "n_banks": len(banks),
        "planned_interventions": len(expected),
        "n_interventions": len(rows),
        "n_generated_interventions": generated,
        "n_noop_reused": noops,
        "n_unavailable_controls": unavailable,
        "total_actual_generations": 80 + generated,
        "identity_gate": True,
        "all_planned_slots_complete": True,
        "scientific_sae_trust_established": False,
        "independent_final_test": False,
        "feature_selection_split": "discovery",
        "whole_reconstruction_quality_used_as_threshold": False,
        "failure_reason_code": None,
    }
    require(all(typed_equal(summary.get(k), v) for k, v in fields.items()))
    require(
        typed_equal(
            run["counts"],
            {
                "cases": 74,
                "baselines": 74,
                "cached_baselines": 68,
                "generated_baselines": 6,
                "identity": 74,
                "interventions": len(rows),
                "generated_interventions": generated,
                "noop_reused": noops,
                "unavailable_controls": unavailable,
                "total_generated_responses": 80 + generated,
            },
        )
    )
    require(
        typed_equal(
            run["signals"],
            {
                "development_designated_foil_rescue_case_arms": sum(
                    g["designated_foil_to_correct"]
                    for g in groups
                    if g["arm"] == "feature_suppress"
                ),
                "development_OTHER_rescue_case_arms": sum(
                    g["OTHER_to_correct"] for g in groups if g["arm"] == "feature_suppress"
                ),
                "independent_final_generalization_claim": 0,
                "automatic_next_bank_selection": 0,
            },
        )
    )
    return frozen, selection, baseline, groups, paired


def category(condition, split):
    if condition == "numeric_control":
        return "기본 계산"
    if split == "safety_only":
        return "조건 변경 · 함정" if condition == "trap" else "조건 변경 · 대조"
    return "함정" if condition == "trap" else "대조"


def cached_type_causal_section(run):
    """Return escaped HTML; unrelated runs are empty, missing proof blocks effects."""
    if not isinstance(run, dict) or run.get("job") != JOB:
        return ""
    title = f"9B 유형별 SAE 인과 탐색 · {escape(run.get('layer', '?'))}층"
    try:
        frozen, selection, baseline, groups, paired = _evidence(run)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return (
            f'<section class="cached-type-causal"><h3>{title}</h3>'
            '<p class="warn">효과 표 보류: FULL 회수·원본 증거·전체 조건 검산 중 하나가 '
            "빠졌거나 일치하지 않습니다. 미완료 결과를 검증 완료로 표시하지 않습니다.</p></section>"
        )
    summary, banks = run["summary"], selection["banks"]
    parts = [f'<section class="cached-type-causal"><h3>{title}</h3>']
    parts.append(
        "<p>74개 입력 = 기존 68개 저장 결과 + 새 산술 6개. 같은 모델에서 identity 74개를 "
        "실제로 재검증했습니다. 추론 토큰 없이 greedy·seed 42·출력 64토큰입니다. "
        "층별로 같은 입력을 재사용하므로 층 수를 곱해 독립 문항 수를 늘리지 않습니다.</p>"
        "<p>발견 문항의 양수 활성만 줄이고 원 SAE 재구성 오차·음수 활성은 유지합니다. "
        "Base 학습 SAE를 Post 모델에 적용한 DEV 탐색이며, 특징의 의미나 유형 공통성·"
        "독립적인 일반화를 입증한 결과는 아닙니다.</p>"
        "<p>요청 폭 6/12와 실제 특징 수를 구분합니다. 동일 ID 집합은 한 은행으로 합쳤습니다. "
        "모든 후보와 억제 강도 50%·100%를 표시하며 최적 조건을 골라 요약하지 않습니다. "
        "각 은행은 모든 유형에 적용하며 대상의 정답을 보고 고르지 않습니다.</p>"
    )
    parts.append(
        table(
            ("후보 은행", "선택 유형", "행동 기준", "요청→실제 특징", "문제군·지지", "범위"),
            [
                (
                    b["bank_id"],
                    TYPES[b["source_type"]],
                    "지정 오답 관측"
                    if b["behavior_gate"] == "strict_foil_observed"
                    else "OTHER 오답",
                    "/".join(map(str, b["requested_widths"])) + "→" + str(b["actual_width"]),
                    f"{len(b['eligible_semantic_groups'])}문제군 · "
                    f"최소 {b['minimum_group_support']}군",
                    "한 문제군 탐색 · 유형 공통 아님"
                    if b["scope"] == "family_exploratory"
                    else "복수 문제군 후보 · 의미 미확증",
                )
                for b in banks
            ],
        )
    )
    skipped = selection.get("skipped", [])
    if skipped:
        parts.append("<details><summary>후보가 없는 유형·행동 기준도 보존</summary>")
        parts.append(
            table(
                ("유형", "행동 기준", "제외 이유"),
                [
                    (
                        TYPES.get(s.get("source_type"), s.get("source_type")),
                        s.get("behavior_gate"),
                        s.get("reason"),
                    )
                    for s in skipped
                ],
            )
        )
        parts.append("</details>")
    parts.append(
        table(
            ("계획 조건", "실제 개입 생성", "무변화 결과 재사용", "대조 불가", "전체 실제 생성"),
            [
                (
                    summary["planned_interventions"],
                    summary["n_generated_interventions"],
                    summary["n_noop_reused"],
                    summary["n_unavailable_controls"],
                    summary["total_actual_generations"],
                )
            ],
        )
    )
    parts.append(
        "<p>무변화는 개입 효과가 아닙니다. 대조 불가도 계획 분모에 남습니다. 랜덤 3회는 "
        "같은 문제의 대조 3개이지 독립 문제 3개가 아닙니다. 내부 보류 문항도 이미 알려진 "
        "문제군의 DEV 변형이며 최종 외부 검증이 아닙니다.</p>"
    )
    base_groups = defaultdict(list)
    for row in baseline:
        base_groups[(row["primary_type"], row["condition"], row["split"])].append(row)
    parts.append("<h4>개입 전 행동 · 교정 기회</h4>")
    parts.append(
        table(
            (
                "유형",
                "문항",
                "구분",
                "입력 수",
                "정답",
                "지정 오답",
                "OTHER",
                "형식 오류",
                "길이 제한",
            ),
            [
                (
                    TYPES[kind],
                    category(condition, split),
                    SPLITS[split],
                    len(rows),
                    *(
                        sum(r["answer_label"] == label for r in rows)
                        for label in ("correct", "lure", "other", "invalid", "truncated")
                    ),
                )
                for (kind, condition, split), rows in base_groups.items()
            ],
        )
    )
    for bank in banks:
        parts.append(f"<details open><summary>{escape(bank['bank_id'])} · 전체 조건</summary>")
        parts.append(
            table(
                (
                    "강도",
                    "개입",
                    "대상 유형",
                    "문항",
                    "구분",
                    "계획/가용",
                    "생성/재사용/불가",
                    "정답 전→후",
                    "지정 오답→정답",
                    "OTHER→정답",
                    "정답 손상",
                    "오류/잘림",
                ),
                [
                    (
                        f"{int(g['fraction'] * 100)}%",
                        ARMS[g["arm"]],
                        TYPES[g["target_type"]],
                        category(g["condition"], g["split"]),
                        SPLITS[g["split"]],
                        f"{g['planned']}/{g['available']}",
                        f"{g['generated']}/{g['noop_reused']}/{g['unavailable']}",
                        f"{g['before_correct']}→{g['after_correct']}",
                        g["designated_foil_to_correct"],
                        g["OTHER_to_correct"],
                        g["previously_correct_harmed_including_invalid"],
                        f"{g['invalid_not_truncated']}/{g['truncated']}",
                    )
                    for g in groups
                    if g["bank_id"] == bank["bank_id"]
                ],
            )
        )
        parts.append("</details>")
    prior = {r["case_id"]: r for r in baseline}
    metadata = {c["case_id"]: c for c in frozen["cases"]}
    changes = [
        r
        for r in run["cached_type_causal_evidence"]["responses"]
        if r["arm"] == "feature_suppress"
        and r["status"] == "generated"
        and r["answer_label"] != prior[r["case_id"]]["answer_label"]
    ]
    if changes:
        parts.append("<h4>MAIN 판정이 바뀐 모든 사례 · 손상도 포함</h4>")
        parts.append(
            "<p>같은 입력이 여러 은행·강도에서 바뀌어도 독립 문항으로 합산하지 않습니다. "
            "조건 변경 대조의 OTHER 교정은 함정답 교정이 아닙니다.</p>"
        )
        parts.append(
            table(
                ("은행·강도", "문항·구분", "원문 사례", "출력 전→후", "판정 전→후"),
                [
                    (
                        r["bank_id"] + f" · {int(r['fraction'] * 100)}%",
                        category(r["condition"], r["split"]) + " · " + SPLITS[r["split"]],
                        metadata[r["case_id"]]["question"],
                        prior[r["case_id"]]["raw_text"] + "→" + r["raw_text"],
                        LABELS[prior[r["case_id"]]["answer_label"]]
                        + "→"
                        + LABELS[r["answer_label"]],
                    )
                    for r in changes
                ],
            )
        )
    parts.append("<h4>공정한 랜덤 비교 · 실제 활성·수정 크기가 맞는 슬롯만</h4>")
    parts.append(
        "<p>아래 비교는 main이 실제로 바뀌고 랜덤 대조가 norm-match를 통과한 동일 "
        "슬롯에 한정합니다. 가용 슬롯과 교정 기회를 모두 공개하며 나머지 조건을 "
        "유리한 결과로 대체하지 않습니다. main 수치도 대조 3개에 걸쳐 반복될 수 있습니다.</p>"
    )
    parts.append(
        table(
            (
                "은행",
                "강도",
                "대조",
                "활성 main/계획",
                "가용 대조/활성 슬롯",
                "불가",
                "서로 다른 입력",
                "지정 오답 기회",
                "main/대조 교정",
                "OTHER 기회",
                "main/대조 교정",
                "main/대조 손상",
            ),
            [
                (
                    p["bank_id"],
                    f"{int(p['fraction'] * 100)}%",
                    ARMS[p["control_arm"]],
                    f"{p['active_main_case_arms']}/{p['planned_main_case_arms']}",
                    f"{p['active_matched_control_slots']}/{p['active_control_slots']}",
                    p["active_unavailable_control_slots"],
                    len(p["matched_unique_case_ids"]),
                    p["designated_foil_baseline_opportunity_slots"],
                    f"{p['main_designated_foil_rescue_matched_slots']}/{p['control_designated_foil_rescue_matched_slots']}",
                    p["OTHER_baseline_opportunity_slots"],
                    f"{p['main_OTHER_rescue_matched_slots']}/{p['control_OTHER_rescue_matched_slots']}",
                    f"{p['main_normal_harm_matched_slots']}/{p['control_normal_harm_matched_slots']}"
                    if p["active_matched_control_slots"]
                    else "비교 없음",
                )
                for p in paired
            ],
        )
    )
    parts.append(
        "<p>지정 오답 교정과 OTHER 교정은 다른 근거입니다. 한 문제군 OTHER 후보의 변화만으로 "
        "함정 특징을 찾았다고 말할 수 없습니다. 정상·대조·조건 변경·산술 손상도 함께 "
        "확인해야 하며, FULL 기술 감사 통과는 SAE 의미·일반화 검증 통과가 아닙니다.</p></section>"
    )
    return "".join(parts)
