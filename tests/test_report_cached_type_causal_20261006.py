"""CPU-only, in-memory reporting proof/denominator and escaping regressions."""

from __future__ import annotations

import copy
import json

import pytest
from test_greedy_counterfactual_behavior import model_proof

from experiments.jobs import greedy_counterfactual_behavior as behavior
from experiments.jobs import sae_cached_type_causal as causal
from scripts import report_cached_type_causal_20261006 as report
from scripts.build_greedy_type_screen_20261006 import build_inputs


def score(case, label="correct", *, thinking=False):
    raw = (
        case["correct_answer"]
        if label == "correct"
        else case["lure_answer"]
        if label == "lure"
        else "99999"
    )
    row = {
        **case,
        "raw_text": raw,
        "model_id": "Qwen/Qwen3.5-9B",
        "answer_label": label,
        "evaluation_label": label,
        "scoring_status": "completed",
        "behavior_label": "hypothesized_foil" if label == "lure" else label,
        "valid_complete_answer": True,
        "thinking_protocol_ok": True,
        "hit_max_tokens": False,
        "ended_with_eos": True,
        "reasoning_tokens": 0,
        "enable_thinking": thinking,
        "seed": 42,
        "effective_generation_policy": behavior.policy(thinking),
        "prompt_token_ids": [1, 2],
        "generated_token_ids": [3, 4],
        "eos_token_ids": [4],
    }
    return row


def make_fixture(*, small_bank=False):
    cases = behavior.inventory(json.loads(build_inputs()[0])) + causal.arithmetic_cases()
    family = next(
        c["semantic_group"]
        for c in cases
        if c["primary_type"] == "role" and c["split"] == "discovery"
    )
    eligible = [
        c
        for c in cases[:68]
        if c["primary_type"] == "role"
        and c["split"] == "discovery"
        and c["semantic_group"] == family
        and c["condition"] == "trap"
    ]
    eligible_ids = {c["case_id"] for c in eligible}
    baseline = []
    for c in cases:
        label = (
            "other"
            if c["case_id"] in eligible_ids
            else "lure"
            if c["condition"] == "trap" and c["primary_type"] == "familiar"
            else "correct"
        )
        baseline.append(score(c, label))
    behavior_rows = [
        r
        for i, c in enumerate(cases[:68])
        for r in (copy.deepcopy(baseline[i]), score(c, thinking=True))
    ]
    banks = []
    for width in (3,) if small_bank else (6, 12):
        members = [
            {
                "feature_id": f,
                "mean_group_contrast": 1.0,
                "decoder_norm": 1.0,
                "selection_score": 1.0,
                "positive_group_support": 1,
                "group_contrasts": {family: 1.0},
            }
            for f in range(width)
        ]
        banks.append(
            {
                "bank_id": f"role__relaxed_OTHER__actual{width}",
                "layer": 15,
                "source_type": "role",
                "behavior_gate": "relaxed_OTHER",
                "actual_width": width,
                "requested_widths": [6, 12] if small_bank else [width],
                "ordered_feature_ids": list(range(width)),
                "members": members,
                "n_eligible_features": 3 if small_bank else 20,
                "eligible_pair_ids": [c["pair_id"] for c in eligible],
                "eligible_semantic_groups": [family],
                "minimum_group_support": 1,
                "scope": "family_exploratory",
                "fit_split": "discovery",
                "independent_final_test": False,
                "heldout_or_safety_used_for_ranking": False,
            }
        )
    selection = {
        "layer": 15,
        "banks": banks,
        "skipped": [
            {
                "source_type": "relation",
                "behavior_gate": "strict_foil_observed",
                "reason": "no_eligible_behavior_groups",
            }
        ],
    }
    frozen = {
        "selection": selection,
        "layer": 15,
        "cases": cases,
        "cached_baselines": copy.deepcopy(baseline[:68]),
        "behavior_rows": behavior_rows,
        "source_model_proof": model_proof(),
        "source_fidelity_gate": True,
        "feature_selection_split": "discovery",
        "independent_final_test": False,
        "whole_reconstruction_quality_threshold": None,
        "evaluation_role": report.ROLE,
        "n_cases": 74,
        "n_cached_baselines": 68,
        "source_provenance": {
            k: "b" * 64
            for k in (
                "preflight_archive_sha256",
                "preflight_config_sha256",
                "preflight_source_zip_sha256",
                "preflight_receipt_sha256",
            )
        },
    }
    identity = [{**copy.deepcopy(r), "identity_exact": True} for r in baseline]
    by_id = {r["case_id"]: r for r in baseline}
    by_case = {c["case_id"]: c for c in cases}
    rows = []
    for entry in causal.compile_matrix(cases, banks):
        cid = entry["case_id"]
        prior = by_id[cid]
        case = by_case[cid]
        unavailable = entry["arm"] == "random_active" and cid == cases[1]["case_id"]
        noop = case["primary_type"] == "numeric_control"
        if unavailable:
            row = {
                **entry,
                "status": "unavailable",
                "generation_reused_noop": False,
                "control": {"matched": False},
            }
        else:
            label = prior["answer_label"]
            if entry["arm"] == "feature_suppress" and label in ("lure", "other"):
                label = "correct"
            if entry["arm"] == "feature_suppress" and case == cases[1] and entry["fraction"] == 1.0:
                label = "other"
            row = {
                **score(case, label),
                **entry,
                "status": "noop_reused" if noop else "generated",
                "generation_reused_noop": noop,
                "control": {"matched": not noop},
            }
            if entry["arm"] == "random_active" and not noop:
                row["control"]["count_matched"] = True
        row.update(layer=15, evaluation_role=report.ROLE)
        rows.append(row)
    summary = causal.summarize(
        baseline, identity, rows, layer=15, selection=selection, complete=True
    )
    return {
        "job": report.JOB,
        "technical_audit": "passed",
        "archive_sha256": "a" * 64,
        "file_sha256": {k: "c" * 64 for k in report.REQUIRED_HASHES},
        "status": "completed_development_causal_probe",
        "evaluation_role": report.ROLE,
        "layer": 15,
        "feature_selection_split": "discovery",
        "independent_final_test": False,
        "scientific_sae_trust_established": False,
        "model_proof": model_proof(),
        "summary": summary,
        "descriptive_summary": copy.deepcopy(summary),
        "groups": copy.deepcopy(summary["groups"]),
        "counts": {
            "cases": 74,
            "baselines": 74,
            "cached_baselines": 68,
            "generated_baselines": 6,
            "identity": 74,
            "interventions": len(rows),
            "generated_interventions": summary["n_generated_interventions"],
            "noop_reused": summary["n_noop_reused"],
            "unavailable_controls": summary["n_unavailable_controls"],
            "total_generated_responses": summary["total_actual_generations"],
        },
        "signals": {
            "development_designated_foil_rescue_case_arms": sum(
                g["designated_foil_to_correct"]
                for g in summary["groups"]
                if g["arm"] == "feature_suppress"
            ),
            "development_OTHER_rescue_case_arms": sum(
                g["OTHER_to_correct"] for g in summary["groups"] if g["arm"] == "feature_suppress"
            ),
            "independent_final_generalization_claim": 0,
            "automatic_next_bank_selection": 0,
        },
        "cached_type_causal_evidence": {
            "frozen_source": frozen,
            "selection": selection,
            "baselines": baseline,
            "identity": identity,
            "responses": rows,
        },
    }


@pytest.fixture
def run():
    return make_fixture()


def blocked(run):
    output = report.cached_type_causal_section(run)
    assert "효과 표 보류" in output
    assert "공정한 랜덤 비교" not in output


def test_all_widths_strengths_controls_scopes_and_denominators(run):
    output = report.cached_type_causal_section(run)
    assert "효과 표 보류" not in output
    for expected in (
        "50%",
        "100%",
        "6→6",
        "12→12",
        "한 문제군 탐색 · 유형 공통 아님",
        "지정 오답→정답",
        "OTHER→정답",
        "정답 손상",
        "조건 변경",
        "기본 계산",
        "발견 문항(DEV)",
        "내부 보류 문항(DEV)",
        "안전성 대조",
        "랜덤 방향",
        "다른 활성 특징",
        "대조 불가",
        "무변화 결과 재사용",
        "독립 문제 3개가 아닙니다",
        "교정 기회",
        "최적 조건을 골라 요약하지 않습니다",
        "2,072",
    ):
        assert expected in output or expected.replace(",", "") in output


def test_requested_larger_bank_small_actual_and_dedup_are_explicit():
    output = report.cached_type_causal_section(make_fixture(small_bank=True))
    assert "6/12→3" in output and "효과 표 보류" not in output


@pytest.mark.parametrize("value", [None, {}, [], "sae_type_intervention", True])
def test_unrelated_is_empty(value):
    assert report.cached_type_causal_section({"job": value}) == ""
    assert report.cached_type_causal_section(value) == ""


@pytest.mark.parametrize(
    "field",
    [
        "archive_sha256",
        "technical_audit",
        "cached_type_causal_evidence",
        "model_proof",
        "descriptive_summary",
        "summary",
        "groups",
        "counts",
        "signals",
        "file_sha256",
    ],
)
def test_missing_evidence_blocks_effects(run, field):
    run.pop(field)
    blocked(run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("archive_sha256", "not-a-hash"),
        ("technical_audit", "failed"),
        ("status", "partial"),
        ("layer", True),
        ("independent_final_test", 0),
        ("scientific_sae_trust_established", True),
        ("feature_selection_split", "heldout"),
    ],
)
def test_failed_or_reinterpreted_proof_blocks(run, field, value):
    run[field] = value
    blocked(run)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_case",
        "duplicate_case",
        "missing_identity",
        "duplicate_identity",
        "identity_raw",
        "identity_ids",
        "source_cached",
        "missing_row",
        "duplicate_row",
        "unexpected_seed",
        "source_type",
        "generation_seed_bool",
        "fraction_int",
        "raw_score",
        "status",
        "noop_changed",
        "unavailable_main",
        "RA_count",
    ],
)
def test_corrupted_complete_ledger_is_blocked(run, mutation):
    e = run["cached_type_causal_evidence"]
    rows = e["responses"]
    if mutation == "missing_case":
        e["baselines"].pop()
    elif mutation == "duplicate_case":
        e["baselines"][-1] = copy.deepcopy(e["baselines"][0])
    elif mutation == "missing_identity":
        e["identity"].pop()
    elif mutation == "duplicate_identity":
        e["identity"][-1] = copy.deepcopy(e["identity"][0])
    elif mutation == "identity_raw":
        e["identity"][0]["raw_text"] = "99999"
    elif mutation == "identity_ids":
        e["identity"][0]["generated_token_ids"] = [9, 4]
    elif mutation == "source_cached":
        e["frozen_source"]["cached_baselines"][0]["raw_text"] = "99999"
    elif mutation == "missing_row":
        rows.pop()
    elif mutation == "duplicate_row":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "unexpected_seed":
        rows[1]["control_seed"] = 9
    elif mutation == "source_type":
        rows[0]["source_type"] = "premise"
    elif mutation == "generation_seed_bool":
        rows[0]["generation_seed"] = True
    elif mutation == "fraction_int":
        rows[-1]["fraction"] = 1
    elif mutation == "raw_score":
        rows[0]["answer_label"] = "lure"
    elif mutation == "status":
        rows[0]["status"] = "planned"
    elif mutation == "noop_changed":
        next(r for r in rows if r["status"] == "noop_reused")["raw_text"] = "99"
    elif mutation == "unavailable_main":
        rows[0]["status"] = "unavailable"
    elif mutation == "RA_count":
        next(r for r in rows if r["arm"] == "random_active" and r["status"] == "generated")[
            "control"
        ]["count_matched"] = False
    blocked(run)


@pytest.mark.parametrize(
    "mutation",
    [
        "width_bool",
        "width_lie",
        "duplicate_features",
        "duplicate_bank",
        "group_support",
        "scope",
        "heldout_selection",
        "eligible_pair",
        "source_behavior_duplicate",
        "score_nan",
        "source_proof",
        "source_metadata_bool",
        "missing_hash",
        "summary_count_bool",
        "summary_lure",
        "paired_opportunity",
        "signal",
        "source_fidelity",
    ],
)
def test_selection_summary_source_and_paired_control_tampering_blocks(run, mutation):
    e = run["cached_type_causal_evidence"]
    bank = e["selection"]["banks"][0]
    if mutation == "width_bool":
        bank["actual_width"] = True
    elif mutation == "width_lie":
        bank["requested_widths"] = [12]
    elif mutation == "duplicate_features":
        bank["ordered_feature_ids"][-1] = bank["ordered_feature_ids"][0]
    elif mutation == "duplicate_bank":
        e["selection"]["banks"].append(copy.deepcopy(bank))
    elif mutation == "group_support":
        bank["minimum_group_support"] = 2
    elif mutation == "scope":
        bank["scope"] = "provisional_type_common"
    elif mutation == "heldout_selection":
        bank["heldout_or_safety_used_for_ranking"] = True
    elif mutation == "eligible_pair":
        bank["eligible_pair_ids"] = ["unseen"]
    elif mutation == "source_behavior_duplicate":
        e["frozen_source"]["behavior_rows"][-1] = copy.deepcopy(
            e["frozen_source"]["behavior_rows"][0]
        )
    elif mutation == "score_nan":
        bank["members"][0]["selection_score"] = float("nan")
    elif mutation == "source_proof":
        e["frozen_source"]["source_model_proof"]["revision"] = "different"
    elif mutation == "source_metadata_bool":
        run["model_proof"]["weight_observer_receipt"]["load_calls"] = True
    elif mutation == "missing_hash":
        run["file_sha256"].pop("responses.json")
    elif mutation == "summary_count_bool":
        run["summary"]["n_cached_baselines"] = True
    elif mutation == "summary_lure":
        run["groups"][0]["designated_foil_to_correct"] += 1
    elif mutation == "paired_opportunity":
        run["summary"]["paired_active_controls"][0]["OTHER_baseline_opportunity_slots"] += 1
    elif mutation == "signal":
        run["signals"]["independent_final_generalization_claim"] = 1
    elif mutation == "source_fidelity":
        e["frozen_source"]["source_fidelity_gate"] = False
    blocked(run)


def test_safe_html_escape_and_no_mutations(run):
    selection = run["cached_type_causal_evidence"]["selection"]
    selection["skipped"][0]["reason"] = '<script>alert("x")</script>'
    before = copy.deepcopy(run)
    output = report.cached_type_causal_section(run)
    assert "&lt;script&gt;" in output and "<script>" not in output
    assert report.typed_equal(run, before)


def test_no_available_random_comparison_is_not_improvement(run):
    e = run["cached_type_causal_evidence"]
    for row in e["responses"]:
        if row["arm"] != "feature_suppress" and row["status"] != "noop_reused":
            row.update(
                status="unavailable", generation_reused_noop=False, control={"matched": False}
            )
    summary = causal.summarize(
        e["baselines"],
        e["identity"],
        e["responses"],
        layer=15,
        selection=e["selection"],
        complete=True,
    )
    run["summary"] = summary
    run["descriptive_summary"] = copy.deepcopy(summary)
    run["groups"] = copy.deepcopy(summary["groups"])
    run["counts"].update(
        generated_interventions=summary["n_generated_interventions"],
        unavailable_controls=summary["n_unavailable_controls"],
        total_generated_responses=summary["total_actual_generations"],
    )
    output = report.cached_type_causal_section(run)
    assert "효과 표 보류" not in output and "비교 없음" in output


def refresh_counts(run):
    e = run["cached_type_causal_evidence"]
    summary = causal.summarize(
        e["baselines"],
        e["identity"],
        e["responses"],
        layer=15,
        selection=e["selection"],
        complete=True,
    )
    run["summary"] = summary
    run["descriptive_summary"] = copy.deepcopy(summary)
    run["groups"] = copy.deepcopy(summary["groups"])
    run["counts"].update(
        generated_interventions=summary["n_generated_interventions"],
        noop_reused=summary["n_noop_reused"],
        unavailable_controls=summary["n_unavailable_controls"],
        total_generated_responses=summary["total_actual_generations"],
    )
    for field, group_field in (
        ("development_designated_foil_rescue_case_arms", "designated_foil_to_correct"),
        ("development_OTHER_rescue_case_arms", "OTHER_to_correct"),
    ):
        run["signals"][field] = sum(
            g[group_field] for g in summary["groups"] if g["arm"] == "feature_suppress"
        )


@pytest.mark.parametrize("failure", ["invalid_format", "invalid_protocol", "truncated"])
def test_honest_invalid_truncated_results_remain_visible_and_count_harm(run, failure):
    row = run["cached_type_causal_evidence"]["responses"][0]
    assert row["answer_label"] == "correct"
    row.update(
        answer_label="truncated" if failure == "truncated" else "invalid",
        evaluation_label="truncated" if failure == "truncated" else "invalid",
        scoring_status=failure,
        valid_complete_answer=False,
    )
    if failure == "invalid_format":
        row["raw_text"] = '<script>alert("x")</script>'
    elif failure == "invalid_protocol":
        row["thinking_protocol_ok"] = False
    else:
        row.update(
            generated_token_ids=[3] * 64,
            ended_with_eos=False,
            hit_max_tokens=True,
        )
    refresh_counts(run)
    output = report.cached_type_causal_section(run)
    assert "효과 표 보류" not in output
    assert "<script>" not in output
    assert run["groups"][0]["previously_correct_harmed_including_invalid"] == 1
    expected = "truncated" if failure == "truncated" else "invalid_not_truncated"
    assert run["groups"][0][expected] == 1


def test_fake_correct_at_length_limit_is_blocked_not_counted_as_rescue(run):
    row = run["cached_type_causal_evidence"]["responses"][0]
    row.update(generated_token_ids=[3] * 64, ended_with_eos=False, hit_max_tokens=True)
    blocked(run)


def test_other_only_candidate_cannot_be_renamed_as_strict_lure_discovery(run):
    bank = run["cached_type_causal_evidence"]["selection"]["banks"][0]
    bank["behavior_gate"] = "strict_foil_observed"
    blocked(run)


def test_same_seeds_are_not_independent_opportunities(run):
    p = run["summary"]["paired_active_controls"][0]
    assert p["active_matched_control_slots"] == 3 * len(p["matched_unique_case_ids"])
    assert p["random_draws_are_independent_questions"] is False
    output = report.cached_type_causal_section(run)
    assert "main 수치도 대조 3개에 걸쳐 반복될 수 있습니다" in output


@pytest.mark.parametrize("field", ["source_fidelity_gate", "n_cases", "n_cached_baselines"])
def test_source_bool_disguised_as_count_or_flag_is_blocked(run, field):
    source = run["cached_type_causal_evidence"]["frozen_source"]
    source[field] = 1 if field == "source_fidelity_gate" else True
    blocked(run)


@pytest.mark.parametrize(
    "condition,split,expected",
    [
        ("trap", "discovery", "함정"),
        ("clean", "discovery", "대조"),
        ("trap", "safety_only", "조건 변경 · 함정"),
        ("clean", "safety_only", "조건 변경 · 대조"),
        ("numeric_control", "safety_only", "기본 계산"),
    ],
)
def test_counterfactual_clean_is_not_reported_as_trap(condition, split, expected):
    assert report.category(condition, split) == expected


def test_binary_hashes_are_not_required_as_nonexistent_json_audit_fields(run):
    assert "applied_states.pt" not in run["file_sha256"]
    assert "artifact_manifest.json" in run["file_sha256"]
    assert "효과 표 보류" not in report.cached_type_causal_section(run)
