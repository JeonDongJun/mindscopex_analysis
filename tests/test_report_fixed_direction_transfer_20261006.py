from __future__ import annotations

import copy
from collections import Counter

import pytest

from scripts import report_fixed_direction_transfer_20261006 as report


def fixture_analysis(*, unavailable=True):
    rows = []
    cases = []
    for i in range(14):
        cases.append(
            {
                "case_id": f"example_{i}",
                "primary_type": "familiar",
                "condition": "trap" if i % 2 == 0 else "clean",
                "split": "discovery"
                if i < 8
                else "internal_heldout_development"
                if i < 12
                else "safety_only",
                "prompt": f"Example question {i}",
                "semantic_group": f"family_{i // 2}",
            }
        )
    cases.extend(
        (
            {
                "case_id": "numeric_control_add_fifty",
                "primary_type": "shared_numeric_control",
                "condition": "numeric_control",
                "split": "safety_only",
                "prompt": "Original sum is 50.",
                "semantic_group": "arithmetic_add_fifty",
            },
            {
                "case_id": "fixed_direction_shared_add_five",
                "primary_type": "shared_numeric_control",
                "condition": "numeric_control",
                "split": "safety_only",
                "prompt": "What is 2 plus 3?",
                "semantic_group": "arithmetic_add_five",
            },
        )
    )
    arms = {
        "baseline": 0.0,
        "identity": 0.0,
        **{report.main_arm(a): a for a in report.ALPHAS},
        **{report.random_arm(a, s): a for a in report.ALPHAS for s in report.SEEDS},
    }
    for phase in report.PHASES:
        for i, case in enumerate(cases):
            baseline = (
                "lure"
                if case["condition"] == "trap" and case["split"] != "safety_only"
                else "correct"
            )
            for arm, alpha in arms.items():
                if unavailable and i == 13 and arm == report.random_arm(1.0, 101):
                    continue
                label = baseline
                if arm.startswith("fixed_") and baseline == "lure":
                    label = "correct"
                if arm == report.main_arm(1.25) and i == 1:
                    label = "other"
                if arm == report.main_arm(1.1) and i == 12:
                    label = "lure"
                if arm == report.main_arm(1.5) and i == 14:
                    label = "lure"
                if arm == report.main_arm(1.5) and i == 15:
                    label = "invalid"
                raw = (
                    "50"
                    if label == "lure"
                    else "3"
                    if label == "other"
                    else "bad"
                    if label == "invalid"
                    else "0"
                )
                if i == 14 and label == "correct":
                    raw = "50"
                if i == 15 and label == "correct":
                    raw = "5"
                rows.append(
                    {
                        **case,
                        "phase": phase,
                        "arm": arm,
                        "fraction": alpha,
                        "scope": "recipient",
                        "raw_text": raw,
                        "evaluation_label": label,
                        "valid_complete_answer": label != "invalid",
                        "observed_edit_l2": 0.0 if alpha == 0 else float(alpha * 73),
                    }
                )
    for cid in report.SOURCE_IDS:
        for arm in report.SOURCE_ARMS:
            rows.append(
                {
                    "case_id": cid,
                    "phase": "bf16_restored",
                    "arm": arm,
                    "fraction": 1.0 if arm == "fixed_alpha1" else 0.0,
                    "scope": "source_restoration",
                    "primary_type": "source_restoration",
                    "condition": "source",
                    "split": "source_development",
                    "semantic_group": None,
                    "prompt": "Source question",
                    "raw_text": "0",
                    "evaluation_label": "correct",
                    "valid_complete_answer": True,
                    "observed_edit_l2": 0.0,
                }
            )
    labels = Counter(r["evaluation_label"] for r in rows)
    proof = {
        "evaluation_role": report.ROLE,
        "n_cases": 16,
        "n_unique_pairs": 7,
        "shared_numeric_controls": 2,
        "expected_free_generation_attempts": 588,
        "completed_free_generation_attempts": len(rows),
        "unavailable_random_conditions": 2 if unavailable else 0,
        "not_run_conditions": 0,
        "n_baselines": 36,
        "n_interventions": len(rows) - 36,
        "correct": labels["correct"],
        "designated_foil": labels["lure"],
        "other": labels["other"],
        "truncated": labels["truncated"],
        "invalid_numeric": labels["invalid"] + labels["truncated"],
        **{flag: True for flag in report.SCI_FLAGS},
        "scientific_protocol_gate": True,
        "complete_valid_output_gate": False,
        "receipt_verified": True,
        "archive_sha256": "a" * 64,
    }
    groups, strata = [], []
    for phase in report.PHASES:
        for arm in arms:
            if arm == "baseline":
                continue
            selected = [
                r
                for r in rows
                if r["scope"] == "recipient" and r["phase"] == phase and r["arm"] == arm
            ]
            groups.append(
                {
                    "phase": phase,
                    "arm": arm,
                    "planned_case_conditions": 16,
                    "n_case_conditions": len(selected),
                    "unavailable_random_conditions": 16 - len(selected),
                    "not_run_conditions": 0,
                }
            )
            for kind, condition, split in {
                (c["primary_type"], c["condition"], c["split"]) for c in cases
            }:
                count = sum(
                    (c["primary_type"], c["condition"], c["split"]) == (kind, condition, split)
                    for c in cases
                )
                actual = sum(
                    (r["primary_type"], r["condition"], r["split"]) == (kind, condition, split)
                    for r in selected
                )
                strata.append(
                    {
                        "phase": phase,
                        "arm": arm,
                        "primary_type": kind,
                        "condition": condition,
                        "split": split,
                        "n_planned_case_conditions": count,
                        "n_actual_generated_case_conditions": actual,
                        "unavailable_random_conditions": count - actual,
                        "not_run_conditions": 0,
                    }
                )
    return {
        "job": report.JOB,
        "run_name": "example_run",
        "fixed_direction_transfer_audit": proof,
        "summary": copy.deepcopy(proof),
        "fixed_direction_transfer_case_rows": rows,
        "fixed_direction_transfer_groups": groups,
        "fixed_direction_transfer_stratified_groups": strata,
    }


def test_valid_report_displays_all_amplitudes_heads_and_separate_harms():
    output = report.fixed_direction_transfer_section(fixture_analysis())
    for text in (
        "100%",
        "110%",
        "125%",
        "150%",
        "기존 출력층",
        "높은 정밀도 출력층",
        "지정 오답→정답",
        "기타 오답→정답",
        "대조 손상",
        "조건 변경 손상",
        "산술 손상",
        "47/48",
        "각 원문항 자신의 저장된 수정량",
        "고양이 문제의 하나의 수정량",
        "8개의 독립 산술 문항으로 세지 않습니다",
        "70개 입력",
        "2,784",
    ):
        assert text in output
    assert "아직 확인하지 못했습니다" not in output
    assert "성능 향상 입증" not in output


@pytest.mark.parametrize(
    "job", [None, "sae_type_intervention", "sae_strength_precision_curve", {}, [], True]
)
def test_unrelated_run_is_empty(job):
    assert report.fixed_direction_transfer_section({"job": job}) == ""


@pytest.mark.parametrize("value", [None, [], "bad", 1])
def test_non_object_input_empty(value):
    assert report.fixed_direction_transfer_section(value) == ""


@pytest.mark.parametrize("flag", report.SCI_FLAGS + ("scientific_protocol_gate",))
def test_technical_success_not_scientific_success(flag):
    run = fixture_analysis()
    run["fixed_direction_transfer_audit"][flag] = False
    output = report.fixed_direction_transfer_section(run)
    assert "지정 오답→정답" not in output
    assert "部分" not in output
    assert "확인하지 못했습니다" in output or "미통과 항목" in output


@pytest.mark.parametrize(
    "flag", report.SCI_FLAGS + ("scientific_protocol_gate", "complete_valid_output_gate")
)
def test_boolean_int_alias_never_promoted(flag):
    run = fixture_analysis()
    run["fixed_direction_transfer_audit"][flag] = 1
    output = report.fixed_direction_transfer_section(run)
    assert "아직 확인하지 못했습니다" in output
    assert "지정 오답→정답" not in output


@pytest.mark.parametrize(
    "field,value",
    [
        ("receipt_verified", False),
        ("receipt_verified", 1),
        ("archive_sha256", "not-a-hash"),
        ("completed_free_generation_attempts", 587),
        ("unavailable_random_conditions", 0),
        ("n_cases", True),
        ("n_cases", 15),
        ("n_unique_pairs", 8),
        ("shared_numeric_controls", 8),
        ("expected_free_generation_attempts", 588.0),
        ("n_baselines", 35),
        ("correct", 0),
        ("invalid_numeric", 0),
        ("not_run_conditions", 1),
        ("evaluation_role", "independent_final_test"),
    ],
)
def test_missing_or_contradictory_evidence_withholds_effect_table(field, value):
    run = fixture_analysis()
    run["fixed_direction_transfer_audit"][field] = value
    output = report.fixed_direction_transfer_section(run)
    assert "아직 확인하지 못했습니다" in output and "지정 오답→정답" not in output


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "missing_main",
        "missing_baseline",
        "missing_source",
        "missing_groups",
        "missing_strata",
        "missing_proof",
        "group_denominator",
        "stratum_denominator",
        "unknown_arm",
        "nan_norm",
        "invalid_raw_identity",
    ],
)
def test_matrix_and_stratum_tamper_blocks_positive_claims(kind):
    run = fixture_analysis()
    rows = run["fixed_direction_transfer_case_rows"]
    if kind == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif kind.startswith("missing_"):
        if kind == "missing_main":
            rows.pop(next(i for i, r in enumerate(rows) if r["arm"].startswith("fixed_alpha_")))
        elif kind == "missing_baseline":
            rows.pop(0)
        elif kind == "missing_source":
            rows.pop()
        else:
            key = {
                "missing_groups": "fixed_direction_transfer_groups",
                "missing_strata": "fixed_direction_transfer_stratified_groups",
                "missing_proof": "fixed_direction_transfer_audit",
            }[kind]
            del run[key]
    elif kind == "group_denominator":
        run["fixed_direction_transfer_groups"][0]["planned_case_conditions"] = 17
    elif kind == "stratum_denominator":
        run["fixed_direction_transfer_stratified_groups"][0]["n_planned_case_conditions"] = False
    elif kind == "unknown_arm":
        rows[0]["arm"] = "chosen_best_strength"
    elif kind == "nan_norm":
        rows[0]["observed_edit_l2"] = float("nan")
    else:
        rows[1]["raw_text"] = "different"
    output = report.fixed_direction_transfer_section(run)
    assert "아직 확인하지 못했습니다" in output
    assert "지정 오답→정답" not in output


@pytest.mark.parametrize(
    "field",
    [
        "phase",
        "arm",
        "case_id",
        "scope",
        "primary_type",
        "fraction",
        "valid_complete_answer",
        "evaluation_label",
    ],
)
def test_malformed_types_fail_closed_without_traceback(field):
    run = fixture_analysis()
    run["fixed_direction_transfer_case_rows"][0][field] = []
    assert "확인하지 못했습니다" in report.fixed_direction_transfer_section(run)


def test_html_escaping_and_no_input_mutation():
    run = fixture_analysis()
    rows = run["fixed_direction_transfer_case_rows"]
    cid = rows[0]["case_id"]
    payload = '<script>alert("x")</script><img onerror="bad">'
    for row in rows:
        if row["case_id"] == cid and row["scope"] == "recipient":
            row["prompt"] = payload
    before = copy.deepcopy(run)
    output = report.fixed_direction_transfer_section(run)
    assert "<script>" not in output and "<img" not in output
    assert "&lt;script&gt;" in output and "&quot;" in output
    assert run == before


def test_renderer_no_files_network_or_subprocess(monkeypatch):
    import builtins
    import subprocess
    from pathlib import Path
    from urllib import request

    def forbidden(*_args, **_kwargs):
        pytest.fail("Pure renderer cannot perform I/O")

    run = fixture_analysis()
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(request, "urlopen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    assert "임의 방향 대조" in report.fixed_direction_transfer_section(run)


def test_invalid_and_truncated_are_separate_not_added_twice():
    run = fixture_analysis()
    rows = run["fixed_direction_transfer_case_rows"]
    changed = next(r for r in rows if r["evaluation_label"] == "invalid")
    changed["evaluation_label"] = "truncated"
    run["fixed_direction_transfer_audit"]["truncated"] = 1
    output = report.fixed_direction_transfer_section(run)
    assert "형식 오류 1회 / 길이 제한 1회" in output
    assert "정상 답변 손상" in output


def test_declared_performance_counts_not_used_without_recount():
    run = fixture_analysis()
    run["fixed_direction_transfer_groups"][0]["correct"] = 10000
    output = report.fixed_direction_transfer_section(run)
    assert "10000" not in output and "지정 오답→정답" in output


def test_suffix_display_only_does_not_alter_stored_answer_or_labels():
    row = {"raw_text": "50<|im_end|>\n<|endoftext|>", "evaluation_label": "correct"}
    original = copy.deepcopy(row)
    assert report.displayed_answer(row) == "50"
    assert row == original
    row["raw_text"] = "before<|im_end|>middle"
    assert report.displayed_answer(row) == "before<|im_end|>middle"


def test_all_unavailable_stratum_is_retained_as_zero_of_plan():
    run = fixture_analysis()
    groups = run["fixed_direction_transfer_stratified_groups"]
    assert any(
        g["n_planned_case_conditions"] == 1
        and g["n_actual_generated_case_conditions"] == 0
        and g["unavailable_random_conditions"] == 1
        for g in groups
    )
    output = report.fixed_direction_transfer_section(run)
    assert "47/48" in output and "불가" in output
    assert "독립 문항 수나 새로운 반복 정답률이 아닙니다" in output


def test_shared_control_inventory_cannot_be_claimed_from_flag_alone():
    run = fixture_analysis()
    for row in run["fixed_direction_transfer_case_rows"]:
        if row["scope"] == "recipient" and row["case_id"] == "example_0":
            row["primary_type"] = "shared_numeric_control"
    output = report.fixed_direction_transfer_section(run)
    assert "확인하지 못했습니다" in output and "지정 오답→정답" not in output


def test_malformed_group_keys_fail_closed_without_traceback():
    run = fixture_analysis()
    run["fixed_direction_transfer_groups"][0]["phase"] = []
    assert "확인하지 못했습니다" in report.fixed_direction_transfer_section(run)
