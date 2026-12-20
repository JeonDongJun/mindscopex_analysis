from __future__ import annotations

import copy

import pytest

from scripts.render_overnight_report import prompt_budget_cross_section


def complete_run():
    rows, comparisons = [], []
    for base in range(6):
        for number in (False, True):
            for marker in (False, True):
                variant = f"base{base}:n{int(number)}:a{int(marker)}"
                comparisons.append({
                    "prompt_variant_id": variant,
                    "prompt_token_ids_exact": True,
                    "four_layer_h0_exact": True,
                    "raw_head_logits_exact": True,
                    "processed_generation_scores_exact": True,
                    "actual_first_generated_token_equal": True,
                })
                for budget in (64, 4096):
                    rows.append({
                        "base_case_id": f"base{base}", "numeric_instruction": number,
                        "answer_marker": marker, "max_new_tokens": budget,
                        "primary_type": "role", "condition": "trap", "correct_answer": "3",
                        "answer": "2", "answer_label": "lure", "hit_max_tokens": False,
                        "valid_complete_answer": True,
                    })
    return {"job": "greedy_prompt_budget_cross",
            "prompt_budget_audit": {"technical_audit": "passed", "full_conditions": 48},
            "descriptive_condition_rows": rows, "budget_comparisons": comparisons}


def test_whole_factorial_report_does_not_claim_new_independent_questions():
    text = prompt_budget_cross_section(complete_run())
    assert "24/24" in text and "64: 지정 오답 2 / 4096: 지정 오답 2" in text
    assert "새 문제 48개가 아닙니다" in text and "heldout" in text
    assert "가중치 버전은 미확인" in text and "인과관계" in text


def test_genuine_first_state_mismatches_are_descriptive_not_hidden():
    run = complete_run()
    for item in run["budget_comparisons"]:
        item["four_layer_h0_exact"] = False
    text = prompt_budget_cross_section(run)
    assert "0/24" in text and "64: 지정 오답 2" in text
    assert "점검이 끝나지" not in text


@pytest.mark.parametrize("change", ("partial", "duplicate", "typed_factor", "audit", "comparisons"))
def test_incomplete_or_unverified_matrix_cannot_be_reported_as_complete(change):
    run = copy.deepcopy(complete_run())
    if change == "partial":
        run["descriptive_condition_rows"].pop()
    elif change == "duplicate":
        run["descriptive_condition_rows"][-1] = run["descriptive_condition_rows"][0]
    elif change == "typed_factor":
        run["descriptive_condition_rows"][0]["numeric_instruction"] = 0
    elif change == "audit":
        run["prompt_budget_audit"]["full_conditions"] = 48.0
    else:
        run["budget_comparisons"][-1] = run["budget_comparisons"][0]
    text = prompt_budget_cross_section(run)
    assert "점검이 끝나지" in text and "64: 지정 오답" not in text


def test_truncated_and_invalid_output_stay_in_the_whole_condition_table():
    run = complete_run()
    run["descriptive_condition_rows"][0]["hit_max_tokens"] = True
    run["descriptive_condition_rows"][1]["valid_complete_answer"] = False
    run["descriptive_condition_rows"][2]["answer"] = "<script>alert(1)</script>"
    text = prompt_budget_cross_section(run)
    assert "64: 미완료 / 4096: 형식·종료 오류" in text
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_other_jobs_do_not_receive_prompt_budget_explanation():
    assert prompt_budget_cross_section({"job": "sae_type_intervention"}) == ""
