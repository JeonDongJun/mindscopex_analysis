import copy

import pytest

from scripts.render_overnight_report import strength_precision_section


def record():
    alphas = (0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5)
    arms = ["baseline", "identity", *[
        "fixed_alpha1" if a == 1 else f"fixed_alpha_{a:g}" for a in alphas]]
    rows = []
    for phase in ("bf16_initial", "fp32_head", "bf16_restored"):
        for cid in range(4):
            for arm in (arms if phase != "bf16_restored" else
                        ["baseline", "identity", "fixed_alpha1"]):
                rows.append({"phase": phase, "case_id": str(cid), "arm": arm,
                             "condition": f"control{cid}", "correct_answer": "0",
                             "raw_text": "0<|im_end|>", "valid_complete_answer": True,
                             "hit_max_tokens": False})
    return {"job": "sae_strength_precision_curve", "strength_precision_curve_rows": rows,
            "strength_precision_audit": {"receipt_verified": True, "strength_precision_gate": True}}


def test_whole_range_is_displayed_without_choosing_a_best_strength():
    text = strength_precision_section(record())
    assert "50%" in text and "150%" in text and "0 / 0" in text
    assert "가장 잘 맞는 강도를 자동 선택하지" in text
    assert "새 문제 100개나 독립 반복 100회가 아닙니다" in text


@pytest.mark.parametrize("mutate", ("partial", "duplicate", "missing_proof"))
def test_incomplete_curves_cannot_be_cherry_picked(mutate):
    run = copy.deepcopy(record())
    if mutate == "partial":
        run["strength_precision_curve_rows"].pop()
    elif mutate == "duplicate":
        run["strength_precision_curve_rows"][-1] = run["strength_precision_curve_rows"][0]
    else:
        run["strength_precision_audit"]["receipt_verified"] = False
    text = strength_precision_section(run)
    assert "아직 확인하지" in text and "0 / 0" not in text


def test_failed_gate_keeps_all_observations_and_refuses_causal_conclusion():
    run = record()
    run["strength_precision_audit"]["strength_precision_gate"] = False
    text = strength_precision_section(run)
    assert "0 / 0" in text and "원인 효과로 결론 내리지" in text


def test_truncated_invalid_and_escaped_answers_stay_visible():
    run = record()
    edits = [r for r in run["strength_precision_curve_rows"] if r["arm"] == "fixed_alpha_0.5"]
    edits[0]["hit_max_tokens"] = True
    edits[1]["valid_complete_answer"] = False
    edits[2]["raw_text"] = "<script>bad</script>"
    text = strength_precision_section(run)
    assert "미완료" in text and "형식·종료 오류" in text
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_unrelated_jobs_are_not_labelled_strength_diagnostics():
    assert strength_precision_section({"job": "greedy_prompt_budget_cross"}) == ""
