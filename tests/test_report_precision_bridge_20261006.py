import copy

from scripts.render_overnight_report import precision_bridge_section


def record():
    rows = []
    for phase in ("bf16_initial", "fp32_head", "bf16_restored"):
        for cid in ("trap", "clean", "alive", "arithmetic"):
            for arm in ("baseline", "identity", "fixed_alpha1"):
                correct = cid != "trap" or (arm == "fixed_alpha1" and phase != "fp32_head")
                rows.append({"phase": phase, "case_id": cid, "arm": arm,
                             "raw_text": "0<|im_end|>" if correct else "50<|im_end|>",
                             "evaluation_label": "correct" if correct else "lure",
                             "valid_complete_answer": True, "hit_max_tokens": False})
    return {"job": "sae_precision_bridge", "precision_bridge_rows": rows,
            "summary": {"precision_causal_gate": True,
                        "first_bf16_source_replication_passed": True,
                        "applied_state_identity_passed": True,
                        "restored_weight_identity_passed": True,
                        "restored_raw_and_first_logits_passed": True},
            "precision_bridge_audit": {"receipt_verified": True, "precision_causal_gate": True}}


def test_bridge_reports_same_four_cases_and_three_phases_not_independent_samples():
    text = precision_bridge_section(record())
    assert "36/36회" in text and "4/4" in text and "3/4" in text
    assert "비교할 조건이 충족" in text and "36개 문제가 아닙니다" in text
    assert "독립 반복 실험이 아닙니다" in text and "출력부만 높은 정밀도" in text
    assert "0&lt;|im_end|&gt;" in text and "50&lt;|im_end|&gt;" in text


def test_no_claim_for_partial_duplicate_or_missing_receipt():
    mutations = (lambda v: v["precision_bridge_rows"].pop(),
                 lambda v: v["precision_bridge_rows"].append(
                     copy.deepcopy(v["precision_bridge_rows"][0])),
                 lambda v: v["precision_bridge_audit"].clear(),
                 lambda v: v["summary"].update(precision_causal_gate=False))
    for mutate in mutations:
        value = record()
        mutate(value)
        text = precision_bridge_section(value)
        assert "정밀도가 답 변화의 원인이라고 결론 내리지 않습니다" in text
        assert "비교할 조건이 충족" not in text


def test_incomplete_case_matrix_does_not_pass_equal_counts():
    value = record()
    value["precision_bridge_rows"][0]["case_id"] = "extra"
    assert "비교할 조건이 충족" not in precision_bridge_section(value)


def test_truncation_does_not_count_as_correct_and_content_is_escaped():
    value = record()
    value["summary"]["precision_causal_gate"] = False
    value["precision_bridge_rows"][0].update(raw_text="<script>alert(1)</script>",
                                            evaluation_label="truncated", hit_max_tokens=True,
                                            valid_complete_answer=False)
    text = precision_bridge_section(value)
    assert "<script>" not in text and "&lt;script&gt;" not in text
    assert "길이 제한" in text and "정밀도가 답 변화의 원인이라고" in text


def test_other_job_is_ignored():
    value = record()
    value["job"] = "other"
    assert precision_bridge_section(value) == ""
