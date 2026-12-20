import json

from scripts.render_overnight_report import output_sensitivity_section


def run(verified=True):
    return {"job": "sae_output_sensitivity",
            "status": ("validated_local_sensitivity" if verified
                       else "completed_unvalidated_diagnostic"),
            "summary": {"technical_gate": verified, "attribution_validated": verified,
                        "backward_calls": 8}}


def test_failed_diagnostic_is_not_a_model_failure_or_feature_attribution():
    text = output_sensitivity_section(run(False), None)
    assert "민감도 분석 미검증" in text
    assert "모델이 문제를 틀렸다는 뜻도 아닙니다" in text
    assert "줄이면 정답 쪽" not in text


def test_only_joint_validated_gates_unlock_local_direction_summary(tmp_path):
    data = [{"case_id": "cat_trap", "features": [
        {"own_positive_activation": 2, "activation_weighted_derivative": 1},
        {"own_positive_activation": 3, "activation_weighted_derivative": -1},
        {"own_positive_activation": 0, "activation_weighted_derivative": 9}]}]
    (tmp_path / "attributions.json").write_text(json.dumps(data), encoding="utf-8")
    text = output_sensitivity_section(run(), tmp_path)
    assert "cat_trap" in text and "줄이면 함정답 쪽" in text
    assert "학습된 공식 J-Lens" in text and "아주 작은 변화" in text
    record = run()
    record["summary"]["technical_gate"] = 1
    assert "줄이면 정답 쪽" not in output_sensitivity_section(record, tmp_path)


def test_other_jobs_do_not_get_a_sensitivity_card():
    assert output_sensitivity_section({"job": "sae_type_intervention"}, None) == ""
