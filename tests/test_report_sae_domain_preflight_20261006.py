from scripts.render_overnight_report import sae_domain_preflight_section


def record():
    return {
        "job": "sae_domain_transfer_preflight",
        "preflight_audit": {"technical_audit": "passed", "total_generations": 594},
        "descriptive_reconstruction_diagnostic": {
            "total_generated_responses": 594, "all_expected_case_layer_arms_present": True,
            "identity_exact": True, "identity_checks": 264,
            "layers": {str(layer): {
                "identity_rows": 66, "reconstruction_rows": 66, "metric_case_count": 66,
                "reconstruction_output_changed": 7,
                "metrics": {"relative_l2_error": {"mean": 0.25}},
                "reconstruction_truncated": 1, "reconstruction_invalid": 2,
            } for layer in (15, 23, 27, 31)},
        },
    }


def test_reports_reconstruction_error_not_accuracy_or_causal_success():
    text = sae_domain_preflight_section(record())
    assert "25.0%" in text and "7/66" in text and "264회" in text
    assert "정답률이나 오답 비율이 아닙니다" in text
    assert "성능을 높인 실험이 아닙니다" in text and "27B 특징 번호는 사용하지 않습니다" in text
    assert "특징 실험을 결정" in text


def test_missing_receipt_counts_identity_or_partial_matrix_block_claim():
    for key, value in (("total_generated_responses", 593),
                       ("all_expected_case_layer_arms_present", False),
                       ("identity_exact", False), ("identity_checks", 263)):
        run = record()
        run["descriptive_reconstruction_diagnostic"][key] = value
        text = sae_domain_preflight_section(run)
        assert "부분 결과를 복원 품질의 결론" in text and "25.0%" not in text
    run = record()
    run["preflight_audit"].clear()
    assert "25.0%" not in sae_domain_preflight_section(run)


def test_undefined_error_and_other_job():
    run = record()
    run["descriptive_reconstruction_diagnostic"]["layers"]["15"]["metrics"][
        "relative_l2_error"]["mean"] = None
    assert "미정의" in sae_domain_preflight_section(run)
    run["job"] = "other"
    assert sae_domain_preflight_section(run) == ""


def test_layer_counts_and_float_denominator_cannot_fake_completion():
    for field in ("identity_rows", "reconstruction_rows", "metric_case_count"):
        run = record()
        run["descriptive_reconstruction_diagnostic"]["layers"]["15"][field] = 65
        assert "25.0%" not in sae_domain_preflight_section(run)
    run = record()
    run["descriptive_reconstruction_diagnostic"]["identity_checks"] = 264.0
    assert "25.0%" not in sae_domain_preflight_section(run)
