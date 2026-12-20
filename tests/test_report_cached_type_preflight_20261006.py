import copy

import pytest

from scripts.render_overnight_report import cached_type_preflight_section


def record():
    groups = []
    for arm in ("identity", "reconstruction_only"):
        for kind in ("relation", "role", "premise", "familiar"):
            for condition in ("trap", "clean"):
                n = 7 if kind == "familiar" else 9
                groups.append({"arm": arm, "primary_type": kind, "condition": condition,
                               "n": n, "labels": {"correct": n - 2, "other": 2},
                               "before_labels": {"correct": n - 1, "other": 1},
                               "raw_changed": 3, "truncated": 0, "invalid_not_truncated": 0})
    summary = {"layer": 15, "status": "completed_descriptive_cached_preflight",
               "n_cases": 68, "n_cached_baselines": 68, "n_generated_baselines": 0,
               "n_identity": 68, "n_reconstruction": 68, "total_generated_responses": 136,
               "all_expected_case_layer_arms_present": True, "source_fidelity_gate": True,
               "scientific_sae_trust_established": False,
               "numerical_quality_acceptance_threshold": None, "groups": groups,
               "n_identity_raw_mismatches": 0, "n_identity_token_mismatches": 0,
               "n_source_h0_mismatches": 0, "n_injected_state_mismatches": 0,
               "reconstruction_metrics": {"relative_l2_error": {"mean": 0.25}}}
    return {"job": "sae_cached_type_preflight", "technical_audit": "passed",
            "archive_sha256": "a" * 64, "actual_generations": 136, "cached_baselines": 68,
            "source_fidelity_gate": True, "scientific_sae_trust_established": False,
            "layer": 15, "descriptive_summary": summary}


def test_uses_unique_cached_denominator_and_descriptive_quality():
    text = cached_type_preflight_section(record())
    assert "544회" in text and "공유 기준 응답 68개" in text and "독립 반복" in text
    assert "25.0%" in text and "정답률이나 오답 비율이 아닙니다" in text
    assert "8/9" in text and "7/9" in text
    assert "특정 특징 억제와 다릅니다" in text and "인과성이 검증됐다는 뜻은 아닙니다" in text


@pytest.mark.parametrize("field,value", [
    ("actual_generations", 135), ("actual_generations", 136.0),
    ("cached_baselines", 67), ("archive_sha256", ""),
    ("technical_audit", "failed"), ("scientific_sae_trust_established", True)])
def test_missing_or_inconsistent_evidence_blocks_quality_claim(field, value):
    run = record()
    run[field] = value
    text = cached_type_preflight_section(run)
    assert "부분 결과로 SAE 품질" in text and "25.0%" not in text


def test_duplicate_group_or_wrong_label_denominator_blocks_summary():
    run = record()
    groups = run["descriptive_summary"]["groups"]
    groups[-1] = copy.deepcopy(groups[0])
    assert "25.0%" not in cached_type_preflight_section(run)
    run = record()
    run["descriptive_summary"]["groups"][0]["labels"]["other"] = 3
    assert "25.0%" not in cached_type_preflight_section(run)


def test_false_fidelity_keeps_observations_but_blocks_feature_reuse():
    run = record()
    run["source_fidelity_gate"] = run["descriptive_summary"]["source_fidelity_gate"] = False
    run["descriptive_summary"]["n_identity_raw_mismatches"] = 2
    text = cached_type_preflight_section(run)
    assert "25.0%" in text and "2/68" in text
    assert "특징 개입의 근거로 사용하지 않습니다" in text


def test_undefined_error_and_unrelated_job():
    run = record()
    run["descriptive_summary"]["reconstruction_metrics"]["relative_l2_error"]["mean"] = None
    assert "미정의" in cached_type_preflight_section(run)
    assert cached_type_preflight_section({"job": "other"}) == ""
