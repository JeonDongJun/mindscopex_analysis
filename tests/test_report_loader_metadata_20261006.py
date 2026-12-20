import copy

import pytest

from scripts.render_overnight_report import loader_metadata_section


def record():
    flags = {"head_is_bfloat16": True, "outer_commit_status": "missing",
             "nested_text_commit_status": "matched", "legacy_combined_guard_would_match": False}
    return {"job": "pinned_model_loader_diagnostic",
            "loader_audit": {"status": "completed_loader_metadata_diagnostic",
                             "generated_responses": 0, "forward_calls": 0,
                             "weights_revision_established": False, "scientific_pass": False,
                             "cause_flags": flags,
                             "package_provenance": {"transformers_version": "5.0.0.dev0"}},
            "summary": {"metadata_collection_complete": True, "cause_flags": copy.deepcopy(flags)}}


def test_reports_missing_metadata_without_claiming_wrong_weights_or_sae_success():
    text = loader_metadata_section(record())
    assert "버전 표시 없음" in text and "BF16" in text and "0개" in text
    assert "과거 원인을 확정할 수 없습니다" in text
    assert "실제 가중치 파일을 검증한 것은 아닙니다" in text


@pytest.mark.parametrize("key,value", (("generated_responses", False), ("forward_calls", 1),
                                      ("weights_revision_established", True),
                                      ("scientific_pass", True)))
def test_missing_or_wrongly_typed_proof_blocks_summary(key, value):
    run = record()
    run["loader_audit"][key] = value
    assert "아직 확보하지" in loader_metadata_section(run)


def test_receipt_and_summary_flags_must_agree():
    run = record()
    run["summary"]["cause_flags"]["head_is_bfloat16"] = False
    assert "아직 확보하지" in loader_metadata_section(run)


def test_all_matching_metadata_still_is_not_a_weight_integrity_pass():
    run = record()
    for flags in (run["loader_audit"]["cause_flags"], run["summary"]["cause_flags"]):
        flags.update(outer_commit_status="matched", legacy_combined_guard_would_match=True)
    assert "실제 가중치 파일을 검증한 것은 아닙니다" in loader_metadata_section(run)


def test_package_version_is_escaped_and_other_jobs_ignored():
    run = record()
    run["loader_audit"]["package_provenance"]["transformers_version"] = "<script>bad</script>"
    text = loader_metadata_section(run)
    assert "<script>" not in text and "&lt;script&gt;" in text
    run["job"] = "sae_type_intervention"
    assert loader_metadata_section(run) == ""
