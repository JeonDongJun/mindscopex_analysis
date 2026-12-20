"""V2 private authority/source binding and original failure preservation."""

import json

from scripts import report_targeted_warranty_fixed_bank_v2_20261007 as report


def test_original_frozen_science_and_reader_globals_untouched():
    assert report.read_run.__globals__["frozen"] is report.frozen
    assert report._BOUND["outputs"].__globals__["DRIVER_SHA"] == report.DRIVER_SHA
    assert report.original.read_run.__globals__["frozen"] is report.original.frozen
    assert report.original.frozen.science.JOB != report.frozen.science.JOB
    assert report._BOUND["verify_support"]() is None


def test_old_failed_and_new_pending_not_scientific_zero_or_negative():
    old = {"id": report.original.frozen.science.PREFIX + "failedV1"}
    state = {"jobs": {old["id"]: {"status": "failed", "error": "launch returned 1"}}}
    result = report.collect({"jobs": [old]}, state)
    assert result["actual_verified_inputs"] == 0
    assert result["counts"]["actual_generation_calls"] == 0
    assert result["original_scientific_protocol_changed"] is False
    assert (
        result["original_V1_workflow_records"][0]["counted_as_completed_scientific_result"] is False
    )
    files = report.outputs(result)
    manifest = json.loads(files["report_manifest.json"])
    assert all(report.original.sha(files[n]) == h for n, h in manifest["files"].items())
    assert manifest["original_V1_failures_not_scientific_negatives"] is True
    assert "연결 오류" in files["README.md"].decode()
    assert "문항·72조건" in files["report.html"].decode()
