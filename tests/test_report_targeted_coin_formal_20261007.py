"""Formal results are individually native-audited and never alter prior wording."""

import hashlib
import json

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts import report_targeted_coin_formal_20261007 as report


def test_private_reader_binding_frozen_original_unchanged_and_source_pins_verified():
    assert report.read_run.__globals__ is not report.frozen.read_run.__globals__
    assert report.frozen.PREFIX == "targeted_20261007_coincleanclarifyv1_"
    report._BOUND["verify_asset"]()
    asset = report.creator.build_asset()
    assert [c["correct_answer"] for c in asset["cases"]] == ["3", "4"]
    assert report.creator.ASSET != report.frozen.creator.ASSET


def job(status="succeeded"):
    entry = {"id": report.PREFIX + "27b_c01", "config": "cfg.toml"}
    record = {"fingerprint": fingerprint(entry), "status": status, "run_dir": "run"}
    return {"jobs": [entry]}, {"jobs": {entry["id"]: record}}


def test_pending_results_unavailable_not_zero_correct():
    plan, state = job("running")
    result = report.collect(plan, state, reader=lambda *_a, **_k: pytest.fail("partial read"))
    assert result["rows"] == [] and result["models"] == []
    assert result["source_statuses"][0]["available"] is False
    assert result["source_family_count"] == 1
    assert result["planned_actual_generations"] == 16
    assert result["SAE_feature_fit_performed"] is False
    assert result["new_repaired_clean_authority"] is False


def test_only_new_prefix_without_old_negative_sources_included():
    entry = {"id": report.frozen.PREFIX + "27b_c01", "config": "cfg.toml"}
    result = report.collect({"jobs": [entry]}, {"jobs": {}})
    assert result["source_statuses"] == []
    assert result["original_and_prior_clarification_counts_combined"] is False


def test_wrong_queue_fingerprint_stays_unavailable():
    plan, state = job()
    state["jobs"][plan["jobs"][0]["id"]]["fingerprint"] = "tampered"
    result = report.collect(plan, state, reader=lambda *_a, **_k: pytest.fail("bad source"))
    assert result["rows"] == []
    assert result["source_statuses"][0]["reason"] == "queue_state_fingerprint_mismatch"


def test_report_preserves_incomplete_parsed_answer_and_manifest_hashes():
    plan, state = job("pending")
    result = report.collect(plan, state)
    result["rows"] = [
        {
            "model_id": "Qwen/Qwen3.5-27B",
            "case_id": "formal",
            "correct_answer": "3",
            "enable_thinking": True,
            "actual_final_answer": None,
            "answer_label": "truncated",
            "valid_complete_answer": False,
            "parsed_but_incomplete_answer_not_scored": "3",
            "actual_generated_tokens": 4096,
            "generation_seconds": 100.0,
            "archive_sha256": "a" * 64,
            "actual_raw_text": "incomplete3",
            "prompt_verbatim": "<formal>& question",
        }
    ]
    files = report.outputs(result)
    manifest = json.loads(files["report_manifest.json"])
    assert manifest["actual_verified_rows"] == 1
    assert all(
        hashlib.sha256(files[name]).hexdigest() == value
        for name, value in manifest["files"].items()
    )
    assert "&lt;formal&gt;&amp;" in files["report.html"].decode()
    assert json.loads(files["metrics.json"])["rows"][0]["actual_final_answer"] is None
    assert "3" in files["cases.csv"].decode()
