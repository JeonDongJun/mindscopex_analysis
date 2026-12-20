"""Lightweight, no checkpoint/model/source-replay presentation regressions."""

import copy
import hashlib
import json

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts import report_targeted_cat_v4_lofo_20261007 as report


@pytest.fixture
def asset():
    path = report.ROOT / "experiments/assets/research_20261007_cat_v4_lofo_150f80ab79d5.json"
    return json.loads(path.read_bytes())


@pytest.fixture
def audited(asset):
    rows = []
    for slot in asset["planned_execution"]:
        if slot["planned_execution"] == "unavailable":
            continue
        arm, cid = slot["arm"], slot["case_id"]
        case = next(c for c in asset["cases"] if c["case_id"] == cid)
        wrong = arm in {"baseline", "identity", "bridge_without35159", "omit_35159"}
        answer = case["lure_answer"] if wrong else case["correct_answer"]
        post = hashlib.sha256((cid + arm).encode()).hexdigest()
        if arm == "omit_10174":
            post = hashlib.sha256((cid + "bridge_full24").encode()).hexdigest()
        if arm == "omit_35159":
            post = hashlib.sha256((cid + "bridge_without35159").encode()).hexdigest()
        origin = slot["planned_execution"]
        rows.append(
            {
                "case_id": cid,
                "arm": arm,
                "answer": answer,
                "raw_text": answer + "<|im_end|>",
                "valid_complete_answer": True,
                "evaluation_label": "lure" if wrong else "correct",
                "generation_origin": origin,
                "actual_edit_l2": 1.0,
                "observed_post_sha256": post,
                "first_head_logits": None
                if origin == "archived_reference"
                else {"capture_count": 1},
                "generated_token_ids": [0, 2],
                "prompt_token_ids": [1, 2, 3],
                "actual_capture_calls_this_condition": int(origin == "actual_current_generation"),
                "reused_from_condition_key": slot.get("reference_arm"),
            }
        )
    proof = {
        "status": report.STATUS,
        "FULL_all_member_hashes_verified": True,
        "causal_protocol_gate": True,
        "archive_sha256": "a" * 64,
        "n_planned_conditions": 127,
        "n_actual_current_generations": 121,
        "n_archived_references": 4,
        "n_current_exact_aliases": 2,
        "n_unavailable_conditions": 0,
    }
    return rows, proof


def test_all24_own_coefficients_and_accounting_not_121_independent_inputs(asset, audited):
    rows, proof = audited
    result = report.summarize(asset, rows, proof, evidence={"fresh_scientific_audit": proof})
    assert result["counts"] == {
        "logical_conditions": 127,
        "actual_current_generations": 121,
        "archived_references": 4,
        "current_exact_aliases": 2,
        "unavailable_conditions": 0,
        "source_baseline_bridge_inputs": 4,
        "independent_causal_inputs": 1,
    }
    assert len(result["omissions"]) == 24
    assert result["descriptive_counts"]["active_original_bank_features"] == 23
    zero = next(x for x in result["omissions"] if x["omitted_feature_id"] == 10174)
    assert zero["active_in_original_trap"] is False
    assert zero["same_physical_post_as_current_full"] is True
    retained = next(x for x in result["omissions"] if x["omitted_feature_id"] == 35159)
    assert retained["lost_full_bank_rescue"] is True
    assert retained["lost_rescue_with_matched_full_correct"] is True
    assert result["minimum_bank_established"] is False
    assert result["selection_authority_created"] is False
    assert result["source_historical_head_available"] is False


def test_unavailable_and_incomplete_are_not_zero_or_completed_correct():
    unavailable = report.exported_answer(None)
    assert unavailable["correct"] is None
    assert unavailable["actual_final_answer"] is None
    assert unavailable["actual_edit_l2"] is None
    assert report.display(unavailable) == "미확보"
    row = {
        "valid_complete_answer": False,
        "answer": "0",
        "raw_text": "unfinished 0",
        "evaluation_label": "truncated",
        "generation_origin": "actual_current_generation",
        "actual_edit_l2": 1,
        "observed_post_sha256": "x",
        "first_head_logits": {},
        "generated_token_ids": [0],
        "prompt_token_ids": [1],
        "actual_capture_calls_this_condition": 1,
    }
    exported = report.exported_answer(row)
    assert exported["actual_final_answer"] is None
    assert exported["correct"] is False
    assert exported["parsed_but_incomplete_answer_not_scored"] == "0"
    assert report.display(exported) == "중단/형식 오류"


@pytest.mark.parametrize("kind", ["duplicate", "missing", "origin", "count", "reselect"])
def test_no_partial_duplicate_or_mixed_accounting(asset, audited, kind):
    rows, proof = copy.deepcopy(audited)
    if kind == "duplicate":
        rows.append(copy.deepcopy(rows[-1]))
    elif kind == "missing":
        rows.pop()
    elif kind == "origin":
        rows[-1]["generation_origin"] = "archived_reference"
    elif kind == "count":
        proof["n_actual_current_generations"] = 127
    else:
        asset["ordered_feature_ids"] = asset["ordered_feature_ids"][:8]
    with pytest.raises(ValueError):
        report.summarize(asset, rows, proof, evidence={})


def completion_inputs(asset):
    config = {
        "run": {"job": report.frozen.science.JOB, "name": asset["run_name"]},
        "remote": {"output_root": "/content/results"},
    }
    manifest = {
        "job": report.frozen.science.JOB,
        "run_name": asset["run_name"],
        "job_returncode": 0,
        "remote_run_dir": "/content/results/" + asset["run_name"],
    }
    return config, manifest


def test_additional_exact_manifest_and_DONE_attestation(asset):
    config, manifest = completion_inputs(asset)
    log = "some messages\nDONE native cat-v4 LOFO24: 127 collected conditions\n"
    result = report.verify_completion_identity(config, asset, manifest, log, 127)
    assert result["manifest_job_run_name_remote_returncode_verified"] is True
    assert result["frozen_auditor_unchanged"] is True


def test_transport_v2_exact_identity_supported_without_rewriting_original(asset):
    asset = {**asset, "run_name": report.transport.science.PREFIX + "test"}
    config, manifest = completion_inputs(asset)
    config["run"]["job"] = report.transport.science.JOB
    manifest["job"] = report.transport.science.JOB
    result = report.verify_completion_identity(
        config, asset, manifest, "DONE native cat-v4 LOFO24: 127 collected conditions", 127
    )
    assert result["manifest_job_run_name_remote_returncode_verified"] is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("job", "other"),
        ("run_name", "other"),
        ("remote_run_dir", "/wrong"),
        ("job_returncode", False),
    ],
)
def test_resealed_wrong_identity_not_accepted(asset, field, value):
    config, manifest = completion_inputs(asset)
    manifest[field] = value
    with pytest.raises(ValueError, match="Exact_completed"):
        report.verify_completion_identity(
            config, asset, manifest, "DONE native cat-v4 LOFO24: 127 collected conditions", 127
        )


@pytest.mark.parametrize(
    "log",
    [
        "DONE",
        "DONE native cat-v4 LOFO24 fixture",
        "DONE native cat-v4 LOFO24: 121 collected conditions",
    ],
)
def test_generic_done_or_actual_count_not_logical_count_rejected(asset, log):
    config, manifest = completion_inputs(asset)
    with pytest.raises(ValueError, match="Exact_actual_LOFO_DONE"):
        report.verify_completion_identity(config, asset, manifest, log, 127)


def test_report_hashes_raw_rows_and_csv_retain_archive_missing_heads(asset, audited):
    rows, proof = audited
    asset["cases"][0]["prompt"] = "<unsafe>& real question"
    result = report.summarize(asset, rows, proof, evidence={"fresh_scientific_audit": proof})
    files = report.outputs(result)
    manifest = json.loads(files["report_manifest.json"])
    assert set(manifest["files"]) == {
        "metrics.json",
        "omissions.csv",
        "conditions.csv",
        "README.md",
        "report.html",
    }
    assert all(hashlib.sha256(files[k]).hexdigest() == v for k, v in manifest["files"].items())
    assert "&lt;unsafe&gt;&amp;" in files["report.html"].decode()
    assert "121" in files["report.html"].decode() and "127" in files["report.html"].decode()
    actual = json.loads(files["metrics.json"])
    archived = [r for r in actual["raw_rows"] if r["generation_origin"] == "archived_reference"]
    assert len(archived) == 4 and all(r["first_head_logits"] is None for r in archived)
    assert actual["new_normal_condition_efficacy_tested"] is False
    assert "35159" in files["omissions.csv"].decode()


def test_queue_selection_pending_skipped_mismatch_rejected_no_attempt_picking():
    entry = {"id": report.frozen.science.PREFIX + "test", "config": "cfg"}
    plan = {"jobs": [entry]}
    state = {"jobs": {entry["id"]: {"fingerprint": fingerprint(entry), "status": "running"}}}
    assert report.selected_runs(plan, state) == []
    state["jobs"][entry["id"]]["fingerprint"] = "tampered"
    with pytest.raises(ValueError, match="fingerprint"):
        report.selected_runs(plan, state)
