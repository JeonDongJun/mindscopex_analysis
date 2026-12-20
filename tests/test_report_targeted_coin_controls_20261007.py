import copy
import hashlib
import json

import pytest

from scripts import report_targeted_coin_controls_20261007 as reporter

REAL_RUN = (
    reporter.ROOT / "results/runs/20261007-035637_targeted_20261007_coincleanclarifyv1_27b_c01"
)


@pytest.fixture(scope="module")
def native_rows():
    rows, proof = reporter.read_run(REAL_RUN)
    return rows, proof


def test_fresh_actual_FULL_native_math_source_and_all_member_hashes(native_rows):
    rows, proof = native_rows
    assert len(rows) == 4
    assert proof["audit"]["status"] == "verified_complete_multimodel_behavior"
    assert proof["FULL_archive_sha256"] == (
        "060dfb6e0b21568185a8a622745a048ca3873d3a2da79a40c75d48c4f3875028"
    )
    assert proof["FULL_all_member_sha256"]
    assert [r["actual_final_answer"] for r in rows if not r["enable_thinking"]] == ["2", "2"]
    assert [r["actual_final_answer"] for r in rows if r["enable_thinking"]] == ["3", "4"]
    assert all(r["actual_generated_tokens"] > 0 for r in rows)


def test_actual_original_source_mutation_rejected(tmp_path):
    asset = tmp_path / reporter.creator.ASSET
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Single_frozen"):
        reporter.verify_asset(tmp_path)


def test_truncated_number_is_blank_final_answer_not_zero(native_rows):
    row = copy.deepcopy(native_rows[0][0])
    row.update(
        valid_complete_answer=False,
        answer_label="truncated",
        actual_final_answer=None,
        parsed_but_incomplete_answer_not_scored="3",
    )
    report = {"rows": [row], "models": [], "interpretation_limit": reporter.LIMIT}
    files = reporter.outputs(report)
    raw = json.loads(files["metrics.json"])
    assert raw["rows"][0]["actual_final_answer"] is None
    assert "짧은 답은 모두 오답" not in files["report.html"].decode()
    assert raw["rows"][0]["parsed_but_incomplete_answer_not_scored"] == "3"


def test_export_receipt_hashes_all_actual_files(native_rows):
    report = {"rows": native_rows[0], "models": [], "interpretation_limit": reporter.LIMIT}
    files = reporter.outputs(report)
    manifest = json.loads(files["report_manifest.json"])
    assert manifest["actual_verified_rows"] == 4
    for name, sha in manifest["files"].items():
        assert hashlib.sha256(files[name]).hexdigest() == sha
    assert manifest["model_generation_calls"] == manifest["queue_writes"] == 0


def test_successful_scientific_rows_not_queue_failed_or_uncollected(native_rows):
    _, jobs = reporter.creator.build_inputs()
    entry = next(j for j in jobs if j["model_id"] == "Qwen/Qwen3.5-27B")
    state = {
        "jobs": {entry["id"]: {"status": "failed", "fingerprint": reporter.fingerprint(entry)}}
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("Uncollected_or_failed_state_cannot_be_read")

    report = reporter.collect({"jobs": [entry]}, state, reader=forbidden)
    assert report["rows"] == [] and report["models"] == []
    assert report["SAE_feature_fit_performed"] is False
    assert report["repaired_clean_authority_created"] is False
    assert report["source_statuses"][0]["available"] is False
