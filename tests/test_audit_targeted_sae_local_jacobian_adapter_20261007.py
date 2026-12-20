"""Read-only regression of real FULL transport adapter; never change evidence."""

from __future__ import annotations

import json

import pytest

from scripts import audit_targeted_sae_local_jacobian_20261007 as corrected

RUN = (
    corrected.ROOT
    / "results/runs/20261007-010100_research_20261007_targeted_sae_local_jacobian_d3dff1447eb9"
)


@pytest.fixture
def actual_run():
    if not (RUN / "artifacts.zip").is_file():
        pytest.skip("Actual 20261007 FULL diagnostic is not present in this checkout")
    return RUN


def test_real_full_helper_requires_diagnostic_specific_JSON_list(actual_run):
    required = tuple(name for name in corrected.REQUIRED if name.endswith(".json"))
    values, hashes, receipt = corrected.verify_full_bundle(actual_run, required=required)
    assert "frozen_anchor_receipt.json" not in required
    assert set(values) == set(required)
    assert "probe_tensors.pt" in hashes and "source_anchors.pt" in hashes
    assert "job.log" in hashes
    assert receipt["scope"] == "full"
    assert values["summary.json"]["n_available_diagnostics"] == 2
    manifest = values["artifact_manifest.json"]
    assert all("name" in member and "path" not in member for member in manifest["files"])


def test_original_default_adapter_failure_is_reproduced_not_hidden(actual_run):
    with pytest.raises(FileNotFoundError, match="frozen_anchor_receipt"):
        corrected.frozen.verify_full_bundle(actual_run)


def test_corrected_adapter_accepts_3tuple_before_unchanged_science(monkeypatch, actual_run):
    called = []
    original = corrected.verify_full_bundle

    def verifier(run, *, required):
        called.append(required)
        return original(run, required=required)

    def stop_before_science(*_args, **_kwargs):
        raise RuntimeError("adapter_checked_before_science")

    monkeypatch.setattr(corrected, "verify_full_bundle", verifier)
    monkeypatch.setattr(corrected, "load_inputs", stop_before_science)
    with pytest.raises(RuntimeError, match="adapter_checked_before_science"):
        corrected.audit_run(actual_run)
    assert called == [tuple(name for name in corrected.REQUIRED if name.endswith(".json"))]


def test_all_frozen_experiment_source_bytes_are_still_identical(actual_run):
    asset = json.loads((actual_run / "artifacts/original_cohort.json").read_bytes())
    for path, expected in asset["source_code_sha256"].items():
        assert corrected.scanner.file_sha(corrected.ROOT / path) == expected


def test_complete_model_output_evidence_not_failed_compute(actual_run):
    status = json.loads((actual_run / "exec_status.json").read_bytes())
    runtime = json.loads((actual_run / "artifacts/runtime.json").read_bytes())
    summary = json.loads((actual_run / "artifacts/summary.json").read_bytes())
    assert status["returncode"] == 0 and status["done_marker_seen"] is True
    assert summary["technical_completed"] is True
    assert summary["n_inputs"] == summary["n_available_diagnostics"] == 2
    assert summary["n_unavailable_diagnostics"] == 0
    assert runtime["restoration"]["passed"] is True
    assert runtime["initial_named_snapshot"] == runtime["final_named_snapshot"]
