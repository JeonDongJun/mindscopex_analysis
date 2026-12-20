"""Actual audited toy FULL exports retain unavailable gradients and one input."""

import copy
import json
import shutil
import tomllib

import pytest
from test_prepare_targeted_conditional_sae_sensitivity_20261007 import (
    actual_full as native_full_fixture,
)

from scripts import export_targeted_conditional_sensitivity_20261007 as exporter

actual_full = native_full_fixture


def read_fixture(actual_full):
    root, run, _, unavailable, _ = actual_full
    proof = exporter.auditor.audit_run(run, root=root)
    config = tomllib.loads((run / "config.toml").read_text())
    asset, _ = exporter.auditor.load_inputs(config, root=root)
    diagnostic = json.loads((run / "artifacts/diagnostic.json").read_bytes())
    baseline = json.loads((run / "artifacts/baselines.json").read_bytes())[0]
    return proof, config, asset, diagnostic, baseline, unavailable


def test_actual_conditional_FULL_is_one_input_not96_independent_questions(actual_full):
    *values, unavailable = read_fixture(actual_full)
    result = exporter.presentation_data(*values, workflow={"status": "failed"})
    assert result["counts"]["unique_inputs"] == 1
    assert result["counts"]["fixed_features"] == 24
    assert result["counts"]["finite_probe_slots"] == 96
    assert result["counts"]["finite_pairs"] == 48
    assert len(result["feature_rows"]) == 24
    assert result["scope"]["historical_named_snapshot_available"] is False
    assert result["free_generation_steering_tested"] is False
    assert result["endpoint"]["whole13_vs10_probability"] is False
    assert result["endpoint"]["common_prefix_teacherforced"] == "1"
    assert result["workflow"]["status"] == "failed"
    if unavailable:
        assert result["feature_derivatives"] == []
        assert result["counts"]["positive_active_projected_helpful_if_suppressed"] is None
        assert all(r["decoder_direction_derivative"] is None for r in result["feature_rows"])
        assert all(r["gradient_unavailable_is_not_zero"] for r in result["feature_rows"])


@pytest.mark.parametrize(
    "gate",
    [
        "technical_completed",
        "diagnostic_protocol_gate",
        "finite_difference_available",
        "FULL_all_member_hashes_verified",
    ],
)
def test_incomplete_proof_is_not_exported_as_research_success(actual_full, gate):
    proof, *values, _ = read_fixture(actual_full)
    proof = copy.deepcopy(proof)
    proof[gate] = False
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, *values, workflow={})


def test_read_actual_fresh_auditor_and_save_leave_source_artifacts_unchanged(actual_full):
    root, run, *_ = actual_full
    shutil.copyfile(exporter.ROOT / exporter.SCRIPT_PATH, root / exporter.SCRIPT_PATH)
    before = {p: exporter.auditor.digest(p.read_bytes()) for p in run.rglob("*") if p.is_file()}
    data = exporter.read_actual(run, root=root)
    paths = exporter.save_export(data, root=root)
    assert len(paths) == 4
    assert data["source_attestation"]["actual_fresh_FULL_auditor_called"] is True
    assert exporter.save_export(data, root=root) == paths
    assert {
        p: exporter.auditor.digest(p.read_bytes()) for p in run.rglob("*") if p.is_file()
    } == before
    with pytest.raises(ValueError):
        exporter.save_export(data, root=root, output_root="results/runs")
