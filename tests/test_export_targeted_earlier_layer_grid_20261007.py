"""Presentation export keeps two cases, physical no-ops and native evidence separate."""

import copy
import json
import shutil
import tomllib

import pytest
from test_prepare_targeted_earlier_residual_layer_grid_20261007 import (
    generated_full as native_grid_fixture,
)

from scripts import export_targeted_earlier_layer_grid_20261007 as exporter

generated_full = native_grid_fixture


def read_fixture(generated_full):
    root, run, _ = generated_full
    proof = exporter.auditor.audit_run(run, root=root)
    config = tomllib.loads((run / "config.toml").read_text())
    asset, _ = exporter.auditor.load_inputs(config, root=root)
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    attempts = json.loads((run / "artifacts/attempt_ledger.json").read_bytes())
    return proof, config, asset, rows, attempts


def test_actual_native_FULL_projection_not_layer_views_as_sample_size(generated_full):
    values = read_fixture(generated_full)
    result = exporter.presentation_data(*values, workflow={"status": "failed"}, reference_rows=[])
    assert result["counts"]["unique_inputs"] == 2
    assert result["counts"]["new_site_views"] == 12
    assert result["counts"]["actual_native_generations"] == 14
    assert result["counts"]["aliases_not_new_generations"] == 48
    assert len(result["condition_rows"]) == 62
    assert len(result["layer_rows"]) == 6
    assert all(row["trap_donor_noop"] for row in result["layer_rows"])
    assert not any(row["trap_non_noop_corrected"] for row in result["layer_rows"])
    assert result["workflow"]["status"] == "failed"
    assert result["maximum_layer_influence_established"] is False
    assert result["normal_arithmetic_preservation_tested"] is False
    assert result["counts"]["older_site_regeneration_calls"] == 0


@pytest.mark.parametrize(
    "gate",
    [
        "FULL_all_member_hashes_verified",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
    ],
)
def test_incomplete_scientific_proof_cannot_be_presented_as_completed(generated_full, gate):
    proof, *rest = read_fixture(generated_full)
    bad = copy.deepcopy(proof)
    bad[gate] = False
    with pytest.raises(ValueError):
        exporter.presentation_data(bad, *rest, workflow={}, reference_rows=[])


def test_read_actual_calls_authority_and_writes_only_dedicated_presentation(generated_full):
    root, run, _ = generated_full
    destination = root / exporter.SCRIPT_PATH
    shutil.copyfile(exporter.ROOT / exporter.SCRIPT_PATH, destination)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    data = exporter.read_actual(run, root=root)
    assert data["source_attestation"]["actual_fresh_FULL_auditor_called"] is True
    paths = exporter.save_export(data, root=root)
    assert len(paths) == 4
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before
    assert exporter.save_export(data, root=root) == paths
    with pytest.raises(ValueError):
        exporter.save_export(data, root=root, output_root=root / "results/runs")
