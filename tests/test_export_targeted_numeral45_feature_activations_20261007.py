"""Saved JSON/ZIP toy fixtures only: no real SAE, tensor audit or model execution."""

from __future__ import annotations

import json
import shutil
import zipfile

import pytest
import test_export_targeted_numeral45_fixed_bank_causal_20261007 as original_test

from scripts import export_targeted_numeral45_feature_activations_20261007 as table


def records():
    proof, asset, rows, attempts = original_test.fixture()
    proof["run_name"] = "toy"
    asset["fixed_bank"] = dict(
        feature_ids=list(table.FEATURE_IDS), bank_id="L63_premise_B_OTHER_n8"
    )
    sparse, controls = {}, {}
    for case in asset["cases"]:
        cid = case["case_id"]
        # Four retained bank coefficients: positive, negative, zero, positive.
        indices = [*table.FEATURE_IDS[:4], *range(46)]
        values = [7.0, -1.0, 0.0, 2.0, *[1.0] * 46]
        sparse[cid] = dict(
            indices=indices,
            values=values,
            algorithm=table.ALGORITHM,
            layer_zero_based=63,
            h0_sha256="toy_h0:" + cid,
            values_sha256="toy_values_sha",
        )
        controls[cid] = dict(
            fixed_bank=dict(
                nominal_feature_ids=list(table.FEATURE_IDS),
                bank_id="L63_premise_B_OTHER_n8",
                active_features=[
                    dict(feature_id=fid, activation=value, removed=value)
                    for fid, value in sorted(zip(indices, values))
                    if fid in table.FEATURE_IDS and value > 0
                ],
                own_recipient_encoding=True,
                outcomes_read=False,
                alpha=1.25,
                alpha1_actual_l2=8.0,
                actual_l2=10.0,
            )
        )
    for row in rows:
        row["h0_sha256"] = "toy_h0:" + row["case_id"]
    metrics = table.presentation.presentation_data(proof, asset, rows, attempts)
    return metrics, asset, sparse, controls, rows, attempts


def test_saved_positive_negative_zero_and_missing_not_fabricated_latentzero():
    metrics, asset, sparse, controls, rows, _ = records()
    result = table.feature_table(metrics, asset, sparse, controls, rows)
    assert result["unique_inputs"] == 8 and result["long_table_rows"] == 64
    first = result["feature_rows"][:8]
    assert [r["membership_status"] for r in first[:4]] == [
        "retained_positive",
        "retained_negative",
        "retained_zero",
        "retained_positive",
    ]
    assert first[1]["signed_top50_coefficient"] == -1.0
    assert first[2]["signed_top50_coefficient"] == 0.0
    assert first[4]["signed_top50_coefficient"] is None
    assert first[4]["membership_status"] == "not_retained"
    assert first[4]["alpha1_removed_coefficient"] is None
    assert first[0]["alpha1_removed_coefficient"] == 7.0  # not 1.25*7 or post-encoding
    assert all(r["post_edit_reencoded_coefficient"] is None for r in first)
    assert result["features_reselected"] is result["SAE_loaded"] is False


@pytest.mark.parametrize(
    "change",
    [
        "subset",
        "order",
        "bank",
        "width",
        "layer",
        "h0",
        "duplicate",
        "nonfinite",
        "foreignactive",
        "negative_selected",
        "removed",
        "alpha",
        "norm",
        "sourceID",
    ],
)
def test_wrong_source_or_changed_record_fails_closed(change):
    metrics, asset, sparse, controls, rows, _ = records()
    cid = asset["cases"][0]["case_id"]
    if change == "subset":
        asset["cases"].pop()
    elif change == "order":
        asset["cases"] = list(reversed(asset["cases"]))
    elif change == "bank":
        asset["fixed_bank"]["feature_ids"] = list(reversed(table.FEATURE_IDS))
    elif change == "width":
        sparse[cid]["indices"].pop()
    elif change == "layer":
        sparse[cid]["layer_zero_based"] = 55
    elif change == "h0":
        sparse[cid]["h0_sha256"] = "donor"
    elif change == "duplicate":
        sparse[cid]["indices"][-1] = sparse[cid]["indices"][0]
    elif change == "nonfinite":
        sparse[cid]["values"][0] = float("nan")
    elif change == "foreignactive":
        controls[cid]["fixed_bank"]["active_features"][0]["feature_id"] = 123
    elif change == "negative_selected":
        controls[cid]["fixed_bank"]["active_features"].append(
            dict(feature_id=table.FEATURE_IDS[1], activation=-1.0, removed=-1.0)
        )
    elif change == "removed":
        controls[cid]["fixed_bank"]["active_features"][0]["removed"] *= 1.25
    elif change == "alpha":
        controls[cid]["fixed_bank"]["alpha"] = 1.0
    elif change == "norm":
        controls[cid]["fixed_bank"]["actual_l2"] = 99.0
    else:
        controls["foreign"] = controls.pop(cid)
    with pytest.raises(ValueError):
        table.feature_table(metrics, asset, sparse, controls, rows)


def test_missing_metrics_waits_zero_no_source_read_or_saved_fakerow(tmp_path):
    before = list(tmp_path.rglob("*"))
    result = table.read_saved(root=tmp_path)
    assert result["unique_inputs"] == 0 and result["feature_rows"] == []
    assert result["status"].startswith("waiting")
    assert list(tmp_path.rglob("*")) == before
    with pytest.raises(ValueError):
        table.outputs(result)


def full_fixture(root):
    metrics, asset, sparse, controls, rows, attempts = records()
    run = root / "results/runs/toy"
    artifact = run / "artifacts"
    artifact.mkdir(parents=True)
    values = {
        "original_cohort.json": asset,
        "response_ledger.json": rows,
        "attempt_ledger.json": attempts,
        "sparse_activations.json": sparse,
        "control_receipts.json": controls,
    }
    raw = {name: table.presentation.encoded(value) for name, value in values.items()}
    manifest = dict(
        job=table.presentation.JOB,
        run_name="toy",
        job_returncode=0,
        files=[
            dict(name=name, size=len(data), sha256=table.presentation.sha(data))
            for name, data in raw.items()
        ],
    )
    raw["artifact_manifest.json"] = table.presentation.encoded(manifest)
    for name, data in raw.items():
        (artifact / name).write_bytes(data)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as packed:
        for name, data in raw.items():
            packed.writestr(name, data)
    digest = table.file_sha(run / "artifacts.zip")
    receipt = dict(
        scope="full",
        remote_file_manifest_available=True,
        not_collected_from_full_manifest=[],
        archive_bytes=(run / "artifacts.zip").stat().st_size,
        archive_sha256=digest,
    )
    (run / "collection_receipt.json").write_bytes(table.presentation.encoded(receipt))
    (run / "source.zip").write_bytes(b"toy_SOURCE_not_actual_scientific_result")
    hashes = {name: table.presentation.sha(data) for name, data in raw.items()}
    metrics["scientific_proof"].update(archive_sha256=digest, artifact_file_sha256=hashes)
    metrics.update(
        FULL_collection_receipt=receipt,
        FULL_all_member_sha256=hashes,
        source_run_directory="results/runs/toy",
        source_zip_sha256=table.file_sha(run / "source.zip"),
        authority_scope="fresh_frozen_normal8_FULL_numerical_reaudit",
        fresh_scientific_audit_performed=True,
        fresh_tensor_recompute=True,
    )
    output = root / table.presentation.OUTPUT
    output.mkdir(parents=True)
    for name, data in table.presentation.outputs(metrics).items():
        (output / name).write_bytes(data)
    for source in (
        *table.presentation.PINS,
        "scripts/export_targeted_numeral45_fixed_bank_causal_20261007.py",
    ):
        target = root / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(table.ROOT / source, target)
    return run, metrics


def test_saved_byte_verifier_uses_prior_scientific_proof_no_torch_or_audit(tmp_path):
    full_fixture(tmp_path)
    result = table.read_saved(root=tmp_path)
    assert result["long_table_rows"] == 64
    assert result["original_scientific_proof_reused"] is True
    assert result["fresh_tensor_recompute"] is False
    files = table.outputs(result)
    assert b"not_retained" in files["feature_table.csv"]
    assert "강도 1 기준" in files["README.md"].decode()
    manifest = json.loads(files["feature_manifest.json"])
    assert manifest["files"] == {
        n: table.presentation.sha(data) for n, data in files.items() if n != "feature_manifest.json"
    }


@pytest.mark.parametrize(
    "change",
    [
        "archive",
        "local_sparse",
        "local_control",
        "receipt",
        "metrics",
        "sourcezip",
        "presentationsource",
        "scientificsource",
    ],
)
def test_tampered_transport_or_missing_fresh_metrics_not_usable(tmp_path, change):
    run, _ = full_fixture(tmp_path)
    if change == "archive":
        path = run / "artifacts.zip"
    elif change == "local_sparse":
        path = run / "artifacts/sparse_activations.json"
    elif change == "local_control":
        path = run / "artifacts/control_receipts.json"
    elif change == "receipt":
        path = run / "collection_receipt.json"
    elif change == "metrics":
        path = tmp_path / table.METRICS
    elif change == "sourcezip":
        path = run / "source.zip"
    elif change == "presentationsource":
        path = tmp_path / "scripts/export_targeted_numeral45_fixed_bank_causal_20261007.py"
    else:
        path = tmp_path / next(iter(table.presentation.PINS))
    if change == "receipt":
        changed_receipt = json.loads(path.read_bytes())
        changed_receipt["scope"] = "partial"
        path.write_bytes(table.presentation.encoded(changed_receipt))
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        table.read_saved(root=tmp_path)


def test_resealed_manifest_cannot_promote_unverified_scientific_scope(tmp_path):
    _, metrics = full_fixture(tmp_path)
    metrics["fresh_tensor_recompute"] = False
    output = tmp_path / table.presentation.OUTPUT
    for name, data in table.presentation.outputs(metrics).items():
        (output / name).write_bytes(data)
    with pytest.raises(ValueError):
        table.read_saved(root=tmp_path)
