"""Both actual native ledger orders, alias/tamper checks, no numerical source audit."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys

import pytest
import test_export_targeted_numeral45_feature_activations_20261007 as feature_test
import test_export_targeted_numeral45_fixed_bank_causal_20261007 as original_test

from scripts import export_targeted_numeral45_feature_activations_v2_20261007 as features
from scripts import export_targeted_numeral45_fixed_bank_causal_v2_20261007 as report


def native_order(rows):
    return [r for r in rows if r["arm"] == "baseline"] + [r for r in rows if r["arm"] != "baseline"]


@pytest.mark.parametrize("order", ["planned", "native"])
@pytest.mark.parametrize("inactive", [False, True])
def test_both_orders_and_real_aliases_preserve_all_original_rows_and_scientific_accounting(
    order, inactive
):
    proof, asset, rows, attempts = original_test.fixture(inactive=inactive)
    if order == "native":
        rows = native_order(rows)
    before = copy.deepcopy((proof, asset, rows, attempts))
    data = report.presentation_data(proof, asset, rows, attempts)
    assert (proof, asset, rows, attempts) == before
    assert data["counts"]["actual_generations"] == (16 if inactive else 48)
    assert data["counts"]["exact_physical_aliases"] == (32 if inactive else 0)
    assert data["original_response_ledger_key_order"] == [
        dict(case_id=r["case_id"], arm=r["arm"]) for r in rows
    ]
    assert data["original_response_ledger_reordered_or_modified"] is False
    assert data["original_native_scientific_protocol_changed"] is False
    assert data["presentation_only_row_order_view"] is True


@pytest.mark.parametrize("change", ["duplicate", "missing", "foreign", "badalias", "head", "gate"])
def test_order_adapter_does_not_allow_bad_keys_aliases_or_weakened_native_gates(change):
    proof, asset, rows, attempts = original_test.fixture(inactive=True)
    if change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif change == "missing":
        rows.pop()
    elif change == "foreign":
        rows[0]["case_id"] = "other_input"
    elif change == "badalias":
        rows[3]["alias_of_condition_key"] = attempts[3]["alias_of_condition_key"] = rows[2][
            "condition_key"
        ]
    elif change == "head":
        rows[1]["first_head_logits"]["global_argmax_token_id"] = 100
    else:
        proof["source_replay_passed"] = False
    with pytest.raises(ValueError):
        report.presentation_data(proof, asset, native_order(rows), attempts)


def test_private_original_audit_bindings_no_monkeypatch_and_presentation_pin_manifest():
    assert report.read_actual.__code__ is report.original.read_actual.__code__
    assert report.read_actual.__globals__ is not report.original.read_actual.__globals__
    assert (
        report.original.read_actual.__globals__["presentation_data"]
        is report.original.presentation_data
    )
    data = report.presentation_data(*original_test.fixture())
    files = report.outputs(data)
    manifest = json.loads(files["report_manifest.json"])
    assert manifest["exporter_source_sha256"] == report.original.sha(
        open(report.__file__, "rb").read()
    )
    assert manifest["original_presentation_reader_sha256"] == report.ORIGINAL_SHA
    assert manifest["files"] == {
        n: report.original.sha(raw) for n, raw in files.items() if n != "report_manifest.json"
    }
    assert "표시 오류" in files["README.md"].decode()


def test_feature_wrapper_only_changes_presentation_pin_and_path_not_saved_math():
    original = features.original
    assert features._BOUND["feature_table"].__code__ is original.feature_table.__code__
    assert features._BOUND["verify_full"].__code__ is original.verify_full.__code__
    assert original.read_saved.__globals__["PRESENTATION_SHA"] != features.PRESENTATION_SHA
    assert features.PRESENTATION_SHA == original.file_sha(report.__file__)
    assert (
        features._BOUND["read_saved"].__globals__["presentation"].presentation_data
        is report.presentation_data
    )


@pytest.mark.parametrize("order", ["planned", "native"])
def test_saved_full_feature_view_accepts_verified_v2_report_both_orders(
    tmp_path, monkeypatch, order
):
    # Tiny complete ZIP fixture; original records/coefficients and validators unchanged.
    old_presentation = feature_test.table.presentation
    proxy = features._BOUND["presentation"]
    monkeypatch.setattr(feature_test.table, "presentation", proxy)
    root = tmp_path
    run, metrics = feature_test.full_fixture(root)
    for name in (report.SCRIPT_PATH,):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report.ROOT / name, target)
    if order == "native":
        import zipfile

        ledger = run / "artifacts/response_ledger.json"
        ledger.write_bytes(report.encoded(native_order(json.loads(ledger.read_bytes()))))
        member_manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
        for entry in member_manifest["files"]:
            if entry["name"] == "response_ledger.json":
                entry.update(size=ledger.stat().st_size, sha256=features.original.file_sha(ledger))
        (run / "artifacts/artifact_manifest.json").write_bytes(report.encoded(member_manifest))
        with zipfile.ZipFile(run / "artifacts.zip", "w") as packed:
            for path in (run / "artifacts").iterdir():
                packed.write(path, path.name)
        hashes = {p.name: features.original.file_sha(p) for p in (run / "artifacts").iterdir()}
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt.update(
            archive_bytes=(run / "artifacts.zip").stat().st_size,
            archive_sha256=features.original.file_sha(run / "artifacts.zip"),
        )
        (run / "collection_receipt.json").write_bytes(report.encoded(receipt))
        proof = metrics["scientific_proof"]
        proof.update(archive_sha256=receipt["archive_sha256"], artifact_file_sha256=hashes)
        asset, rows, attempts = (
            json.loads((run / "artifacts" / name).read_bytes())
            for name in ("original_cohort.json", "response_ledger.json", "attempt_ledger.json")
        )
        metrics = report.presentation_data(proof, asset, rows, attempts) | {
            **{
                k: v
                for k, v in metrics.items()
                if k not in report.presentation_data(proof, asset, rows, attempts)
            },
            "FULL_collection_receipt": receipt,
            "FULL_all_member_sha256": hashes,
        }
        for name, raw in report.outputs(metrics).items():
            (root / report.OUTPUT / name).write_bytes(raw)
    result = features.read_saved(root=root)
    assert result["long_table_rows"] == 64 and result["fresh_tensor_recompute"] is False
    assert (
        features.original.presentation is proxy
    )  # reverted by monkeypatch, never source/global clone reuse
    monkeypatch.setattr(feature_test.table, "presentation", old_presentation)


def test_cold_interpreter_entrypoints_start_without_import_or_history_dependency():
    for module in (report, features):
        completed = subprocess.run(
            [sys.executable, module.__file__, "--help"], capture_output=True, text=True
        )
        assert completed.returncode == 0, completed.stderr
