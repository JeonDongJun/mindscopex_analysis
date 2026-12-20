"""CPU fixtures: fresh FULL authority, frozen bytecode, own-layer scan gates."""

import copy
import json
from pathlib import Path

import pytest
import torch

from experiments.jobs.sae_precision_bridge import tensor_digest
from scripts import plan_targeted_feature_followups_recovered_20261007 as planner
from scripts import scan_targeted_type_features_recovered_20261007 as scanner
from tests import test_plan_targeted_feature_followups_20261007 as fixtures
from tests import test_scan_targeted_type_features_multilayer_20261007 as own_fixtures

ROOT = Path(__file__).resolve().parents[1]


def copy_closure(root):
    for relative in scanner.SOURCE_CLOSURE:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())


def make_sources(root, monkeypatch, chunks=(1,)):
    # Reuse only the original CPU fixture construction. Its temporary auditor
    # mock is restored BEFORE the new production adapter is called.
    runs = []
    for chunk in chunks:
        with monkeypatch.context() as local:
            _, run, _ = fixtures.make_source(root, local, chunk)
        runs.append(run)
    copy_closure(root)
    calls = []

    def authority(run, *, root):
        run = Path(run)
        calls.append(run)
        cfg = __import__("tomllib").loads((run / "config.toml").read_text())
        members = {
            p.name: planner.digest(p.read_bytes())
            for p in (run / "artifacts").iterdir()
            if p.is_file()
        }
        return {
            "status": "verified_complete_multimodel_behavior",
            "model_id": planner.MODEL,
            "run_name": cfg["run"]["name"],
            "archive_sha256": planner.digest((run / "artifacts.zip").read_bytes()),
            "file_sha256": members,
            "family_collision_recovery": {
                "id": planner.recovery.RECOVERY_ID,
                "status": "scientific_audit_passed_original_workflow_not_modified",
                "original_FULL_audit_body_AST_identical": True,
                "source_semantic_family_preserved_in_case_metadata": True,
                "row_scorer_family_strictly_primary_type": True,
                "all_other_metadata_exact": True,
                "all_original_later_row_gates_called_unchanged": True,
                "original_workflow_state_modified": False,
                "original_helper_and_runner_modified": False,
                "frozen_asset_sha256": planner.recovery.ASSET_SHA,
                "recovery_auditor_sha256": planner.RECOVERY_SHA,
                "FULL_all_member_sha256": members,
                "source_zip_sha256": planner.digest((run / "source.zip").read_bytes()),
            },
        }

    monkeypatch.setattr(planner.recovery, "audit_run", authority)
    return runs, calls, authority


def test_public_aliases_are_original_pure_functions():
    for name in (
        "validate_asset",
        "validate_rows",
        "pair_gates",
        "support_table",
        "numeric",
        "numeric_generated_output",
        "repository_run",
        "write_report",
    ):
        assert getattr(planner, name) is getattr(planner.frozen, name)
    assert planner.TARGETED_JOB == "targeted_multimodel_behavior"


def test_isolated_clone_keeps_exact_code_and_never_changes_original_globals():
    original = planner.frozen.collect_source
    original_globals = original.__globals__
    old_auditor = original_globals["audit_source"]
    private = {**original_globals, "audit_source": object()}
    clone = planner.isolated_clone(original, private)
    assert clone.__code__ is original.__code__
    assert clone.__defaults__ == original.__defaults__
    assert clone.__kwdefaults__ == original.__kwdefaults__
    assert clone.__globals__ is private and private is not original_globals
    assert original_globals["audit_source"] is old_auditor


def test_fresh_full_once_preserves_original_metadata_and_native_cache(tmp_path, monkeypatch):
    runs, calls, _ = make_sources(tmp_path, monkeypatch)
    old_auditor = planner.frozen.audit_source
    before = {p: p.read_bytes() for p in runs[0].rglob("*") if p.is_file()}
    record, bundle = planner.collect_source(runs[0], root=tmp_path)
    assert calls == runs
    assert planner.frozen.audit_source is old_auditor
    assert record["status"] == "verified_FULL_behavior_and_cached_states"
    assert record["fresh_source_auditor_proof"]["family_collision_recovery"]
    assert record["original_workflow_evidence"]["original_controller_status"] == "not_supplied"
    assert bundle["whole_cases"] == planner.validate_asset(
        json.loads((tmp_path / fixtures.PILOT).read_bytes())
    )
    assert all(
        c["family"] == bundle["whole_cases"][c["case_id"]]["family"]
        for c in bundle["cases"]
    )
    assert record["cache"]["file"] == "prefill_states.pt"
    assert record["cache"]["layers_zero_based"] == [47, 55, 63]
    assert before == {p: p.read_bytes() for p in runs[0].rglob("*") if p.is_file()}


def test_failed_original_workflow_is_preserved_not_succeeded(tmp_path, monkeypatch):
    runs, _, _ = make_sources(tmp_path, monkeypatch)
    name = "fake_27b_c01"
    entry = {"id": name, "run_config": "frozen_fixture.toml"}
    state = {
        "jobs": {
            name: {
                "fingerprint": planner.reporting.fingerprint(entry),
                "status": "failed",
                "error": "Frozen_case_metadata_mismatch",
                "run_dir": runs[0].relative_to(tmp_path).as_posix(),
            }
        }
    }
    before = copy.deepcopy(state)
    record, _ = planner.collect_source(runs[0], root=tmp_path, plan={"jobs": [entry]}, state=state)
    evidence = record["original_workflow_evidence"]
    assert evidence["original_controller_status"] == "failed"
    assert evidence["original_controller_error"] == "Frozen_case_metadata_mismatch"
    assert evidence["controller_success_inferred"] is False
    assert evidence["original_status_modified"] is False
    assert state == before


@pytest.mark.parametrize(
    "field",
    [
        "original_FULL_audit_body_AST_identical",
        "source_semantic_family_preserved_in_case_metadata",
        "row_scorer_family_strictly_primary_type",
        "all_other_metadata_exact",
        "all_original_later_row_gates_called_unchanged",
    ],
)
def test_no_recovery_gate_can_be_omitted(tmp_path, monkeypatch, field):
    runs, _, authority = make_sources(tmp_path, monkeypatch)

    def bad(*a, **k):
        proof = authority(*a, **k)
        proof["family_collision_recovery"][field] = False
        return proof

    monkeypatch.setattr(planner.recovery, "audit_run", bad)
    with pytest.raises(ValueError, match="Fresh_exact_family"):
        planner.collect_source(runs[0], root=tmp_path)


def test_cached_sidecar_never_substitutes_for_fresh_failed_authority(tmp_path, monkeypatch):
    runs, _, authority = make_sources(tmp_path, monkeypatch)
    (runs[0] / "analysis_family_collision_recovery.json").write_bytes(
        planner.encoded(authority(runs[0], root=tmp_path))
    )

    def failed(*a, **k):
        raise ValueError("actual_FULL_corrupted")

    monkeypatch.setattr(planner.recovery, "audit_run", failed)
    report = planner.plan_runs(runs, root=tmp_path)
    assert report["cohorts"] == []
    assert report["sources"][0]["status"] == "rejected_FULL_audit"
    assert report["sources"][0]["partial_rows_used"] == 0


def test_full_binary_member_must_still_match_actual_fresh_proof(tmp_path, monkeypatch):
    runs, _, authority = make_sources(tmp_path, monkeypatch)
    (runs[0] / "artifacts/job.log").write_bytes(b"original log")

    def corrupted(*a, **k):
        proof = authority(*a, **k)
        (runs[0] / "artifacts/job.log").write_bytes(b"changed after fresh audit")
        return proof

    monkeypatch.setattr(planner.recovery, "audit_run", corrupted)
    with pytest.raises(ValueError, match="Every_current_FULL_member"):
        planner.collect_source(runs[0], root=tmp_path)


@pytest.mark.parametrize("mutation", ["metadata", "seed_bool", "cached_h0", "dataset"])
def test_original_secondary_typed_gates_still_apply(tmp_path, monkeypatch, mutation):
    runs, _, _ = make_sources(tmp_path, monkeypatch)
    artifacts = runs[0] / "artifacts"
    if mutation == "metadata":
        path = artifacts / "case_metadata.json"
        value = json.loads(path.read_bytes())
        value[0]["family"] = "wrong_family"
        path.write_bytes(planner.encoded(value))
    elif mutation == "seed_bool":
        path = artifacts / "baselines.json"
        value = json.loads(path.read_bytes())
        value[0]["seed"] = True
        path.write_bytes(planner.encoded(value))
    elif mutation == "dataset":
        path = tmp_path / fixtures.PILOT
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path = artifacts / "prefill_states.pt"
        value = torch.load(path, weights_only=True)
        next(v for k, v in value.items() if k.endswith("::OFF"))["residuals"][55][0] += 1
        torch.save(value, path)
    report = planner.plan_runs(runs, root=tmp_path)
    assert not report["cohorts"]
    assert report["sources"][0]["status"] == "rejected_FULL_audit"


def test_three_fresh_full_chunks_merge_all96_without_changing_splits(tmp_path, monkeypatch):
    runs, calls, _ = make_sources(tmp_path, monkeypatch, (1, 2, 3))
    report = planner.plan_runs(runs, root=tmp_path)
    assert calls == runs
    assert scanner.whole_three_shards_ready(report)
    cohort = report["cohorts"][0]
    assert cohort["verified_cases"] == cohort["whole_expected_cases"] == 96
    assert len(cohort["paired_gates"]) == 32
    assert len(cohort["required_later_evaluation_case_ids"]["safety_only"]) == 32
    assert len(cohort["required_later_evaluation_case_ids"]["internal_heldout_development"]) == 16
    assert sum(s["eligible_pairs"] for s in cohort["candidate_support"]) == 24
    assert report["feature_fit_performed"] is False


@pytest.mark.parametrize("chunks", [(), (1,), (1, 2)])
def test_incomplete_whole96_never_loads_sae(tmp_path, monkeypatch, chunks):
    runs, calls, _ = make_sources(tmp_path, monkeypatch, chunks)
    original_clone = planner.isolated_clone

    def no_scan_clone(function, namespace):
        assert function is not scanner.frozen.scan_runs_multilayer, (
            "no original scan before whole96"
        )
        return original_clone(function, namespace)

    monkeypatch.setattr(planner, "isolated_clone", no_scan_clone)
    report, tensors = scanner.scan_runs_multilayer(runs, root=tmp_path)
    assert calls == runs
    assert report["status"] == "waiting_three_FULL_typepilot_shards"
    assert tensors is None and all(r["SAE_loaded"] is False for r in report["layer_status"])


def test_private_scan_same_own_encoder_and_full_bytecode_output(tmp_path, monkeypatch):
    runs, _, _ = make_sources(tmp_path, monkeypatch, (1, 2, 3))
    # Distinct own trap/clean h0 values are made ONLY in this synthetic fixture.
    for run in runs:
        path = run / "artifacts/prefill_states.pt"
        saved = torch.load(path, weights_only=True)
        rows_path = run / "artifacts/baselines.json"
        rows = json.loads(rows_path.read_bytes())
        for row in rows:
            if row["enable_thinking"] is False:
                states = saved[row["case_id"] + "::OFF"]["residuals"]
                for layer, vector in states.items():
                    vector.zero_()
                    vector[0] = layer - 45 if row["condition"] == "trap" else 0
                row["residual_sha256"] = {str(k): tensor_digest(v) for k, v in states.items()}
        torch.save(saved, path)
        rows_path.write_bytes(planner.encoded(rows))
    paths = {layer: tmp_path / f"toy{layer}.pt" for layer in scanner.LAYERS}
    for path in paths.values():
        path.write_bytes(b"CPU fixture only, not an official checkpoint")
    original_clone = planner.isolated_clone
    calls = []

    def fake_load(path, layer, manifest):
        calls.append(layer)
        return own_fixtures.toy_sae(layer, 5120), {
            "layer_zero_based": layer,
            "file_sha256": str(layer),
        }

    def isolated_fixture(function, namespace):
        if function is scanner.frozen.scan_runs_multilayer:
            namespace = {**namespace, "load_local_layer_sae": fake_load}
        return original_clone(function, namespace)

    monkeypatch.setattr(planner, "isolated_clone", isolated_fixture)
    old_globals = dict(vars(scanner.frozen))
    report, tensors = scanner.scan_runs_multilayer(runs, checkpoint_paths=paths, root=tmp_path)
    assert calls == [47, 55, 63]
    assert report["status"] == "candidate_bundles_only"
    assert len(report["bundles"]) == 3
    behavior = report["behavior_gate_plan"]
    reference = original_clone(
        scanner.frozen.scan_runs_multilayer,
        {
            **vars(scanner.frozen),
            "planner": scanner.FreshPlanView(behavior, runs, tmp_path),
            "load_local_layer_sae": fake_load,
        },
    )
    expected, expected_tensors = reference(runs, checkpoint_paths=paths, root=tmp_path)
    clean = copy.deepcopy(report)
    clean.pop("adapter_provenance")
    for bundle in clean["bundles"]:
        bundle.pop("adapter_provenance")
    assert clean == expected
    for key in tensors:
        assert torch.equal(
            tensors[key]["decoder_vectors"], expected_tensors[key]["decoder_vectors"]
        )
        assert tensors[key]["feature_ids"].tolist() == expected_tensors[key]["feature_ids"].tolist()
        layer = tensors[key]["layer_zero_based"]
        assert all(
            bundle["layer_zero_based"] == layer
            for bundle in report["bundles"]
            if bundle["tensor_bundle_key"] == key
        )
    assert all(vars(scanner.frozen)[k] is v for k, v in old_globals.items())


def test_frozen_source_or_workflow_reader_mutation_rejected(tmp_path):
    copy_closure(tmp_path)
    path = tmp_path / planner.REPORTING_PATH
    path.write_bytes(path.read_bytes() + b"\nchanged\n")
    with pytest.raises(ValueError, match="workflow_evidence_reader"):
        planner.adapter_provenance(root=tmp_path)


def test_fresh_inmemory_view_cannot_be_reused_for_different_sources(tmp_path):
    first = tmp_path / "results/runs/20261007-000000_first"
    second = tmp_path / "results/runs/20261007-000000_second"
    first.mkdir(parents=True)
    second.mkdir()
    view = scanner.FreshPlanView({"fixture": True}, [first], tmp_path)
    assert view.plan_runs([first], root=tmp_path) == {"fixture": True}
    with pytest.raises(ValueError, match="same_exact_sources"):
        view.plan_runs([second], root=tmp_path)
