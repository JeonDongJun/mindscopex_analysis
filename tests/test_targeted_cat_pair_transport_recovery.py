"""Actual CPU toy native/FULL recovery; upstream authority is a labelled test double.

Production scope is one immutable actual archive. Tests change that scope ONLY
inside pytest to exercise resealed numerical attacks, not merely the archive pin.
No real run, original receipt, global verifier or scientific source is modified.
"""

import copy
import json
import shutil
import zipfile

import pytest
import test_targeted_cat_pair_sufficiency as pair_tests
import torch

from scripts import audit_targeted_cat_pair_transport_recovery_20261007 as recovery

full_run = pair_tests.full_run
repack = pair_tests.repack


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def recovered_fixture(full_run, tmp_path, monkeypatch):
    root, original, asset = full_run
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(original, run)
    (run / "exec_status.json").unlink()
    for path in (*recovery.PINS, recovery.SCRIPT_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(recovery.ROOT / path, target)
    monkeypatch.setattr(recovery, "RUN", run.relative_to(root).as_posix())
    monkeypatch.setattr(recovery, "NAME", asset["run_name"])
    monkeypatch.setattr(
        recovery, "FULL_SHA", recovery.frozen.digest((run / "artifacts.zip").read_bytes())
    )
    return root, run, asset


def reseal(run, monkeypatch):
    repack(run)
    (run / "exec_status.json").unlink()
    monkeypatch.setattr(
        recovery, "FULL_SHA", recovery.frozen.digest((run / "artifacts.zip").read_bytes())
    )


def test_actual_native_FULL_missing_receipt_preserves_all_numerical_gates(recovered_fixture):
    root, run, _ = recovered_fixture
    with pytest.raises(FileNotFoundError):
        recovery.frozen.audit_run(run, root=root)
    original_globals = dict(recovery.frozen.audit_run.__globals__)
    proof, data = recovery.read_actual(run, root=root)
    assert proof["causal_protocol_gate"] is True
    assert proof["FULL_all_member_hashes_verified"] is True
    assert proof["n_planned_conditions"] == 18
    transport = proof["missing_original_CLI_transport_recovery"]
    assert transport["original_CLI_returncode_imputed"] is False
    assert transport["original_CLI_completion"].startswith("unavailable")
    assert transport["original_cat_audit_same_code_object"] is True
    assert transport["original_native_numerical_gates_unchanged"] is True
    assert transport["original_workflow"]["status"] == "not_inferred"
    assert data["counts"]["planned_condition_slots"] == 18
    assert data["original_workflow_not_promoted_to_success"] is True
    assert not (run / "exec_status.json").exists()
    assert dict(recovery.frozen.audit_run.__globals__) == original_globals
    assert recovery.full.verified_payloads is recovery.payload.verified_payloads


def test_exact_AST_only_CLI_predicates_removed_and_parent_route_unchanged(
    recovered_fixture, tmp_path
):
    root, run, _ = recovered_fixture
    verify, evidence = recovery.recovered_verifier(root=root)
    assert evidence["payload"]["removed_original_CLI_predicates"] == 4
    assert evidence["whole_FULL"]["removed_original_CLI_predicates"] == 4
    assert all(p["remaining_body_copied_without_other_edits"] for p in evidence.values())
    # A different parent archive without its receipt still uses the original gate.
    parent = root / "results/runs" / (tmp_path.name + "_parent")
    shutil.copytree(run, parent)
    with pytest.raises(FileNotFoundError):
        verify(parent, recovery.frozen.REQUIRED)


@pytest.mark.parametrize("value", [{"returncode": 0}, {"returncode": 1}])
def test_missing_only_scope_never_accepts_existing_CLI_receipt(recovered_fixture, value):
    root, run, _ = recovered_fixture
    (run / "exec_status.json").write_bytes(recovery.frozen.encoded(value))
    with pytest.raises(ValueError, match="Missing_original_CLI_only"):
        recovery.validate_remote_completion(run, root=root)


@pytest.mark.parametrize("mutation", ["DONE", "duplicate_DONE", "progress_bool", "remote_rc_bool"])
def test_genuine_original_remote_completion_required(recovered_fixture, mutation):
    root, run, _ = recovered_fixture
    if mutation.startswith("DONE") or mutation == "duplicate_DONE":
        path = run / "artifacts/job.log"
        value = path.read_text()
        path.write_text("partial\n" if mutation == "DONE" else value + value)
    else:
        path = run / "artifacts" / (
            "progress.json" if mutation == "progress_bool" else "artifact_manifest.json"
        )
        value = json.loads(path.read_bytes())
        value["completed" if mutation == "progress_bool" else "job_returncode"] = (
            True if mutation == "progress_bool" else False
        )
        path.write_bytes(recovery.frozen.encoded(value))
    with pytest.raises(ValueError, match="Genuine_original_remote"):
        recovery.validate_remote_completion(run, root=root)


@pytest.mark.parametrize("mutation", ["head", "post", "ROLE", "raw", "alias", "weight"])
def test_resealed_native_tensor_head_token_role_restoration_gates_unchanged(
    recovered_fixture, monkeypatch, mutation
):
    root, run, _ = recovered_fixture
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if mutation in ("head", "post"):
        path = artifacts / ("head_inputs.pt" if mutation == "head" else "applied_states.pt")
        states = torch.load(path, weights_only=True)
        states[key][0] += 1
        torch.save(states, path)
    elif mutation == "weight":
        path = artifacts / "runtime.json"
        runtime = json.loads(path.read_bytes())
        runtime["final_weight_snapshot"]["head_weight_sha256"] = "0" * 64
        path.write_bytes(recovery.frozen.encoded(runtime))
    else:
        if mutation == "ROLE":
            rows[2]["evaluation_role"] = recovery.frozen.science.frozen.ROLE
        elif mutation == "raw":
            rows[2]["raw_text"] = "0"
        else:
            alias = next(r for r in rows if r["generation_origin"] == "current_exact_alias")
            alias["reused_from_condition_key"] = recovery.frozen.science.TRAP + ":baseline"
        (artifacts / "response_ledger.json").write_bytes(recovery.frozen.encoded(rows))
    reseal(run, monkeypatch)
    with pytest.raises(ValueError):
        recovery.audit_run(run, root=root)


def test_source_archive_never_relaxed(recovered_fixture):
    root, run, _ = recovered_fixture
    with zipfile.ZipFile(run / "source.zip", "a") as archive:
        archive.writestr("unexpected_transport_test_member", "CPU fixture only")
        # The original exact scientific source entry must stay unique and literal.
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(recovery.frozen.JOB_PATH, "tampered\n")
    with pytest.raises(ValueError, match="uploaded_scientific"):
        recovery.audit_run(run, root=root)


@pytest.mark.parametrize("mutation", ["collection_stage", "compute_stage", "scope", "size"])
def test_both_original_transport_layers_keep_all_non_CLI_gates(recovered_fixture, mutation):
    root, run, _ = recovered_fixture
    path = run / (
        "collection_status.json" if mutation.endswith("stage") else "collection_receipt.json"
    )
    value = json.loads(path.read_bytes())
    if mutation == "collection_stage":
        value["status"] = "collecting"
    elif mutation == "compute_stage":
        value["compute_status"] = "unknown"
    elif mutation == "scope":
        value["scope"] = "critical_json"
    else:
        value["archive_bytes"] = True
    path.write_bytes(recovery.frozen.encoded(value))
    verify, _ = recovery.recovered_verifier(root=root)
    with pytest.raises(ValueError):
        verify(run, recovery.frozen.REQUIRED)


def test_workflow_failure_is_recorded_not_promoted_or_mutated():
    entry = {"id": recovery.NAME, "config": "CPU_fixture_only", "analysis": []}
    state = {"jobs": {recovery.NAME: {"status": "failed",
             "error": "missing_original_launcher_completion_receipt",
             "fingerprint": recovery.full.fingerprint(entry), "run_dir": "CPU_fixture_only"}}}
    before = copy.deepcopy(state)
    result = recovery.workflow_evidence({"jobs": [entry]}, state)
    assert result["status"] == "failed"
    assert result["success_not_inferred_from_workflow"] is True
    assert state == before
    with pytest.raises(ValueError):
        recovery.workflow_evidence({"jobs": [entry]}, {"jobs": {}})
