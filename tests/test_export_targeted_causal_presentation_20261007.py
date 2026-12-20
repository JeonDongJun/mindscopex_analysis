"""Presentation export must use actual FULL audits; never infer task success from DONE."""

import copy
import json
from pathlib import Path

import pytest
import test_prepare_targeted_type_bank_layer_causal_20261007 as layer_fixture
import test_targeted_j_guided_bank_causal as J_fixture

from scripts import export_targeted_causal_presentation_20261007 as exporter

ROOT = exporter.ROOT
actual_layer_full = layer_fixture.actual_generated_full_fixture
actual_j_full = J_fixture.actual_full


def J_presentation_fixture(actual_j_full):
    """Real CPU native ledger, with explicitly fake upstream gradient metadata."""
    root, run, _ = actual_j_full
    audit = exporter.guided.audit_run(run, root=root, checkpoint="cpu_toy_only")
    config = exporter.old55.load(run / "artifacts/config_snapshot.json")
    asset = exporter.old55.load(run / "artifacts/original_cohort.json")
    rows = exporter.old55.load(run / "artifacts/response_ledger.json")
    attempts = exporter.old55.load(run / "artifacts/attempt_ledger.json")
    asset["J_source"]["archive_sha256"] = "f" * 64
    return exporter.presentation_data(
        audit,
        config,
        asset,
        rows,
        attempts,
        kind="j_guided",
        evidence={"fixture_only": True, "official_gradient_source_not_claimed": True},
    )


def test_own_layer_export_calls_actual_scientific_auditor_and_preserves_four_cases(
    actual_layer_full, monkeypatch
):
    root, run, _ = actual_layer_full
    actual = exporter.layer.audit_run
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0])
        return actual(*args, **kwargs)

    monkeypatch.setattr(exporter.layer, "audit_run", spy)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    data = exporter.read_new(run, root=root, checkpoint="cpu_toy_only")
    assert calls == [run]
    assert data["kind"] == "layer_causal" and data["scope"]["layer_zero_based"] == 47
    assert data["counts"]["unique_inputs"] == 4
    assert data["counts"]["actual_native_generations"] == 28
    assert len(data["examples"]) == 4 and len(data["condition_rows"]) == 28
    assert data["technical_protocol_completed"] is True
    assert data["hypothesis_success_not_inferred_from_technical_completion"] is True
    assert data["different_model_dtype_layer_or_bank_results_pooled"] is False
    assert all(r["correct_answer"] for r in data["condition_rows"])
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


def test_J_export_real_native_alias_fixture_counts_not_fabricated_calls(actual_j_full):
    root, run, _ = actual_j_full
    data = J_presentation_fixture(actual_j_full)
    assert data["kind"] == "j_guided"
    assert data["counts"]["condition_slots"] == 32
    assert data["counts"]["actual_native_generations"] == 24
    assert data["counts"]["aliases_not_new_generations"] == 4
    assert data["counts"]["unavailable_conditions"] == 4
    assert data["J_guided_selection"]["original_activation_candidates"] == 24
    assert data["J_guided_selection"]["derivative_helpful_sign_candidates"] == 15
    assert data["J_guided_selection"]["derivative_opposite_sign_candidates"] == 9
    aliases = [r for r in data["condition_rows"] if r["BF16_identical_state_alias"]]
    assert len(aliases) == 4 and all(not r["actual_new_generation"] for r in aliases)
    assert all(r["alias_of_condition_key"] for r in aliases)
    assert all(r["current_baseline_first_head_measured"] for r in data["examples"])
    assert data["followup_policy"]["new_experiment_launched"] is False


def test_generation_count_tamper_is_not_presentation_only_relabel(actual_j_full):
    root, run, _ = actual_j_full
    audit = exporter.guided.audit_run(run, root=root, checkpoint="cpu_toy_only")
    config = exporter.old55.load(run / "artifacts/config_snapshot.json")
    asset = exporter.old55.load(run / "artifacts/original_cohort.json")
    rows = exporter.old55.load(run / "artifacts/response_ledger.json")
    attempts = exporter.old55.load(run / "artifacts/attempt_ledger.json")
    audit["n_generated_conditions"] += 1
    with pytest.raises(ValueError, match="generation_count"):
        exporter.presentation_data(
            audit, config, asset, rows, attempts, kind="j_guided", evidence={}
        )


@pytest.mark.parametrize(
    "gate",
    [
        "causal_protocol_gate",
        "technical_completed",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
        "FULL_all_member_hashes_verified",
    ],
)
def test_any_unverified_scientific_gate_excludes_run(actual_j_full, gate):
    root, run, _ = actual_j_full
    audit = exporter.guided.audit_run(run, root=root, checkpoint="cpu_toy_only")
    audit[gate] = False
    with pytest.raises(ValueError, match="scientific_audit"):
        exporter.presentation_data(audit, {}, {}, [], [], kind="j_guided", evidence={})


def test_completed_transport_alone_never_replaces_scientific_audit():
    with pytest.raises(ValueError, match="scientific_audit"):
        exporter.presentation_data(
            {"status": "computed", "technical_completed": True},
            {},
            {},
            [],
            [],
            kind="layer_causal",
            evidence={},
        )


def test_original_controller_failure_is_kept_separate_from_scientific_success(tmp_path):
    run = tmp_path / "results/runs/fixture"
    run.mkdir(parents=True)
    entry = {"id": "fixture", "config": "fixture.toml"}
    state = {
        "jobs": {
            "fixture": {
                "status": "failed",
                "error": "analysis returned 1",
                "fingerprint": exporter.fingerprint(entry),
                "run_dir": str(run),
            }
        }
    }
    untouched = copy.deepcopy(state)
    data = exporter.workflow_evidence(
        "fixture", run, root=tmp_path, plan={"jobs": [entry]}, state=state
    )
    assert data["original_controller_status"] == "failed"
    assert data["original_controller_error"] == "analysis returned 1"
    assert data["controller_success_inferred"] is False
    assert state == untouched


@pytest.mark.parametrize("mutation", ["fingerprint", "run", "missing"])
def test_wrong_controller_identity_is_not_silently_attached(tmp_path, mutation):
    run = tmp_path / "results/runs/fixture"
    run.mkdir(parents=True)
    entry = {"id": "fixture", "config": "fixture.toml"}
    row = {"status": "succeeded", "fingerprint": exporter.fingerprint(entry), "run_dir": str(run)}
    if mutation == "fingerprint":
        row["fingerprint"] = "wrong"
    elif mutation == "run":
        row["run_dir"] = str(tmp_path / "results/runs/other")
    state = {"jobs": {} if mutation == "missing" else {"fixture": row}}
    with pytest.raises(ValueError):
        exporter.workflow_evidence(
            "fixture", run, root=tmp_path, plan={"jobs": [entry]}, state=state
        )


def test_export_has_separate_immutable_directories_and_scope_ids(actual_j_full, tmp_path):
    root, run, _ = actual_j_full
    data = J_presentation_fixture(actual_j_full)
    paths = exporter.save_export(data, root=tmp_path)
    assert len(paths) == 4 and all("/j_guided/" in Path(p).as_posix() for p in paths)
    before = {p: Path(p).read_bytes() for p in paths}
    assert exporter.save_export(data, root=tmp_path) == paths
    assert {p: Path(p).read_bytes() for p in paths} == before
    changed_scope = copy.deepcopy(data["scope"])
    changed_scope["layer_zero_based"] = 63
    assert exporter.old55.digest(exporter.old55.encoded(changed_scope)) != (
        exporter.old55.digest(exporter.old55.encoded(data["scope"]))
    )
    assert json.loads(Path(paths[0]).read_bytes())["counts"]["actual_native_generations"] == 24
    assert b"alias_of_condition_key" in Path(paths[1]).read_bytes()


def test_output_cannot_escape_presentation_directory(actual_j_full, tmp_path):
    root, run, _ = actual_j_full
    data = J_presentation_fixture(actual_j_full)
    with pytest.raises(ValueError, match="presentation_directory"):
        exporter.save_export(data, root=tmp_path, output_root=tmp_path / "unrelated")


def test_post_audit_member_tamper_cannot_be_exported(actual_j_full, tmp_path):
    _, original, _ = actual_j_full
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("artifact_manifest.json", "response_ledger.json"):
        (artifacts / name).write_bytes((original / "artifacts" / name).read_bytes())
    (artifacts / "response_ledger.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="source_changed"):
        exporter.recheck_export_members(tmp_path, ["response_ledger.json"])


def test_unrelated_fp32_model_conditions_never_pool(actual_j_full):
    root, run, _ = actual_j_full
    audit = exporter.guided.audit_run(run, root=root, checkpoint="cpu_toy_only")
    config = exporter.old55.load(run / "artifacts/config_snapshot.json")
    config["model"]["dtype"] = "float32"
    with pytest.raises(ValueError, match="native27B"):
        exporter.presentation_data(audit, config, {}, [], [], kind="j_guided", evidence={})


def test_real_export_does_not_accept_mock_missing_gradient_source_archive(actual_j_full):
    root, run, _ = actual_j_full
    with pytest.raises(ValueError, match="gradient_source_archive"):
        exporter.read_new(run, root=root, checkpoint="cpu_toy_only")
