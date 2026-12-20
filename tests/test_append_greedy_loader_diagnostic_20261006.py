"""Independent CPU-only source/transport/immutability audits for loader metadata."""

from __future__ import annotations

import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import pinned_model_loader_diagnostic as diagnostic
from experiments.jobs import sae_domain_transfer_preflight as original
from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_loader_diagnostic_20261006 as builder
from scripts import cpu_audit_bridge

REAL_ROOT = Path(__file__).resolve().parents[1]
REAL_SOURCE_EVIDENCE = builder.source_evidence


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def source_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("loader_source")
    run = root / builder.SOURCE_RUN
    shutil.copytree(REAL_ROOT / builder.SOURCE_RUN, run)
    for relative in (original.COHORT_PATH,):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REAL_ROOT / relative).read_bytes())
    state = json.loads((REAL_ROOT / builder.STATE_PATH).read_bytes())
    key = Path(builder.SOURCE_RUN).name.split("_", 1)[1]
    source_state = {"jobs": {key: copy.deepcopy(state["jobs"][key])}}
    path = root / builder.STATE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(builder.encoded(source_state))
    return root


@pytest.fixture
def proposal_root(tmp_path, source_template, monkeypatch):
    evidence = REAL_SOURCE_EVIDENCE(source_template)
    monkeypatch.setattr(
        builder, "source_evidence", lambda *_args, **_kwargs: copy.deepcopy(evidence))
    path = tmp_path / original.COHORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((REAL_ROOT / original.COHORT_PATH).read_bytes())
    return tmp_path


def queue_file(root):
    previous = {"id": "previous", "config": "previous.toml"}
    (root / "previous.toml").write_text(
        '[run]\nname="previous"\njob="sae_causal_screen"\n', encoding="utf8")
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "greedy1006",
            "sessions": ["greedy1006-a"], "jobs": [previous]}
    path = root / "queue.json"
    path.write_bytes(builder.encoded(plan))
    return path


def test_actual_failed_source_full_receipt_retains_failure_and_unknown_cause(source_template):
    before = snapshot(source_template)
    evidence = REAL_SOURCE_EVIDENCE(source_template)
    assert evidence["source_status"] == "failed"
    assert type(evidence["original_cli_returncode"]) is int
    assert evidence["original_cli_returncode"] == 0
    assert evidence["remote_job_returncode"] == 1
    assert evidence["planned_generations"] == 594
    assert evidence["generated_responses"] == 0
    assert evidence["weights_revision_established"] is False
    assert evidence["cause_not_disambiguated_by_source"] is True
    assert evidence["loader_model_recipe"]["repo_id"] == original.MODEL
    assert evidence["loader_model_recipe"]["revision"] == original.MODEL_REVISION
    assert snapshot(source_template) == before


def test_pure_fixed_loader_proposal_has_two_files_one_job_and_no_science(proposal_root):
    before = snapshot(proposal_root)
    files, jobs = builder.build_inputs(proposal_root)
    repeated, again = builder.build_inputs(proposal_root)
    assert files == repeated and jobs == again
    assert snapshot(proposal_root) == before
    assert len(files) == 2 and len(jobs) == 1
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    inventory = json.loads(files[builder.INVENTORY_PATH])
    assert config["run"]["name"] == builder.NAME
    assert config["model"]["id"] == original.MODEL
    assert config["model"]["revision"] == original.MODEL_REVISION
    assert config["model"]["dtype"] == "bfloat16"
    assert config["model"]["attn_implementation"] == "sdpa"
    assert config["model"]["device_map"] == "auto"
    assert config["provenance"]["model_config_sha256"] == original.MODEL_CONFIG_SHA256
    assert inventory["weights_revision_established"] is False
    assert inventory["cause_not_disambiguated_by_source"] is True
    assert jobs[0]["id"] == builder.NAME
    assert jobs[0]["evaluation_role"] == builder.ROLE
    assert "sae" not in config
    assert "generation" not in config


def test_provenance_paths_name_assets_the_runtime_really_consumes(proposal_root):
    files, _ = builder.build_inputs(proposal_root)
    for relative, raw in files.items():
        path = proposal_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    validate_provenance_assets(config, proposal_root)


@pytest.mark.parametrize("relative_name", ["CONFIG_PATH", "INVENTORY_PATH"])
def test_changed_frozen_input_is_rejected_without_overwrite(proposal_root, relative_name):
    relative = getattr(builder, relative_name)
    path = proposal_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"external existing edit")
    before = snapshot(proposal_root)
    with pytest.raises(ValueError):
        builder.build_inputs(proposal_root)
    assert snapshot(proposal_root) == before


def test_default_prepare_writes_nothing_and_temp_apply_is_append_only_idempotent(proposal_root):
    queue = queue_file(proposal_root)
    before = snapshot(proposal_root)
    result = builder.prepare(queue, root=proposal_root)
    assert result["applied"] is False and snapshot(proposal_root) == before
    original_job = json.loads(queue.read_bytes())["jobs"][0]
    builder.prepare(queue, root=proposal_root, apply=True)
    fixed = snapshot(proposal_root)
    assert json.loads(queue.read_bytes())["jobs"][0] == original_job
    assert len(json.loads(queue.read_bytes())["jobs"]) == 2
    builder.prepare(queue, root=proposal_root, apply=True)
    assert snapshot(proposal_root) == fixed


def test_same_job_id_with_changed_definition_is_not_replaced(proposal_root):
    queue = queue_file(proposal_root)
    builder.prepare(queue, root=proposal_root, apply=True)
    plan = json.loads(queue.read_bytes())
    plan["jobs"][-1]["evaluation_role"] = "different_role"
    queue.write_bytes(builder.encoded(plan))
    before = snapshot(proposal_root)
    with pytest.raises(ValueError):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert snapshot(proposal_root) == before


def test_queue_cas_rejects_concurrent_edit_and_keeps_it(proposal_root, monkeypatch):
    queue = queue_file(proposal_root)
    validate = builder.validate_plan

    def changed(plan, root):
        validate(plan, root)
        existing = json.loads(queue.read_bytes())
        existing["external_change"] = True
        queue.write_bytes(builder.encoded(existing))

    monkeypatch.setattr(builder, "validate_plan", changed)
    with pytest.raises(ValueError, match="CAS_changed|queue_changed"):
        builder.prepare(queue, root=proposal_root, apply=True)
    plan = json.loads(queue.read_bytes())
    assert plan["external_change"] is True
    assert len(plan["jobs"]) == 1


def repack_source(run, changed_values):
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        members = {item.filename: archive.read(item.filename)
                   for item in archive.infolist() if not item.is_dir()}
    members.update({name: builder.encoded(value) for name, value in changed_values.items()})
    manifest = json.loads(members["artifact_manifest.json"])
    manifest["files"] = [{"name": name, "size": len(raw), "sha256": builder.sha256(raw)}
                         for name, raw in members.items() if name != "artifact_manifest.json"]
    members["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
            (run / "artifacts" / name).write_bytes(raw)
    raw = (run / "artifacts.zip").read_bytes()
    receipt_path = run / "collection_receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(archive_sha256=builder.sha256(raw), archive_bytes=len(raw))
    receipt["json_files"] = {name: {"size": len(content), "sha256": builder.sha256(content)}
                             for name, content in members.items() if name.endswith(".json")}
    receipt_path.write_bytes(builder.encoded(receipt))
    path = run / "exec_status.json"
    execution = json.loads(path.read_bytes())
    execution["archive_sha256"] = receipt["archive_sha256"]
    path.write_bytes(builder.encoded(execution))


def metadata_fixture():
    class NeverForwardModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_head = torch.nn.Linear(4096, 4, bias=False, dtype=torch.bfloat16)
            self.config = SimpleNamespace(
                _commit_hash=None, model_type="qwen3_5", _attn_implementation="sdpa",
                text_config=SimpleNamespace(
                    _commit_hash=original.MODEL_REVISION, model_type="qwen3_5_text",
                    hidden_size=4096, num_hidden_layers=32, _attn_implementation="sdpa"))
            self.generation_config = SimpleNamespace(
                renormalize_logits=False, watermarking_config=None)
            self.model = SimpleNamespace(language_model=SimpleNamespace(layers=[None] * 32))
            self.eval()
            for parameter in self.parameters():
                parameter.requires_grad_(False)

        def get_output_embeddings(self):
            return self.output_head

        def forward(self, *_args, **_kwargs):
            raise AssertionError("CPU fixture must never forward")

        def generate(self, *_args, **_kwargs):
            raise AssertionError("CPU fixture must never generate")

    model = NeverForwardModel()
    observations = diagnostic.config_observations(model.config)
    metadata = diagnostic.collect_metadata(
        model, before=observations, hf_config_after=copy.deepcopy(observations),
        config_proof={"repo_id": original.MODEL, "revision": original.MODEL_REVISION,
                      "config_sha256": original.MODEL_CONFIG_SHA256})
    metadata["package_provenance"] = {
        "transformers_version": "5.18.0", "distribution_direct_url_present": False,
        "distribution_vcs_commit_id": None, "distribution_vcs_commit_known": False,
        "original_failed_runtime_package_revision_unknown": True,
        "source_files": {key: {"available": False, "sha256": None, "module_name": None}
                         for key in ("model_class_module", "configuration_utils",
                                     "auto_factory", "modeling_utils")}}
    return metadata


def repack_target(run, values, *, manifest_updates=None):
    artifacts = run / "artifacts"
    members = {name: builder.encoded(value) for name, value in values.items()
               if name != "artifact_manifest.json"}
    members["job.log"] = b"DONE loader metadata diagnostic: zero forward and zero generation\n"
    manifest = {"run_name": builder.NAME, "job": diagnostic.JOB, "job_returncode": 0,
                "remote_run_dir": "/content/mindscopex_artifacts/" + builder.NAME,
                "files": [{"name": name, "size": len(raw), "sha256": builder.sha256(raw)}
                          for name, raw in members.items()]}
    if manifest_updates:
        manifest.update(manifest_updates)
    values["artifact_manifest.json"] = manifest
    members["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
            (artifacts / name).write_bytes(raw)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {"scope": "full", "archive_sha256": builder.sha256(archive_raw),
               "archive_bytes": len(archive_raw), "baseline_rows": 0, "intervention_rows": 0,
               "remote_file_manifest_available": True, "not_collected_from_full_manifest": [],
               "json_files": {name: {"size": len(raw), "sha256": builder.sha256(raw)}
                              for name, raw in members.items() if name.endswith(".json")}}
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(builder.encoded({
        "status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.encoded({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"]}))


@pytest.fixture
def complete_run(proposal_root):
    files, _ = builder.build_inputs(proposal_root)
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    evidence = json.loads(files[builder.INVENTORY_PATH])
    metadata = metadata_fixture()
    run = proposal_root / "results/runs" / ("20261006-160000_" + builder.NAME)
    (run / "artifacts").mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
        archive.writestr("experiments/jobs/pinned_model_loader_diagnostic.py",
                         (REAL_ROOT / "experiments/jobs/pinned_model_loader_diagnostic.py")
                         .read_bytes())
    runtime = {
        "model_id": original.MODEL, "requested_model_revision": original.MODEL_REVISION,
        "model_config_sha256": original.MODEL_CONFIG_SHA256, "requested_dtype": "torch.bfloat16",
        "requested_attention": "sdpa", "device_map": "auto",
        "loader_recipe": diagnostic.loader_recipe(), "forward_calls": 0, "generation_calls": 0,
        "sae_load_calls": 0, "weight_cast_calls": 0, "weights_revision_established": False,
        "model_training": False, "source_old_weights_revision_known": False,
    }
    values = {"config_snapshot.json": config, "runtime.json": runtime,
              "loader_metadata.json": metadata, "source_evidence.json": evidence,
              "summary.json": diagnostic.diagnostic_summary(
                  metadata, complete=True, elapsed_seconds=1.0),
              "progress.json": {"complete": True, "failed": False, "stage": "complete",
                                "completed": 1, "total": 1, "n_baselines": 0, "n_responses": 0,
                                "generated_responses": 0},
              "baselines.json": [], "responses.json": []}
    repack_target(run, values)
    return run, values, proposal_root


def test_complete_zero_generation_metadata_is_readonly_and_not_weight_integrity(complete_run):
    run, _values, root = complete_run
    before = snapshot(root)
    proof = builder.audit_run(run, root=root)
    assert proof["weights_revision_established"] is False
    assert snapshot(root) == before


@pytest.mark.parametrize("status", ["missing", "nonmatching", "matched",
                                    "invalid_metadata_type_or_format"])
def test_commit_metadata_observations_never_establish_loaded_weight_revision(complete_run, status):
    run, values, root = complete_run
    metadata = values["loader_metadata.json"]
    for field in ("hf_config_before_model_load", "hf_config_after_model_load",
                  "model_config_after_model_load"):
        metadata[field]["outer_commit"] = {
            "attribute_present": True,
            "value": (original.MODEL_REVISION if status == "matched"
                      else "0" * 40 if status == "nonmatching" else None),
            "status": status,
        }
    flags = metadata["cause_flags"]
    flags["outer_commit_status"] = status
    flags["legacy_outer_commit_check_would_match"] = status == "matched"
    flags["legacy_combined_guard_would_match"] = status == "matched"
    values["summary.json"] = diagnostic.diagnostic_summary(
        metadata, complete=True, elapsed_seconds=1.0)
    repack_target(run, values)
    proof = builder.audit_run(run, root=root)
    assert proof["weights_revision_established"] is False


def test_observed_non_bf16_head_is_retained_as_diagnostic_not_silently_cast(complete_run):
    run, values, root = complete_run
    metadata = values["loader_metadata.json"]
    metadata["output_head_dtype"] = "torch.float32"
    metadata["dtype_summary"] = {
        "parameter_tensor_count_by_dtype": {"torch.float32": 1},
        "parameter_elements_by_dtype": {"torch.float32": 4 * 4096}}
    flags = metadata["cause_flags"]
    flags["head_is_bfloat16"] = False
    flags["legacy_head_check_would_match"] = False
    flags["legacy_combined_guard_would_match"] = False
    values["summary.json"] = diagnostic.diagnostic_summary(
        metadata, complete=True, elapsed_seconds=1.0)
    repack_target(run, values)
    proof = builder.audit_run(run, root=root)
    assert proof["weights_revision_established"] is False


@pytest.mark.parametrize("mutation", [
    "recipe_forward", "recipe_dtype", "runtime_model", "runtime_revision",
    "runtime_dtype", "runtime_forward_bool", "runtime_generate_one", "runtime_sae_load",
    "runtime_cast", "runtime_scientific", "metadata_generation", "metadata_cast",
    "metadata_config_sha", "metadata_config_repo", "metadata_config_revision",
    "metadata_commit_flag", "metadata_combined_flag", "metadata_scientific_flag",
    "metadata_training", "metadata_unfrozen", "summary_generations_bool", "summary_generated",
    "summary_scientific", "summary_original_reclassified", "summary_cause_drift",
    "summary_elapsed_negative", "summary_elapsed_nan", "progress_completed_bool",
    "progress_total_float", "progress_complete_false", "baseline_nonempty", "response_nonempty",
    "source_proof_drift", "manifest_run", "manifest_job", "manifest_dir", "manifest_rc_bool",
    "receipt_scope", "receipt_baselines_bool", "receipt_responses_float", "receipt_size_float",
    "exec_bool", "missing_metadata", "source_zip_config", "source_zip_inventory",
    "package_direct_url_flag", "package_known_flag", "package_commit", "package_version",
    "package_missing_source", "package_source_available", "package_source_sha",
    "package_source_false_sha", "commit_status", "commit_value", "commit_present",
    "package_module_url", "metadata_class_url", "metadata_shape_bool", "metadata_count_bool",
])
def test_target_typed_zero_operation_and_metadata_claims_fail_closed(complete_run, mutation):
    run, values, root = complete_run
    metadata = values["loader_metadata.json"]
    runtime = values["runtime.json"]
    summary = values["summary.json"]
    manifest_updates = None
    if mutation.startswith("recipe_"):
        recipe = metadata["requested_loader_recipe"]
        if mutation == "recipe_forward":
            recipe["forward_calls"] = 1
        else:
            recipe["auto_model_kwargs"]["torch_dtype"] = "torch.float32"
    elif mutation.startswith("runtime_"):
        field, replacement = {
            "runtime_model": ("model_id", "different-model"),
            "runtime_revision": ("requested_model_revision", "main"),
            "runtime_dtype": ("requested_dtype", "torch.float32"),
            "runtime_forward_bool": ("forward_calls", False),
            "runtime_generate_one": ("generation_calls", 1),
            "runtime_sae_load": ("sae_load_calls", 1),
            "runtime_cast": ("weight_cast_calls", 1),
            "runtime_scientific": ("weights_revision_established", True),
        }[mutation]
        runtime[field] = replacement
    elif mutation.startswith("package_"):
        package = metadata["package_provenance"]
        if mutation == "package_direct_url_flag":
            package["distribution_direct_url_present"] = 0
        elif mutation == "package_known_flag":
            package["distribution_vcs_commit_known"] = True
        elif mutation == "package_commit":
            package.update(distribution_vcs_commit_id="https://private.invalid/token",
                           distribution_vcs_commit_known=True)
        elif mutation == "package_version":
            package["transformers_version"] = "https://private.invalid/token"
        elif mutation == "package_missing_source":
            package["source_files"].pop("auto_factory")
        elif mutation == "package_source_available":
            package["source_files"]["auto_factory"]["available"] = 0
        elif mutation == "package_source_sha":
            package["source_files"]["auto_factory"].update(available=True, sha256="not_sha")
        elif mutation == "package_source_false_sha":
            package["source_files"]["auto_factory"]["sha256"] = "0" * 64
        elif mutation == "package_module_url":
            package["source_files"]["auto_factory"]["module_name"] = "https://private.invalid/token"
    elif mutation.startswith("commit_"):
        observation = metadata["model_config_after_model_load"]["outer_commit"]
        field, replacement = {
            "commit_status": ("status", "matched"),
            "commit_value": ("value", "secret-value-not-commit"),
            "commit_present": ("attribute_present", 1),
        }[mutation]
        observation[field] = replacement
    elif mutation.startswith("metadata_"):
        if mutation in {"metadata_generation", "metadata_cast", "metadata_training",
                        "metadata_unfrozen", "metadata_class_url", "metadata_shape_bool"}:
            field, replacement = {
                "metadata_generation": ("generation_calls", 1),
                "metadata_cast": ("weight_cast_calls", 1),
                "metadata_training": ("model_training", True),
                "metadata_unfrozen": ("all_parameters_frozen", False),
                "metadata_class_url": ("model_class", "https://private.invalid/token"),
                "metadata_shape_bool": ("output_head_shape", [True, 4096]),
            }[mutation]
            metadata[field] = replacement
        elif mutation == "metadata_count_bool":
            metadata["dtype_summary"]["parameter_tensor_count_by_dtype"]["torch.bfloat16"] = True
        elif mutation.startswith("metadata_config_"):
            field, replacement = {
                "metadata_config_sha": ("config_sha256", "0" * 64),
                "metadata_config_repo": ("repo_id", "different-model"),
                "metadata_config_revision": ("revision", "main"),
            }[mutation]
            metadata["pinned_config_proof"][field] = replacement
        else:
            field = {"metadata_commit_flag": "legacy_outer_commit_check_would_match",
                     "metadata_combined_flag": "legacy_combined_guard_would_match",
                     "metadata_scientific_flag": "scientific_pass"}[mutation]
            metadata["cause_flags"][field] = True
    elif mutation.startswith("summary_"):
        if mutation == "summary_cause_drift":
            summary["cause_flags"]["scientific_pass"] = True
        else:
            field, replacement = {
                "summary_generations_bool": ("total_generated_responses", False),
                "summary_generated": ("total_generated_responses", 1),
                "summary_scientific": ("scientific_pass", True),
                "summary_original_reclassified": ("original_preflight_reclassified", True),
                "summary_elapsed_negative": ("elapsed_seconds", -1.0),
                "summary_elapsed_nan": ("elapsed_seconds", float("nan")),
            }[mutation]
            summary[field] = replacement
    elif mutation.startswith("progress_"):
        field, replacement = {
            "progress_completed_bool": ("completed", True),
            "progress_total_float": ("total", 1.0),
            "progress_complete_false": ("complete", False),
        }[mutation]
        values["progress.json"][field] = replacement
    elif mutation in {"baseline_nonempty", "response_nonempty"}:
        name = "baselines.json" if mutation == "baseline_nonempty" else "responses.json"
        values[name] = [{"case_id": "unexpected-generation"}]
    elif mutation == "source_proof_drift":
        values["source_evidence.json"]["archive_sha256"] = "0" * 64
    elif mutation.startswith("manifest_"):
        field, replacement = {
            "manifest_run": ("run_name", "foreign"), "manifest_job": ("job", "foreign"),
            "manifest_dir": ("remote_run_dir", "/content/mindscopex_artifacts/foreign"),
            "manifest_rc_bool": ("job_returncode", False),
        }[mutation]
        manifest_updates = {field: replacement}
    elif mutation == "missing_metadata":
        values.pop("loader_metadata.json")
        (run / "artifacts/loader_metadata.json").unlink()
    elif mutation.startswith("source_zip_"):
        with zipfile.ZipFile(run / "source.zip") as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        name = (builder.CONFIG_PATH if mutation == "source_zip_config"
                else builder.INVENTORY_PATH)
        members[name] += b"\nchanged"
        with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in members.items():
                archive.writestr(name, raw)
    repack_target(run, values, manifest_updates=manifest_updates)
    if mutation.startswith("receipt_"):
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        field, replacement = {
            "receipt_scope": ("scope", "critical_json"),
            "receipt_baselines_bool": ("baseline_rows", False),
            "receipt_responses_float": ("intervention_rows", 0.0),
            "receipt_size_float": ("archive_bytes", float(receipt["archive_bytes"])),
        }[mutation]
        receipt[field] = replacement
        path.write_bytes(builder.encoded(receipt))
    elif mutation == "exec_bool":
        path = run / "exec_status.json"
        execution = json.loads(path.read_bytes())
        execution["returncode"] = False
        path.write_bytes(builder.encoded(execution))
    with pytest.raises((ValueError, KeyError, AssertionError)):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize("mutation", [
    "scope", "receipt_sha", "archive_size_float", "exec_bool", "exec_no_failure",
    "state_success", "state_foreign_config", "manifest_run", "manifest_job", "manifest_dir",
    "manifest_rc_bool", "manifest_rc_zero", "summary_reason", "summary_stage",
    "summary_generated_float", "summary_generated_bool", "summary_generated_one",
    "summary_planned_float", "summary_status", "summary_scientific_claim",
    "progress_completed_bool", "progress_total_float", "progress_not_failed",
    "progress_wrong_stage", "progress_complete", "baseline_nonempty", "response_nonempty",
    "source_zip_cohort", "source_zip_job", "submitted_config",
])
def test_source_semantic_failure_gate_rejects_mutations_even_after_rehash(
    source_template, tmp_path, mutation,
):
    root = tmp_path / "source_mutation"
    shutil.copytree(source_template, root)
    run = root / builder.SOURCE_RUN
    if mutation in {"scope", "receipt_sha", "archive_size_float"}:
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        if mutation == "scope":
            receipt["scope"] = "critical_json"
        elif mutation == "receipt_sha":
            receipt["archive_sha256"] = "0" * 64
        else:
            receipt["archive_bytes"] = float(receipt["archive_bytes"])
        path.write_bytes(builder.encoded(receipt))
    elif mutation.startswith("exec_"):
        path = run / "exec_status.json"
        execution = json.loads(path.read_bytes())
        execution["returncode"] = False if mutation == "exec_bool" else 0
        if mutation == "exec_no_failure":
            execution["failure_codes"] = []
        path.write_bytes(builder.encoded(execution))
    elif mutation.startswith("state_"):
        path = root / builder.STATE_PATH
        state = json.loads(path.read_bytes())
        row = next(iter(state["jobs"].values()))
        if mutation == "state_success":
            row["status"] = "succeeded"
        else:
            row["config"] = "experiments/configs/another.toml"
        path.write_bytes(builder.encoded(state))
    elif mutation.startswith("manifest_"):
        value = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
        field, replacement = {
            "manifest_run": ("run_name", "foreign"), "manifest_job": ("job", "foreign"),
            "manifest_dir": ("remote_run_dir", "/content/mindscopex_artifacts/foreign"),
            "manifest_rc_bool": ("job_returncode", True),
            "manifest_rc_zero": ("job_returncode", 0),
        }[mutation]
        value[field] = replacement
        repack_source(run, {"artifact_manifest.json": value})
    elif mutation.startswith("summary_"):
        value = json.loads((run / "artifacts/summary.json").read_bytes())
        field, replacement = {
            "summary_reason": ("failure_reason_code", "other_failure"),
            "summary_stage": ("failure_stage", "sae_load"),
            "summary_generated_float": ("total_generated_responses", 0.0),
            "summary_generated_bool": ("total_generated_responses", False),
            "summary_generated_one": ("total_generated_responses", 1),
            "summary_planned_float": ("planned_generations", 594.0),
            "summary_status": ("status", "complete"),
            "summary_scientific_claim": ("scientific_sae_trust_established", True),
        }[mutation]
        value[field] = replacement
        repack_source(run, {"summary.json": value})
    elif mutation.startswith("progress_"):
        value = json.loads((run / "artifacts/progress.json").read_bytes())
        field, replacement = {
            "progress_completed_bool": ("completed", False),
            "progress_total_float": ("total", 594.0),
            "progress_not_failed": ("failed", False),
            "progress_wrong_stage": ("stage", "baseline"),
            "progress_complete": ("complete", True),
        }[mutation]
        value[field] = replacement
        repack_source(run, {"progress.json": value})
    elif mutation in {"baseline_nonempty", "response_nonempty"}:
        name = "baselines.json" if mutation == "baseline_nonempty" else "responses.json"
        repack_source(run, {name: [{"case_id": "some_generated_case"}]})
    elif mutation.startswith("source_zip_"):
        with zipfile.ZipFile(run / "source.zip") as archive:
            members = {item.filename: archive.read(item.filename)
                       for item in archive.infolist() if not item.is_dir()}
        name = (original.COHORT_PATH if mutation == "source_zip_cohort"
                else "experiments/jobs/sae_domain_transfer_preflight.py")
        members[name] += b"\n# source changed\n"
        with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in members.items():
                archive.writestr(name, raw)
    elif mutation == "submitted_config":
        path = run / "config.toml"
        path.write_bytes(path.read_bytes().replace(b'bfloat16', b'float32'))
    with pytest.raises((ValueError, KeyError, AssertionError)):
        REAL_SOURCE_EVIDENCE(root)


def test_job_ast_has_no_generation_forward_or_dtype_mutation_calls():
    path = REAL_ROOT / "experiments/jobs/pinned_model_loader_diagnostic.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    forbidden = {"generate", "forward", "to", "float", "half", "bfloat16", "load_pinned_sae"}
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr in forbidden]
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and node.module and "qwen_scope" in node.module]


@pytest.mark.parametrize("replacement", [
    b'torch_dtype=torch.float32', b'attn_implementation="eager"',
    b'revision="main"', b'trust_remote_code=False',
])
def test_archived_loader_ast_rejects_changed_loader_arguments_without_execution(replacement):
    source = (REAL_ROOT / builder.SOURCE_RUN / "source.zip")
    with zipfile.ZipFile(source) as archive:
        raw = archive.read(builder.SOURCE_JOB_PATH)
    builder.verify_source_loader_ast(raw)
    if replacement.startswith(b"torch_dtype"):
        old = b"torch_dtype=torch.bfloat16"
    elif replacement.startswith(b"attn_implementation"):
        old = b'attn_implementation="sdpa"'
    elif replacement.startswith(b"revision"):
        old = b"revision=MODEL_REVISION"
    else:
        old = b"trust_remote_code=True"
    assert old in raw
    with pytest.raises(ValueError):
        builder.verify_source_loader_ast(raw.replace(old, replacement))


def test_cpu_bridge_routes_only_existing_run_audits_before_experiment_imports():
    relative = "scripts/append_greedy_loader_diagnostic_20261006.py"
    script = cpu_audit_bridge.WSL_ROOT + "/" + relative
    run = cpu_audit_bridge.WSL_ROOT + "/results/runs/loader_readonly_fixture"
    command = cpu_audit_bridge.bridge_command(script, ["--audit-run", run])
    assert command[-2] == "--audit-run"
    assert command[-1].endswith("loader_readonly_fixture")
    with pytest.raises(cpu_audit_bridge.AuditBridgeRefused):
        cpu_audit_bridge.bridge_command(script, ["--apply"])
    tree = ast.parse((REAL_ROOT / relative).read_text(encoding="utf8"))
    bridge_line = min(node.lineno for node in ast.walk(tree)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                      and node.func.id == "maybe_bridge_audit")
    experiment_line = min(node.lineno for node in tree.body
                          if isinstance(node, ast.ImportFrom) and node.module
                          and node.module.startswith("experiments."))
    assert bridge_line < experiment_line


def test_real_source_pure_proposals_match_across_python_hash_seeds(source_template):
    before = snapshot(source_template)
    code = (
        "import hashlib,json,sys;from pathlib import Path;"
        "from scripts import append_greedy_loader_diagnostic_20261006 as b;"
        "files,jobs=b.build_inputs(Path(sys.argv[1]));"
        "print(json.dumps({'files':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()},"
        "'jobs':jobs},sort_keys=True))"
    )
    outputs = []
    for hash_seed in (1, 98765):
        environment = dict(os.environ)
        environment.update(PYTHONHASHSEED=str(hash_seed), CUDA_VISIBLE_DEVICES="",
                           PYTHONUTF8="1", PYTHONIOENCODING="utf8")
        completed = subprocess.run(
            [sys.executable, "-c", code, str(source_template)], cwd=REAL_ROOT,
            env=environment, shell=False, check=True, capture_output=True,
            text=True, timeout=30)
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1]
    assert snapshot(source_template) == before


def test_existing_semantically_equal_reordered_evidence_preserves_exact_bytes(proposal_root):
    files, _ = builder.build_inputs(proposal_root)
    evidence = json.loads(files[builder.INVENTORY_PATH])

    def reorder(value):
        if isinstance(value, dict):
            return {key: reorder(value[key]) for key in sorted(value, reverse=True)}
        if isinstance(value, list):
            return [reorder(item) for item in value]
        return value

    reordered = (json.dumps(reorder(evidence), ensure_ascii=False, indent=2) + "\n").encode()
    assert reordered != files[builder.INVENTORY_PATH]
    path = proposal_root / builder.INVENTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(reordered)
    preserved, jobs = builder.build_inputs(proposal_root)
    assert preserved[builder.INVENTORY_PATH] == reordered
    config = tomllib.loads(preserved[builder.CONFIG_PATH].decode())
    assert config["provenance"]["case_selection_sha256"] == builder.sha256(reordered)
    config_path = proposal_root / builder.CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_bytes(preserved[builder.CONFIG_PATH])
    before = snapshot(proposal_root)
    again, repeated = builder.build_inputs(proposal_root)
    assert again == preserved and repeated == jobs
    assert snapshot(proposal_root) == before
