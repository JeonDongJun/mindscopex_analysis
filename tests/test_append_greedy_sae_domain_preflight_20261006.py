"""Independent immutable 9B preflight proposal/full-collection CPU audits."""

from __future__ import annotations

import ast
import copy
import json
import tomllib
import zipfile
from pathlib import Path

import pytest
import torch
from test_sae_domain_transfer_preflight import audit_fixture as small_audit_fixture

from experiments.jobs import sae_domain_transfer_preflight as preflight
from scripts import append_greedy_cat_norm_diagnostic_20261006 as verified
from scripts import append_greedy_sae_domain_preflight_20261006 as builder
from scripts import cpu_audit_bridge

REAL_VERIFIED_PAYLOADS = verified.verified_payloads
REAL_ROOT = builder.ROOT


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def proposal_root(tmp_path):
    path = tmp_path / builder.COHORT_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((REAL_ROOT / builder.COHORT_PATH).read_bytes())
    return tmp_path


def repack(run, values, *, manifest_updates=None):
    artifacts = run / "artifacts"
    raw = {p.name: p.read_bytes() for p in artifacts.glob("*.pt")}
    raw.update({name: builder.encoded(value) for name, value in values.items()
                if name != "artifact_manifest.json"})
    manifest = {"run_name": builder.NAME, "job": "sae_domain_transfer_preflight",
                "job_returncode": 0,
                "remote_run_dir": "/content/mindscopex_artifacts/" + builder.NAME,
                "files": [
                    {"name": name, "size": len(content), "sha256": builder.sha256(content)}
                    for name, content in raw.items()]}
    if manifest_updates:
        manifest.update(manifest_updates)
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    values["artifact_manifest.json"] = manifest
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, content in raw.items():
            archive.writestr(name, content)
            (artifacts / name).write_bytes(content)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {"scope": "full", "archive_sha256": builder.sha256(archive_raw),
               "archive_bytes": len(archive_raw), "baseline_rows": len(values["baselines.json"]),
               "intervention_rows": len(values["responses.json"]), "json_files": {
                   name: {"size": len(content), "sha256": builder.sha256(content)}
                   for name, content in raw.items() if name.endswith(".json")}}
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(builder.encoded({
        "status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.encoded({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"]}))


@pytest.fixture
def complete_run(proposal_root, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", proposal_root)
    run, values = small_audit_fixture(proposal_root, monkeypatch)
    monkeypatch.setattr(verified, "verified_payloads", REAL_VERIFIED_PAYLOADS)
    repack(run, values)
    return run, values, proposal_root


def audit(context):
    run, _values, root = context
    return builder.audit_run(run, root=root)


def test_exact_common66_whole_matrix_and_fixed_public_pins(proposal_root):
    before = snapshot(proposal_root)
    files, jobs = builder.build_inputs(proposal_root)
    repeated, again = builder.build_inputs(proposal_root)
    assert files == repeated and jobs == again
    assert snapshot(proposal_root) == before
    assert len(files) == 2 and len(jobs) == 1
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    inventory = json.loads(files[builder.INVENTORY_PATH])
    source = json.loads((proposal_root / builder.COHORT_PATH).read_bytes())
    actual = {row["case_id"]: row for row in inventory["cases"]}
    for pair in source["pairs"]:
        for condition in ("trap", "clean"):
            original = pair[condition]
            assert actual[original["case_id"]]["condition"] == condition
            assert all(actual[original["case_id"]][field] == original[field]
                       for field in ("prompt", "correct_answer", "lure_answer"))
    assert len(actual) == 66
    assert len(source["pairs"]) == 30
    assert len({p["semantic_group"] for p in source["pairs"]}) == 28
    assert len([r for r in actual.values() if r["condition"] == "numeric_control"]) == 6
    assert config["sae"]["layers"] == [15, 23, 27, 31]
    assert config["model"]["revision"] == preflight.MODEL_REVISION
    assert config["sae"]["revision"] == preflight.SAE_REVISION
    assert config["provenance"]["model_config_sha256"] == preflight.MODEL_CONFIG_SHA256
    assert config["provenance"]["sae_config_sha256"] == preflight.SAE_CONFIG_SHA256
    assert config["provenance"]["sae_checkpoint_lfs_sha256_in_layer_order"] == [
        preflight.SAE_FILE_SHA256[layer] for layer in preflight.LAYERS]
    assert config["sae"]["training_model_id"] != config["model"]["id"]
    assert config["sae"]["dtype"] == "float32" and config["sae"]["device"] == "cpu"
    assert config["diagnostic"]["signed_topk_no_relu"] is True
    assert config["diagnostic"]["decoder_bias_included"] is True
    assert config["diagnostic"]["max_full_sae_layers_in_memory"] == 1
    assert jobs[0]["expected_total_generated_responses"] == 66 + 66 * 4 * 2 == 594
    assert jobs[0]["expected_identity_responses"] == 264
    assert jobs[0]["expected_reconstruction_responses"] == 264
    assert jobs[0]["automatic_reuse_allowed"] is False
    assert jobs[0]["feature_selection_allowed"] is False


@pytest.mark.parametrize("path_kind", ["cohort", "inventory", "config"])
def test_changed_same_name_frozen_inputs_are_never_overwritten(proposal_root, path_kind):
    files, _ = builder.build_inputs(proposal_root)
    relative = {"cohort": builder.COHORT_PATH, "inventory": builder.INVENTORY_PATH,
                "config": builder.CONFIG_PATH}[path_kind]
    path = proposal_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"changed")
    before = snapshot(proposal_root)
    with pytest.raises(ValueError):
        builder.build_inputs(proposal_root)
    assert snapshot(proposal_root) == before
    assert len(files) == 2


def queue_file(root):
    (root / "dummy.toml").write_text('[run]\nname="dummy"\njob="sae_causal_screen"\n')
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "greedy1006",
            "sessions": ["greedy1006-a"], "jobs": [{"id": "dummy", "config": "dummy.toml"}]}
    path = root / "queue.json"
    path.write_bytes(builder.encoded(plan))
    return path


def test_prepare_default_writes0_and_temp_append_is_idempotent(proposal_root):
    queue = queue_file(proposal_root)
    before = snapshot(proposal_root)
    assert builder.prepare(queue, root=proposal_root)["applied"] is False
    assert snapshot(proposal_root) == before
    applied = builder.prepare(queue, root=proposal_root, apply=True)
    assert applied["resulting_jobs"] == 2
    fixed = snapshot(proposal_root)
    assert builder.prepare(queue, root=proposal_root, apply=True)["resulting_jobs"] == 2
    assert snapshot(proposal_root) == fixed


def test_append_rejects_changed_registered_same_id(proposal_root):
    queue = queue_file(proposal_root)
    builder.prepare(queue, root=proposal_root, apply=True)
    plan = json.loads(queue.read_bytes())
    plan["jobs"][-1]["expected_total_generated_responses"] = 1
    queue.write_bytes(builder.encoded(plan))
    before = queue.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert queue.read_bytes() == before


def test_prepare_cas_rejects_live_queue_changed_during_validation(proposal_root, monkeypatch):
    queue = queue_file(proposal_root)
    original = builder.validate_plan

    def validate(plan, root):
        original(plan, root)
        current = json.loads(queue.read_bytes())
        current["audit_change"] = True
        queue.write_bytes(builder.encoded(current))

    monkeypatch.setattr(builder, "validate_plan", validate)
    with pytest.raises(ValueError, match="Queue changed"):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert len(json.loads(queue.read_bytes())["jobs"]) == 1


def test_complete_full_receipt_audit_is_descriptive_only(complete_run):
    before = snapshot(complete_run[2])
    proof = audit(complete_run)
    assert proof["total_generations"] == 594
    assert proof["identity"] == 264 and proof["reconstruction"] == 264
    assert proof["scientific_sae_trust_established"] is False
    assert proof["causal_interpretation_allowed"] is False
    assert proof["automatic_reuse_allowed"] is False
    assert proof["feature_selection_allowed"] is False
    assert snapshot(complete_run[2]) == before


@pytest.mark.parametrize("mutation", [
    "missing_arm", "duplicate_arm", "unknown_case", "tokens", "raw", "seed", "revision",
    "dictionary_revision", "dictionary_sha", "topk_duplicate", "topk_count", "bias",
    "relu", "metric", "state_shape", "state_dtype", "replacement_cast", "tensor_sha",
    "identity_hash", "identity_checks", "partial", "causal_claim", "source_sha",
    "source_inventory", "receipt_scope", "receipt_sha", "model_config", "backend",
    "manifest_returncode", "manifest_job", "manifest_run", "layer_float", "type", "group",
    "manifest_returncode_bool", "progress_float", "sae_layer_float", "sae_topk_float",
])
def test_full_audit_rejects_mutated_evidence(complete_run, mutation):
    run, values, _root = complete_run
    row = values["responses.json"][0]
    cid, layer = row["case_id"], row["layer"]
    manifest = None
    if mutation == "missing_arm":
        values["responses.json"].pop()
    elif mutation == "duplicate_arm":
        values["responses.json"][-1] = copy.deepcopy(row)
    elif mutation == "unknown_case":
        row["case_id"] = "foreign"
    elif mutation == "tokens":
        row["generated_token_ids"] = [6, 248044]
    elif mutation == "raw":
        row["raw_text"] = "explanation"
    elif mutation == "seed":
        row["seed"] = True
    elif mutation == "revision":
        values["runtime.json"]["model_revision"] = "main"
    elif mutation == "dictionary_revision":
        values["sae_provenance.json"][0]["revision"] = "main"
    elif mutation == "dictionary_sha":
        values["sae_provenance.json"][0]["file_sha256"] = "0" * 64
    elif mutation in {"topk_duplicate", "topk_count"}:
        sparse = values["retained_topk_activations.json"][str(layer)][cid]
        if mutation == "topk_duplicate":
            sparse["indices"][-1] = 0
        else:
            sparse["indices"].pop()
    elif mutation == "bias":
        values["reconstruction_metrics.json"][0]["decoder_bias_included"] = False
    elif mutation == "relu":
        values["reconstruction_metrics.json"][0]["relu_applied"] = True
    elif mutation == "metric":
        values["reconstruction_metrics.json"][0]["error_l2"] = 999.0
    elif mutation in {"state_shape", "state_dtype", "replacement_cast"}:
        name = "states.pt" if mutation != "replacement_cast" else "replacement_states_bf16.pt"
        path = run / "artifacts" / name
        states = torch.load(path, weights_only=True)
        if mutation == "state_shape":
            states[layer][cid] = states[layer][cid][:-1]
        elif mutation == "state_dtype":
            states[layer][cid] = states[layer][cid].float()
        else:
            states[layer][cid][0] = 1
        torch.save(states, path)
    elif mutation == "identity_hash":
        row["actual_prefill_state_sha256"] = "0" * 64
    elif mutation == "identity_checks":
        values["identity_audit.json"]["checks"].pop()
    elif mutation == "partial":
        values["progress.json"]["complete"] = False
    elif mutation == "causal_claim":
        row["causal_interpretation_allowed"] = True
    elif mutation == "source_sha":
        values["runtime.json"]["job_source_sha256"] = "0" * 64
    elif mutation == "source_inventory":
        with zipfile.ZipFile(run / "source.zip", "a") as archive:
            archive.writestr("foreign", b"not an approved inventory")
            archive.writestr(builder.INVENTORY_PATH, b"{}")
    elif mutation in {"model_config", "backend"}:
        key, value = ("config_sha256", "0" * 64) if mutation == "model_config" else (
            "attn_implementation_actual", "eager")
        values["runtime.json"]["model_provenance"][key] = value
    elif mutation == "manifest_returncode_bool":
        manifest = {"job_returncode": False}
    elif mutation.startswith("manifest_"):
        key, value = {"manifest_returncode": ("job_returncode", 1),
                      "manifest_job": ("job", "other"),
                      "manifest_run": ("run_name", "foreign")}[mutation]
        manifest = {key: value}
    elif mutation == "layer_float":
        row["layer"] = float(layer)
    elif mutation == "type":
        row["target_type"] = "misclassified"
    elif mutation == "group":
        row["semantic_group"] = "foreign family"
    elif mutation == "progress_float":
        values["progress.json"]["completed"] = 594.0
    elif mutation == "sae_layer_float":
        values["sae_provenance.json"][0]["layer"] = 15.0
    elif mutation == "sae_topk_float":
        values["sae_provenance.json"][0]["top_k"] = 50.0
    repack(run, values, manifest_updates=manifest)
    if mutation in {"receipt_scope", "receipt_sha"}:
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["scope" if mutation == "receipt_scope" else "archive_sha256"] = (
            "critical_json" if mutation == "receipt_scope" else "0" * 64)
        path.write_bytes(builder.encoded(receipt))
    elif mutation == "tensor_sha":
        torch.save({}, run / "artifacts/states.pt")
    with pytest.raises((ValueError, KeyError)):
        audit(complete_run)


@pytest.mark.parametrize("mode", ["invalid", "truncated"])
def test_reconstruction_failures_remain_whole594_descriptive_denominator(complete_run, mode):
    run, values, _root = complete_run
    row = next(r for r in values["responses.json"] if r["arm"] == "reconstruction_only")
    row.update(valid_complete_answer=False, answer_label=mode)
    if mode == "invalid":
        row["raw_text"] = "not a number"
    else:
        row.update(generated_token_ids=[5] * 64, output_tokens=64,
                   ended_with_eos=False, hit_max_tokens=True)
    values["summary.json"] = preflight.descriptive_summary(
        values["baselines.json"], values["responses.json"], values["reconstruction_metrics.json"],
        complete=True, identity_checks=values["identity_audit.json"]["checks"])
    repack(run, values)
    proof = audit(complete_run)
    assert proof["total_generations"] == 594
    assert proof["responses"] == 528
    assert proof["scientific_sae_trust_established"] is False
    assert proof["descriptive_summary"]["layers"]["15"][
        "reconstruction_invalid" if mode == "invalid" else "reconstruction_truncated"] == 1


@pytest.mark.parametrize("flag", ["--audit-run", "--analyze-run"])
def test_cpu_bridge_routes_only_existing_audit_forms(flag):
    argv = cpu_audit_bridge.bridge_command(
        "scripts/append_greedy_sae_domain_preflight_20261006.py",
        [flag, "results/runs/test-preflight"],
    )
    assert argv[0] == "/mnt/d/dev/colab/.venv/Scripts/python.exe"
    assert argv[2] == flag
    assert argv[3] == "D:\\dev\\colab\\results\\runs\\test-preflight"


@pytest.mark.parametrize("argv", [[], ["--apply"], ["--queue", "queue.json"],
                                     ["--audit-run", "results/runs/test", "--apply"]])
def test_cpu_bridge_never_routes_preparation_or_remote_jobs(argv):
    with pytest.raises(cpu_audit_bridge.AuditBridgeRefused):
        cpu_audit_bridge.bridge_command(
            "scripts/append_greedy_sae_domain_preflight_20261006.py", argv)


def test_cpu_bridge_hook_precedes_experiment_imports():
    tree = ast.parse(Path(builder.__file__).read_text(encoding="utf8"))
    route_index = next(index for index, node in enumerate(tree.body)
                       if isinstance(node, ast.If)
                       and "maybe_bridge_audit" in ast.unparse(node))
    first_job_import = next(index for index, node in enumerate(tree.body)
                            if isinstance(node, ast.ImportFrom)
                            and (node.module or "").startswith("experiments."))
    assert route_index < first_job_import
