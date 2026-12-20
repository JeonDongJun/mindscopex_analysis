"""Propose ONE zero-generation diagnostic without changing the failed preflight.

Default is pure/read-only. --apply creates two new immutable inputs and appends
one job. A failed source is a reference, never a dependency requiring success.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_layer_discovery_20261006 import render_toml  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

NAME = "research_20261006_greedy_9b_loader_metadata_diagnostic"
JOB = "pinned_model_loader_diagnostic"
ROLE = "development_zero_generation_pinned_loader_metadata_diagnostic"
SOURCE_NAME = "research_20261006_greedy_sae_9b_base_to_post_preflight"
SOURCE_RUN = "results/runs/20261006-142352_" + SOURCE_NAME
STATE_PATH = "results/analysis/greedy_20261006/state.json"
QUEUE_PATH = "experiments/queues/greedy_20261006.json"
CONFIG_PATH = "experiments/configs/" + NAME + ".toml"
INVENTORY_PATH = "experiments/assets/" + NAME + "_source_evidence.json"
MODEL = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_CONFIG_SHA256 = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
SOURCE_ARCHIVE_SHA256 = "51465f2dd39bfe99c9d9b9b2a6bb5000be7dcf278eaf2088c8c4ea1e140e3c0a"
SOURCE_INPUT_SHA256 = "3d24c6a7a8fa06cc0bbc47f50f5d08b44b8d136b910593fac4dd356c659b2f2d"
SOURCE_CONFIG_SHA256 = "209be9572ff93633ac5b8c397940be7c8eaa45c68bda117eaac50f040bdf024c"
SOURCE_JOB_PATH = "experiments/jobs/sae_domain_transfer_preflight.py"
LIMITATION = (
    "Zero-forward, zero-generation DEVELOPMENT metadata diagnosis only. The requested HF "
    "revision and downloaded config SHA are checked, but model-weight revision is NOT "
    "established by this diagnostic. Missing/matching/nonmatching commit metadata and head "
    "dtype are descriptive observations, never a weight-integrity, SAE-trust, feature, "
    "causal or scientific pass. The original failed preflight is preserved, not relaxed. "
    "Older 9B behavior runs have unknown weight revision; no same-weights claim is made."
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(typed_equal(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def loader_recipe():
    return {
        "repo_id": MODEL,
        "revision": MODEL_REVISION,
        "config_sha256": MODEL_CONFIG_SHA256,
        "auto_config_kwargs": {"revision": MODEL_REVISION, "trust_remote_code": True},
        "auto_processor_kwargs": {"revision": MODEL_REVISION, "trust_remote_code": True},
        "auto_model_kwargs": {
            "revision": MODEL_REVISION,
            "config": "same_AutoConfig_object",
            "torch_dtype": "torch.bfloat16",
            "attn_implementation": "sdpa",
            "device_map": "auto",
            "trust_remote_code": True,
        },
        "model_eval_called": True,
        "parameters_frozen": True,
        "weight_cast_called": False,
        "forward_calls": 0,
        "generation_calls": 0,
        "sae_load_calls": 0,
        "extra_model_weight_hash_downloads": 0,
    }


def verified_collection(run, *, failed=False):
    """Verify all full ZIP members and JSON receipts, even for a genuine failed job."""
    run = Path(run)
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    status = json.loads((run / "collection_status.json").read_bytes())
    execution = json.loads((run / "exec_status.json").read_bytes())
    if (
        status.get("status") != "collected"
        or receipt.get("scope") != "full"
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest") != []
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or not typed_equal(execution.get("failure_codes"), [1] if failed else [])
        or execution.get("done_marker_seen") is not (not failed)
        or status.get("compute_status")
        != ("failed_or_incomplete" if failed else "validated_complete")
    ):
        raise ValueError("Loader_diagnostic_FULL_collection_or_execution_mismatch")
    archive = (run / "artifacts.zip").read_bytes()
    if (
        type(receipt.get("archive_bytes")) is not int
        or len(archive) != receipt["archive_bytes"]
        or sha256(archive) != receipt.get("archive_sha256")
        or execution.get("archive_sha256") != receipt["archive_sha256"]
    ):
        raise ValueError("Loader_diagnostic_archive_SHA_or_size_mismatch")
    values, hashes = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        names = bundle.namelist()
        if bundle.testzip() is not None or len(names) != len(set(names)):
            raise ValueError("Loader_diagnostic_archive_CRC_or_duplicates")
        manifest = json.loads(bundle.read("artifact_manifest.json"))
        expected_name, expected_job = (
            (SOURCE_NAME, "sae_domain_transfer_preflight") if failed else (NAME, JOB)
        )
        if (
            manifest.get("run_name") != expected_name
            or manifest.get("job") != expected_job
            or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + expected_name
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != (1 if failed else 0)
        ):
            raise ValueError("Loader_diagnostic_remote_identity_mismatch")
        entries = {row["name"]: row for row in manifest["files"]}
        members = {name for name in names if not name.endswith("/")}
        if len(entries) != len(manifest["files"]) or set(entries) != members - {
            "artifact_manifest.json"
        }:
            raise ValueError("Loader_diagnostic_incomplete_remote_manifest")
        for name in members:
            raw = bundle.read(name)
            if raw != (run / "artifacts" / name).read_bytes():
                raise ValueError("Loader_diagnostic_unpacked_file_mismatch")
            if name in entries:
                entry = entries[name]
                if (
                    type(entry.get("size")) is not int
                    or len(raw) != entry["size"]
                    or sha256(raw) != entry.get("sha256")
                ):
                    raise ValueError("Loader_diagnostic_remote_file_SHA_mismatch")
            if name.endswith(".json"):
                entry = receipt.get("json_files", {}).get(name, {})
                if (
                    type(entry.get("size")) is not int
                    or len(raw) != entry["size"]
                    or sha256(raw) != entry.get("sha256")
                ):
                    raise ValueError("Loader_diagnostic_JSON_receipt_mismatch")
                values[name], hashes[name] = json.loads(raw), sha256(raw)
        values["job.log"] = bundle.read("job.log").decode()
    if not failed and "JOB_FAILED" in values["job.log"]:
        raise ValueError("Loader_diagnostic_explicit_job_failure")
    return values, hashes, receipt, execution


def verify_source_loader_ast(raw):
    """Check the archived SAME loading calls without executing archived Python."""
    tree = ast.parse(raw)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "load_pinned_model"
    ]
    if len(functions) != 1:
        raise ValueError("Loader_diagnostic_original_loader_missing")
    actual = {}
    for node in ast.walk(functions[0]):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.attr == "from_pretrained"
        ):
            actual[node.func.value.id] = node
    expected = {
        "AutoConfig": "AutoConfig.from_pretrained(MODEL,revision=MODEL_REVISION,"
        "trust_remote_code=True)",
        "AutoProcessor": "AutoProcessor.from_pretrained(MODEL,revision=MODEL_REVISION,"
        "trust_remote_code=True)",
        "AutoModelForMultimodalLM": "AutoModelForMultimodalLM.from_pretrained(MODEL,"
        "revision=MODEL_REVISION,config=hf_config,torch_dtype=torch.bfloat16,"
        "attn_implementation='sdpa',device_map=config['model'].get('device_map','auto'),"
        "trust_remote_code=True)",
    }
    if set(actual) != set(expected) or any(
        ast.dump(actual[key], include_attributes=False)
        != ast.dump(ast.parse(value, mode="eval").body, include_attributes=False)
        for key, value in expected.items()
    ):
        raise ValueError("Loader_diagnostic_original_loading_kwargs_mismatch")


def source_evidence(root=ROOT, state_path=None):
    root = Path(root).resolve()
    state_file = Path(state_path) if state_path else root / STATE_PATH
    state = json.loads(state_file.read_bytes())
    record = state.get("jobs", {}).get(SOURCE_NAME, {})
    if (
        record.get("status") != "failed"
        or record.get("config") != "experiments/configs/" + SOURCE_NAME + ".toml"
    ):
        raise ValueError("Loader_diagnostic_source_must_remain_failed")
    run = root / SOURCE_RUN
    values, hashes, receipt, execution = verified_collection(run, failed=True)
    if (
        receipt["archive_sha256"] != SOURCE_ARCHIVE_SHA256
        or sha256((run / "source.zip").read_bytes()) != SOURCE_INPUT_SHA256
        or sha256((run / "config.toml").read_bytes()) != SOURCE_CONFIG_SHA256
    ):
        raise ValueError("Loader_diagnostic_frozen_failure_source_changed")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    if (
        not typed_equal(config, values["config_snapshot.json"])
        or config["model"]
        != {
            "id": MODEL,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "block_path_template": "model.language_model.layers.{layer}",
        }
        or config["provenance"].get("model_config_sha256") != MODEL_CONFIG_SHA256
    ):
        raise ValueError("Loader_diagnostic_source_pin_or_config_mismatch")
    summary, progress = values["summary.json"], values["progress.json"]
    zeros = (
        "n_baselines",
        "n_responses",
        "n_identity",
        "n_reconstruction",
        "n_generated_interventions",
        "total_generated_responses",
    )
    if (
        summary.get("status") != "failed_technical_preflight"
        or summary.get("failure_stage") != "model_load"
        or summary.get("failure_reason_code") != "Post_model_head_dtype_or_revision_mismatch"
        or any(type(summary.get(k)) is not int or summary[k] != 0 for k in zeros)
        or type(summary.get("planned_generations")) is not int
        or summary["planned_generations"] != 594
        or summary.get("preflight_passed_technical") is not False
        or progress.get("complete") is not False
        or progress.get("failed") is not True
        or progress.get("stage") != "model_load"
        or any(
            type(progress.get(k)) is not int or progress[k] != value
            for k, value in (
                ("completed", 0),
                ("total", 594),
                ("n_baselines", 0),
                ("n_responses", 0),
            )
        )
        or values["baselines.json"] != []
        or values["responses.json"] != []
        or values["sae_provenance.json"] != []
        or "Post_model_head_dtype_or_revision_mismatch" not in values["job.log"]
        or any(
            type(receipt.get(k)) is not int or receipt[k] != 0
            for k in ("baseline_rows", "intervention_rows")
        )
    ):
        raise ValueError("Loader_diagnostic_source_not_exact_zero_generation_failure")
    config_path = "experiments/configs/" + SOURCE_NAME + ".toml"
    with zipfile.ZipFile(run / "source.zip") as bundle:
        if (
            bundle.testzip() is not None
            or bundle.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Loader_diagnostic_source_input_ZIP_mismatch")
        archived_loader = bundle.read(SOURCE_JOB_PATH)
        verify_source_loader_ast(archived_loader)
    return {
        "source_run_name": SOURCE_NAME,
        "source_run_directory": SOURCE_RUN,
        "archive_sha256": receipt["archive_sha256"],
        "source_zip_sha256": SOURCE_INPUT_SHA256,
        "submitted_config_sha256": SOURCE_CONFIG_SHA256,
        "source_status": "failed",
        "original_cli_returncode": execution["returncode"],
        "remote_job_returncode": 1,
        "planned_generations": 594,
        "generated_responses": 0,
        "file_sha256": hashes,
        "archived_loader_source_sha256": sha256(archived_loader),
        "loader_model_recipe": loader_recipe(),
        "weights_revision_established": False,
        "source_old_weights_revision_known": False,
        "cause_not_disambiguated_by_source": True,
        "original_failed_result_preserved": True,
    }


def build_inputs(root=ROOT, state_path=None):
    root = Path(root).resolve()
    evidence = source_evidence(root, state_path)
    evidence_raw = encoded(evidence)
    # Preserve already-registered bytes, including older JSON key order. Remote
    # ZIP member sets may otherwise serialize in a different order in another
    # Python process and falsely invalidate the immutable provenance digest.
    inventory = root / INVENTORY_PATH
    if inventory.exists():
        frozen_raw = inventory.read_bytes()
        if not typed_equal(json.loads(frozen_raw), evidence):
            raise ValueError("Loader_diagnostic_changed_existing_input")
        evidence_raw = frozen_raw
    provenance = {
        "case_selection_path": INVENTORY_PATH,
        "case_selection_sha256": sha256(evidence_raw),
        "model_revision": MODEL_REVISION,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "source_run_name": SOURCE_NAME,
        "source_archive_sha256": evidence["archive_sha256"],
        "source_input_zip_sha256": evidence["source_zip_sha256"],
        "source_submitted_config_sha256": evidence["submitted_config_sha256"],
        "source_reference_is_failed_not_success_dependency": True,
        "weights_revision_established": False,
        "source_old_weights_revision_known": False,
    }
    config = {
        "run": {"name": NAME, "job": JOB},
        "model": {
            "id": MODEL,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "probe": {"case_selection_path": INVENTORY_PATH},
        "diagnostic": {
            "evaluation_role": ROLE,
            "forward_allowed": False,
            "generation_allowed": False,
            "sae_load_allowed": False,
            "weight_cast_allowed": False,
            "weights_revision_established": False,
            "feature_selection_allowed": False,
            "causal_interpretation_allowed": False,
            "scientific_pass": False,
            "interpretation_limit": LIMITATION,
        },
        "provenance": provenance,
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }
    files = {CONFIG_PATH: render_toml(config).encode(), INVENTORY_PATH: evidence_raw}
    for relative, raw in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Loader_diagnostic_changed_existing_input")
    entry = job(
        NAME,
        CONFIG_PATH,
        "Zero-forward/zero-generation SAME pinned9B loader metadata diagnosis; "
        "separate head dtype and missing/nonmatching commit evidence, no integrity pass.",
        timeout=1200,
    )
    entry.update(
        evaluation_role=ROLE,
        expected_total_cases=0,
        expected_baseline_responses=0,
        expected_intervention_responses=0,
        expected_total_generated_responses=0,
        min_remaining_seconds=600,
        max_attempts=1,
        forward_allowed=False,
        feature_selection_allowed=False,
        causal_interpretation_allowed=False,
        independent_validation=False,
        provenance=copy.deepcopy(provenance),
        analysis=[
            {
                "argv": [
                    "{python}",
                    "scripts/append_greedy_loader_diagnostic_20261006.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 180,
            },
            {
                "argv": [
                    "{python}",
                    "scripts/append_greedy_loader_diagnostic_20261006.py",
                    "--analyze-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 180,
            },
        ],
    )
    return files, [entry]


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root, state_path)
    proposed = append_only(plan, additions)
    if apply:
        if build_inputs(root, state_path)[0] != files:
            raise ValueError("Loader_diagnostic_source_changed_during_proposal")
        if queue_path.read_bytes() != before:
            raise ValueError("Loader_diagnostic_queue_changed_during_proposal")
        for relative, raw in files.items():
            path = root / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Loader_diagnostic_changed_frozen_input")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if build_inputs(root, state_path)[0] != files or queue_path.read_bytes() != before:
            raise ValueError("Loader_diagnostic_CAS_changed_before_append")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": 2,
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "expected_generated_responses": 0,
        "weights_revision_established": False,
    }


def validate_observation(observation):
    if (
        not isinstance(observation, dict)
        or set(observation) != {"attribute_present", "value", "status"}
        or type(observation["attribute_present"]) is not bool
    ):
        raise ValueError("Loader_diagnostic_invalid_commit_observation")
    value, status = observation["value"], observation["status"]
    if value is None:
        if status not in ("missing", "invalid_metadata_type_or_format"):
            raise ValueError("Loader_diagnostic_invalid_missing_commit_status")
    elif (
        not isinstance(value, str)
        or not re.fullmatch(r"[0-9a-f]{40}", value)
        or status != ("matched" if value == MODEL_REVISION else "nonmatching")
        or observation["attribute_present"] is not True
    ):
        raise ValueError("Loader_diagnostic_invalid_nonmissing_commit_status")


def validate_metadata(metadata):
    if not isinstance(metadata, dict) or set(metadata) != {
        "requested_loader_recipe",
        "pinned_config_proof",
        "hf_config_before_model_load",
        "hf_config_after_model_load",
        "model_config_after_model_load",
        "model_class",
        "output_head_dtype",
        "output_head_shape",
        "model_training",
        "all_parameters_frozen",
        "dtype_summary",
        "topology",
        "attention",
        "generation_config_metadata",
        "cause_flags",
        "forward_calls",
        "generation_calls",
        "sae_load_calls",
        "weight_cast_calls",
        "interpretation_limit",
        "package_provenance",
    }:
        raise ValueError("Loader_diagnostic_metadata_keys_mismatch")
    if (
        not typed_equal(metadata.get("requested_loader_recipe"), loader_recipe())
        or not typed_equal(
            metadata.get("pinned_config_proof"),
            {"repo_id": MODEL, "revision": MODEL_REVISION, "config_sha256": MODEL_CONFIG_SHA256},
        )
        or metadata.get("model_training") is not False
        or metadata.get("all_parameters_frozen") is not True
        or any(
            type(metadata.get(k)) is not int or metadata[k] != 0
            for k in ("forward_calls", "generation_calls", "sae_load_calls", "weight_cast_calls")
        )
        or metadata.get("interpretation_limit") != LIMITATION
    ):
        raise ValueError("Loader_diagnostic_metadata_protocol_mismatch")
    for key in (
        "hf_config_before_model_load",
        "hf_config_after_model_load",
        "model_config_after_model_load",
    ):
        value = metadata.get(key)
        if not isinstance(value, dict) or set(value) != {"outer_commit", "text_commit"}:
            raise ValueError("Loader_diagnostic_config_metadata_missing")
        for observation in value.values():
            validate_observation(observation)
    head = metadata.get("output_head_dtype")
    if head is not None and (
        not isinstance(head, str) or not re.fullmatch(r"torch\.[a-z0-9_]+", head)
    ):
        raise ValueError("Loader_diagnostic_invalid_head_dtype_metadata")
    shape = metadata.get("output_head_shape")
    if (head is None and shape is not None) or (
        head is not None
        and (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(value) is not int or value <= 0 for value in shape)
        )
    ):
        raise ValueError("Loader_diagnostic_invalid_head_shape_metadata")
    if not isinstance(metadata.get("model_class"), str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]{0,100}", metadata["model_class"]
    ):
        raise ValueError("Loader_diagnostic_invalid_model_class_metadata")
    dtype_counts = metadata.get("dtype_summary", {})
    if set(dtype_counts) != {"parameter_tensor_count_by_dtype", "parameter_elements_by_dtype"}:
        raise ValueError("Loader_diagnostic_invalid_dtype_summary")
    for values in dtype_counts.values():
        if not isinstance(values, dict) or any(
            not isinstance(key, str)
            or not re.fullmatch(r"torch\.[a-z0-9_]+", key)
            or type(value) is not int
            or value < 0
            for key, value in values.items()
        ):
            raise ValueError("Loader_diagnostic_invalid_dtype_count")
    if set(dtype_counts["parameter_tensor_count_by_dtype"]) != set(
        dtype_counts["parameter_elements_by_dtype"]
    ):
        raise ValueError("Loader_diagnostic_dtype_summary_keys_mismatch")
    topology = metadata.get("topology", {})
    if set(topology) != {
        "outer_model_type",
        "text_model_type",
        "text_hidden_size",
        "text_num_hidden_layers",
        "actual_language_model_layers",
    }:
        raise ValueError("Loader_diagnostic_invalid_topology_keys")
    for key in ("text_hidden_size", "text_num_hidden_layers", "actual_language_model_layers"):
        value = topology[key]
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError("Loader_diagnostic_invalid_topology_number")
    for key in ("outer_model_type", "text_model_type"):
        value = topology[key]
        if value is not None and (
            not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value)
        ):
            raise ValueError("Loader_diagnostic_invalid_model_type_metadata")
    attention = metadata.get("attention", {})
    if set(attention) != {"requested", "outer_actual", "text_actual"}:
        raise ValueError("Loader_diagnostic_invalid_attention_metadata")
    if attention["requested"] != "sdpa" or any(
        value is not None
        and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value))
        for value in attention.values()
    ):
        raise ValueError("Loader_diagnostic_invalid_attention_value")
    generation = metadata.get("generation_config_metadata", {})
    if set(generation) != {
        "renormalize_logits_attribute_present",
        "renormalize_logits",
        "renormalize_logits_type",
        "watermarking_config_attribute_present",
        "watermarking_config_is_none",
    } or any(
        type(generation[key]) is not bool
        for key in (
            "renormalize_logits_attribute_present",
            "watermarking_config_attribute_present",
            "watermarking_config_is_none",
        )
    ):
        raise ValueError("Loader_diagnostic_invalid_generation_metadata")
    if (
        generation["renormalize_logits"] is not None
        and type(generation["renormalize_logits"]) is not bool
    ) or (
        not isinstance(generation["renormalize_logits_type"], str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,100}", generation["renormalize_logits_type"])
    ):
        raise ValueError("Loader_diagnostic_invalid_generation_metadata_type")
    outer = metadata["model_config_after_model_load"]["outer_commit"]["status"]
    nested = metadata["model_config_after_model_load"]["text_commit"]["status"]
    flags = {
        "head_is_bfloat16": head == "torch.bfloat16",
        "outer_commit_status": outer,
        "nested_text_commit_status": nested,
        "legacy_head_check_would_match": head == "torch.bfloat16",
        "legacy_outer_commit_check_would_match": outer == "matched",
        "legacy_combined_guard_would_match": head == "torch.bfloat16" and outer == "matched",
        "weights_revision_established": False,
        "sae_trust_established": False,
        "scientific_pass": False,
    }
    if not typed_equal(metadata.get("cause_flags"), flags):
        raise ValueError("Loader_diagnostic_cause_flags_mismatch")
    package = metadata.get("package_provenance", {})
    if (
        type(package.get("distribution_direct_url_present")) is not bool
        or type(package.get("distribution_vcs_commit_known")) is not bool
        or package.get("original_failed_runtime_package_revision_unknown") is not True
    ):
        raise ValueError("Loader_diagnostic_package_metadata_missing")
    commit = package.get("distribution_vcs_commit_id")
    if (
        (commit is None) != (package["distribution_vcs_commit_known"] is False)
        or commit is not None
        and (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{7,64}", commit))
    ):
        raise ValueError("Loader_diagnostic_invalid_package_commit")
    version = package.get("transformers_version")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_.+\-]{1,80}", version):
        raise ValueError("Loader_diagnostic_package_version_missing")
    sources = package.get("source_files", {})
    if set(sources) != {
        "model_class_module",
        "configuration_utils",
        "auto_factory",
        "modeling_utils",
    }:
        raise ValueError("Loader_diagnostic_source_module_proof_missing")
    for value in sources.values():
        if (
            type(value.get("available")) is not bool
            or (value["available"] is True and not isinstance(value.get("sha256"), str))
            or (value["available"] is True and not re.fullmatch(r"[0-9a-f]{64}", value["sha256"]))
            or value["available"] is False
            and value.get("sha256") is not None
        ):
            raise ValueError("Loader_diagnostic_invalid_source_module_proof")
        module_name = value.get("module_name")
        if module_name is not None and (
            not isinstance(module_name, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", module_name)
        ):
            raise ValueError("Loader_diagnostic_invalid_source_module_name")
    return flags


def audit_run(run_dir, *, root=ROOT, state_path=None):
    from experiments.jobs import pinned_model_loader_diagnostic as diagnostic

    run = Path(run_dir)
    files, _ = build_inputs(root, state_path)
    values, hashes, receipt, _ = verified_collection(run)
    required = {
        "config_snapshot.json",
        "source_evidence.json",
        "loader_metadata.json",
        "runtime.json",
        "summary.json",
        "progress.json",
        "baselines.json",
        "responses.json",
    }
    if not required <= set(values):
        raise ValueError("Loader_diagnostic_target_required_JSON_missing")
    if (
        (run / "config.toml").read_bytes() != files[CONFIG_PATH]
        or not typed_equal(
            tomllib.loads(files[CONFIG_PATH].decode()), values["config_snapshot.json"]
        )
        or not typed_equal(json.loads(files[INVENTORY_PATH]), values["source_evidence.json"])
    ):
        raise ValueError("Loader_diagnostic_target_frozen_inputs_mismatch")
    with zipfile.ZipFile(run / "source.zip") as bundle:
        if (
            bundle.testzip() is not None
            or bundle.read(CONFIG_PATH) != files[CONFIG_PATH]
            or bundle.read(INVENTORY_PATH) != files[INVENTORY_PATH]
        ):
            raise ValueError("Loader_diagnostic_target_source_ZIP_mismatch")
    if (
        values["baselines.json"] != []
        or values["responses.json"] != []
        or any(
            type(receipt.get(k)) is not int or receipt[k] != 0
            for k in ("baseline_rows", "intervention_rows")
        )
    ):
        raise ValueError("Loader_diagnostic_target_nonzero_generations")
    progress = values["progress.json"]
    expected_progress = {
        "complete": True,
        "failed": False,
        "stage": "complete",
        "completed": 1,
        "total": 1,
        "n_baselines": 0,
        "n_responses": 0,
        "generated_responses": 0,
    }
    if not typed_equal(progress, expected_progress):
        raise ValueError("Loader_diagnostic_target_progress_mismatch")
    metadata = values["loader_metadata.json"]
    flags = validate_metadata(metadata)
    runtime = values["runtime.json"]
    expected_runtime = {
        "model_id": MODEL,
        "requested_model_revision": MODEL_REVISION,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "requested_dtype": "torch.bfloat16",
        "requested_attention": "sdpa",
        "device_map": "auto",
        "loader_recipe": loader_recipe(),
        "forward_calls": 0,
        "generation_calls": 0,
        "sae_load_calls": 0,
        "weight_cast_calls": 0,
        "weights_revision_established": False,
        "model_training": False,
        "source_old_weights_revision_known": False,
    }
    if not typed_equal(runtime, expected_runtime):
        raise ValueError("Loader_diagnostic_target_runtime_mismatch")
    summary = values["summary.json"]
    elapsed = summary.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Loader_diagnostic_invalid_elapsed_seconds")
    expected_summary = diagnostic.diagnostic_summary(
        metadata, complete=True, elapsed_seconds=elapsed
    )
    if not typed_equal(summary, expected_summary):
        raise ValueError("Loader_diagnostic_target_summary_mismatch")
    return {
        "status": "completed_loader_metadata_diagnostic",
        "run_name": NAME,
        "cause_flags": flags,
        "generated_responses": 0,
        "forward_calls": 0,
        "source_archive_sha256": values["source_evidence.json"]["archive_sha256"],
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "package_provenance": metadata["package_provenance"],
        "weights_revision_established": False,
        "scientific_pass": False,
    }


def analyze_run(run_dir, *, root=ROOT, state_path=None):
    proof = audit_run(run_dir, root=root, state_path=state_path)
    run = Path(run_dir)
    summary = json.loads((run / "artifacts/summary.json").read_bytes())
    analysis = {
        "run_name": NAME,
        "run_dir": str(run.resolve()),
        "job": JOB,
        "layer": None,
        "status": proof["status"],
        "groups": [],
        "summary": summary,
        "loader_audit": proof,
        "counts": {
            "baselines": 0,
            "interventions": 0,
            "cases": 0,
            "generated_responses": 0,
            "truncated": 0,
            "invalid_numeric": 0,
        },
        "signals": {
            "candidate_features": 0,
            "causal_rescue": 0,
            "sae_trust": 0,
            "weights_revision_pass": 0,
        },
        "weights_revision_established": False,
        "scientific_pass": False,
        "interpretation_limit": LIMITATION,
    }
    atomic_json(run / "analysis.json", analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default=str(ROOT / QUEUE_PATH))
    parser.add_argument("--state")
    parser.add_argument("--apply", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-run")
    mode.add_argument("--analyze-run")
    args = parser.parse_args()
    if args.apply and (args.audit_run or args.analyze_run):
        parser.error("--apply is only for proposal preparation")
    result = (
        audit_run(args.audit_run, state_path=args.state)
        if args.audit_run
        else analyze_run(args.analyze_run, state_path=args.state)
        if args.analyze_run
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
