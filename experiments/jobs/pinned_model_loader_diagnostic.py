"""Zero-forward, zero-generation metadata diagnostic for the unchanged 9B loader.

The requested HF revision and config bytes are pinned. No model-weight bytes are
hashed, so even matching metadata does not establish the loaded weight revision.
Unlike the preflight, head dtype/commit metadata mismatches are recorded rather
than asserted. This does NOT authorize relaxing or re-running that preflight.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.jobs.sae_domain_transfer_preflight import (  # noqa: E402
    MODEL,
    MODEL_CONFIG_SHA256,
    MODEL_REVISION,
    pinned_config,
)
from experiments.jobs.sae_type_intervention import write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402

NAME = "research_20261006_greedy_9b_loader_metadata_diagnostic"
JOB = "pinned_model_loader_diagnostic"
ROLE = "development_zero_generation_pinned_loader_metadata_diagnostic"
STATUS = "completed_loader_metadata_diagnostic"
LIMITATION = (
    "Zero-forward, zero-generation DEVELOPMENT metadata diagnosis only. The requested HF "
    "revision and downloaded config SHA are checked, but model-weight revision is NOT "
    "established by this diagnostic. Missing/matching/nonmatching commit metadata and head "
    "dtype are descriptive observations, never a weight-integrity, SAE-trust, feature, "
    "causal or scientific pass. The original failed preflight is preserved, not relaxed. "
    "Older 9B behavior runs have unknown weight revision; no same-weights claim is made."
)


def loader_recipe():
    """Exactly the public arguments used by the original preflight loader."""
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


def commit_observation(config):
    """Only allow public commit hashes through, not arbitrary exception/object text."""
    present = config is not None and hasattr(config, "_commit_hash")
    value = getattr(config, "_commit_hash", None) if config is not None else None
    if value is None:
        state, safe_value = "missing", None
    elif isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value):
        safe_value = value.lower()
        state = "matched" if safe_value == MODEL_REVISION else "nonmatching"
    else:
        state, safe_value = "invalid_metadata_type_or_format", None
    return {"attribute_present": present, "value": safe_value, "status": state}


def config_observations(config):
    return {
        "outer_commit": commit_observation(config),
        "text_commit": commit_observation(getattr(config, "text_config", None)),
    }


def safe_metadata_scalar(value):
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value):
        return value
    return None


def dtype_summary(model):
    """Inspect dtype/shape metadata only; no tensor arithmetic or model forward."""
    tensors, elements = Counter(), Counter()
    for parameter in model.parameters():
        tensors[str(parameter.dtype)] += 1
        elements[str(parameter.dtype)] += parameter.numel()
    return {
        "parameter_tensor_count_by_dtype": dict(tensors),
        "parameter_elements_by_dtype": dict(elements),
    }


def safe_module_name(value):
    return (
        value
        if isinstance(value, str)
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", value)
        else None
    )


def package_provenance(model):
    """Public version/source digests only; never emit direct_url URLs or credentials."""
    import transformers

    commit = None
    direct_url_present = False
    try:
        raw = importlib.metadata.distribution("transformers").read_text("direct_url.json")
        direct_url_present = raw is not None
        info = json.loads(raw) if raw is not None else {}
        value = info.get("vcs_info", {}).get("commit_id") if isinstance(info, dict) else None
        if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{7,64}", value):
            commit = value.lower()
    except (importlib.metadata.PackageNotFoundError, ValueError, TypeError, AttributeError):
        pass
    paths = {"model_class_module": type(model)}
    for label, module in (
        ("configuration_utils", "transformers.configuration_utils"),
        ("auto_factory", "transformers.models.auto.auto_factory"),
        ("modeling_utils", "transformers.modeling_utils"),
    ):
        try:
            paths[label] = importlib.import_module(module)
        except (ImportError, AttributeError):
            paths[label] = None
    files = {}
    for label, obj in paths.items():
        try:
            path = Path(inspect.getfile(obj)) if obj is not None else None
            digest = (
                hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None
            )
            files[label] = {
                "available": digest is not None,
                "sha256": digest,
                "module_name": safe_module_name(
                    getattr(obj, "__module__", None)
                    if label == "model_class_module"
                    else getattr(obj, "__name__", None)
                ),
            }
        except (TypeError, OSError):
            files[label] = {"available": False, "sha256": None, "module_name": None}
    return {
        "transformers_version": getattr(transformers, "__version__", None),
        "distribution_direct_url_present": direct_url_present,
        "distribution_vcs_commit_id": commit,
        "distribution_vcs_commit_known": commit is not None,
        "source_files": files,
        "original_failed_runtime_package_revision_unknown": True,
    }


def collect_metadata(model, *, before, hf_config_after, config_proof):
    head = model.get_output_embeddings()
    weight = getattr(head, "weight", None)
    head_dtype = str(weight.dtype) if isinstance(weight, torch.Tensor) else None
    head_shape = list(weight.shape) if isinstance(weight, torch.Tensor) else None
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None)
    generation = getattr(model, "generation_config", None)
    language = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(language, "layers", None)
    try:
        actual_layers = len(layers) if layers is not None else None
    except TypeError:
        actual_layers = None
    renormalize = getattr(generation, "renormalize_logits", None)
    after = config_observations(config)
    flags = {
        "head_is_bfloat16": head_dtype == "torch.bfloat16",
        "outer_commit_status": after["outer_commit"]["status"],
        "nested_text_commit_status": after["text_commit"]["status"],
        "legacy_head_check_would_match": head_dtype == "torch.bfloat16",
        "legacy_outer_commit_check_would_match": after["outer_commit"]["status"] == "matched",
        "legacy_combined_guard_would_match": head_dtype == "torch.bfloat16"
        and after["outer_commit"]["status"] == "matched",
        "weights_revision_established": False,
        "sae_trust_established": False,
        "scientific_pass": False,
    }
    return {
        "requested_loader_recipe": loader_recipe(),
        "pinned_config_proof": config_proof,
        "hf_config_before_model_load": before,
        "hf_config_after_model_load": hf_config_after,
        "model_config_after_model_load": after,
        "model_class": type(model).__name__,
        "output_head_dtype": head_dtype,
        "output_head_shape": head_shape,
        "model_training": bool(model.training),
        "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
        "dtype_summary": dtype_summary(model),
        "topology": {
            "outer_model_type": safe_metadata_scalar(getattr(config, "model_type", None)),
            "text_model_type": safe_metadata_scalar(getattr(text, "model_type", None)),
            "text_hidden_size": safe_metadata_scalar(getattr(text, "hidden_size", None)),
            "text_num_hidden_layers": safe_metadata_scalar(
                getattr(text, "num_hidden_layers", None)
            ),
            "actual_language_model_layers": actual_layers,
        },
        "attention": {
            "requested": "sdpa",
            "outer_actual": safe_metadata_scalar(getattr(config, "_attn_implementation", None)),
            "text_actual": safe_metadata_scalar(getattr(text, "_attn_implementation", None)),
        },
        "generation_config_metadata": {
            "renormalize_logits_attribute_present": generation is not None
            and hasattr(generation, "renormalize_logits"),
            "renormalize_logits": renormalize if type(renormalize) is bool else None,
            "renormalize_logits_type": type(renormalize).__name__,
            "watermarking_config_attribute_present": generation is not None
            and hasattr(generation, "watermarking_config"),
            "watermarking_config_is_none": generation is not None
            and hasattr(generation, "watermarking_config")
            and getattr(generation, "watermarking_config") is None,
        },
        "cause_flags": flags,
        "forward_calls": 0,
        "generation_calls": 0,
        "sae_load_calls": 0,
        "weight_cast_calls": 0,
        "interpretation_limit": LIMITATION,
    }


def load_and_observe(config, *, auto_config=None, auto_processor=None, auto_model=None):
    """The SAME unchanged load path, except the failed combined check is observed."""
    if auto_config is None or auto_processor is None or auto_model is None:
        from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

        auto_config = AutoConfig if auto_config is None else auto_config
        auto_processor = AutoProcessor if auto_processor is None else auto_processor
        auto_model = AutoModelForMultimodalLM if auto_model is None else auto_model
    raw, proof = pinned_config(MODEL, MODEL_REVISION, MODEL_CONFIG_SHA256)
    text = raw.get("text_config", {})
    if (
        raw.get("model_type") != "qwen3_5"
        or type(text.get("hidden_size")) is not int
        or text["hidden_size"] != 4096
        or type(text.get("num_hidden_layers")) is not int
        or text["num_hidden_layers"] != 32
        or text.get("use_cache") is not True
        or [text["layer_types"][layer] for layer in (15, 23, 27, 31)] != ["full_attention"] * 4
    ):
        raise ValueError("Pinned_raw_config_topology_mismatch")
    hf_config = auto_config.from_pretrained(MODEL, revision=MODEL_REVISION, trust_remote_code=True)
    before = config_observations(hf_config)
    processor = auto_processor.from_pretrained(
        MODEL, revision=MODEL_REVISION, trust_remote_code=True
    )
    model = auto_model.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        config=hf_config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=config["model"].get("device_map", "auto"),
        trust_remote_code=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata = collect_metadata(
        model, before=before, hf_config_after=config_observations(hf_config), config_proof=proof
    )
    metadata["package_provenance"] = package_provenance(model)
    del processor
    return model, metadata


def validate_config(config):
    expected_model = {
        "id": MODEL,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if (
        config.get("run") != {"name": NAME, "job": JOB}
        or config.get("model") != expected_model
        or "sae" in config
        or "generation" in config
        or config.get("diagnostic", {}).get("evaluation_role") != ROLE
    ):
        raise ValueError("Loader_diagnostic_fixed_protocol_mismatch")
    for flag in (
        "forward_allowed",
        "generation_allowed",
        "sae_load_allowed",
        "weight_cast_allowed",
        "weights_revision_established",
        "feature_selection_allowed",
        "causal_interpretation_allowed",
        "scientific_pass",
    ):
        if config["diagnostic"].get(flag) is not False:
            raise ValueError("Loader_diagnostic_forbidden_operation_or_claim")
    if (
        config["provenance"].get("model_revision") != MODEL_REVISION
        or config["provenance"].get("model_config_sha256") != MODEL_CONFIG_SHA256
    ):
        raise ValueError("Loader_diagnostic_pin_mismatch")


def diagnostic_summary(metadata, *, complete, failure_reason=None, elapsed_seconds=0):
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "status": STATUS if complete else "failed_loader_metadata_diagnostic",
        "n_cases": 0,
        "n_baselines": 0,
        "n_responses": 0,
        "n_interventions": 0,
        "n_generated_interventions": 0,
        "n_noop_reused": 0,
        "total_generated_responses": 0,
        "forward_calls": 0,
        "generation_calls": 0,
        "sae_load_calls": 0,
        "weight_cast_calls": 0,
        "elapsed_seconds": elapsed_seconds,
        "metadata_collection_complete": complete,
        "cause_flags": metadata.get("cause_flags") if metadata else None,
        "failure_reason_code": failure_reason,
        "weights_revision_established": False,
        "scientific_sae_trust_established": False,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "scientific_pass": False,
        "original_preflight_reclassified": False,
        "interpretation_limit": LIMITATION,
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    validate_config(config)
    assets = validate_provenance_assets(config, ROOT)
    evidence = json.loads((ROOT / config["probe"]["case_selection_path"]).read_bytes())
    if (
        evidence.get("loader_model_recipe") != loader_recipe()
        or evidence.get("generated_responses") != 0
        or evidence.get("weights_revision_established") is not False
    ):
        raise ValueError("Loader_diagnostic_source_evidence_mismatch")
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    if any(
        (destination / name).exists()
        for name in (
            "progress.json",
            "summary.json",
            "config_snapshot.json",
            "loader_metadata.json",
        )
    ):
        raise ValueError("Loader_diagnostic_existing_run_overwrite_forbidden")
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "source_evidence.json", evidence)
    write_json(destination / "provenance_validation.json", assets)
    write_json(destination / "baselines.json", [])
    write_json(destination / "responses.json", [])
    started = time.perf_counter()
    metadata = None
    write_json(
        destination / "progress.json",
        {
            "complete": False,
            "failed": False,
            "stage": "model_load",
            "completed": 0,
            "total": 1,
            "n_baselines": 0,
            "n_responses": 0,
            "generated_responses": 0,
        },
    )
    try:
        model, metadata = load_and_observe(config)
        write_json(destination / "loader_metadata.json", metadata)
        write_json(
            destination / "runtime.json",
            {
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
                "model_training": bool(model.training),
                "source_old_weights_revision_known": False,
            },
        )
        write_json(
            destination / "summary.json",
            diagnostic_summary(
                metadata, complete=True, elapsed_seconds=time.perf_counter() - started
            ),
        )
        write_json(
            destination / "progress.json",
            {
                "complete": True,
                "failed": False,
                "stage": "complete",
                "completed": 1,
                "total": 1,
                "n_baselines": 0,
                "n_responses": 0,
                "generated_responses": 0,
            },
        )
        print("DONE loader metadata diagnostic: zero forward and zero generation", flush=True)
        return destination
    except Exception as exc:
        reason = (
            str(exc)
            if type(exc) is ValueError
            and str(exc) in ("Pinned_HF_config_SHA_mismatch", "Pinned_raw_config_topology_mismatch")
            else type(exc).__name__
        )
        write_json(
            destination / "summary.json",
            diagnostic_summary(
                metadata,
                complete=False,
                failure_reason=reason,
                elapsed_seconds=time.perf_counter() - started,
            ),
        )
        write_json(
            destination / "progress.json",
            {
                "complete": False,
                "failed": True,
                "stage": "model_load",
                "completed": 0,
                "total": 1,
                "n_baselines": 0,
                "n_responses": 0,
                "generated_responses": 0,
            },
        )
        raise RuntimeError("Loader_metadata_diagnostic_failed_" + reason) from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
