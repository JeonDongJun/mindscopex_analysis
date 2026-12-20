"""A new, fail-closed native 5.18 loader with actual pinned checkpoint-byte proof.

The earlier metadata-guarded loader and its failed runs are not changed. This
loader preserves their public model-loading arguments but verifies the files
actually consumed instead of repairing absent ``_commit_hash`` attributes.
No fallback, package install, model forward/generation, or dtype cast occurs.
Only call this inside a sequential model-load process: its scoped observer
temporarily wraps native Python loading boundaries and restores them exactly.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from mindscopex_analysis import pinned_weight_provenance as provenance

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_CONFIG_SHA256 = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
MODEL_INDEX_SHA256 = "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5"
MODEL_INDEX_GIT_BLOB_SHA1 = "e4c1cb7dba5096b43b9d92bc781aba5e3aa8acd8"
TRANSFORMERS_VERSION = "5.18.0"
GENERATION_MODULE = "transformers.generation.utils"
GENERATION_SOURCE_SHA256 = "7c24fb4503d2fadf5aff1bb7b0f253e2e7442b9e2775ea5fa703eea5e47d2b1b"
FULL_ATTENTION_LAYERS = (15, 23, 27, 31)
HEAD_SHAPE = (248320, 4096)
SHARDS = (
    ("model.safetensors-00001-of-00004.safetensors", 5_276_436_216,
     "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e"),
    ("model.safetensors-00002-of-00004.safetensors", 5_335_161_512,
     "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330"),
    ("model.safetensors-00003-of-00004.safetensors", 5_368_717_440,
     "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec"),
    ("model.safetensors-00004-of-00004.safetensors", 3_325_995_712,
     "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6"),
)
IGNORED_MTP_KEYS = (
    "mtp.layers.0.mlp.down_proj.weight", "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight", "mtp.fc.weight",
    "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight", "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
    "mtp.layers.0.self_attn.k_norm.weight", "mtp.layers.0.self_attn.q_norm.weight",
)
LIMITATION = (
    "New loader provenance, not a scientific, SAE-semantic or causal pass. The pinned "
    "checkpoint index and four actual consumed shard files are byte-hashed. Only five "
    "native loading source modules plus the logits-processor source are checked against "
    "the official PyPI 5.18.0 wheel; transitive dependencies, tokenizer/processor assets "
    "and all runtime machine code are not byte-verified. This is not a cryptographic "
    "attestation of post-load tensor memory. Missing raw commit metadata stays missing. "
    "Older 9B runs have unknown weight revision; no same-weights claim is made."
)
_FAILURES = frozenset((
    "requested_model_policy_mismatch", "transformers_version_mismatch",
    "package_source_proof_failed", "pinned_config_path_mismatch",
    "pinned_config_sha256_mismatch", "pinned_config_topology_mismatch",
    "loaded_model_class_mismatch", "loaded_model_topology_mismatch",
    "loaded_model_head_dtype_or_shape_mismatch", "loaded_model_sdpa_mismatch",
    "loaded_model_not_eval_or_frozen", "raw_commit_metadata_conflicts_with_pin",
    "generation_source_or_binding_mismatch", "generation_configuration_unsupported",
    "actual_weight_provenance_failed", "model_proof_invalid", "native_loader_failed",
    "receipt_write_failed",
))


class PinnedModelError(ValueError):
    """Safe fixed error codes, not original model/cache/credential messages."""

    def __init__(self, reason):
        self.reason_code = reason if reason in _FAILURES else "native_loader_failed"
        super().__init__(self.reason_code)


def _fail(reason):
    raise PinnedModelError(reason)


def pinned_weight_manifest() -> dict:
    """Frozen full-revision HF metadata (2026-10-06); no metadata/weight download."""
    siblings = [{
        "rfilename": "model.safetensors.index.json", "size": 79_657,
        "blob_id": MODEL_INDEX_GIT_BLOB_SHA1,
    }]
    siblings.extend({"rfilename": name, "size": size,
                     "lfs": {"size": size, "sha256": digest}} for name, size, digest in SHARDS)
    return provenance.manifest_from_model_info(
        {"id": MODEL_ID, "sha": MODEL_REVISION, "siblings": siblings},
        repo_id=MODEL_ID, revision=MODEL_REVISION, expected_shard_count=4,
        expected_index_sha256=MODEL_INDEX_SHA256,
    )


def _canonical_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _same_typed(actual, expected):
    if isinstance(expected, Mapping):
        return (isinstance(actual, Mapping) and set(actual) == set(expected)
                and all(_same_typed(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return (type(actual) is list and len(actual) == len(expected)
                and all(_same_typed(a, e) for a, e in zip(actual, expected, strict=True)))
    return type(actual) is type(expected) and actual == expected


def loader_recipe() -> dict:
    """Same public kwargs as the original loader; no precision/format intervention."""
    return {
        "repo_id": MODEL_ID, "revision": MODEL_REVISION,
        "config_sha256": MODEL_CONFIG_SHA256,
        "auto_config_kwargs": {"revision": MODEL_REVISION, "trust_remote_code": True},
        "auto_processor_kwargs": {"revision": MODEL_REVISION, "trust_remote_code": True},
        "auto_model_kwargs": {
            "revision": MODEL_REVISION, "config": "same_AutoConfig_object",
            "torch_dtype": "torch.bfloat16", "attn_implementation": "sdpa",
            "device_map": "auto", "trust_remote_code": True,
        },
        "model_eval_called": True, "parameters_frozen": True,
        "weight_cast_called": False, "forward_calls": 0, "generation_calls": 0,
        "sae_load_calls": 0,
    }


def _validate_requested(config):
    if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
        _fail("requested_model_policy_mismatch")
    model = config["model"]
    if (model.get("id") != MODEL_ID or model.get("revision") != MODEL_REVISION
            or model.get("dtype") != "bfloat16" or model.get("device_map", "auto") != "auto"
            or model.get("attn_implementation", "sdpa") != "sdpa"
            or model.get("trust_remote_code", True) is not True
            or model.get("block_path_template", "model.language_model.layers.{layer}")
            != "model.language_model.layers.{layer}"):
        _fail("requested_model_policy_mismatch")
    requested_provenance = config.get("provenance", {})
    if (not isinstance(requested_provenance, Mapping)
            or requested_provenance.get("model_revision", MODEL_REVISION) != MODEL_REVISION
            or requested_provenance.get("model_config_sha256", MODEL_CONFIG_SHA256)
            != MODEL_CONFIG_SHA256):
        _fail("requested_model_policy_mismatch")


def _runtime():
    """Lazy imports only: tests replace this boundary, never load a real model."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    return SimpleNamespace(
        torch=torch, hf_hub_download=hf_hub_download, auto_config=AutoConfig,
        auto_processor=AutoProcessor, auto_model=AutoModelForMultimodalLM,
        modeling_module=importlib.import_module(provenance.MODELING_MODULE),
        model_class=Qwen3_5ForConditionalGeneration,
        generation_module=importlib.import_module(GENERATION_MODULE),
    )


def _raw_config(runtime):
    path = Path(runtime.hf_hub_download(
        repo_id=MODEL_ID, filename="config.json", revision=MODEL_REVISION,
    )).absolute()
    if (path.name != "config.json" or path.parent.name != MODEL_REVISION
            or path.parent.parent.name != "snapshots"
            or path.parent.parent.parent.name != "models--Qwen--Qwen3.5-9B"
            or not path.is_file()
            or not path.resolve().is_relative_to(path.parent.parent.parent.parent.resolve())):
        _fail("pinned_config_path_mismatch")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_CONFIG_SHA256:
        _fail("pinned_config_sha256_mismatch")
    raw = json.loads(data, object_pairs_hook=provenance._unique_json)
    text = raw.get("text_config") if isinstance(raw, Mapping) else None
    layers = text.get("layer_types") if isinstance(text, Mapping) else None
    if (raw.get("model_type") != "qwen3_5" or not isinstance(text, Mapping)
            or type(text.get("hidden_size")) is not int or text["hidden_size"] != 4096
            or type(text.get("num_hidden_layers")) is not int or text["num_hidden_layers"] != 32
            or text.get("use_cache") is not True or not isinstance(layers, list)
            or len(layers) != 32
            or [layers[layer] for layer in FULL_ATTENTION_LAYERS] != ["full_attention"] * 4):
        _fail("pinned_config_topology_mismatch")
    return raw


def _commit_observation(config):
    present = config is not None and hasattr(config, "_commit_hash")
    value = getattr(config, "_commit_hash", None) if config is not None else None
    if value is None:
        status, safe = "missing", None
    elif isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value):
        safe = value
        status = "matched" if value == MODEL_REVISION else "nonmatching"
    else:
        status, safe = "invalid_type_or_format", None
    return {"attribute_present": present, "value": safe, "status": status}


def _config_observations(config):
    return {"outer_commit": _commit_observation(config),
            "text_commit": _commit_observation(getattr(config, "text_config", None))}


def _observe_generation(model, runtime):
    module = runtime.generation_module
    function = getattr(model, "_get_logits_processor", None)
    function = getattr(function, "__func__", function)
    if (getattr(module, "__name__", None) != GENERATION_MODULE
            or provenance._source_file_sha(module) != GENERATION_SOURCE_SHA256
            or getattr(function, "__module__", None) != GENERATION_MODULE
            or Path(inspect.getfile(function)).resolve()
            != Path(inspect.getfile(module)).resolve()):
        _fail("generation_source_or_binding_mismatch")
    generation = getattr(model, "generation_config", None)
    present = generation is not None and hasattr(generation, "renormalize_logits")
    value = getattr(generation, "renormalize_logits", None)
    watermark_present = generation is not None and hasattr(generation, "watermarking_config")
    watermark = getattr(generation, "watermarking_config", None)
    # Official 5.18.0 checks `is True`, not bool(value). No setting is changed here.
    if not present or value is not None and value is not False or not watermark_present:
        _fail("generation_configuration_unsupported")
    if watermark is not None:
        _fail("generation_configuration_unsupported")
    return {
        "renormalize_logits_attribute_present": present, "renormalize_logits": value,
        "renormalize_logits_type": "NoneType" if value is None else "bool",
        "renormalize_logits_effective_enabled": False,
        "renormalize_logits_source_condition": "generation_config.renormalize_logits is True",
        "watermarking_config_attribute_present": watermark_present, "watermarking_config": None,
        "source_sha256": GENERATION_SOURCE_SHA256, "actual_method_binding_verified": True,
        "configuration_mutated": False,
    }


def _observe_model(model, runtime):
    if type(model) is not runtime.model_class:
        _fail("loaded_model_class_mismatch")
    text = getattr(getattr(model, "config", None), "text_config", None)
    layers = getattr(text, "layer_types", None)
    actual_layers = getattr(getattr(getattr(model, "model", None), "language_model", None),
                            "layers", None)
    if (getattr(model.config, "model_type", None) != "qwen3_5"
            or type(getattr(text, "hidden_size", None)) is not int or text.hidden_size != 4096
            or type(getattr(text, "num_hidden_layers", None)) is not int
            or text.num_hidden_layers != 32 or getattr(text, "use_cache", None) is not True
            or not isinstance(layers, (list, tuple)) or len(layers) != 32
            or [layers[layer] for layer in FULL_ATTENTION_LAYERS] != ["full_attention"] * 4
            or actual_layers is None or len(actual_layers) != 32):
        _fail("loaded_model_topology_mismatch")
    weight = model.get_output_embeddings().weight
    if (not isinstance(weight, runtime.torch.Tensor) or weight.dtype != runtime.torch.bfloat16
            or tuple(weight.shape) != HEAD_SHAPE):
        _fail("loaded_model_head_dtype_or_shape_mismatch")
    if getattr(text, "_attn_implementation", None) != "sdpa":
        _fail("loaded_model_sdpa_mismatch")
    parameters = list(model.parameters())
    if (model.training is not False or not parameters
            or any(parameter.requires_grad is not False for parameter in parameters)):
        _fail("loaded_model_not_eval_or_frozen")
    counts, elements = Counter(), Counter()
    for parameter in parameters:
        counts[str(parameter.dtype)] += 1
        elements[str(parameter.dtype)] += parameter.numel()
    return {
        "model_class": provenance.MODEL_CLASS, "head_dtype": str(weight.dtype),
        "head_shape": list(weight.shape), "model_training": model.training,
        "all_parameters_frozen": True, "forced_fp32_output_head": False,
        "attn_implementation_requested": "sdpa", "attn_implementation_actual": "sdpa",
        "num_hidden_layers": 32, "hidden_size": 4096,
        "parameter_tensor_count_by_dtype": dict(counts),
        "parameter_elements_by_dtype": dict(elements),
    }


def _write_receipt(path, proof):
    if path is None:
        return
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(
            json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        temporary.replace(target)
    except Exception:
        raise PinnedModelError("receipt_write_failed") from None


def validate_model_proof(proof) -> bool:
    """Pure typed/hash checks for consumers; a receipt is not tensor-memory attestation."""
    if not isinstance(proof, Mapping):
        _fail("model_proof_invalid")
    for key, expected in {
        "model_id": MODEL_ID, "repo_id": MODEL_ID, "revision": MODEL_REVISION,
        "config_sha256": MODEL_CONFIG_SHA256, "transformers_version": TRANSFORMERS_VERSION,
        "head_dtype": "torch.bfloat16", "head_shape": list(HEAD_SHAPE),
        "model_class": provenance.MODEL_CLASS, "attn_implementation_actual": "sdpa",
        "num_hidden_layers": 32, "hidden_size": 4096,
        "requested_config_proof": loader_recipe(),
        "weight_manifest": pinned_weight_manifest(),
    }.items():
        if not _same_typed(proof.get(key), expected):
            _fail("model_proof_invalid")
    for key in ("weights_revision_established", "source_package_verified",
                "loader_policy_passed", "all_parameters_frozen"):
        if proof.get(key) is not True:
            _fail("model_proof_invalid")
    for key in ("model_training", "forced_fp32_output_head", "scientific_pass"):
        if proof.get(key) is not False:
            _fail("model_proof_invalid")
    for key in ("forward_calls", "generation_calls", "weight_cast_calls"):
        if type(proof.get(key)) is not int or proof[key] != 0:
            _fail("model_proof_invalid")
    source = proof.get("source_package_proof")
    if (not isinstance(source, Mapping) or source.get("verified") is not True
            or source.get("authority") != "pypi_release_wheel"
            or source.get("transformers_version") != TRANSFORMERS_VERSION
            or source.get("transformers_commit") is not None
            or source.get("wheel_sha256") != provenance.PYPI_WHEEL_SHA256
            or source.get("source_sha256") != provenance.PYPI_SOURCE_SHA256
            or source.get("transitive_dependencies_verified") is not False):
        _fail("model_proof_invalid")
    observed = proof.get("weight_observer_receipt")
    if not isinstance(observed, Mapping):
        _fail("model_proof_invalid")
    for key in ("weights_revision_established", "actual_consumed_files_exact",
                "loading_policy_passed", "file_stats_unchanged_after_load", "observer_restored",
                "actual_loading_seam_binding_verified"):
        if observed.get(key) is not True:
            _fail("model_proof_invalid")
    for key in ("resolution_calls", "load_calls"):
        if type(observed.get(key)) is not int or observed[key] != 1:
            _fail("model_proof_invalid")
    for key in ("forward_calls", "generation_calls", "weight_cast_calls"):
        if type(observed.get(key)) is not int or observed[key] != 0:
            _fail("model_proof_invalid")
    if observed.get("scientific_pass") is not False:
        _fail("model_proof_invalid")
    if (observed.get("source_proof") != source or observed.get("repo_id") != MODEL_ID
            or observed.get("requested_revision") != MODEL_REVISION
            or observed.get("manifest_sha256") != _canonical_hash(pinned_weight_manifest())
            or observed.get("native_loader_signature_variant") != "pypi_5_18_0"
            or observed.get("failure_reason") is not None):
        _fail("model_proof_invalid")
    loading = observed.get("loading_info")
    if (not isinstance(loading, Mapping) or loading.get("missing_keys") != []
            or loading.get("allowed_unexpected_keys") != sorted(IGNORED_MTP_KEYS)
            or not isinstance(loading.get("unexpected_keys"), list)
            or any(key not in IGNORED_MTP_KEYS for key in loading["unexpected_keys"])
            or len(set(loading["unexpected_keys"])) != len(loading["unexpected_keys"])):
        _fail("model_proof_invalid")
    for key in ("mismatched_count", "error_count", "conversion_error_count"):
        if type(loading.get(key)) is not int or loading[key] != 0:
            _fail("model_proof_invalid")
    index = observed.get("index")
    if (not isinstance(index, Mapping) or index.get("verified") is not True
            or index.get("filename") != "model.safetensors.index.json"
            or type(index.get("size")) is not int or index["size"] != 79_657
            or index.get("snapshot_revision") != MODEL_REVISION
            or index.get("sha256") != MODEL_INDEX_SHA256
            or index.get("git_blob_sha1") != MODEL_INDEX_GIT_BLOB_SHA1):
        _fail("model_proof_invalid")
    shards = observed.get("shards")
    if not isinstance(shards, list) or len(shards) != 4:
        _fail("model_proof_invalid")
    for actual, (name, size, digest) in zip(shards, SHARDS, strict=True):
        if (not isinstance(actual, Mapping) or actual.get("verified") is not True
                or actual.get("filename") != name or type(actual.get("size")) is not int
                or actual["size"] != size or actual.get("sha256") != digest
                or actual.get("snapshot_revision") != MODEL_REVISION):
            _fail("model_proof_invalid")
    generation = proof.get("generation_config_observation")
    if (not isinstance(generation, Mapping)
            or generation.get("renormalize_logits_effective_enabled") is not False
            or generation.get("actual_method_binding_verified") is not True
            or generation.get("configuration_mutated") is not False
            or generation.get("source_sha256") != GENERATION_SOURCE_SHA256):
        _fail("model_proof_invalid")
    renormalize = generation.get("renormalize_logits")
    if (generation.get("renormalize_logits_attribute_present") is not True
            or renormalize is not None and renormalize is not False
            or generation.get("renormalize_logits_type")
            != ("NoneType" if renormalize is None else "bool")
            or generation.get("renormalize_logits_source_condition")
            != "generation_config.renormalize_logits is True"
            or generation.get("watermarking_config_attribute_present") is not True
            or generation.get("watermarking_config") is not None):
        _fail("model_proof_invalid")
    metadata = proof.get("raw_config_metadata")
    if not isinstance(metadata, Mapping) or set(metadata) != {
        "before_model", "after_AutoConfig", "actual_model",
    }:
        _fail("model_proof_invalid")
    for config_metadata in metadata.values():
        if not isinstance(config_metadata, Mapping) or set(config_metadata) != {
            "outer_commit", "text_commit",
        }:
            _fail("model_proof_invalid")
        for row in config_metadata.values():
            if (not isinstance(row, Mapping) or type(row.get("attribute_present")) is not bool
                    or row.get("status") not in ("missing", "matched")
                    or row.get("value") != (MODEL_REVISION if row["status"] == "matched" else None)
                    or row["status"] == "matched" and row["attribute_present"] is not True):
                _fail("model_proof_invalid")
    return True


def load_verified_model(config, *, receipt_path=None):
    """Return (model, processor, proof), or save safe failure evidence and raise.

    Checkpoint hashing streams the already-resolved 19.31 GB of files once;
    it does not download a second copy or move/cast tensor weights. The caller
    must keep any later generation/SAE operations outside this loading scope.
    """
    proof = {
        "schema_version": 1, "model_id": MODEL_ID, "repo_id": MODEL_ID,
        "revision": MODEL_REVISION, "config_sha256": MODEL_CONFIG_SHA256,
        "requested_config_proof": loader_recipe(), "weight_manifest": pinned_weight_manifest(),
        "transformers_version": None, "source_package_proof": {"verified": False},
        "source_package_verified": False, "weight_observer_receipt": None,
        "weights_revision_established": False, "loader_policy_passed": False,
        "scientific_pass": False, "failure_reason": None, "forward_calls": 0,
        "generation_calls": 0, "weight_cast_calls": 0,
        "processor_asset_hashes_verified": False, "interpretation_limit": LIMITATION,
    }
    monitor = None
    try:
        _validate_requested(config)
        version = importlib.metadata.version("transformers")
        proof["transformers_version"] = version if version == TRANSFORMERS_VERSION else None
        if version != TRANSFORMERS_VERSION:
            _fail("transformers_version_mismatch")
        package_policy = provenance.official_pypi_518_policy()
        try:
            proof["source_package_proof"] = provenance.verify_package_sources(package_policy)
        except provenance.WeightProvenanceError:
            _fail("package_source_proof_failed")
        runtime = _runtime()
        _raw_config(runtime)
        hf_config = runtime.auto_config.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
        )
        proof["raw_config_metadata"] = {"before_model": _config_observations(hf_config)}
        processor = runtime.auto_processor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
        )
        monitor = provenance.PinnedWeightObserver(
            pinned_weight_manifest(), modeling_module=runtime.modeling_module,
            model_class=runtime.model_class, package_policy=package_policy,
            ignored_unexpected_keys=IGNORED_MTP_KEYS,
        )
        with monitor:
            model = runtime.auto_model.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, config=hf_config,
                torch_dtype=runtime.torch.bfloat16, attn_implementation="sdpa",
                device_map=config["model"].get("device_map", "auto"), trust_remote_code=True,
            )
        proof["weight_observer_receipt"] = monitor.receipt()
        proof["source_package_proof"] = monitor.receipt()["source_proof"]
        proof["source_package_verified"] = (
            proof["source_package_proof"].get("verified") is True
            and monitor.receipt().get("actual_loading_seam_binding_verified") is True
        )
        proof["weights_revision_established"] = monitor.receipt()["weights_revision_established"]
        if proof["weights_revision_established"] is not True:
            _fail("actual_weight_provenance_failed")
        proof["raw_config_metadata"].update(
            after_AutoConfig=_config_observations(hf_config),
            actual_model=_config_observations(model.config),
        )
        for config_metadata in proof["raw_config_metadata"].values():
            if any(row["status"] not in ("missing", "matched")
                   for row in config_metadata.values()):
                _fail("raw_commit_metadata_conflicts_with_pin")
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        proof.update(_observe_model(model, runtime))
        proof["generation_config_observation"] = _observe_generation(model, runtime)
        proof["loader_policy_passed"] = True
        validate_model_proof(proof)
        _write_receipt(receipt_path, proof)
        return model, processor, proof
    except Exception as error:
        if monitor is not None:
            proof["weight_observer_receipt"] = monitor.receipt()
        proof["loader_policy_passed"] = False
        reason = (
            error.reason_code if isinstance(error, PinnedModelError) else "native_loader_failed"
        )
        if isinstance(error, provenance.WeightProvenanceError):
            reason = "actual_weight_provenance_failed"
        proof["failure_reason"] = reason
        _write_receipt(receipt_path, proof)
        raise PinnedModelError(reason) from None
