"""Pinned published *classic* J-Lenses, with read-only diagnostic readout.

The upstream J keys index decoder **block outputs**, not block inputs.  A
published file proves its own bytes, model name and residual width; it does
not prove which model revision was used during fitting.  Consequently these
readouts remain nominally compatible diagnostics until independent controls
and a model/capture audit pass.  J++ and Oracle lenses are never substituted.

No model parameter, parameter dtype, tokenizer setting or generation option
is changed here.  Only the requested vocabulary rows are decoded: these are
forced-concept scores, not full-vocabulary ranks or probabilities.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPOSITORY = "neuronpedia/jacobian-lens"
REVISION = "9fa267f841d62aa468dab5b9b38c3dc45a82d863"
HOOK_SOURCE = "https://github.com/anthropics/jacobian-lens/blob/main/jlens/hooks.py"
UNEMBED_SOURCE = "https://github.com/anthropics/jacobian-lens/blob/main/jlens/hf.py"
SPECS = {
    "Qwen/Qwen3.5-2B": {
        "filename": "qwen3.5-2b/jlens/Salesforce-wikitext/Qwen3.5-2B_jacobian_lens.pt",
        "sha256": "69e02a9794c340da7a69cfaa1638c0267192f25a64e7f4fa23f3021e72393c82",
        "size": 192946315,
        "d_model": 2048,
        "target_layer": 23,
        "n_prompts": 283,
    },
    "Qwen/Qwen3.5-27B": {
        "filename": "qwen3.5-27b/jlens/Salesforce-wikitext/Qwen3.5-27B_jacobian_lens.pt",
        "sha256": "bb2e080ae9c9c20825adfa66c115be214ae027d867e525246a6879cb7fe6bbd6",
        "size": 3303033664,
        "d_model": 5120,
        "target_layer": 63,
        "n_prompts": 672,
    },
}


def published_lens_spec(model_id: str) -> dict[str, Any]:
    """Return the audited availability contract without downloading anything."""
    common = {
        "model_id": model_id,
        "repository": REPOSITORY,
        "revision": REVISION,
        "method": "classic_averaged_jacobian_lens",
        "capture_point": "decoder_block_output_resid_post",
        "lens_layer_to_capture_block_offset": 0,
        "capture_evidence": HOOK_SOURCE,
        "source_capture_contract_status": "standard_upstream_inferred_not_fit_byte_attested",
        "source_model_revision": None,
        "source_model_revision_verified": False,
        "fit_domain": "Salesforce/wikitext wikitext-103-raw-v1 train; plain text",
        "evaluation_domain": "native thinking-OFF chat; distribution shift is tested",
        "causal_proof": False,
    }
    if model_id not in SPECS:
        return {
            **common,
            "status": "unavailable",
            "layers": [],
            "reason": (
                "No published classic all-layer J-Lens for this exact model name "
                "in the pinned repository revision. J++/Oracle are different "
                "methods and are not silently substituted."
            ),
            "published_alternative": (
                "J++ all-layer Qwen3.5-9B exists, but requires a separately "
                "declared comparison arm."
                if model_id == "Qwen/Qwen3.5-9B"
                else None
            ),
        }
    spec = SPECS[model_id]
    return {
        **common,
        **spec,
        "status": "available_not_loaded",
        "layers": list(range(spec["target_layer"])),
        "capture_compatibility": "nominal_model_and_block_output_match_only",
        "scope": "diagnostic_only_pending_independent_quality_gate",
    }


def _file_hash(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _model_readout_parts(model: Any):
    for path in ("model.language_model.norm", "model.norm", "language_model.norm"):
        try:
            norm = model.get_submodule(path)
        except (AttributeError, KeyError):
            continue
        head = model.get_output_embeddings()
        if head is None or not torch.is_tensor(getattr(head, "weight", None)):
            raise ValueError("Actual_model_output_embedding_weight_required")
        return norm, head, path
    raise ValueError("Supported_model_final_norm_not_found")


def _norm_device(norm: Any, fallback: torch.device) -> torch.device:
    parameter = next(iter(norm.parameters()), None)
    if parameter is None:
        return fallback
    if parameter.device.type == "meta":
        raise ValueError("Offloaded_meta_final_norm_not_supported")
    return parameter.device


def _decode_selected(states: torch.Tensor, token_ids: list[int], model: Any):
    norm, head, norm_path = _model_readout_parts(model)
    weight = head.weight
    if weight.device.type == "meta":
        raise ValueError("Offloaded_meta_output_embedding_not_supported")
    if weight.ndim != 2 or states.shape[-1] != weight.shape[-1]:
        raise ValueError("Residual_output_embedding_width_mismatch")
    if not token_ids or any(type(token) is not int for token in token_ids):
        raise ValueError("Nonempty_integer_concept_token_ids_required")
    if len(set(token_ids)) != len(token_ids):
        raise ValueError("Unique_concept_token_ids_required")
    if min(token_ids) < 0 or max(token_ids) >= weight.shape[0]:
        raise ValueError("Concept_token_id_out_of_vocabulary")
    device = _norm_device(norm, weight.device)
    ids = torch.tensor(token_ids, device=weight.device, dtype=torch.long)
    rows = weight.index_select(0, ids)
    # These are functional FP32 diagnostics using the original norm parameters
    # and copied vocabulary rows. Calling .float() on tensors is not a model
    # dtype mutation. The native-precision path is retained independently.
    normalized = norm(states.to(device=device, dtype=torch.float32))
    fp32 = F.linear(normalized.to(weight.device).float(), rows.float())
    native_norm = norm(states.to(device=device, dtype=weight.dtype))
    native = F.linear(native_norm.to(weight.device, weight.dtype), rows)
    if getattr(head, "bias", None) is not None:
        selected_bias = head.bias.index_select(0, ids)
        fp32 = fp32 + selected_bias.float()
        native = native + selected_bias.to(native.dtype)
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if softcap is not None:
        fp32 = softcap * torch.tanh(fp32 / softcap)
        native = softcap * torch.tanh(native / softcap)
    if not bool(torch.isfinite(fp32).all()) or not bool(torch.isfinite(native).all()):
        raise ValueError("Nonfinite_selected_concept_readout")
    return (
        fp32.detach().cpu(),
        native.detach().float().cpu(),
        {
            "norm_path": norm_path,
            "model_head_dtype": str(weight.dtype),
            "readout": "FP32_functional_selected_vocabulary_rows",
            "native_selected_readout": "upstream_input_rounding_then_final_norm_and_selected_rows",
            "native_selected_equals_actual_full_head_logits": False,
            "full_vocabulary_rank_computed": False,
            "probability_computed": False,
            "model_parameters_modified": False,
        },
    )


@torch.no_grad()
def plain_concept_readout(h: torch.Tensor, concept_token_ids: list[int], model: Any):
    """Small ordinary-logit-lens diagnostic, also usable when J is unavailable."""
    if not torch.is_tensor(h) or h.ndim != 1 or not bool(torch.isfinite(h).all()):
        raise ValueError("Finite_single_residual_vector_required")
    scores, native, metadata = _decode_selected(h[None], concept_token_ids, model)
    return {
        "logit_lens_logits": {
            str(token): float(scores[0, index]) for index, token in enumerate(concept_token_ids)
        },
        "logit_lens_native_selected_logits": {
            str(token): float(native[0, index]) for index, token in enumerate(concept_token_ids)
        },
        "metadata": metadata,
    }


class PublishedLens:
    """CPU original maps and one lazily cached FP32 device map at a time."""

    def __init__(self, jacobians: dict[int, torch.Tensor], metadata: dict[str, Any]):
        self._jacobians = jacobians
        self.layers = tuple(sorted(jacobians))
        self.source_layers = self.layers
        self.metadata = dict(metadata)
        self.d_model = int(metadata["d_model"])
        self.n_prompts = int(metadata["n_prompts"])
        self.target_layer = int(metadata["target_layer"])
        self._cached_key = None
        self._cached_map = None

    def clear_device_cache(self):
        self._cached_key = None
        self._cached_map = None

    def _map(self, layer: int, device: torch.device) -> torch.Tensor:
        if type(layer) is not int or layer not in self._jacobians:
            raise ValueError("Requested_layer_not_fitted_by_this_lens")
        key = (layer, str(device))
        if self._cached_key != key:
            self.clear_device_cache()
            self._cached_map = self._jacobians[layer].to(device=device, dtype=torch.float32)
            self._cached_key = key
        return self._cached_map

    @torch.no_grad()
    def readout_batch(
        self, states: torch.Tensor, layer: int, concept_token_ids: list[int], model: Any
    ) -> dict[str, Any]:
        if (
            not torch.is_tensor(states)
            or states.ndim != 2
            or states.shape[1] != self.d_model
            or states.shape[0] < 1
            or not bool(torch.isfinite(states).all())
        ):
            raise ValueError("Finite_residual_matrix_N_by_fitted_width_required")
        _, head, _ = _model_readout_parts(model)
        device = head.weight.device
        if device.type == "meta":
            raise ValueError("Offloaded_meta_output_embedding_not_supported")
        residual = states.to(device=device, dtype=torch.float32)
        transported = residual @ self._map(layer, device).T
        j_scores, j_native, detail = _decode_selected(transported, concept_token_ids, model)
        raw_scores, raw_native, _ = _decode_selected(residual, concept_token_ids, model)
        return {
            "layer": layer,
            "capture_block": layer,
            "concept_token_ids": list(concept_token_ids),
            "j_logits": {str(t): j_scores[:, i].tolist() for i, t in enumerate(concept_token_ids)},
            "logit_lens_logits": {
                str(t): raw_scores[:, i].tolist() for i, t in enumerate(concept_token_ids)
            },
            "j_native_selected_logits": {
                str(t): j_native[:, i].tolist() for i, t in enumerate(concept_token_ids)
            },
            "logit_lens_native_selected_logits": {
                str(t): raw_native[:, i].tolist() for i, t in enumerate(concept_token_ids)
            },
            "residual_l2": residual.norm(dim=1).detach().cpu().tolist(),
            "transported_l2": transported.norm(dim=1).detach().cpu().tolist(),
            "metadata": {
                **detail,
                "method": "classic_averaged_jacobian_lens",
                "capture_point": "decoder_block_output_resid_post",
                "capture_point_verified_on_input_tensor": False,
                "residual_input_dtype": str(states.dtype),
                "source_model_revision_verified": False,
                "nominal_model_id": self.metadata["model_id"],
                "rank_or_hidden_concept_proof": False,
                "finite_causal_intervention_performed": False,
            },
        }

    @torch.no_grad()
    def readout(
        self, h: torch.Tensor, layer: int, concept_token_ids: list[int], model: Any
    ) -> dict[str, Any]:
        if not torch.is_tensor(h) or h.ndim != 1:
            raise ValueError("Single_residual_vector_required")
        result = self.readout_batch(h[None], layer, concept_token_ids, model)
        for key in (
            "j_logits",
            "logit_lens_logits",
            "j_native_selected_logits",
            "logit_lens_native_selected_logits",
        ):
            result[key] = {token: values[0] for token, values in result[key].items()}
        for key in ("residual_l2", "transported_l2"):
            result[key] = result[key][0]
        return result


def load_published_lens(
    model_id: str, revision_manifest: dict[str, Any] | None = None
) -> PublishedLens | dict[str, Any]:
    """Download/verify a pinned classic lens, or return explicit unavailability.

    ``revision_manifest`` may provide ``model_revision`` (or ``revision``),
    ``lens_path`` for already-downloaded bytes, ``local_files_only`` and
    ``cache_dir``.  It does not certify an upstream source-model revision.
    ``download=False`` returns the availability contract without I/O.
    Model/lens format/hash mismatches raise; they are not silently downgraded.
    """
    manifest = dict(revision_manifest or {})
    if "models" in manifest:
        manifest = dict(manifest["models"].get(model_id, {}))
    info = published_lens_spec(model_id)
    info["evaluation_model_revision"] = manifest.get("model_revision", manifest.get("revision"))
    if info["status"] == "unavailable" or manifest.get("download") is False:
        return info
    if manifest.get("lens_path") is not None:
        path = Path(manifest["lens_path"])
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id=REPOSITORY,
                filename=info["filename"],
                revision=REVISION,
                local_files_only=bool(manifest.get("local_files_only", False)),
                cache_dir=manifest.get("cache_dir"),
            )
        )
    if path.stat().st_size != info["size"] or _file_hash(path) != info["sha256"]:
        raise ValueError("Pinned_published_JLens_bytes_mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("J"), dict):
        raise ValueError("Published_classic_JLens_tensor_dictionary_required")
    if (
        payload.get("d_model") != info["d_model"]
        or payload.get("n_prompts") != info["n_prompts"]
        or payload.get("source_layers") != info["layers"]
        or sorted(payload["J"]) != info["layers"]
    ):
        raise ValueError("Published_classic_JLens_metadata_mismatch")
    for tensor in payload["J"].values():
        if (
            not torch.is_tensor(tensor)
            or tensor.shape != (info["d_model"], info["d_model"])
            or tensor.dtype != torch.float16
            or tensor.device.type != "cpu"
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError("Finite_published_FP16_Jacobian_square_matrices_required")
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Published_provenance_mapping_required")
    if "model_id" in provenance and provenance["model_id"] != model_id:
        raise ValueError("Published_source_model_name_mismatch")
    if "target_layer" in provenance and provenance["target_layer"] != info["target_layer"]:
        raise ValueError("Published_target_residual_site_mismatch")
    return PublishedLens(
        payload["J"],
        {
            **info,
            "status": "loaded_SHA_verified_nominal_compatibility_only",
            "file_hash_verified": True,
            "upstream_provenance": provenance,
            "fit_model_precision": "bfloat16",
            "stored_map_precision": "float16",
            "transport_precision": "float32",
            "source_model_revision_verified": False,
            "unembed_evidence": UNEMBED_SOURCE,
        },
    )
