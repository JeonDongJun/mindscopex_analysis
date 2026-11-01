"""Explicit Qwen-Scope demo/report encoder, separate from historical protocols.

The official model cards use uncentered value TopK without a ReLU. The pinned
official QwenScope app instead applies ReLU before value TopK. This module
deliberately follows the latter, adding a declared stable feature-ID tie rule.
It is not a silent change to qwen_scope.encode_qwen_scope_topk or to any frozen
centered, absolute-TopK experimental worker. Decoder bias is NOT subtracted.

Official reference, get_sae / topk_relu / compute_sae_features:
https://huggingface.co/spaces/Qwen/QwenScope/blob/
8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from mindscopex_analysis.qwen_scope import QwenScopeSAE

ENCODING_ID = "qwen_scope_uncentered_relu_value_topk_fp32_stable_feature_id_v1"
OFFICIAL_APP_REVISION = "8f9f60b7eb3e19207bfd640214c9ae68320e6453"
OFFICIAL_APP_URL = (
    "https://huggingface.co/spaces/Qwen/QwenScope/blob/" + OFFICIAL_APP_REVISION + "/app.py"
)


def official_qwen_scope_encoding_metadata() -> dict[str, Any]:
    """Fresh JSON-compatible declaration; no loading, downloading or mutation."""
    return {
        "encoding_id": ENCODING_ID,
        "official_app_revision": OFFICIAL_APP_REVISION,
        "official_app_url": OFFICIAL_APP_URL,
        "official_functions": ["get_sae", "topk_relu", "compute_sae_features"],
        "preactivation": "h @ W_enc.T + b_enc",
        "subtract_decoder_bias": False,
        "sparsifier": "ReLU_then_descending_value_TopK",
        "absolute_value_ranking": False,
        "top_k": "sae.top_k; caller_must_pin_the_checkpoint_K",
        "computation_dtype": "torch.float32",
        "tie_rule": "ascending_feature_ID_for_equal_post_ReLU_values",
        "indices_may_include_zero_fillers": True,
        "model_card_difference": "model_card_example_has_value_TopK_but_omits_ReLU",
        "numerical_scope": "declared_math_and_stable_ties_not_cross_device_bitwise_identity",
    }


def _official_preactivations(residual: torch.Tensor, sae: QwenScopeSAE) -> torch.Tensor:
    if not isinstance(residual, torch.Tensor) or residual.ndim < 1:
        raise ValueError("official_encoder_needs_a_residual_tensor_with_hidden_axis")
    if not residual.is_floating_point():
        raise ValueError("official_encoder_needs_real_floating_residuals")
    encoder, bias = sae.W_enc, sae.b_enc
    if (
        not isinstance(encoder, torch.Tensor)
        or encoder.ndim != 2
        or encoder.shape[0] < 1
        or encoder.shape[1] < 1
        or not isinstance(bias, torch.Tensor)
        or bias.shape != (encoder.shape[0],)
        or encoder.device != bias.device
    ):
        raise ValueError("official_encoder_weight_bias_shape_and_device_must_match")
    # The official app caches encoder.T.float() and b_enc.float() once at load.
    # Require the already loaded FP32 parameters rather than silently allocating
    # a potentially multi-GB converted encoder on every token/case call.
    if encoder.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("official_encoder_parameters_must_be_loaded_as_FP32")
    if residual.shape[-1] != encoder.shape[1]:
        raise ValueError("official_encoder_residual_hidden_width_mismatch")
    if type(sae.top_k) is not int or not 0 < sae.top_k <= encoder.shape[0]:
        raise ValueError("official_encoder_top_k_must_be_an_integer_within_dictionary")
    hidden = residual.to(device=encoder.device, dtype=torch.float32)
    if not bool(torch.isfinite(hidden).all()):
        raise ValueError("official_encoder_residual_must_be_finite_in_FP32")
    # b_dec belongs to reconstruction. It must NOT shift encoder inputs.
    # A surrounding model autocast context must not silently turn this explicit
    # FP32 analysis matmul into BF16/FP16. The context is restored on exit.
    with torch.autocast(device_type=encoder.device.type, enabled=False):
        preactivation = hidden @ encoder.T + bias
    if not bool(torch.isfinite(preactivation).all()):
        raise ValueError("official_encoder_preactivations_must_be_finite")
    return preactivation


def encode_qwen_scope_official_topk(
    residual: torch.Tensor,
    sae: QwenScopeSAE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 nonnegative values and feature IDs, shaped ``(..., K)``.

    Accepts one hidden vector or arbitrary batch/token leading dimensions.
    The computation is ``TopK(ReLU(h @ W_enc.T + b_enc))``, never centered or
    ranked by absolute magnitude. Exact ties use ascending feature ID. Unlike
    torch.topk's unspecified tie order, this declared convention is repeatable.

    Exactly K slots are returned, but slots with value zero are only padding:
    a feature fires iff its coefficient is strictly positive. The historical
    qwen_scope.encode_qwen_scope_topk remains unchanged and may return negatives.
    This function never changes residuals, parameters, decoder bias or K.
    """
    rectified = torch.relu(_official_preactivations(residual, sae))
    indices = torch.argsort(rectified, dim=-1, descending=True, stable=True)[..., : sae.top_k]
    values = rectified.gather(-1, indices)
    return values, indices


def qwen_scope_official_sparse_activations(
    residual: torch.Tensor,
    sae: QwenScopeSAE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(dense_sparse, indices)`` for single-vector or batch callers.

    ``dense_sparse`` has shape ``(..., d_sae)`` and is zero outside the selected
    slots. ``indices`` includes zero fillers, just like the compact encoder;
    do not equate membership alone with activation. This wrapper makes the new
    protocol usable as an explicit replacement for a worker's sparse_encoding,
    without changing that historical function or any checkpoint/manifest.
    """
    values, indices = encode_qwen_scope_official_topk(residual, sae)
    sparse = values.new_zeros((*values.shape[:-1], sae.W_enc.shape[0]))
    sparse.scatter_(-1, indices, values)
    return sparse, indices
