"""CPU-only official-math regression tests; no checkpoint download or model call."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from mindscopex_analysis.qwen_scope import QwenScopeSAE, encode_qwen_scope_topk
from mindscopex_analysis.qwen_scope_official import (
    ENCODING_ID,
    OFFICIAL_APP_REVISION,
    encode_qwen_scope_official_topk,
    official_qwen_scope_encoding_metadata,
    qwen_scope_official_sparse_activations,
)


def sae(*, k=2):
    return QwenScopeSAE(
        repo_id="fixture/no-download",
        layer=7,
        W_enc=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -2.0]]),
        W_dec=torch.tensor([[1.0, 0.0, 1.0, -1.0], [0.0, 1.0, 1.0, -2.0]]),
        b_enc=torch.tensor([0.5, -0.25, 1.0, -100.0]),
        b_dec=torch.tensor([10.0, 20.0]),
        top_k=k,
    )


def official_demo_reference(hidden, checkpoint):
    # Independent direct transcription of the official get_sae /
    # compute_sae_features / topk_relu math. torch.topk tie choices are not
    # asserted here; only the resulting sparse values are compared.
    pre = hidden.float() @ checkpoint.W_enc.T.float() + checkpoint.b_enc.float()
    rectified = torch.relu(pre)
    values, indices = torch.topk(rectified, checkpoint.top_k, dim=-1)
    out = torch.zeros_like(rectified)
    out.scatter_(-1, indices, values)
    return out


@pytest.mark.parametrize("shape", [(2,), (3, 2), (2, 3, 2), (2, 1, 3, 2), (0, 2)])
def test_single_and_batch_shapes_match_official_demo_math(shape):
    generator = torch.Generator().manual_seed(47)
    hidden = torch.randn(shape, generator=generator)
    checkpoint = sae()
    sparse, indices = qwen_scope_official_sparse_activations(hidden, checkpoint)
    values, compact = encode_qwen_scope_official_topk(hidden, checkpoint)
    assert sparse.shape == (*shape[:-1], 4)
    assert values.shape == indices.shape == (*shape[:-1], 2)
    assert torch.equal(indices, compact)
    assert sparse.dtype == values.dtype == torch.float32
    assert indices.dtype == torch.int64
    assert torch.equal(sparse, official_demo_reference(hidden, checkpoint))


def test_nonzero_decoder_bias_is_never_subtracted():
    checkpoint = sae()
    hidden = torch.tensor([2.0, 3.0], dtype=torch.bfloat16)
    values, indices = encode_qwen_scope_official_topk(hidden, checkpoint)
    assert indices.tolist() == [2, 1]
    assert values.tolist() == [6.0, 2.75]
    checkpoint.b_dec = torch.tensor([-1234.0, 9876.0])
    second, second_indices = encode_qwen_scope_official_topk(hidden, checkpoint)
    assert torch.equal(values, second) and torch.equal(indices, second_indices)


def test_large_negative_preactivation_cannot_steal_a_positive_slot():
    checkpoint = sae()
    hidden = torch.tensor([2.0, 3.0])
    pre = checkpoint.W_enc @ hidden + checkpoint.b_enc
    assert pre[3] == -108.0 and int(pre.abs().argmax()) == 3
    values, indices = encode_qwen_scope_official_topk(hidden, checkpoint)
    assert indices.tolist() == [2, 1] and values.tolist() == [6.0, 2.75]
    sparse, _ = qwen_scope_official_sparse_activations(hidden, checkpoint)
    assert sparse[3] == 0 and (sparse > 0).sum() == 2


def test_ReLU_makes_the_intentional_model_card_difference_explicit():
    checkpoint = sae(k=3)
    checkpoint.W_enc = torch.zeros(4, 2)
    checkpoint.b_enc = torch.tensor([-1000.0, -3.0, -2.0, -1.0])
    hidden = torch.zeros(2)
    official, ids = encode_qwen_scope_official_topk(hidden, checkpoint)
    historical, historical_ids = encode_qwen_scope_topk(hidden, checkpoint)
    assert official.tolist() == [0.0, 0.0, 0.0] and ids.tolist() == [0, 1, 2]
    assert historical.tolist() == [-1.0, -2.0, -3.0] and historical_ids.tolist() == [3, 2, 1]


def test_positive_ties_are_resolved_by_ascending_feature_ID():
    checkpoint = sae(k=2)
    checkpoint.W_enc.zero_()
    checkpoint.b_enc = torch.tensor([3.0, 4.0, 4.0, 4.0])
    values, indices = encode_qwen_scope_official_topk(torch.zeros(2), checkpoint)
    assert indices.tolist() == [1, 2] and values.tolist() == [4.0, 4.0]


def test_zero_fillers_do_not_count_as_firing_features():
    checkpoint = sae(k=3)
    checkpoint.W_enc.zero_()
    checkpoint.b_enc = torch.tensor([-10.0, 0.0, 4.0, -2.0])
    values, indices = encode_qwen_scope_official_topk(torch.zeros(2), checkpoint)
    assert values.tolist() == [4.0, 0.0, 0.0] and indices.tolist() == [2, 0, 1]
    sparse, _ = qwen_scope_official_sparse_activations(torch.zeros(2), checkpoint)
    assert torch.nonzero(sparse > 0).flatten().tolist() == [2]


def test_all_features_retained_still_means_ReLU_not_signed_reconstruction():
    checkpoint = sae(k=4)
    hidden = torch.tensor([2.0, 3.0])
    sparse, _ = qwen_scope_official_sparse_activations(hidden, checkpoint)
    assert torch.equal(sparse, torch.relu(checkpoint.W_enc @ hidden + checkpoint.b_enc))


def test_native_BF16_input_is_promoted_to_FP32_without_mutating_anything():
    checkpoint = sae()
    hidden = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16)
    initial = deepcopy(checkpoint)
    original = hidden.clone()
    values, _ = encode_qwen_scope_official_topk(hidden, checkpoint)
    assert values.dtype == torch.float32 and hidden.dtype == torch.bfloat16
    assert torch.equal(hidden, original)
    assert checkpoint.top_k == initial.top_k
    for field in ("W_enc", "W_dec", "b_enc", "b_dec"):
        assert torch.equal(getattr(checkpoint, field), getattr(initial, field))


def test_outer_autocast_cannot_silently_downcast_the_analysis_matmul():
    checkpoint = sae()
    hidden = torch.tensor([[2.123456, 3.765432]])
    expected, ids = encode_qwen_scope_official_topk(hidden, checkpoint)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        observed, observed_ids = encode_qwen_scope_official_topk(hidden, checkpoint)
        # Leaving the helper restores the caller's autocast regime.
        assert (hidden @ checkpoint.W_enc.T).dtype == torch.bfloat16
    assert torch.equal(observed, expected)
    assert torch.equal(observed_ids, ids)


@pytest.mark.parametrize("k", [0, -1, 5, True, 2.0, None])
def test_invalid_K_is_rejected(k):
    checkpoint = sae()
    checkpoint.top_k = k
    with pytest.raises(ValueError, match="integer_within_dictionary"):
        encode_qwen_scope_official_topk(torch.zeros(2), checkpoint)


@pytest.mark.parametrize(
    "hidden", [torch.tensor(2.0), torch.zeros(3), torch.ones(2, dtype=torch.int64)]
)
def test_wrong_hidden_shape_or_dtype_is_rejected(hidden):
    with pytest.raises(ValueError):
        encode_qwen_scope_official_topk(hidden, sae())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_residual_is_rejected(bad):
    with pytest.raises(ValueError, match="residual_must_be_finite"):
        encode_qwen_scope_official_topk(torch.tensor([bad, 0.0]), sae())


def test_FP32_conversion_overflow_is_not_silently_rectified():
    with pytest.raises(ValueError, match="residual_must_be_finite"):
        encode_qwen_scope_official_topk(torch.tensor([1e300, 0.0], dtype=torch.float64), sae())


def test_nonfinite_preactivation_is_rejected():
    checkpoint = sae()
    checkpoint.b_enc[0] = float("nan")
    with pytest.raises(ValueError, match="preactivations_must_be_finite"):
        encode_qwen_scope_official_topk(torch.ones(2), checkpoint)


def test_malformed_encoder_and_bias_are_rejected():
    checkpoint = sae()
    checkpoint.b_enc = torch.zeros(4, 1)
    with pytest.raises(ValueError, match="weight_bias_shape_and_device"):
        encode_qwen_scope_official_topk(torch.ones(2), checkpoint)
    checkpoint = sae()
    checkpoint.W_enc = torch.ones(4)
    with pytest.raises(ValueError, match="weight_bias_shape_and_device"):
        encode_qwen_scope_official_topk(torch.ones(2), checkpoint)


def test_parameters_must_be_preloaded_FP32_not_reconverted_per_call():
    checkpoint = sae().to(dtype=torch.float16)
    with pytest.raises(ValueError, match="parameters_must_be_loaded_as_FP32"):
        encode_qwen_scope_official_topk(torch.ones(2), checkpoint)


def test_decoder_tensors_are_not_used_in_encoding():
    original = sae()
    encoder_only = SimpleNamespace(W_enc=original.W_enc, b_enc=original.b_enc, top_k=2)
    values, indices = encode_qwen_scope_official_topk(torch.tensor([2.0, 3.0]), encoder_only)
    assert values.tolist() == [6.0, 2.75] and indices.tolist() == [2, 1]


def test_metadata_declares_source_formula_model_card_difference_and_ties():
    spec = official_qwen_scope_encoding_metadata()
    assert spec["encoding_id"] == ENCODING_ID
    assert spec["official_app_revision"] == OFFICIAL_APP_REVISION
    assert spec["subtract_decoder_bias"] is False
    assert spec["absolute_value_ranking"] is False
    assert spec["indices_may_include_zero_fillers"] is True
    assert "omits_ReLU" in spec["model_card_difference"]
    spec["official_functions"].clear()
    assert len(official_qwen_scope_encoding_metadata()["official_functions"]) == 3
