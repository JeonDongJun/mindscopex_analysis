"""Actual CPU BF16 graph probes; no model download, generation library or GPU."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mindscopex_analysis import native_local_jacobian as subject  # noqa: E402


class Cache:
    __module__ = "transformers.cache_utils"

    def __init__(self):
        self.length = 0

    def get_seq_length(self):
        return self.length


class Block(nn.Module):
    def __init__(self, *, packaging="tensor"):
        super().__init__()
        self.packaging = packaging

    def forward(self, hidden):
        result = hidden * 0.75
        if self.packaging == "tuple":
            return result, "fixed metadata"
        if self.packaging == "list":
            return [result, "fixed metadata"]
        return result


class Toy(nn.Module):
    def __init__(self, *, packaging="tensor"):
        super().__init__()
        self.embedding = nn.Embedding(8, 4, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([Block(packaging=packaging), Block()])
        self.head = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        self.calls = 0
        self.fail_downstream = False
        self.gradient_drift = False
        self.seen_kwargs = []
        self.requires_grad_(False)
        self.eval()
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(32).reshape(8, 4) / 32)
            self.head.weight.copy_(torch.arange(32).reshape(8, 4) / 16 - 1)

    def forward(
        self, input_ids, *, use_cache, past_key_values, logits_to_keep, attention_mask, position_ids
    ):
        assert use_cache is True
        assert past_key_values.get_seq_length() == 0
        self.calls += 1
        self.seen_kwargs.append(
            {
                "mask": attention_mask.clone(),
                "positions": position_ids.clone(),
                "keep": logits_to_keep,
                "cache": past_key_values,
            }
        )
        hidden = self.embedding(input_ids)
        output = self.layers[0](hidden)
        hidden = output[0] if isinstance(output, (list, tuple)) else output
        if self.fail_downstream:
            raise RuntimeError("prespecified downstream error")
        if self.gradient_drift and torch.is_grad_enabled():
            hidden = hidden + 0.5
        hidden = self.layers[1](hidden)
        past_key_values.length = input_ids.shape[1]
        return SimpleNamespace(logits=self.head(hidden[:, -logits_to_keep:]))


@pytest.fixture
def prepared():
    return {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "use_cache": True,
        "past_key_values": Cache(),
        "logits_to_keep": 1,
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2]]),
    }


def reference(model, prepared):
    before = subject.hook_inventory(model)
    with (
        torch.no_grad(),
        subject.capture_native_first_forward(model) as original,
        subject.capture_first_head(model.head) as head,
    ):
        model(**prepared)
    assert subject.hook_inventory(model) == before
    frozen = original["kwargs"]
    anchor = (model.embedding(frozen["input_ids"])[0, -1] * 0.75).detach().cpu()
    result = {
        "state": anchor,
        "actual": anchor,
        "head_input": head["input"],
        "logits": head["logits"],
        "score": float(head["logits"][1].float() - head["logits"][2].float()),
    }
    return frozen, anchor, result


def score(model, frozen, anchor, **kwargs):
    return subject.first_prefill_score(
        model,
        model.head,
        frozen,
        module_path="layers.0",
        anchor=anchor,
        wrong_id=1,
        correct_id=2,
        **kwargs,
    )


@pytest.mark.parametrize("packaging", ["tensor", "tuple", "list"])
def test_actual_BF16_leaf_forward_gradient_and_exact_identity(prepared, packaging):
    model = Toy(packaging=packaging)
    frozen, anchor, expected = reference(model, prepared)
    initial = subject.hook_inventory(model)
    no_grad = score(model, frozen, anchor)
    grad = score(model, frozen, anchor, gradient=True)
    subject.require_exact_reference(no_grad, expected)
    subject.require_exact_reference(grad, expected)
    assert grad["gradient"].shape == anchor.shape
    assert grad["gradient"].dtype == torch.float32
    assert torch.isfinite(grad["gradient"]).all() and grad["gradient"].abs().sum() > 0
    assert subject.hook_inventory(model) == initial
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert model.head.weight.dtype == torch.bfloat16
    assert all(
        torch.equal(r["positions"], frozen["position_ids"]) and r["keep"] == 1
        for r in model.seen_kwargs
    )
    assert frozen["past_key_values"].get_seq_length() == 0
    assert len({id(r["cache"]) for r in model.seen_kwargs}) == 3


def test_autograd_path_change_is_not_tolerated(prepared):
    model = Toy()
    frozen, anchor, expected = reference(model, prepared)
    model.gradient_drift = True
    actual = score(model, frozen, anchor, gradient=True)
    with pytest.raises(ValueError, match="not_bit_exact"):
        subject.require_exact_reference(actual, expected)


def test_wrong_anchor_fails_before_downstream_attribution(prepared):
    model = Toy()
    frozen, anchor, _ = reference(model, prepared)
    with pytest.raises(ValueError, match="h0_not_bit_exact"):
        score(model, frozen, anchor + 0.5, gradient=True)
    assert not model.layers[0]._forward_hooks and not model.head._forward_hooks


def test_downstream_exception_always_restores_hooks(prepared):
    model = Toy()
    frozen, anchor, _ = reference(model, prepared)
    before = subject.hook_inventory(model)
    model.fail_downstream = True
    with pytest.raises(RuntimeError, match="downstream"):
        score(model, frozen, anchor, gradient=True)
    assert subject.hook_inventory(model) == before


def test_unfrozen_parameter_or_stale_grad_is_forbidden(prepared):
    model = Toy()
    frozen, anchor, _ = reference(model, prepared)
    model.head.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="All_parameters_frozen"):
        score(model, frozen, anchor, gradient=True)
    model.head.weight.requires_grad_(False)
    model.head.weight.grad = torch.ones_like(model.head.weight)
    with pytest.raises(ValueError, match="All_parameters_frozen"):
        score(model, frozen, anchor, gradient=True)


def test_capture_clones_empty_cache_before_original_mutation(prepared):
    model = Toy()
    frozen, _, _ = reference(model, prepared)
    assert prepared["past_key_values"].get_seq_length() == 3
    assert frozen["past_key_values"].get_seq_length() == 0
    clone = subject.clone_forward_value(frozen)
    clone["input_ids"][0, 0] = 7
    clone["past_key_values"].length = 99
    assert frozen["input_ids"].tolist() == [[1, 2, 3]]
    assert frozen["past_key_values"].get_seq_length() == 0


def test_nonempty_or_untrusted_cache_is_not_changed_to_no_cache():
    cache = Cache()
    cache.length = 1
    with pytest.raises(ValueError, match="empty_prefill_cache"):
        subject.clone_forward_value(cache)
    with pytest.raises(ValueError, match="Unsupported_native"):
        subject.clone_forward_value(SimpleNamespace())


def test_capture_fails_when_actual_generation_uses_no_cache(prepared):
    model = Toy()
    prepared["use_cache"] = False
    with pytest.raises(ValueError, match="keyword_prefill_with_cache"):
        with subject.capture_native_first_forward(model):
            model(**prepared)
    assert not model._forward_pre_hooks


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(map(chr, ids))


def test_OTHER_endpoint_is_observed10_not_hypothetical_foil3():
    result = subject.endpoint_ids(
        Tokenizer(), observed_wrong="10", correct="7", designated_foil="3"
    )
    assert result["endpoints"]["observed_wrong"]["token_ids"] == [49, 48]
    assert result["observed_wrong_is_designated_foil"] is False
    assert result["whole_answer_probability"] is False


@pytest.mark.parametrize("wrong,gold", [("10", "12"), ("10 units", "7"), ("1e1", "7"), ("", "7")])
def test_ambiguous_or_colliding_endpoints_are_unavailable(wrong, gold):
    result = subject.endpoint_ids(
        Tokenizer(), observed_wrong=wrong, correct=gold, designated_foil="3"
    )
    assert result["status"].startswith("unavailable_")


def test_actual_finite_edits_use_realized_BF16_delta(prepared):
    model = Toy()
    frozen, anchor, expected = reference(model, prepared)
    grad = score(model, frozen, anchor, gradient=True)["gradient"]
    direction = torch.ones_like(anchor, dtype=torch.float32)
    plus = score(model, frozen, anchor, delta=0.03 * direction)
    minus = score(model, frozen, anchor, delta=-0.03 * direction)
    record = subject.finite_edit_record(
        grad, anchor, direction, 0.03, plus, minus, expected["score"]
    )
    actual_plus = plus["actual"].float() - anchor.float()
    assert record["plus_actual_l2"] == float(actual_plus.double().norm())
    assert record["plus_actual_delta_linear_prediction"] == float(
        torch.dot(grad.double(), actual_plus.double())
    )
    assert record["plus_actual_logit_gap_change"] == plus["score"] - expected["score"]
    assert record["quantized_both_noop"] is False


def test_quantized_zero_edit_is_not_informative(prepared):
    model = Toy()
    frozen, anchor, expected = reference(model, prepared)
    grad = score(model, frozen, anchor, gradient=True)["gradient"]
    direction = torch.ones_like(anchor, dtype=torch.float32)
    plus = score(model, frozen, anchor, delta=1e-10 * direction)
    minus = score(model, frozen, anchor, delta=-1e-10 * direction)
    record = subject.finite_edit_record(
        grad, anchor, direction, 0.01, plus, minus, expected["score"]
    )
    assert record["quantized_both_noop"] is True
    assert record["plus_actual_l2"] == record["minus_actual_l2"] == 0


def test_descriptor_preserves_original_cache_class_and_all_tensor_kwargs(prepared):
    descriptor = subject.describe_forward_value(prepared)
    assert set(descriptor) == set(prepared)
    assert descriptor["past_key_values"]["class"] == "transformers.cache_utils.Cache"
    assert descriptor["use_cache"] is True
    assert descriptor["position_ids"]["shape"] == [1, 3]
    assert prepared == copy.copy(prepared)
