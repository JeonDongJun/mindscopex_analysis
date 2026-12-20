"""Actual CPU BF16 cached graphs; no HF downloads, GPU or cache-off fallback."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mindscopex_analysis import native_conditional_jacobian as subject  # noqa: E402


class Cache:
    __module__ = "transformers.cache_utils"

    def __init__(self):
        self.length, self.hidden = 0, None

    def get_seq_length(self):
        return self.length


class Block(nn.Module):
    def __init__(self, packaging="tensor"):
        super().__init__()
        self.packaging = packaging

    def forward(self, hidden):
        if self.packaging == "tuple":
            return hidden, "unchanged block metadata"
        if self.packaging == "list":
            return [hidden, "unchanged block metadata"]
        return hidden


class Toy(nn.Module):
    def __init__(self, packaging="tensor"):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [Block(packaging if i == 55 else "tensor") for i in range(64)]
        )
        self.embedding = nn.Embedding(32, 4, dtype=torch.bfloat16)
        self.head = nn.Linear(4, 32, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(128).reshape(32, 4) / 64)
            self.head.weight.copy_(torch.arange(128).reshape(32, 4) / 32 - 1)
        self.eval().requires_grad_(False)
        self.seen_caches, self.seen_ids, self.seen_flags = [], [], []
        self.inplace_failure, self.gradient_drift, self.output_drift = False, False, False
        self.downstream_failure = False

    def forward(
        self, input_ids, *, past_key_values, use_cache, attention_mask, position_ids, logits_to_keep
    ):
        assert use_cache is True
        assert torch.equal(attention_mask, torch.ones_like(attention_mask))
        assert logits_to_keep == 1
        self.seen_caches.append(past_key_values)
        self.seen_ids.append(input_ids.tolist())
        self.seen_flags.append(torch.is_grad_enabled())
        hidden = self.embedding(input_ids)
        if past_key_values.length:
            cached = past_key_values.hidden
            hidden = hidden + (cached.square() if self.inplace_failure else cached) * 0.125
            if self.inplace_failure and torch.is_grad_enabled():
                cached.add_(0.25)  # Genuine saved-tensor version violation on backward.
        for i, block in enumerate(self.model.language_model.layers):
            output = block(hidden)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if i == 60 and self.downstream_failure:
                raise RuntimeError("native downstream forward unsupported")
        if self.gradient_drift and torch.is_grad_enabled():
            hidden = hidden + 0.5
        past_key_values.length += input_ids.shape[1]
        past_key_values.hidden = hidden[:, -1:].clone()
        logits = self.head(hidden[:, -1:])
        if self.output_drift:
            logits = logits + 1
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def kwargs(ids, cache, start):
    return {
        "input_ids": torch.tensor([ids]),
        "past_key_values": cache,
        "use_cache": True,
        "attention_mask": torch.ones(1, start + len(ids), dtype=torch.long),
        "position_ids": torch.tensor([list(range(start, start + len(ids)))]),
        "logits_to_keep": 1,
    }


def prepare(model):
    initial_hooks = subject.first.hook_inventory(model)
    cache = Cache()
    with (
        torch.inference_mode(),
        subject.capture_native_three_forwards(model) as bridge,
        subject.capture_heads(model.head, 3) as heads,
    ):
        model(**kwargs([2, 4, 6], cache, 0))
        model(**kwargs([16], cache, 3))
        model(**kwargs([18], cache, 4))
    assert subject.first.hook_inventory(model) == initial_hooks
    anchor = model.embedding(torch.tensor(6)).detach().cpu()
    reference = {
        "state": anchor,
        "actual": anchor,
        "heads": heads,
        "score": float(heads[1]["logits"][18].float() - heads[1]["logits"][15].float()),
    }
    return bridge, anchor, reference


@pytest.mark.parametrize("packaging", ["tensor", "tuple", "list"])
def test_actual_cached_BF16_two_step_VJP_and_three_step_identity(packaging):
    model = Toy(packaging)
    bridge, anchor, expected = prepare(model)
    hooks = subject.first.hook_inventory(model)
    identity = subject.replay(model, model.head, bridge, anchor=anchor, eos=True)
    subject.require_exact(identity, expected)
    measured = subject.replay(model, model.head, bridge, anchor=anchor, gradient=True)
    subject.require_exact(measured, {**expected, "heads": expected["heads"][:2]})
    assert measured["gradient"].dtype == torch.float32
    assert measured["gradient"].shape == (4,) and measured["gradient"].abs().sum() > 0
    assert measured["forward_calls"] == 2
    assert identity["forward_calls"] == 3
    assert measured["teacherforced_common_prefix"] == [16]
    assert measured["unmodified_native_cache_graph"] is True
    assert bridge["kwargs"][0]["past_key_values"].get_seq_length() == 0
    assert "past_key_values" not in bridge["kwargs"][1]
    assert model.seen_caches[-1] is model.seen_caches[-2]
    assert model.seen_caches[-2] is not model.seen_caches[-3]
    assert model.seen_ids[-2:] == [[[2, 4, 6]], [[16]]]
    assert subject.first.hook_inventory(model) == hooks
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_inplace_native_cache_failure_is_not_replaced_by_full_prefix_or_cacheoff():
    model = Toy()
    model.inplace_failure = True
    bridge, anchor, expected = prepare(model)
    initial = subject.first.hook_inventory(model)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        subject.replay(model, model.head, bridge, anchor=anchor, gradient=True)
    assert model.seen_ids[-2:] == [[[2, 4, 6]], [[16]]]
    assert subject.first.hook_inventory(model) == initial
    assert all(p.grad is None for p in model.parameters())
    finite = subject.replay(model, model.head, bridge, anchor=anchor)
    subject.require_exact(finite, {**expected, "heads": expected["heads"][:2]})


def test_gradient_native_value_drift_fails_bit_exact_gate():
    model = Toy()
    bridge, anchor, expected = prepare(model)
    model.gradient_drift = True
    value = subject.replay(model, model.head, bridge, anchor=anchor, gradient=True)
    with pytest.raises(ValueError, match="not_bit_exact"):
        subject.require_exact(value, {**expected, "heads": expected["heads"][:2]})


@pytest.mark.parametrize("failure", ["anchor", "downstream", "output", "unfrozen"])
def test_failures_restore_all_hooks_and_never_mutate_original_empty_cache(failure):
    model = Toy()
    bridge, anchor, _ = prepare(model)
    before = subject.first.hook_inventory(model)
    if failure == "anchor":
        anchor = anchor + 0.5
    elif failure == "downstream":
        model.downstream_failure = True
    elif failure == "output":
        model.output_drift = True
    else:
        model.head.weight.requires_grad_(True)
    with pytest.raises((RuntimeError, ValueError)):
        subject.replay(model, model.head, bridge, anchor=anchor, gradient=True)
    assert subject.first.hook_inventory(model) == before
    assert bridge["kwargs"][0]["past_key_values"].get_seq_length() == 0


def test_each_finite_probe_has_fresh_empty_cache_and_actual_BF16_delta():
    model = Toy()
    bridge, anchor, reference = prepare(model)
    gradient = subject.replay(model, model.head, bridge, anchor=anchor, gradient=True)["gradient"]
    direction = torch.ones(4)
    plus = subject.replay(model, model.head, bridge, anchor=anchor, delta=0.03 * direction)
    minus = subject.replay(model, model.head, bridge, anchor=anchor, delta=-0.03 * direction)
    record = subject.finite_record(
        anchor, direction, 0.03, plus, minus, reference["score"], gradient
    )
    assert record["plus_actual_l2"] == float(
        (plus["actual"].float() - anchor.float()).double().norm()
    )
    assert record["is_exact_jacobian"] is False
    assert record["whole_answer_probability"] is False
    assert record["quantized_both_noop"] is False
    assert model.seen_caches[-4] is model.seen_caches[-3]
    assert model.seen_caches[-2] is model.seen_caches[-1]
    assert model.seen_caches[-4] is not model.seen_caches[-2]


def test_quantized_noop_is_never_informative_derivative_support():
    model = Toy()
    bridge, anchor, reference = prepare(model)
    plus = subject.replay(model, model.head, bridge, anchor=anchor, delta=torch.ones(4) * 1e-10)
    minus = subject.replay(model, model.head, bridge, anchor=anchor, delta=-torch.ones(4) * 1e-10)
    row = subject.finite_record(anchor, torch.ones(4), 0.03, plus, minus, reference["score"])
    assert row["quantized_both_noop"] is True
    assert row["plus_actual_l2"] == row["minus_actual_l2"] == 0
    assert row["central_directional_estimate"] == 0
    assert "requested_continuous_central_derivative" not in row


def test_projection_is_fixed_decoder_derivative_not_answer_probability():
    g, decoder = torch.tensor([1.0, 2.0]), torch.tensor([[3.0, -3.0], [4.0, -4.0]])
    rows = subject.records(g, decoder, [7, 9], {7: 2.0, 9: -5.0})
    assert rows[0]["decoder_direction_derivative"] == 11
    assert rows[0]["predicted_single_positive_suppression"] == -22
    assert rows[1]["source_positive_coefficient"] == 0
    assert rows[1]["predicted_single_positive_suppression"] == 0


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [int(ch) + 15 for ch in text]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(str(i - 15) for i in ids)


def test_observed13_gold10_prefix_collision_requires_exact_second_digit_and_EOS():
    proof = subject.validate_tokenization(Tokenizer(), [16, 18, 248046])
    assert proof["common_prefix"] == [16]
    assert proof["whole_answer_probability"] is False
    with pytest.raises(ValueError, match="whole_answer13"):
        subject.validate_tokenization(Tokenizer(), [16, 18])


def test_actual_common_prefix_mismatch_is_rejected_and_capture_hook_removed():
    model, cache = Toy(), Cache()
    with pytest.raises(ValueError, match="common_prefix"):
        with subject.capture_native_three_forwards(model):
            model(**kwargs([2, 4, 6], cache, 0))
            model(**kwargs([17], cache, 3))
            model(**kwargs([18], cache, 4))
    assert not model._forward_pre_hooks


def test_actual_native_no_cache_regime_is_rejected_before_any_fallback():
    model, cache = Toy(), Cache()
    call = kwargs([2, 4, 6], cache, 0)
    call["use_cache"] = False
    with pytest.raises(ValueError, match="cache_required"):
        with subject.capture_native_three_forwards(model):
            model(**call)
    assert not model._forward_pre_hooks
