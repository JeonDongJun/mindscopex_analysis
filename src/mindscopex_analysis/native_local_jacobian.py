"""Exact-native first-prefill local Jacobian primitives, not a trained J-Lens.

The only gradient leaf is one FP32 continuous extension of an observed BF16
residual. Discrete BF16 finite edits must be measured separately. No model
parameters, head precision, source kwargs, generation budget or cache regime
may be changed to make a derivative available.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager

import torch

from mindscopex_analysis.activation_patching import _hidden_from_output
from mindscopex_analysis.activations import get_module


def hook_inventory(model):
    return {
        name: (tuple(module._forward_pre_hooks), tuple(module._forward_hooks))
        for name, module in model.named_modules()
    }


def clone_forward_value(value):
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            raise ValueError("Original_native_forward_inputs_must_be_detached")
        return value.detach().clone()
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if type(value) is dict:
        return {key: clone_forward_value(item) for key, item in value.items()}
    if type(value) in {tuple, list}:
        return type(value)(clone_forward_value(item) for item in value)
    module = type(value).__module__
    if not module.startswith("transformers.") or not callable(
        getattr(value, "get_seq_length", None)
    ):
        raise ValueError("Unsupported_native_forward_metadata_object")
    if value.get_seq_length() != 0:
        raise ValueError("Only_an_original_empty_prefill_cache_may_be_cloned")
    # Copy BEFORE native generation mutates its cache, and use fresh clones for
    # every replay. Never disable cache or reset the already mutated source cache.
    cloned = copy.deepcopy(value)
    if cloned is value or cloned.get_seq_length() != 0:
        raise ValueError("Independent_empty_cache_clone_required")
    return cloned


def describe_forward_value(value):
    if isinstance(value, torch.Tensor):
        from experiments.jobs.sae_precision_bridge import tensor_digest

        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": tensor_digest(value),
            "device": str(value.device),
        }
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if type(value) is dict:
        return {key: describe_forward_value(item) for key, item in value.items()}
    if type(value) in {tuple, list}:
        return {
            "kind": type(value).__name__,
            "values": [describe_forward_value(item) for item in value],
        }
    return {
        "kind": "independently_cloned_original_empty_cache",
        "class": f"{type(value).__module__}.{type(value).__qualname__}",
        "original_sequence_length": value.get_seq_length(),
    }


@contextmanager
def capture_native_first_forward(model):
    """Capture actual generate prefill arguments before any mutable cache update."""
    result = {"forward_calls": 0}

    def capture(_module, args, kwargs):
        result["forward_calls"] += 1
        if result["forward_calls"] != 1:
            return
        if args or kwargs.get("use_cache") is not True:
            raise ValueError("Actual_native_keyword_prefill_with_cache_required")
        ids = kwargs.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("One_native_prefill_input_required")
        # Native generate runs in inference_mode. Copies for a later differentiable
        # replay must be ordinary tensors, without modifying the actual inputs.
        with torch.inference_mode(False), torch.no_grad():
            result["kwargs"] = clone_forward_value(kwargs)
        result["kwargs_receipt"] = describe_forward_value(result["kwargs"])

    handle = model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        yield result
        if "kwargs" not in result:
            raise ValueError("Native_generate_first_forward_was_not_observed")
    finally:
        handle.remove()


@contextmanager
def capture_first_head(head):
    result = {"calls": 0}

    def capture(_module, args, output):
        result["calls"] += 1
        if result["calls"] != 1:
            return
        if (
            not args
            or not isinstance(args[0], torch.Tensor)
            or not isinstance(output, torch.Tensor)
            or output.ndim != 3
            or output.shape[0] != 1
            or output.dtype != torch.bfloat16
        ):
            raise ValueError("Actual_native_BF16_first_head_required")
        result["input"] = args[0][0, -1].detach().cpu().clone()
        result["logits"] = output[0, -1].detach().cpu().clone()
        if not torch.isfinite(result["input"]).all() or not torch.isfinite(result["logits"]).all():
            raise ValueError("Finite_native_first_head_required")

    handle = head.register_forward_hook(capture)
    try:
        yield result
        if result["calls"] < 1:
            raise ValueError("Actual_native_first_head_unobserved")
    finally:
        handle.remove()


def endpoint_ids(tokenizer, *, observed_wrong, correct, designated_foil):
    """A measured OTHER answer stays OTHER; a hypothetical foil is not substituted."""
    import re

    backend = getattr(tokenizer, "tokenizer", tokenizer)
    values = {}
    for role, answer in (
        ("observed_wrong", observed_wrong),
        ("correct", correct),
        ("designated_foil", designated_foil),
    ):
        if type(answer) is not str or not re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", answer
        ):
            return {"status": "unavailable_noncanonical_numeric_endpoint", "role": role}
        ids = list(backend.encode(answer, add_special_tokens=False))
        if not ids or backend.decode(ids, skip_special_tokens=False) != answer:
            return {"status": "unavailable_numeric_tokenization_not_exact", "role": role}
        values[role] = {"answer": answer, "token_ids": ids, "first_token_id": ids[0]}
    if values["observed_wrong"]["first_token_id"] == values["correct"]["first_token_id"]:
        return {
            "status": "unavailable_wrong_and_correct_first_token_collision",
            "endpoints": values,
        }
    return {
        "status": "available_observed_wrong_minus_correct_first_token",
        "endpoints": values,
        "observed_wrong_is_designated_foil": observed_wrong == designated_foil,
        "whole_answer_probability": False,
    }


@contextmanager
def native_residual_leaf(model, *, module_path, prompt_length, anchor, delta=None, gradient=False):
    block = get_module(model, module_path)
    trace = {"calls": 0}

    def replace(_module, _args, output):
        if trace["calls"]:
            raise ValueError("One_native_prefill_block_call_required")
        hidden = _hidden_from_output(output)
        if hidden.dtype != torch.bfloat16 or hidden.shape != (1, prompt_length, anchor.numel()):
            raise ValueError("Exact_native_BF16_prefill_block_geometry_required")
        original = hidden[0, -1].detach()
        if not torch.equal(original.cpu(), anchor):
            raise ValueError("Native_forward_preedit_h0_not_bit_exact")
        leaf = anchor.to(original.device).float().clone()
        if delta is not None:
            if delta.shape != leaf.shape or not torch.isfinite(delta).all():
                raise ValueError("Finite_frozen_direction_required")
            leaf = leaf + delta.to(leaf.device, leaf.dtype)
        leaf.requires_grad_(gradient)
        actual = leaf.bfloat16()
        patched = hidden.detach().clone()
        patched[0, -1] = actual
        trace.update(
            calls=1,
            leaf=leaf,
            original=original.detach().cpu().clone(),
            actual=actual.detach().cpu().clone(),
        )
        if isinstance(output, torch.Tensor):
            return patched
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return [patched, *output[1:]]

    handle = block.register_forward_hook(replace)
    try:
        yield trace
        if trace["calls"] != 1:
            raise ValueError("Exact_native_residual_leaf_unobserved")
    finally:
        handle.remove()


def first_prefill_score(
    model,
    head,
    frozen_kwargs,
    *,
    module_path,
    anchor,
    wrong_id,
    correct_id,
    gradient=False,
    delta=None,
    on_backward=None,
):
    if any(
        parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()
    ):
        raise ValueError("All_parameters_frozen_and_without_gradients_required")
    kwargs = clone_forward_value(frozen_kwargs)
    before = hook_inventory(model)
    with (
        torch.enable_grad() if gradient else torch.no_grad(),
        native_residual_leaf(
            model,
            module_path=module_path,
            prompt_length=kwargs["input_ids"].shape[1],
            anchor=anchor,
            delta=delta,
            gradient=gradient,
        ) as trace,
        capture_first_head(head) as head_trace,
    ):
        output = model(**kwargs)
        logits = output.logits[0, -1]
        if (
            logits.dtype != torch.bfloat16
            or not 0 <= min(wrong_id, correct_id) <= max(wrong_id, correct_id) < logits.numel()
        ):
            raise ValueError("Native_BF16_first_logit_endpoint_geometry_required")
        score = logits[wrong_id].float() - logits[correct_id].float()
        if gradient and on_backward is not None:
            on_backward()
        grad = (
            torch.autograd.grad(score, trace["leaf"], allow_unused=False)[0] if gradient else None
        )
    if hook_inventory(model) != before:
        raise ValueError("Native_prefill_hook_inventory_changed")
    if head_trace["calls"] != 1 or trace["calls"] != 1:
        raise ValueError("Single_native_prefill_and_head_required")
    if not torch.equal(head_trace["logits"], logits.detach().cpu()):
        raise ValueError("Native_forward_output_differs_from_actual_head")
    if not torch.isfinite(score) or grad is not None and not torch.isfinite(grad).all():
        raise ValueError("Finite_raw_logit_gap_and_gradient_required")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Unexpected_parameter_gradients")
    return {
        "score": float(score.detach().cpu()),
        "gradient": None if grad is None else grad.detach().cpu().float(),
        "state": trace["original"],
        "actual": trace["actual"],
        "head_input": head_trace["input"],
        "logits": head_trace["logits"],
        "wrong_logit": float(logits[wrong_id].detach().cpu()),
        "correct_logit": float(logits[correct_id].detach().cpu()),
        "forward_kwargs_receipt": describe_forward_value(frozen_kwargs),
    }


def require_exact_reference(actual, expected):
    for key in ("state", "actual", "head_input", "logits"):
        if not torch.equal(actual[key], expected[key]):
            raise ValueError(f"Native_{key}_replay_not_bit_exact_no_gradient_attribution_allowed")
    if actual["score"] != expected["score"]:
        raise ValueError("Native_raw_logit_gap_replay_not_exact")


def finite_edit_record(gradient, anchor, direction, step, plus, minus, reference_score):
    if type(step) is not float or not math.isfinite(step) or step <= 0:
        raise ValueError("Prespecified_positive_finite_step_required")
    actual_plus = plus["actual"].float() - anchor.float()
    actual_minus = minus["actual"].float() - anchor.float()
    predicted_plus = float(torch.dot(gradient.double(), actual_plus.double()))
    predicted_minus = float(torch.dot(gradient.double(), actual_minus.double()))
    plus_change, minus_change = plus["score"] - reference_score, minus["score"] - reference_score
    informative = bool(actual_plus.any() or actual_minus.any())

    def sign(value):
        return 0 if value == 0 else 1 if value > 0 else -1

    return {
        "step": step,
        "requested_direction_l2": float(direction.double().norm()),
        "requested_continuous_central_derivative": float(
            torch.dot(gradient.double(), direction.double())
        ),
        "plus_actual_l2": float(actual_plus.double().norm()),
        "minus_actual_l2": float(actual_minus.double().norm()),
        "quantized_both_noop": not informative,
        "plus_actual_logit_gap_change": plus_change,
        "minus_actual_logit_gap_change": minus_change,
        "plus_actual_delta_linear_prediction": predicted_plus,
        "minus_actual_delta_linear_prediction": predicted_minus,
        "plus_prediction_error": plus_change - predicted_plus,
        "minus_prediction_error": minus_change - predicted_minus,
        "central_realized_score_change": (plus["score"] - minus["score"]) / 2,
        "central_realized_linear_prediction": (predicted_plus - predicted_minus) / 2,
        "plus_sign_agrees": sign(plus_change) == sign(predicted_plus),
        "minus_sign_agrees": sign(minus_change) == sign(predicted_minus),
        "finite_difference_support_is_descriptive_not_an_exact_causal_proof": True,
    }
