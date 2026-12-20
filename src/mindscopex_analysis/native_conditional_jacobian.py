"""Native cached divergent-token sensitivity; never replace it with full-prefix forward."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from mindscopex_analysis import native_local_jacobian as first

PREFIX = (16,)
WRONG_ID, CORRECT_ID, EOS_ID = 18, 15, 248046
STEPS = (0.03, 0.1)


@contextmanager
def capture_native_three_forwards(model):
    """Capture empty prefill, actual cached common prefix, and observed EOS step.

    Nonempty caches are described, NOT detached/copied into a gradient replay.
    Each replay must build its own live cache from an independent empty cache.
    """
    result = {"kwargs": [], "receipts": [], "cache_classes": [], "calls": 0}

    def capture(_module, args, kwargs):
        result["calls"] += 1
        if result["calls"] > 3:
            raise ValueError("Exactly_observed_two_numeric_tokens_plus_EOS_required")
        if args or kwargs.get("use_cache") is not True:
            raise ValueError("Native_keyword_forward_with_cache_required")
        cache = kwargs.get("past_key_values")
        cache_name = (
            None if cache is None else f"{type(cache).__module__}.{type(cache).__qualname__}"
        )
        with torch.inference_mode(False), torch.no_grad():
            saved = first.clone_forward_value(
                kwargs
                if result["calls"] == 1
                else {key: value for key, value in kwargs.items() if key != "past_key_values"}
            )
        result["kwargs"].append(saved)
        result["receipts"].append(first.describe_forward_value(saved))
        result["cache_classes"].append(cache_name)

    handle = model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        yield result
        if result["calls"] != 3:
            raise ValueError("Actual_native_three_forward_bridge_required")
        if result["kwargs"][1]["input_ids"].tolist() != [list(PREFIX)]:
            raise ValueError("Actual_native_common_prefix_must_be_digit_one_token16")
        if result["kwargs"][2]["input_ids"].tolist() != [[WRONG_ID]]:
            raise ValueError("Actual_observed_second_digit_three_token18_required")
    finally:
        handle.remove()


@contextmanager
def capture_heads(head, count):
    values = []

    def hook(_module, args, output):
        if (
            len(values) >= count
            or not args
            or output.ndim != 3
            or output.shape[0] != 1
            or output.dtype != torch.bfloat16
        ):
            raise ValueError("Exact_native_BF16_head_count_and_geometry_required")
        row = {
            "input": args[0][0, -1].detach().cpu().clone(),
            "logits": output[0, -1].detach().cpu().clone(),
        }
        if any(not torch.isfinite(v).all() for v in row.values()):
            raise ValueError("Finite_native_head_required")
        values.append(row)

    handle = head.register_forward_hook(hook)
    try:
        yield values
        if len(values) != count:
            raise ValueError("Every_native_head_must_be_measured")
    finally:
        handle.remove()


def validate_tokenization(tokenizer, actual_ids):
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    expected = {"13": [16, 18], "10": [16, 15], "1": [16], "3": [18], "0": [15]}
    if list(actual_ids) != [16, 18, EOS_ID]:
        raise ValueError("Observed_original_whole_answer13_and_EOS_required")
    for text, ids in expected.items():
        if (
            list(backend.encode(text, add_special_tokens=False)) != ids
            or backend.decode(ids, skip_special_tokens=False) != text
        ):
            raise ValueError("Exact_divergent_numeric_tokenization_required")
    return {
        "common_prefix": [16],
        "observed_wrong_second": 18,
        "gold_second": 15,
        "observed_EOS": EOS_ID,
        "whole_answer_probability": False,
        "conditional_log_probability_margin_equals_raw_logit_gap": True,
    }


def replay(
    model,
    head,
    bridge,
    *,
    anchor,
    gradient=False,
    delta=None,
    eos=False,
    on_forward=None,
    on_backward=None,
):
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("All_parameters_frozen_and_clean_required")
    if eos and gradient:
        raise ValueError("Gradient_endpoint_stops_at_second_head_not_EOS")
    before = first.hook_inventory(model)
    kwargs = first.clone_forward_value(bridge["kwargs"][0])
    count = 3 if eos else 2
    with torch.enable_grad() if gradient else torch.no_grad(), capture_heads(head, count) as heads:
        with first.native_residual_leaf(
            model,
            module_path="model.language_model.layers.55",
            prompt_length=kwargs["input_ids"].shape[1],
            anchor=anchor,
            delta=delta,
            gradient=gradient,
        ) as trace:
            if on_forward is not None:
                on_forward()
            output = model(**kwargs)
            if not torch.equal(heads[-1]["logits"], output.logits[0, -1].detach().cpu()):
                raise ValueError("Native_prefill_output_differs_from_measured_head")
        # Never clone/detach a graph-bearing cache. It is used directly, once,
        # within this independent empty-cache replay; native inplace failures
        # are unavailable, not a reason to change kernel/cache semantics.
        for index in range(1, count):
            step = first.clone_forward_value(bridge["kwargs"][index])
            cache = output.past_key_values
            actual_class = f"{type(cache).__module__}.{type(cache).__qualname__}"
            if actual_class != bridge["cache_classes"][index]:
                raise ValueError("Actual_native_cache_class_changed")
            step["past_key_values"] = cache
            if on_forward is not None:
                on_forward()
            output = model(**step)
            if not torch.equal(heads[-1]["logits"], output.logits[0, -1].detach().cpu()):
                raise ValueError("Native_cached_output_differs_from_measured_head")
            if index == 1:
                logits = output.logits[0, -1]
                if logits.dtype != torch.bfloat16:
                    raise ValueError("Native_BF16_conditional_logits_required")
                score = logits[WRONG_ID].float() - logits[CORRECT_ID].float()
                score_tensor = score
        if gradient and on_backward is not None:
            on_backward()
        grad = (
            torch.autograd.grad(score_tensor, trace["leaf"], allow_unused=False)[0]
            if gradient
            else None
        )
    if first.hook_inventory(model) != before or any(p.grad is not None for p in model.parameters()):
        raise ValueError("Hooks_or_parameter_gradients_not_restored")
    if not torch.isfinite(score) or grad is not None and not torch.isfinite(grad).all():
        raise ValueError("Finite_conditional_score_and_gradient_required")
    return {
        "state": trace["original"],
        "actual": trace["actual"],
        "heads": heads,
        "score": float(score.detach().cpu()),
        "gradient": None if grad is None else grad.detach().cpu().float(),
        "forward_calls": count,
        "teacherforced_common_prefix": list(PREFIX),
        "unmodified_native_cache_graph": True,
    }


def require_exact(actual, reference):
    if (
        not torch.equal(actual["state"], reference["state"])
        or not torch.equal(actual["actual"], reference["actual"])
        or actual["score"] != reference["score"]
        or len(actual["heads"]) != len(reference["heads"])
        or any(
            not torch.equal(a[field], b[field])
            for a, b in zip(actual["heads"], reference["heads"], strict=True)
            for field in ("input", "logits")
        )
    ):
        raise ValueError("Native_conditional_replay_not_bit_exact")


def records(gradient, decoder, feature_ids, sparse):
    return [
        {
            "feature_id": fid,
            "source_positive_coefficient": max(0.0, sparse.get(fid, 0.0)),
            "decoder_direction_derivative": float(torch.dot(gradient.double(), column.double())),
            "predicted_single_positive_suppression": -max(0.0, sparse.get(fid, 0.0))
            * float(torch.dot(gradient.double(), column.double())),
        }
        for fid, column in zip(feature_ids, decoder.T, strict=True)
    ]


def finite_record(anchor, direction, step, plus, minus, reference_score, gradient=None):
    plus_delta = plus["actual"].float() - anchor.float()
    minus_delta = minus["actual"].float() - anchor.float()
    result = {
        "step": step,
        "plus_actual_l2": float(plus_delta.double().norm()),
        "minus_actual_l2": float(minus_delta.double().norm()),
        "plus_score_change": plus["score"] - reference_score,
        "minus_score_change": minus["score"] - reference_score,
        "quantized_both_noop": not bool(plus_delta.any() or minus_delta.any()),
        "central_directional_estimate": (plus["score"] - minus["score"]) / (2 * step),
        "is_exact_jacobian": False,
        "whole_answer_probability": False,
    }
    if gradient is not None:
        result.update(
            first.finite_edit_record(
                gradient,
                anchor,
                direction,
                step,
                {**plus, "head_input": plus["heads"][1]["input"]},
                {**minus, "head_input": minus["heads"][1]["input"]},
                reference_score,
            )
        )
    return result
