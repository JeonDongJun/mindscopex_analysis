"""True-output local SAE-direction sensitivity, not a fitted J-Lens readout.

The diagnostic differentiates completed numeric answer-string log probabilities
through the actual remaining model. It neither identifies a read/write circuit
nor selects a new feature bank. Finite differences can invalidate attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import torch  # noqa: E402

from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.activation_patching import _hidden_from_output  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    find_output_head,
    load_qwen_text_generation_model,
    use_fp32_output_head,
)
from mindscopex_analysis.qwen_scope import (  # noqa: E402
    encode_qwen_scope_topk,
    load_qwen_scope_sae,
)

ROLE = "development_true_output_local_sensitivity"
FD_STEPS = (0.01, 0.03)
FD_FEATURE_IDS = (80014, 74064, 638)
RANDOM_SEEDS = (19101, 19102, 19103)
TOLERANCES = {
    "state_abs": 0.02,
    "state_relative_norm": 0.01,
    "cache_logit_max_abs": 0.25,
    "cache_answer_score_abs": 0.25,
    "identity_score_abs": 1e-5,
    "fd_abs": 0.001,
    "fd_relative": 0.25,
    "fd_signal_floor": 0.0001,
}
LIMIT = (
    "Four prespecified known development cases, not four independent mechanisms. "
    "True-output local direction sensitivity, not official trained J-Lens or a read/write "
    "circuit proof. Frozen SAE IDs are never fitted, reranked, or selected by these scores. "
    "Teacher-forced two-answer probability is not free-generation accuracy. "
    "BF16 casts are differentiated by autograd but may quantize actual small edits. "
    "Failed path/finite-difference gates leave attribution explicitly unvalidated."
)


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().float().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def answer_token_ids(tokenizer, answer: str, stop_id: int) -> list[int]:
    """Keep the numeric native scale and append exactly one actual stop token."""
    if not isinstance(answer, str) or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", answer):
        raise ValueError("A canonical whole numeric answer is required")
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    ids = list(backend.encode(answer, add_special_tokens=False))
    if (
        not ids
        or type(stop_id) is not int
        or stop_id < 0
        or stop_id in ids
        or backend.decode(ids, skip_special_tokens=False) != answer
    ):
        raise ValueError("Numeric answer tokenization does not preserve the exact answer")
    return [*ids, stop_id]


def teacher_inputs(prefix: dict[str, torch.Tensor], answer_ids: list[int]):
    """Exclude the final target token; prediction positions start at original P-1."""
    ids = prefix["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or not answer_ids:
        raise ValueError("One nonempty frozen prefix and answer are required")
    extra = torch.tensor([answer_ids[:-1]], dtype=ids.dtype, device=ids.device)
    inputs = {"input_ids": torch.cat((ids, extra), dim=-1)}
    length, count = ids.shape[1], len(answer_ids)
    for name, value in prefix.items():
        if name == "input_ids":
            continue
        if name in {"attention_mask", "token_type_ids", "mm_token_type_ids"}:
            fill = 1 if name == "attention_mask" else 0
            if value.shape != ids.shape:
                raise ValueError("Unexpected text prefix metadata shape")
            inputs[name] = torch.cat((value, value.new_full(extra.shape, fill)), dim=-1)
        elif name == "position_ids" and value.shape[-1] == length:
            steps = torch.arange(1, count, device=value.device)
            inputs[name] = torch.cat((value, value[..., -1:] + steps), dim=-1)
        else:
            raise ValueError("Unsupported text prefix metadata; never silently drop inputs")
    positions = torch.arange(length - 1, length + count - 1, device=ids.device)
    return inputs, positions


def sequence_logprob(logits: torch.Tensor, answer_ids: list[int]) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[:2] != (1, len(answer_ids)):
        raise ValueError("Logits must cover every answer prediction position exactly once")
    labels = torch.tensor(answer_ids, device=logits.device, dtype=torch.long)
    return logits[0].float().log_softmax(-1).gather(-1, labels[:, None]).sum()


@contextmanager
def residual_leaf_hook(
    model,
    *,
    layer: int,
    position: int,
    sequence_length: int,
    delta: torch.Tensor | None = None,
    gradient: bool = True,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
    anchor=None,
):
    """Detach all other states and create exactly one original-prefix residual leaf."""
    block = get_module(model, block_path_template.format(layer=layer, i=layer))
    trace: dict[str, Any] = {"calls": 0}

    def hook(_module, _inputs, output):
        if trace["calls"]:
            raise ValueError("The teacher-forced source hook must fire only once")
        hidden = _hidden_from_output(output)
        if hidden.ndim != 3 or hidden.shape[:2] != (1, sequence_length):
            raise ValueError("Unexpected teacher-forced block output")
        if not 0 <= position < sequence_length:
            raise ValueError("The edited token must be the original prefix position")
        original = hidden[0, position].detach().clone()
        reference = original if anchor is None else anchor.to(original.device)
        if reference.shape != original.shape or not torch.isfinite(reference).all():
            raise ValueError("Invalid fixed original-prefill residual anchor")
        leaf = (
            reference.detach()
            .to(torch.float64 if original.dtype == torch.float64 else torch.float32)
            .clone()
        )
        if delta is not None:
            if delta.shape != leaf.shape or not torch.isfinite(delta).all():
                raise ValueError("Invalid residual perturbation")
            leaf = leaf + delta.to(leaf.device, leaf.dtype)
        leaf.requires_grad_(gradient)
        actual = leaf.to(hidden.dtype)
        patched = hidden.detach().clone()
        patched[0, position] = actual
        trace.update(
            calls=1,
            leaf=leaf,
            original=original.detach().cpu(),
            actual=actual.detach().cpu(),
            position=position,
        )
        if isinstance(output, torch.Tensor):
            return patched
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return [patched, *output[1:]]

    handle = block.register_forward_hook(hook)
    try:
        yield trace
        if trace["calls"] != 1:
            raise ValueError("The source hook never fired")
    finally:
        handle.remove()


def branch_score(
    model,
    prefix,
    answer_ids,
    *,
    layer,
    gradient=False,
    delta=None,
    hook=True,
    block_path_template=DEFAULT_BLOCK_PATH_TEMPLATE,
    on_backward=None,
    anchor=None,
):
    inputs, positions = teacher_inputs(prefix, answer_ids)
    kwargs = {**inputs, "use_cache": False, "past_key_values": None, "logits_to_keep": positions}
    context = torch.enable_grad() if gradient else torch.no_grad()
    with context:
        if hook:
            with residual_leaf_hook(
                model,
                layer=layer,
                position=prefix["input_ids"].shape[1] - 1,
                sequence_length=inputs["input_ids"].shape[1],
                delta=delta,
                gradient=gradient,
                block_path_template=block_path_template,
                anchor=anchor,
            ) as trace:
                output = model(**kwargs)
                score = sequence_logprob(output.logits, answer_ids)
                if gradient and on_backward is not None:
                    on_backward()
                grad = torch.autograd.grad(score, trace["leaf"])[0] if gradient else None
        else:
            output = model(**kwargs)
            score = sequence_logprob(output.logits, answer_ids)
            trace, grad = {}, None
    if not torch.isfinite(score) or (grad is not None and not torch.isfinite(grad).all()):
        raise ValueError("Nonfinite true-output score or residual derivative")
    return {
        "score": float(score.detach().cpu()),
        "gradient": None if grad is None else grad.detach().cpu().float(),
        "trace": trace,
    }


def contrast_score(
    model,
    prefix,
    correct_ids,
    lure_ids,
    *,
    layer,
    delta=None,
    gradient=False,
    block_path_template=DEFAULT_BLOCK_PATH_TEMPLATE,
    on_backward=None,
    anchor=None,
):
    correct = branch_score(
        model,
        prefix,
        correct_ids,
        layer=layer,
        delta=delta,
        gradient=gradient,
        block_path_template=block_path_template,
        on_backward=on_backward,
        anchor=anchor,
    )
    lure = branch_score(
        model,
        prefix,
        lure_ids,
        layer=layer,
        delta=delta,
        gradient=gradient,
        block_path_template=block_path_template,
        on_backward=on_backward,
        anchor=anchor,
    )
    if anchor is None and not torch.equal(correct["trace"]["original"], lure["trace"]["original"]):
        raise ValueError("Answer branches changed the causal prefix residual")
    if not torch.equal(correct["trace"]["actual"], lure["trace"]["actual"]):
        raise ValueError("Answer branches received different residual perturbations")
    return {
        "correct_score": correct["score"],
        "lure_score": lure["score"],
        "margin": lure["score"] - correct["score"],
        "gradient": (lure["gradient"] - correct["gradient"]) if gradient else None,
        "state": correct["trace"]["original"],
        "actual": correct["trace"]["actual"],
        "prepatch_states": [correct["trace"]["original"], lure["trace"]["original"]],
    }


def _require_sequential_cache_protocol(model):
    """Use the verified 5.18 generation helpers, never an unsafe direct fallback."""
    names = ("prepare_inputs_for_generation", "_prepare_position_ids_for_generation",
             "_update_model_kwargs_for_generation")
    if any(not callable(getattr(model, name, None)) for name in names):
        raise ValueError("Unsupported sequential-cache generation protocol")
    parameters = inspect.signature(model.prepare_inputs_for_generation).parameters
    if not {"next_sequence_length", "is_first_iteration", "past_key_values",
            "attention_mask"}.issubset(parameters):
        raise ValueError("Unsupported sequential-cache preparation signature")
    if type(model).__module__.startswith("transformers."):
        module = sys.modules.get("transformers")
        if getattr(module, "__version__", None) != "5.18.0":
            raise ValueError("Unsupported sequential-cache Transformers version")
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False) is not False:
        raise ValueError("Sequential-cache diagnostic requires decoder-only generation")


def _validate_sequential_cache_inputs(inputs, full_ids, expected_mask, *, prefill):
    """Keep the complete attention mask and slice only current tokens/positions."""
    if not isinstance(inputs, dict):
        raise ValueError("Prepared sequential-cache inputs must be a dictionary")
    current = full_ids.shape[1] if prefill else 1
    ids, positions, mask = (inputs.get(key) for key in
                            ("input_ids", "position_ids", "attention_mask"))
    if (not isinstance(ids, torch.Tensor)
            or tuple(ids.shape) != (1, current)
            or not torch.equal(ids, full_ids[:, -current:])
            or not isinstance(positions, torch.Tensor) or positions.ndim not in (2, 3)
            or positions.shape[-2:] != (1, current)
            or not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(full_ids.shape)
            or not torch.equal(mask, expected_mask)
            or inputs.get("use_cache") is not True or inputs.get("logits_to_keep") != 1):
        raise ValueError("Prepared sequential-cache token/position/mask identity differs")


def cached_sequence_score(model, prefix, answer_ids):
    """No-edit teacher forcing through the official 5.18 generation cache protocol.

    Position preparation and kwargs updates follow GenerationMixin. The public
    preparation helper slices current position IDs alongside current tokens, while
    retaining the full attention mask. Known answer tokens, including the actual
    stop token, are scored directly; no generation or chat templating is repeated.
    """
    _require_sequential_cache_protocol(model)
    if (not isinstance(prefix, dict) or set(prefix) - {
            "input_ids", "attention_mask", "position_ids", "token_type_ids", "mm_token_type_ids"}
            or not isinstance(prefix.get("input_ids"), torch.Tensor)
            or prefix["input_ids"].ndim != 2 or prefix["input_ids"].shape[0] != 1
            or prefix["input_ids"].shape[1] < 1
            or not isinstance(answer_ids, (tuple, list)) or not answer_ids
            or any(type(token) is not int or token < 0 for token in answer_ids)
            or any(not isinstance(value, torch.Tensor) for value in prefix.values())):
        raise ValueError("Sequential-cache requires a nonempty text prefix and answer tokens")
    full_ids = prefix["input_ids"].detach().clone()
    kwargs = {key: value.detach().clone() for key, value in prefix.items() if key != "input_ids"}
    if "attention_mask" not in kwargs:
        kwargs["attention_mask"] = torch.ones_like(full_ids)
    if tuple(kwargs["attention_mask"].shape) != tuple(full_ids.shape):
        raise ValueError("Sequential-cache prefix attention mask shape differs")
    expected_mask = kwargs["attention_mask"].clone()
    kwargs.update(use_cache=True, past_key_values=None, logits_to_keep=1)
    with torch.no_grad():
        if kwargs.get("position_ids") is None:
            kwargs["position_ids"] = model._prepare_position_ids_for_generation(full_ids, kwargs)
        prepared = model.prepare_inputs_for_generation(
            full_ids, next_sequence_length=None, is_first_iteration=True, **kwargs,
        )
        _validate_sequential_cache_inputs(prepared, full_ids, expected_mask, prefill=True)
        output = model(**prepared)
        first = None
        result = 0.0
        for index, token in enumerate(answer_ids):
            logits = getattr(output, "logits", None)
            if (not isinstance(logits, torch.Tensor) or logits.ndim != 3
                    or logits.shape[0] != 1 or logits.shape[1] < 1
                    or token >= logits.shape[-1] or not bool(torch.isfinite(logits[0, -1]).all())):
                raise ValueError("Sequential-cache returned malformed or nonfinite answer logits")
            if first is None:
                first = logits[0, -1].detach().float().cpu().clone()
            result += float(logits[0, -1].float().log_softmax(-1)[token].cpu())
            if index + 1 < len(answer_ids):
                kwargs = model._update_model_kwargs_for_generation(
                    output, kwargs, is_encoder_decoder=False, num_new_tokens=1,
                )
                if not isinstance(kwargs, dict) or kwargs.get("past_key_values") is None:
                    raise ValueError("Sequential-cache update did not preserve the actual cache")
                full_ids = torch.cat((full_ids, full_ids.new_tensor([[token]])), dim=-1)
                expected_mask = torch.cat((expected_mask, expected_mask.new_ones((1, 1))), dim=-1)
                prepared = model.prepare_inputs_for_generation(
                    full_ids, next_sequence_length=1, is_first_iteration=False, **kwargs,
                )
                _validate_sequential_cache_inputs(prepared, full_ids, expected_mask, prefill=False)
                output = model(**prepared)
    return result, first


def finite_difference_record(gradient, direction, epsilon, plus, minus, *, name):
    realized = (plus["actual"].float() - minus["actual"].float()) / 2
    requested = epsilon * direction.float()
    predicted = float(torch.dot(gradient.float(), realized))
    observed = (plus["margin"] - minus["margin"]) / 2
    scale = max(abs(predicted), abs(observed))
    nonzero = float(realized.norm()) > 0
    informative = nonzero and scale > TOLERANCES["fd_signal_floor"]
    sign_agrees = (predicted * observed > 0) if informative else None
    passed = (
        nonzero
        and abs(predicted - observed)
        <= max(TOLERANCES["fd_abs"], TOLERANCES["fd_relative"] * scale)
        and (not informative or sign_agrees)
    )
    return {
        "direction": name,
        "epsilon": epsilon,
        "realized_half_difference": realized.tolist(),
        "requested_half_difference_l2": float(requested.norm()),
        "realized_half_difference_l2": float(realized.norm()),
        "rounding_relative_l2": float(
            (realized - requested).norm() / requested.norm().clamp_min(1e-12)
        ),
        "continuous_requested_prediction": float(torch.dot(gradient.float(), requested)),
        "cast_realized_prediction": predicted,
        "observed_half_margin_difference": observed,
        "plus_margin": plus["margin"],
        "minus_margin": minus["margin"],
        "informative": informative,
        "sign_agrees": sign_agrees,
        "passed": bool(passed),
        "relative_error": abs(predicted - observed) / max(scale, 1e-12),
    }


def probe_directions(directions, own_coefficients, *, random_seeds=RANDOM_SEEDS):
    zero = torch.zeros_like(next(iter(directions.values())))
    full = -sum(
        (
            max(0.0, own_coefficients.get(fid, 0.0)) * vector.float()
            for fid, vector in directions.items()
        ),
        zero,
    )
    norm = float(full.norm())
    scale = norm if norm > 0 else 1.0
    output = {
        f"feature_{fid}": directions[fid].float()
        / directions[fid].float().norm().clamp_min(1e-12)
        * scale
        for fid in FD_FEATURE_IDS
    }
    output["full24_suppression"] = full
    for seed in random_seeds:
        vector = torch.randn(full.shape, generator=torch.Generator().manual_seed(seed))
        output[f"random_{seed}"] = vector / vector.norm().clamp_min(1e-12) * scale
    return output, full


def parameter_gradients_absent(model):
    return all(parameter.grad is None for parameter in model.parameters())


def _optional_attribute(value, name):
    try:
        return getattr(value, name, None)
    except (AttributeError, TypeError, RuntimeError):
        return None


def _source_metadata(cls):
    """Read local implementation bytes only; never download or import a backend."""
    try:
        source_sha = hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
    except (OSError, TypeError, ValueError, AttributeError):
        source_sha = None
    return {
        "class_name": cls.__name__,
        "class_module": cls.__module__,
        "class_source_sha256": source_sha,
    }


def runtime_backend(model):
    """Optional backend description, not a mutation or a gradient validity gate.

    Older Transformers stores the chunk function on each GatedDeltaNet instance;
    newer releases call the modeling module's global function. An unknown callable
    is explicitly recorded as unavailable, not installed, selected, or replaced.
    """
    text = getattr(model.config, "text_config", model.config)
    missing = []
    try:
        layers = get_module(model, "model.language_model.layers")
    except (AttributeError, TypeError):
        layers = []
        missing.append("layer_container_unavailable")
    linear = [
        (index, _optional_attribute(layer, "linear_attn"))
        for index, layer in enumerate(layers)
        if _optional_attribute(layer, "linear_attn") is not None
    ]
    details = []
    for index, module in linear:
        chunk = _optional_attribute(module, "chunk_gated_delta_rule")
        origin = "instance_attribute" if callable(chunk) else "unavailable"
        if not callable(chunk):
            modeling_module = sys.modules.get(type(module).__module__)
            chunk = _optional_attribute(modeling_module, "chunk_gated_delta_rule")
            if callable(chunk):
                origin = "modeling_module_global"
        norm = _optional_attribute(module, "norm")
        if origin == "unavailable":
            missing.append(f"linear_layer_{index}_chunk_callable_unavailable")
        if norm is None:
            missing.append(f"linear_layer_{index}_norm_unavailable")
        class_metadata = _source_metadata(type(module))
        if class_metadata["class_source_sha256"] is None:
            missing.append(f"linear_layer_{index}_class_source_unavailable")
        details.append(
            {
                "layer_index": index,
                **class_metadata,
                "chunk_callable_origin": origin,
                "chunk_callable_name": getattr(chunk, "__name__", None)
                if callable(chunk)
                else None,
                "norm_class": type(norm).__name__ if norm is not None else None,
            }
        )
    model_source = _source_metadata(type(model))
    if model_source["class_source_sha256"] is None:
        missing.append("model_class_source_unavailable")
    return {
        "attention_implementation": getattr(text, "_attn_implementation", None),
        "linear_chunk_functions": sorted(
            {
                detail["chunk_callable_name"]
                for detail in details
                if detail["chunk_callable_name"] is not None
            }
        ),
        "linear_norm_modules": sorted(
            {detail["norm_class"] for detail in details if detail["norm_class"] is not None}
        ),
        "linear_backend_details": details,
        "missing_optional_metadata": missing,
        "model_class": model_source["class_name"],
        "model_class_module": model_source["class_module"],
        "layer_types": list(getattr(text, "layer_types", [])),
        "model_revision": getattr(text, "_commit_hash", None),
        "modeling_source_sha256": model_source["class_source_sha256"],
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
    }


def safe_failure_details(error):
    """Classify only fixed known error grammar; never return arbitrary text."""
    if isinstance(error, AttributeError):
        symbol = r"[A-Za-z_][A-Za-z0-9_]{0,127}"
        pattern = rf"'({symbol})' object has no attribute '({symbol})'"
        match = re.fullmatch(pattern, str(error))
        if match:
            return {
                "reason_code": "attribute_missing",
                "object_class": match[1],
                "attribute_name": match[2],
            }
        module_symbol = rf"{symbol}(?:\.{symbol}){{0,7}}"
        match = re.fullmatch(
            rf"module '({module_symbol})' has no attribute '({symbol})'", str(error)
        )
        if match:
            return {
                "reason_code": "module_attribute_missing",
                "module_name": match[1],
                "attribute_name": match[2],
            }
        return {"reason_code": "attribute_error_message_redacted"}
    if isinstance(error, RuntimeError):
        dtype = r"(?:Half|BFloat16|Float|Double|Long|Int|Short|Char|Byte|Bool)"
        if (re.fullmatch(rf"mat1 and mat2 must have the same dtype, but got {dtype} and {dtype}",
                         str(error))
                or re.fullmatch(rf"expected scalar type {dtype} but found {dtype}", str(error))):
            return {"reason_code": "dtype_mismatch"}
        inference_inplace = (
            "Inplace update to inference tensor outside InferenceMode is not allowed."
            "You can make a clone to get a normal tensor before doing inplace update."
            "See https://github.com/pytorch/rfcs/pull/17 for more details."
        )
        if str(error) == inference_inplace:
            return {"reason_code": "inference_tensor_inplace"}
        if str(error) == (
            "Inference tensors cannot be saved for backward. To work around you can make a clone "
            "to get a normal tensor and use it in autograd."
        ):
            return {"reason_code": "inference_tensor_backward"}
    return {
        "reason_code": {
            RuntimeError: "runtime_error_message_redacted",
            ValueError: "validation_error_message_redacted",
            TypeError: "type_error_message_redacted",
            KeyError: "key_error_message_redacted",
        }.get(type(error), "technical_error_message_redacted")
    }


def safe_source_traceback(error):
    """Last20 frames: safe Python basename/function/line only, no paths or locals."""
    pending, traceback = [], error.__traceback__
    while traceback is not None:
        pending.append(traceback)
        pending = pending[-20:]
        traceback = traceback.tb_next
    frames = []
    for traceback in pending:
        code = traceback.tb_frame.f_code
        filename = code.co_filename.replace("\\", "/").rsplit("/", 1)[-1]
        function = code.co_name
        lineno = traceback.tb_lineno
        if (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}\.py", filename)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", function)
                and type(lineno) is int and lineno > 0):
            frames.append({"filename": filename, "function": function, "lineno": lineno})
    return frames


def run(config_path: Path, output_root: Path) -> Path:
    from experiments.jobs.free_generation_sae_falsification import (
        numeric_output_text,
        numeric_response_row,
        strict_numeric_output,
    )

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    bank = json.loads((ROOT / config["sae"]["feature_bank_path"]).read_bytes())
    if (
        config["model"]["id"] != "Qwen/Qwen3.5-27B"
        or config["model"]["layer"] != 55
        or config["generation"]["do_sample"] is not False
        or config["generation"]["seeds"] != [42]
        or config["generation"]["max_new_tokens"] != 64
        or config["probe"].get("evaluation_role") != ROLE
        or asset.get("evaluation_role") != ROLE
        or len(asset["cases"]) != 4
        or tuple(config["sensitivity"]["fd_steps"]) != FD_STEPS
        or tuple(config["sensitivity"]["fd_feature_ids"]) != FD_FEATURE_IDS
        or tuple(config["sensitivity"]["random_seeds"]) != RANDOM_SEEDS
        or asset.get("tolerances") != TOLERANCES
        or set(bank["selections"]) != {"cat24"}
    ):
        raise ValueError("The prespecified sensitivity recipe changed before model loading")
    ids = [member["feature_id"] for member in bank["selections"]["cat24"]["members"]]
    if len(ids) != 24 or len(set(ids)) != 24 or not set(FD_FEATURE_IDS) <= set(ids):
        raise ValueError("Frozen cat24 bank membership is invalid")
    destination = output_root / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)

    def write(name, data):
        atomic_json(destination / name, data)

    write("config_snapshot.json", config)
    write("original_cohort.json", asset)
    write("feature_bank_source.json", {"path": config["sae"]["feature_bank_path"], "bank": bank})
    write("provenance_validation.json", provenance)
    write("runtime.json", {"status": "not_loaded", "official_trained_jlens": False})
    write("selected_features.json", bank["selections"])
    write("sparse_activations.json", {})
    write("prompt_token_ids.json", {})
    baselines, responses, attributions = [], [], []
    finite_differences, paths, identities = [], [], []
    sparse, prompt_ids, gradients, case_scores = {}, {}, {}, []
    gradient_status = {"status": "not_started", "backward_calls": 0, "parameter_gradients": False}
    started, model, stage, backend, head = time.perf_counter(), None, "model_load", {}, {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        model, tokenizer = load_qwen_text_generation_model(
            config["model"]["id"],
            device_map=config["model"].get("device_map", "auto"),
            dtype=config["model"].get("dtype", "bfloat16"),
        )
        stage = "freezing"
        model.eval()
        model.requires_grad_(False)
        for parameter in model.parameters():
            parameter.grad = None
        stage = "fp32_head"
        head = use_fp32_output_head(model)
        stage = "backend_metadata"
        backend = runtime_backend(model)
        stage = "terminal_validation"
        token_backend = getattr(tokenizer, "tokenizer", tokenizer)
        stop_id = token_backend.convert_tokens_to_ids("<|im_end|>")
        eos = model.generation_config.eos_token_id
        eos = [eos] if type(eos) is int else list(eos or [])
        if type(stop_id) is not int or stop_id not in eos:
            raise ValueError("The prespecified im_end stop token is not an actual generation EOS")
        write(
            "runtime.json",
            {
                "model_id": config["model"]["id"],
                "layer_zero_based": 55,
                "token_site": "last_prefill",
                "seed": 42,
                "model_training": model.training,
                "parameters_frozen": all(not p.requires_grad for p in model.parameters()),
                "fp32_head": head,
                "backend": backend,
                "stop_token_id": stop_id,
                "actual_output_head_dtype": str(find_output_head(model)[1].weight.dtype),
                "eos_token_ids": eos,
                "use_cache_for_gradient": False,
                "official_trained_jlens": False,
            },
        )
        states, prepared = {}, {}
        stage = "behavior_baselines"
        cases = [
            LureCase(
                case_id=row["case_id"],
                family=row["condition"],
                prompt=row["prompt"],
                correct_answer=row["correct_answer"],
                lure_answer=row["lure_answer"],
            )
            for row in asset["cases"]
        ]

        def generate(case):
            row = numeric_response_row(
                generate_qwen_text_response(
                    model,
                    tokenizer,
                    case,
                    model_id=config["model"]["id"],
                    enable_thinking=False,
                    system_prompt=config["generation"]["system_prompt"],
                    max_new_tokens=64,
                    do_sample=False,
                    seed=42,
                    generation_kwargs={"num_beams": 1},
                )
            )
            valid = strict_numeric_output(row["raw_text"]) and not row["hit_max_tokens"]
            return {
                **row,
                "evaluation_role": ROLE,
                "generation_attempts": 1,
                "valid_complete_answer": valid,
                "evaluation_label": row["answer_label"]
                if valid
                else "truncated"
                if row["hit_max_tokens"]
                else "invalid",
            }

        for case, original in zip(cases, asset["cases"], strict=True):
            prefix = prepare_qwen_inputs(
                tokenizer,
                case.prompt,
                system_prompt=config["generation"]["system_prompt"],
                enable_thinking=False,
                use_chat_template=True,
            )
            device = model.get_input_embeddings().weight.device
            prefix = {key: value.to(device) for key, value in prefix.items()}
            actual_ids = prefix["input_ids"][0].tolist()
            if actual_ids != original["source_prompt_token_ids"]:
                raise ValueError("Actual chat prefix differs from the frozen behavioral source")
            prompt_ids[case.case_id], prepared[case.case_id] = actual_ids, prefix
            with prefill_state_hook(model, [55], prompt_length=len(actual_ids)) as trace:
                baseline = generate(case)
            state = trace.vectors[55].float()
            expected = state.new_tensor(original["source_residual"])
            difference = state - expected
            if (
                float(difference.abs().max()) > TOLERANCES["state_abs"]
                or float(difference.norm() / expected.norm().clamp_min(1e-12))
                > TOLERANCES["state_relative_norm"]
            ):
                raise ValueError("Recipient residual differs from the frozen source coordinates")
            states[case.case_id] = state
            baselines.append({**baseline, "condition": original["condition"]})
            write("baselines.json", baselines)
            write("prompt_token_ids.json", prompt_ids)
        stage = "sae_own_encoding"
        sae = load_qwen_scope_sae(config["sae"]["repo_id"], 55, device="cpu", dtype=torch.float32)
        directions = {fid: sae.W_dec[:, fid].float().clone() for fid in ids}
        if any(
            tensor_sha256(vector) != asset["decoder_sha256"][str(fid)]
            for fid, vector in directions.items()
        ):
            raise ValueError("Current SAE decoder differs from the frozen source directions")
        values, indices = encode_qwen_scope_topk(torch.stack(list(states.values())), sae)
        for case, idx, val in zip(cases, indices, values, strict=True):
            sparse[case.case_id] = dict(zip(idx.tolist(), val.tolist(), strict=True))
        del sae
        write("sparse_activations.json", sparse)
        write("selected_features.json", bank["selections"])
        stage = "true_output_gradient"
        for case, original, baseline in zip(cases, asset["cases"], baselines, strict=True):
            prefix = prepared[case.case_id]
            correct = answer_token_ids(tokenizer, case.correct_answer, stop_id)
            lure = answer_token_ids(tokenizer, case.lure_answer, stop_id)

            def count_backward():
                gradient_status["backward_calls"] += 1

            margin = contrast_score(
                model,
                prefix,
                correct,
                lure,
                layer=55,
                gradient=True,
                on_backward=count_backward,
                anchor=states[case.case_id],
            )
            gradient = margin["gradient"]
            gradients[case.case_id] = gradient.tolist()
            if not parameter_gradients_absent(model):
                raise ValueError("Unexpected parameter gradients; only a residual leaf is allowed")
            if not torch.equal(margin["actual"].float(), states[case.case_id]):
                raise ValueError("Actual derivative anchor differs from original generated prefill")
            own = sparse[case.case_id]
            probes, full = probe_directions(directions, own)
            attribution = [
                {
                    "feature_id": fid,
                    "own_positive_activation": max(0.0, own.get(fid, 0)),
                    "decoder_l2": float(directions[fid].norm()),
                    "direction_derivative": float(torch.dot(gradient, directions[fid])),
                    "unit_direction_derivative": float(
                        torch.dot(gradient, directions[fid]) / directions[fid].norm()
                    ),
                    "activation_weighted_derivative": float(torch.dot(gradient, directions[fid]))
                    * max(0.0, own.get(fid, 0)),
                }
                for fid in ids
            ]
            attributions.append(
                {
                    "case_id": case.case_id,
                    "feature_ids": ids,
                    "features": attribution,
                    "gradient_l2": float(gradient.norm()),
                    "alpha1_linear_prediction": float(torch.dot(gradient, full)),
                    "own_full_suppression_l2": float(full.norm()),
                }
            )
            scores = {key: margin[key] for key in ("correct_score", "lure_score", "margin")}
            case_scores.append(
                {
                    "case_id": case.case_id,
                    "correct_token_ids": correct,
                    "lure_token_ids": lure,
                    "correct_string": case.correct_answer,
                    "lure_string": case.lure_answer,
                    "original_prefill_index": len(prompt_ids[case.case_id]) - 1,
                    **scores,
                }
            )
            stage = "direct_no_hook"
            direct = [
                branch_score(model, prefix, answer, layer=55, hook=False)["score"]
                for answer in (correct, lure)
            ]
            stage = "zero_identity"
            zero = [
                branch_score(model, prefix, answer, layer=55)["score"] for answer in (correct, lure)
            ]
            stage = "sequential_cache"
            cache_scores, cache_first = zip(
                *(cached_sequence_score(model, prefix, answer) for answer in (correct, lure)),
                strict=True,
            )
            stage = "uncached_prefill"
            with torch.no_grad():
                no_cache = (
                    model(**prefix, use_cache=False, past_key_values=None, logits_to_keep=1)
                    .logits[0, -1]
                    .float()
                    .cpu()
                )
            stage = "path_validation"
            zero_gap = max(abs(direct[index] - zero[index]) for index in (0, 1))
            anchor_gap = max(
                abs(direct[0] - scores["correct_score"]), abs(direct[1] - scores["lure_score"])
            )
            state_gap = max(
                float((state.float() - states[case.case_id]).abs().max())
                for state in margin["prepatch_states"]
            )
            cache_gap = max(abs(cache_scores[index] - direct[index]) for index in (0, 1))
            logits_gap = max(float((first - no_cache).abs().max()) for first in cache_first)
            source_answer = numeric_output_text(original["source_raw_text"])
            source_first = token_backend.encode(source_answer, add_special_tokens=False)[0]
            source_same = baseline["raw_text"] == original["source_raw_text"]
            source_argmax = int(no_cache.argmax()) == source_first
            paths.append(
                {
                    "case_id": case.case_id,
                    "prefix_identical": True,
                    "fixed_original_prefill_anchor": True,
                    "teacher_prepatch_state_max_abs": state_gap,
                    "anchor_score_max_abs": anchor_gap,
                    "zero_score_max_abs": zero_gap,
                    "cache_score_max_abs": cache_gap,
                    "cache_logit_max_abs": logits_gap,
                    "source_baseline_raw_identical": source_same,
                    "source_output_derived_first_token_id": source_first,
                    "current_uncached_first_argmax_id": int(no_cache.argmax()),
                    "source_first_argmax_matches": source_argmax,
                    "passed": zero_gap <= TOLERANCES["identity_score_abs"]
                    and state_gap <= TOLERANCES["state_abs"]
                    and anchor_gap <= TOLERANCES["cache_answer_score_abs"]
                    and cache_gap <= TOLERANCES["cache_answer_score_abs"]
                    and logits_gap <= TOLERANCES["cache_logit_max_abs"]
                    and source_same
                    and source_argmax,
                }
            )
            stage = "finite_difference"
            for name, direction in probes.items():
                for epsilon in FD_STEPS:
                    plus = contrast_score(
                        model,
                        prefix,
                        correct,
                        lure,
                        layer=55,
                        delta=epsilon * direction,
                        anchor=states[case.case_id],
                    )
                    minus = contrast_score(
                        model,
                        prefix,
                        correct,
                        lure,
                        layer=55,
                        delta=-epsilon * direction,
                        anchor=states[case.case_id],
                    )
                    finite_differences.append(
                        {
                            "case_id": case.case_id,
                            **finite_difference_record(
                                gradient, direction, epsilon, plus, minus, name=name
                            ),
                        }
                    )
            stage = "free_generation_identity_and_edits"
            with prefill_state_hook(
                model,
                [55],
                prompt_length=len(prompt_ids[case.case_id]),
                replacements={55: states[case.case_id]},
            ) as identity_trace:
                identity = generate(case)
            same = (
                identity["raw_text"] == baseline["raw_text"]
                and identity["hit_max_tokens"] == baseline["hit_max_tokens"]
                and identity["reasoning_tokens"] == 0
                and identity_trace.calls == {55: 1}
            )
            identities.append({"case_id": case.case_id, "same_raw_output": same})
            responses.append(
                {
                    **identity,
                    "condition": original["condition"],
                    "arm": "self",
                    "source_type": "identity",
                    "fraction": 0.0,
                    "baseline_raw_text": baseline["raw_text"],
                    "edit_l2": 0.0,
                    "prefill_patch_count": identity_trace.calls[55],
                }
            )
            for alpha in (0.5, 1.0):
                replacement = states[case.case_id] + alpha * full
                with prefill_state_hook(
                    model,
                    [55],
                    prompt_length=len(prompt_ids[case.case_id]),
                    replacements={55: replacement},
                ) as edited_trace:
                    edited = generate(case)
                realized = (
                    replacement.to(edited_trace.vectors[55].dtype).float() - states[case.case_id]
                )
                actual_margin = contrast_score(
                    model,
                    prefix,
                    correct,
                    lure,
                    layer=55,
                    delta=alpha * full,
                    anchor=states[case.case_id],
                )
                responses.append(
                    {
                        **edited,
                        "condition": original["condition"],
                        "arm": "suppress",
                        "source_type": "cat24",
                        "fraction": alpha,
                        "baseline_raw_text": baseline["raw_text"],
                        "prefill_patch_count": edited_trace.calls[55],
                        "edit_l2": float(realized.norm()),
                        "teacher_margin": actual_margin["margin"],
                        "teacher_margin_delta": (actual_margin["margin"] - scores["margin"]),
                        "linear_prediction": alpha * float(torch.dot(gradient, full)),
                    }
                )
            write("attributions.json", attributions)
            write("residual_gradients.json", gradients)
            write("answer_scores.json", case_scores)
            write("finite_differences.json", finite_differences)
            write("path_audit.json", paths)
            write("responses.json", responses)
            write(
                "progress.json",
                {
                    "stage": "diagnostic",
                    "completed": len(attributions),
                    "total": 4,
                    "n_baselines": len(baselines),
                    "n_responses": len(responses),
                },
            )
            print(
                f"[sensitivity] {len(attributions)}/4; {len(finite_differences)} FD checks",
                flush=True,
            )
            stage = "true_output_gradient"
        gradient_status.update(status="completed", parameter_gradients=False)
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
        gradient_status.update(
            status="technical_failure",
            failed_stage=stage,
            exception_type=type(exc).__name__,
            safe_exception=safe_failure_details(exc),
            source_traceback=safe_source_traceback(exc),
            exception_message_sha256=hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
            reason="technical_failure_is_not_a_wrong_model_answer",
        )
        print(
            f"SENSITIVITY_TECHNICAL_FAILURE stage={stage} type={type(exc).__name__} "
            f"details={json.dumps(safe_failure_details(exc), sort_keys=True)}",
            flush=True,
        )
    finally:
        absent = True if model is None else parameter_gradients_absent(model)
        gradient_status["parameter_gradients"] = not absent
        fd_by_case = {
            case["case_id"]: [
                row for row in finite_differences if row["case_id"] == case["case_id"]
            ]
            for case in asset["cases"]
        }
        fd_pass = (
            len(finite_differences) == 56
            and all(row["passed"] for row in finite_differences)
            and all(
                any(
                    row["informative"] and not row["direction"].startswith("random_")
                    for row in rows
                )
                for rows in fd_by_case.values()
            )
        )
        identity_pass = len(identities) == 4 and all(row["same_raw_output"] for row in identities)
        path_pass = len(paths) == 4 and all(row["passed"] for row in paths)
        technical = (
            gradient_status["status"] == "completed"
            and absent
            and identity_pass
            and path_pass
            and fd_pass
            and gradient_status["backward_calls"] == 8
        )
        summary = {
            "mode": "sae_output_sensitivity",
            "evaluation_role": ROLE,
            "n_cases": 4,
            "n_baselines": len(baselines),
            "n_interventions": len(responses),
            "n_generated_interventions": len(responses),
            "n_noop_reused": 0,
            "identity_mismatches": (
                sum(not row["same_raw_output"] for row in identities)
                if len(identities) == 4
                else None
            ),
            "backward_calls": gradient_status["backward_calls"],
            "technical_gate": technical,
            "attribution_validated": technical,
            "attribution_label": "local_sensitivity_validated"
            if technical
            else "unvalidated_attribution",
            "finite_difference_gate": fd_pass,
            "identity_gate": identity_pass,
            "path_gate": path_pass,
            "gradient_status": gradient_status["status"],
            "tolerances": TOLERANCES,
            "elapsed_seconds": time.perf_counter() - started,
            "fp32_head": head,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else 0,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()
            if torch.cuda.is_available()
            else 0,
            "interpretation_limit": LIMIT,
        }
        for name, data in (
            ("baselines.json", baselines),
            ("responses.json", responses),
            ("attributions.json", attributions),
            ("answer_scores.json", case_scores),
            ("residual_gradients.json", gradients),
            ("finite_differences.json", finite_differences),
            ("path_audit.json", paths),
            ("gradient_status.json", gradient_status),
            (
                "identity_audit.json",
                {
                    "n": len(identities),
                    "cases": identities,
                    "mismatches": summary["identity_mismatches"],
                },
            ),
            ("summary.json", summary),
        ):
            write(name, data)
        write(
            "progress.json",
            {
                "stage": "complete",
                "completed": len(attributions),
                "total": 4,
                "n_baselines": len(baselines),
                "n_responses": len(responses),
                "technical_gate": technical,
            },
        )
        if model is not None:
            del model
        clear_device_cache()
    print(
        f"DONE sensitivity technical_gate={int(technical)} validated={int(technical)}", flush=True
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
