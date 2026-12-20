"""Whole-residual activation patching for protocol-aligned choice readouts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mindscopex_analysis.activations import get_module
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.choice_scoring import (
    ConstrainedChoiceMargin,
    constrained_choice_from_logits,
    prepare_constrained_choice_inputs,
)
from mindscopex_analysis.models import DEFAULT_BLOCK_PATH_TEMPLATE
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT


@dataclass(frozen=True)
class LayerPatchResult:
    """Bidirectional clean/trap replacement result at one decoder layer."""

    layer: int
    trap_baseline_margin: float
    clean_baseline_margin: float
    clean_to_trap_margin: float
    trap_to_clean_margin: float
    clean_to_trap_delta: float
    trap_to_clean_delta: float
    clean_to_trap_preferred: str
    trap_to_clean_preferred: str
    clean_to_trap_flip: bool
    trap_to_clean_flip: bool
    residual_cosine: float
    residual_l2_distance: float

    def as_row(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class TokenAnchor:
    """One tokenizer-aligned anchor for a requested piece of prompt text."""

    target_text: str
    occurrence: int
    matched_text: str
    span_start: int
    span_end: int
    token_index: int
    token_id: int
    token_text: str

    def as_row(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, TypeError):
        return next(model.parameters()).device


def _hidden_from_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"decoder block output has no leading hidden tensor: {type(output).__name__}")


def _subsequence_starts(sequence: Sequence[int], needle: Sequence[int]) -> list[int]:
    if not needle or len(needle) > len(sequence):
        return []
    width = len(needle)
    return [
        index
        for index in range(len(sequence) - width + 1)
        if list(sequence[index : index + width]) == list(needle)
    ]


def find_text_token_anchor(
    tokenizer: Any,
    input_ids: torch.Tensor | Sequence[int],
    target_text: str,
    *,
    occurrence: int = 0,
) -> TokenAnchor:
    """Locate the last subtoken of one text occurrence in an encoded prompt.

    Chat tokenizers normally merge the leading space into a word token.  The
    leading-space spelling is therefore tried first, followed by the bare text
    for sentence-initial or punctuation-adjacent occurrences.
    """

    text = str(target_text).strip()
    if not text:
        raise ValueError("target_text must be non-empty")
    if occurrence < 0:
        raise ValueError("occurrence must be non-negative")

    if isinstance(input_ids, torch.Tensor):
        ids = input_ids.detach().cpu()
        if ids.ndim == 2:
            if ids.shape[0] != 1:
                raise ValueError(f"expected one input sequence, got shape {tuple(ids.shape)}")
            ids = ids[0]
        if ids.ndim != 1:
            raise ValueError(f"expected one-dimensional input_ids, got shape {tuple(ids.shape)}")
        sequence = [int(token_id) for token_id in ids.tolist()]
    else:
        sequence = [int(token_id) for token_id in input_ids]

    backend = getattr(tokenizer, "tokenizer", tokenizer)
    for matched_text in (f" {text}", text):
        needle = [
            int(token_id)
            for token_id in backend.encode(matched_text, add_special_tokens=False)
        ]
        starts = _subsequence_starts(sequence, needle)
        if occurrence >= len(starts):
            continue
        start = starts[occurrence]
        end = start + len(needle)
        token_index = end - 1
        token_id = sequence[token_index]
        try:
            token_text = str(
                backend.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
        except TypeError:
            token_text = str(backend.decode([token_id], skip_special_tokens=False))
        return TokenAnchor(
            target_text=text,
            occurrence=occurrence,
            matched_text=matched_text,
            span_start=start,
            span_end=end,
            token_index=token_index,
            token_id=token_id,
            token_text=token_text,
        )

    raise ValueError(
        f"could not find occurrence {occurrence} of {text!r} in {len(sequence)} prompt tokens"
    )


def _replace_hidden(output: Any, token_index: int, replacement: torch.Tensor) -> Any:
    hidden = _hidden_from_output(output)
    if hidden.ndim != 3 or hidden.shape[0] != 1:
        raise ValueError(f"expected hidden shape (1, seq, d_model), got {tuple(hidden.shape)}")
    index = token_index if token_index >= 0 else hidden.shape[1] + token_index
    if not 0 <= index < hidden.shape[1]:
        raise IndexError(f"token index {token_index} is outside sequence length {hidden.shape[1]}")
    vector = replacement.to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
    if vector.shape[0] != hidden.shape[-1]:
        raise ValueError(
            f"replacement width {vector.shape[0]} does not match hidden width {hidden.shape[-1]}"
        )
    patched = hidden.clone()
    patched[:, index, :] = vector
    if isinstance(output, torch.Tensor):
        return patched
    if isinstance(output, tuple):
        return (patched, *output[1:])
    return [patched, *output[1:]]


def _forward_last_logits(model: Any, model_inputs: dict[str, torch.Tensor]) -> Any:
    """Ask current HF causal LMs to materialize only the final-position logits."""

    try:
        return model(**model_inputs, use_cache=False, logits_to_keep=1)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        return model(**model_inputs, use_cache=False)


def capture_layer_vectors(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    layers: Sequence[int],
    *,
    token_index: int,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Capture one token's post-block residual at many layers in one forward pass."""

    wanted = tuple(dict.fromkeys(int(layer) for layer in layers))
    if not wanted:
        raise ValueError("layers must not be empty")
    captures: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    try:
        for layer in wanted:
            block = get_module(model, block_path_template.format(layer=layer, i=layer))

            def hook(_module: Any, _inputs: Any, output: Any, *, layer: int = layer) -> None:
                hidden = _hidden_from_output(output)
                captures[layer] = hidden[0, token_index, :].detach().float().cpu()

            handles.append(block.register_forward_hook(hook))
        with torch.inference_mode():
            output = _forward_last_logits(model, model_inputs)
    finally:
        for handle in handles:
            handle.remove()
    missing = sorted(set(wanted) - captures.keys())
    if missing:
        raise RuntimeError(f"decoder hooks did not fire for layers {missing}")
    return output.logits[0, -1].detach().float().cpu(), captures


def logits_with_layer_patch(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    *,
    layer: int,
    token_index: int,
    replacement: torch.Tensor,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
) -> torch.Tensor:
    """Run one forward pass after replacing one token's whole residual vector."""

    block = get_module(model, block_path_template.format(layer=int(layer), i=int(layer)))

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        return _replace_hidden(output, token_index, replacement)

    handle = block.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            output = _forward_last_logits(model, model_inputs)
    finally:
        handle.remove()
    return output.logits[0, -1].detach().float().cpu()


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    denominator = float(first.norm().item() * second.norm().item())
    if denominator == 0:
        return 0.0
    return float(torch.dot(first, second).item() / denominator)


def _score(
    case: LureCase,
    spec: Any,
    logits: torch.Tensor,
    input_tokens: int,
) -> ConstrainedChoiceMargin:
    return constrained_choice_from_logits(
        case.case_id,
        spec,
        logits,
        input_tokens=input_tokens,
    )


def bidirectional_choice_layer_patch(
    model: Any,
    tokenizer: Any,
    trap_case: LureCase,
    clean_case: LureCase,
    layers: Sequence[int],
    *,
    system_prompt: str = CRT_FINAL_ANSWER_SYSTEM_PROMPT,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
) -> dict[str, Any]:
    """Sweep clean→trap and trap→clean last-prompt-token residual replacement."""

    if trap_case.correct_answer.strip() != clean_case.correct_answer.strip():
        raise ValueError("trap and clean correct answers must match")
    if trap_case.lure_answer.strip() != clean_case.lure_answer.strip():
        raise ValueError("trap and clean lure answers must match")
    wanted = tuple(dict.fromkeys(int(layer) for layer in layers))
    device = _input_device(model)
    trap_inputs, trap_spec, trap_prompt_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        trap_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    clean_inputs, clean_spec, clean_prompt_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        clean_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    trap_index = trap_prompt_tokens - 1
    clean_index = clean_prompt_tokens - 1
    trap_logits, trap_vectors = capture_layer_vectors(
        model,
        trap_inputs,
        wanted,
        token_index=trap_index,
        block_path_template=block_path_template,
    )
    clean_logits, clean_vectors = capture_layer_vectors(
        model,
        clean_inputs,
        wanted,
        token_index=clean_index,
        block_path_template=block_path_template,
    )
    trap_baseline = _score(trap_case, trap_spec, trap_logits, trap_prompt_tokens)
    clean_baseline = _score(clean_case, clean_spec, clean_logits, clean_prompt_tokens)

    rows: list[LayerPatchResult] = []
    for layer in wanted:
        clean_to_trap_logits = logits_with_layer_patch(
            model,
            trap_inputs,
            layer=layer,
            token_index=trap_index,
            replacement=clean_vectors[layer],
            block_path_template=block_path_template,
        )
        trap_to_clean_logits = logits_with_layer_patch(
            model,
            clean_inputs,
            layer=layer,
            token_index=clean_index,
            replacement=trap_vectors[layer],
            block_path_template=block_path_template,
        )
        clean_to_trap = _score(
            trap_case,
            trap_spec,
            clean_to_trap_logits,
            trap_prompt_tokens,
        )
        trap_to_clean = _score(
            clean_case,
            clean_spec,
            trap_to_clean_logits,
            clean_prompt_tokens,
        )
        trap_vector = trap_vectors[layer]
        clean_vector = clean_vectors[layer]
        rows.append(
            LayerPatchResult(
                layer=layer,
                trap_baseline_margin=trap_baseline.margin,
                clean_baseline_margin=clean_baseline.margin,
                clean_to_trap_margin=clean_to_trap.margin,
                trap_to_clean_margin=trap_to_clean.margin,
                clean_to_trap_delta=clean_to_trap.margin - trap_baseline.margin,
                trap_to_clean_delta=trap_to_clean.margin - clean_baseline.margin,
                clean_to_trap_preferred=clean_to_trap.preferred_answer,
                trap_to_clean_preferred=trap_to_clean.preferred_answer,
                clean_to_trap_flip=(
                    trap_baseline.preferred_answer == "lure"
                    and clean_to_trap.preferred_answer == "correct"
                ),
                trap_to_clean_flip=(
                    clean_baseline.preferred_answer == "correct"
                    and trap_to_clean.preferred_answer == "lure"
                ),
                residual_cosine=_cosine(trap_vector, clean_vector),
                residual_l2_distance=float((trap_vector - clean_vector).norm().item()),
            )
        )

    return {
        "trap_case_id": trap_case.case_id,
        "clean_case_id": clean_case.case_id,
        "trap_input_tokens": trap_prompt_tokens,
        "clean_input_tokens": clean_prompt_tokens,
        "trap_common_prefix_tokens": len(trap_spec.common_prefix_ids),
        "clean_common_prefix_tokens": len(clean_spec.common_prefix_ids),
        "trap_patch_token_index": trap_index,
        "clean_patch_token_index": clean_index,
        "trap_baseline": trap_baseline.as_row(),
        "clean_baseline": clean_baseline.as_row(),
        "layers": [row.as_row() for row in rows],
    }


def residual_choice_direction_transfer(
    model: Any,
    tokenizer: Any,
    source_trap_case: LureCase,
    source_clean_case: LureCase,
    evaluation_trap_case: LureCase,
    evaluation_clean_case: LureCase,
    layers: Sequence[int],
    alphas: Sequence[float],
    *,
    system_prompt: str = CRT_FINAL_ANSWER_SYSTEM_PROMPT,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
) -> dict[str, Any]:
    """Apply a source clean-minus-trap residual direction to evaluation prompts."""

    for trap_case, clean_case, label in (
        (source_trap_case, source_clean_case, "source"),
        (evaluation_trap_case, evaluation_clean_case, "evaluation"),
    ):
        if trap_case.correct_answer.strip() != clean_case.correct_answer.strip():
            raise ValueError(f"{label} trap and clean correct answers must match")
        if trap_case.lure_answer.strip() != clean_case.lure_answer.strip():
            raise ValueError(f"{label} trap and clean lure answers must match")

    wanted = tuple(dict.fromkeys(int(layer) for layer in layers))
    if not wanted:
        raise ValueError("layers must not be empty")
    strengths = tuple(float(alpha) for alpha in alphas)
    if not strengths or any(not 0.0 < alpha <= 1.0 for alpha in strengths):
        raise ValueError("alphas must contain values in (0, 1]")
    if len(strengths) != len(set(strengths)):
        raise ValueError("alphas must not contain duplicates")

    device = _input_device(model)

    def prepare(case: LureCase) -> dict[str, Any]:
        inputs, spec, prompt_tokens = prepare_constrained_choice_inputs(
            tokenizer,
            case,
            device=device,
            system_prompt=system_prompt,
            enable_thinking=False,
            use_chat_template=True,
        )
        patch_index = prompt_tokens - 1
        logits, vectors = capture_layer_vectors(
            model,
            inputs,
            wanted,
            token_index=patch_index,
            block_path_template=block_path_template,
        )
        score = _score(case, spec, logits, prompt_tokens)
        return {
            "case": case,
            "inputs": inputs,
            "spec": spec,
            "prompt_tokens": prompt_tokens,
            "common_prefix_tokens": len(spec.common_prefix_ids),
            "patch_index": patch_index,
            "vectors": vectors,
            "score": score,
        }

    source_trap = prepare(source_trap_case)
    source_clean = prepare(source_clean_case)
    evaluation_trap = prepare(evaluation_trap_case)
    evaluation_clean = prepare(evaluation_clean_case)

    layer_diagnostics: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for layer in wanted:
        source_direction = source_clean["vectors"][layer] - source_trap["vectors"][layer]
        evaluation_direction = (
            evaluation_clean["vectors"][layer] - evaluation_trap["vectors"][layer]
        )
        direction_norm = float(source_direction.norm().item())
        layer_diagnostics.append(
            {
                "layer": layer,
                "source_direction_norm": direction_norm,
                "evaluation_direction_norm": float(evaluation_direction.norm().item()),
                "source_evaluation_direction_cosine": _cosine(
                    source_direction,
                    evaluation_direction,
                ),
            }
        )
        for recipient_name, recipient in (
            ("evaluation_trap", evaluation_trap),
            ("evaluation_clean", evaluation_clean),
        ):
            baseline: ConstrainedChoiceMargin = recipient["score"]
            recipient_vector = recipient["vectors"][layer]
            recipient_norm = float(recipient_vector.norm().item())
            signed_strengths = (0.0,) + tuple(
                sign * alpha for alpha in strengths for sign in (-1.0, 1.0)
            )
            for signed_alpha in signed_strengths:
                replacement = recipient_vector + signed_alpha * source_direction
                patched_logits = logits_with_layer_patch(
                    model,
                    recipient["inputs"],
                    layer=layer,
                    token_index=recipient["patch_index"],
                    replacement=replacement,
                    block_path_template=block_path_template,
                )
                patched = _score(
                    recipient["case"],
                    recipient["spec"],
                    patched_logits,
                    recipient["prompt_tokens"],
                )
                expected_sign = 1.0 if recipient_name == "evaluation_trap" else -1.0
                rows.append(
                    {
                        "layer": layer,
                        "recipient": recipient_name,
                        "signed_alpha": signed_alpha,
                        "alpha": abs(signed_alpha),
                        "direction_sign": (
                            0 if signed_alpha == 0.0 else (1 if signed_alpha > 0 else -1)
                        ),
                        "is_target_direction": signed_alpha != 0.0
                        and (1.0 if signed_alpha > 0 else -1.0) == expected_sign,
                        "baseline_margin": baseline.margin,
                        "patched_margin": patched.margin,
                        "margin_delta": patched.margin - baseline.margin,
                        "baseline_preferred": baseline.preferred_answer,
                        "patched_preferred": patched.preferred_answer,
                        "flip_from_baseline": (
                            patched.preferred_answer != baseline.preferred_answer
                        ),
                        "target_flip": (
                            baseline.preferred_answer
                            == ("lure" if recipient_name == "evaluation_trap" else "correct")
                            and patched.preferred_answer
                            == ("correct" if recipient_name == "evaluation_trap" else "lure")
                            and signed_alpha != 0.0
                            and (1.0 if signed_alpha > 0 else -1.0) == expected_sign
                        ),
                        "source_direction_norm": direction_norm,
                        "recipient_residual_norm": recipient_norm,
                        "perturbation_norm": abs(signed_alpha) * direction_norm,
                        "perturbation_to_residual_ratio": (
                            abs(signed_alpha) * direction_norm / recipient_norm
                            if recipient_norm
                            else 0.0
                        ),
                    }
                )

    def case_metadata(prepared: dict[str, Any]) -> dict[str, Any]:
        case: LureCase = prepared["case"]
        return {
            "case_id": case.case_id,
            "prompt": case.prompt,
            "correct_answer": case.correct_answer.strip(),
            "lure_answer": case.lure_answer.strip(),
            "input_tokens": prepared["prompt_tokens"],
            "common_prefix_tokens": prepared["common_prefix_tokens"],
            "patch_token_index": prepared["patch_index"],
            "baseline": prepared["score"].as_row(),
        }

    return {
        "source_trap": case_metadata(source_trap),
        "source_clean": case_metadata(source_clean),
        "evaluation_trap": case_metadata(evaluation_trap),
        "evaluation_clean": case_metadata(evaluation_clean),
        "source_trap_equals_evaluation_trap": (
            source_trap_case.prompt == evaluation_trap_case.prompt
            and source_trap_case.correct_answer == evaluation_trap_case.correct_answer
            and source_trap_case.lure_answer == evaluation_trap_case.lure_answer
        ),
        "layers": list(wanted),
        "alphas": list(strengths),
        "layer_diagnostics": layer_diagnostics,
        "rows": rows,
    }


__all__ = [
    "LayerPatchResult",
    "TokenAnchor",
    "bidirectional_choice_layer_patch",
    "capture_layer_vectors",
    "find_text_token_anchor",
    "logits_with_layer_patch",
    "residual_choice_direction_transfer",
]
