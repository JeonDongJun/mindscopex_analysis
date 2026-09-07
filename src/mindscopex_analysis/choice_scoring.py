"""Protocol-aligned logit margins for constrained correct-vs-lure choices.

The constrained generator does not compare full answer-sequence likelihoods.
It greedily chooses between the two answer branches at their first divergent
token under the Qwen chat template. This module measures that exact decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import prepare_qwen_inputs
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT


@dataclass(frozen=True)
class ConstrainedChoiceMargin:
    """One correct-vs-lure branch decision in the constrained protocol."""

    case_id: str
    correct_answer: str
    lure_answer: str
    input_tokens: int
    common_prefix_ids: tuple[int, ...]
    correct_branch_token_id: int
    lure_branch_token_id: int
    correct_branch_logit: float
    lure_branch_logit: float

    @property
    def margin(self) -> float:
        """Return lure-minus-correct branch logit difference in nats."""

        return self.lure_branch_logit - self.correct_branch_logit

    @property
    def preferred_answer(self) -> str:
        if self.margin > 0:
            return "lure"
        if self.margin < 0:
            return "correct"
        return "tie"

    def as_row(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "correct_answer": self.correct_answer,
            "lure_answer": self.lure_answer,
            "input_tokens": self.input_tokens,
            "common_prefix_ids": list(self.common_prefix_ids),
            "common_prefix_tokens": len(self.common_prefix_ids),
            "correct_branch_token_id": self.correct_branch_token_id,
            "lure_branch_token_id": self.lure_branch_token_id,
            "correct_branch_logit": self.correct_branch_logit,
            "lure_branch_logit": self.lure_branch_logit,
            "choice_margin": self.margin,
            "preferred_answer": self.preferred_answer,
        }


@dataclass(frozen=True)
class ConstrainedChoiceSpec:
    """Tokenizer-level branches for one correct-vs-lure choice."""

    correct_answer: str
    lure_answer: str
    common_prefix_ids: tuple[int, ...]
    correct_options: tuple[int, ...]
    lure_options: tuple[int, ...]


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, TypeError):
        return next(model.parameters()).device


def _eos_ids(tokenizer: Any) -> tuple[int, ...]:
    token_backend = getattr(tokenizer, "tokenizer", tokenizer)
    value = token_backend.eos_token_id
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(int(token_id) for token_id in value)
    return (int(value),)


def _common_prefix(first: list[int], second: list[int]) -> list[int]:
    length = min(len(first), len(second))
    index = 0
    while index < length and first[index] == second[index]:
        index += 1
    return first[:index]


def _branch_options(
    candidate_ids: list[int],
    prefix_length: int,
    eos_ids: tuple[int, ...],
) -> tuple[int, ...]:
    if prefix_length < len(candidate_ids):
        return (int(candidate_ids[prefix_length]),)
    if not eos_ids:
        raise ValueError("an answer-prefix branch requires an eos_token_id")
    return eos_ids


def _extend_inputs(
    inputs: dict[str, torch.Tensor],
    suffix_ids: list[int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model_inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    input_ids = model_inputs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"expected one input sequence, got shape {tuple(input_ids.shape)}")
    if not suffix_ids:
        return model_inputs

    suffix = torch.tensor([suffix_ids], dtype=input_ids.dtype, device=device)
    model_inputs["input_ids"] = torch.cat((input_ids, suffix), dim=-1)
    attention_mask = model_inputs.get("attention_mask")
    if attention_mask is not None:
        extension = torch.ones(
            (attention_mask.shape[0], len(suffix_ids)),
            dtype=attention_mask.dtype,
            device=device,
        )
        model_inputs["attention_mask"] = torch.cat((attention_mask, extension), dim=-1)
    return model_inputs


def _best_branch(logits: torch.Tensor, options: tuple[int, ...]) -> tuple[int, float]:
    option_ids = torch.tensor(options, dtype=torch.long, device=logits.device)
    option_logits = logits.index_select(0, option_ids)
    index = int(torch.argmax(option_logits).item())
    token_id = int(options[index])
    return token_id, float(option_logits[index].detach().float().cpu().item())


def constrained_choice_spec(
    tokenizer: Any,
    case: LureCase,
) -> ConstrainedChoiceSpec:
    """Build the exact tokenizer branches used by constrained generation."""

    token_backend = getattr(tokenizer, "tokenizer", tokenizer)
    correct_answer = case.correct_answer.strip()
    lure_answer = case.lure_answer.strip()
    correct_ids = list(token_backend.encode(correct_answer, add_special_tokens=False))
    lure_ids = list(token_backend.encode(lure_answer, add_special_tokens=False))
    if not correct_ids or not lure_ids:
        raise ValueError(f"case {case.case_id!r} has an answer with no tokenizer tokens")
    if correct_ids == lure_ids:
        raise ValueError(f"case {case.case_id!r} has token-identical answers")

    common_prefix = _common_prefix(correct_ids, lure_ids)
    eos_ids = _eos_ids(tokenizer)
    correct_options = _branch_options(correct_ids, len(common_prefix), eos_ids)
    lure_options = _branch_options(lure_ids, len(common_prefix), eos_ids)
    overlap = set(correct_options) & set(lure_options)
    if overlap:
        raise ValueError(f"case {case.case_id!r} has overlapping branch tokens: {sorted(overlap)}")
    return ConstrainedChoiceSpec(
        correct_answer=correct_answer,
        lure_answer=lure_answer,
        common_prefix_ids=tuple(common_prefix),
        correct_options=correct_options,
        lure_options=lure_options,
    )


def prepare_constrained_choice_inputs(
    tokenizer: Any,
    case: LureCase,
    *,
    device: torch.device,
    system_prompt: str = CRT_FINAL_ANSWER_SYSTEM_PROMPT,
    enable_thinking: bool = False,
    use_chat_template: bool = True,
) -> tuple[dict[str, torch.Tensor], ConstrainedChoiceSpec, int]:
    """Prepare model inputs and return the unextended prompt-token count."""

    spec = constrained_choice_spec(tokenizer, case)
    inputs = prepare_qwen_inputs(
        tokenizer,
        case.prompt,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        use_chat_template=use_chat_template,
    )
    input_tokens = int(inputs["input_ids"].shape[-1])
    model_inputs = _extend_inputs(inputs, list(spec.common_prefix_ids), device)
    return model_inputs, spec, input_tokens


def constrained_choice_from_logits(
    case_id: str,
    spec: ConstrainedChoiceSpec,
    logits: torch.Tensor,
    *,
    input_tokens: int,
) -> ConstrainedChoiceMargin:
    """Score one next-token logit vector against a prepared choice spec."""

    if logits.ndim != 1:
        raise ValueError(f"expected a one-dimensional logit vector, got {tuple(logits.shape)}")
    correct_token, correct_logit = _best_branch(logits, spec.correct_options)
    lure_token, lure_logit = _best_branch(logits, spec.lure_options)
    return ConstrainedChoiceMargin(
        case_id=case_id,
        correct_answer=spec.correct_answer,
        lure_answer=spec.lure_answer,
        input_tokens=int(input_tokens),
        common_prefix_ids=spec.common_prefix_ids,
        correct_branch_token_id=correct_token,
        lure_branch_token_id=lure_token,
        correct_branch_logit=correct_logit,
        lure_branch_logit=lure_logit,
    )


def constrained_choice_margin(
    model: Any,
    tokenizer: Any,
    case: LureCase,
    *,
    system_prompt: str = CRT_FINAL_ANSWER_SYSTEM_PROMPT,
    enable_thinking: bool = False,
    use_chat_template: bool = True,
) -> ConstrainedChoiceMargin:
    """Measure the exact greedy branch used by constrained binary generation."""

    device = _input_device(model)
    model_inputs, spec, input_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        use_chat_template=use_chat_template,
    )
    with torch.inference_mode():
        output = model(**model_inputs, use_cache=False)
    logits = output.logits[0, -1].float()
    return constrained_choice_from_logits(
        case.case_id,
        spec,
        logits,
        input_tokens=input_tokens,
    )


__all__ = [
    "ConstrainedChoiceMargin",
    "ConstrainedChoiceSpec",
    "constrained_choice_from_logits",
    "constrained_choice_margin",
    "constrained_choice_spec",
    "prepare_constrained_choice_inputs",
]
