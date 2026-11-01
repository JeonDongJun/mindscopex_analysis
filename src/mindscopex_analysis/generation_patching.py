"""Capture or replace residual states once, during generation's prompt prefill.

These whole-state edits are answer-aware localization controls, not isolated
features. Decode steps are never edited, including when the cache is disabled.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from mindscopex_analysis.activation_patching import _hidden_from_output, _replace_hidden
from mindscopex_analysis.activations import get_module
from mindscopex_analysis.models import DEFAULT_BLOCK_PATH_TEMPLATE


@dataclass
class PrefillTrace:
    vectors: dict[int, torch.Tensor] = field(default_factory=dict)
    calls: dict[int, int] = field(default_factory=dict)


@contextmanager
def prefill_state_hook(
    model: Any,
    layers: Sequence[int],
    *,
    prompt_length: int,
    token_index: int | None = None,
    replacements: Mapping[int, torch.Tensor] | None = None,
    block_path_template: str = DEFAULT_BLOCK_PATH_TEMPLATE,
) -> Iterator[PrefillTrace]:
    """Capture one prompt state, then optionally replace it once (default: last).

    Use with the same generation function for donors, baselines and interventions
    to avoid mixing cached-prefill and uncached-forward numerical paths.
    """
    wanted = tuple(dict.fromkeys(int(layer) for layer in layers))
    if not wanted or prompt_length < 1:
        raise ValueError("nonempty layers and positive prompt_length required")
    position = prompt_length - 1 if token_index is None else int(token_index)
    if not 0 <= position < prompt_length:
        raise ValueError("token_index must refer to a prompt token")
    replacements = {} if replacements is None else replacements
    if set(replacements) - set(wanted):
        raise ValueError("replacement layer is not being hooked")
    trace = PrefillTrace()
    handles = []
    try:
        for layer in wanted:
            block = get_module(model, block_path_template.format(layer=layer, i=layer))

            def hook(_module: Any, _inputs: Any, output: Any, *, layer: int = layer) -> Any:
                if trace.calls.get(layer, 0):
                    return output
                hidden = _hidden_from_output(output)
                if hidden.ndim != 3 or hidden.shape[:2] != (1, prompt_length):
                    raise ValueError("first hook call must be a single full-prompt prefill")
                trace.vectors[layer] = hidden[0, position].detach().cpu().clone()
                trace.calls[layer] = 1
                if layer in replacements:
                    return _replace_hidden(output, position, replacements[layer])
                return output

            handles.append(block.register_forward_hook(hook))
        yield trace
        if set(trace.calls) != set(wanted):
            raise RuntimeError("not every requested prefill hook fired")
    finally:
        for handle in handles:
            handle.remove()


def norm_matched_random_state(
    recipient: torch.Tensor,
    donor: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    """Random delta with the same L2 length as donor minus recipient."""
    if recipient.shape != donor.shape:
        raise ValueError("donor and recipient shapes differ")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(recipient.shape, generator=generator)
    distance = (donor.float().cpu() - recipient.float().cpu()).norm()
    delta = noise / noise.norm().clamp_min(1e-12) * distance
    return (recipient.float().cpu() + delta).to(recipient.dtype)
