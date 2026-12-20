"""Small, dependency-light helpers for Jacobian-lens CRT experiments.

The Anthropic ``jlens`` package is imported only by the GPU job.  Keeping data
splitting and readout scoring here lets us test the experimental contract on a
CPU-only development machine.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.choice_scoring import ConstrainedChoiceSpec


@dataclass(frozen=True)
class JLensCaseSplit:
    """Disjoint, family-balanced cases used to fit and evaluate a lens."""

    fit: tuple[LureCase, ...]
    evaluate: tuple[LureCase, ...]


def stratified_j_lens_split(
    cases: Sequence[LureCase],
    *,
    fit_per_family: int,
    eval_per_family: int,
    seed: int,
) -> JLensCaseSplit:
    """Return a deterministic within-family fit/evaluation split."""

    if fit_per_family < 1 or eval_per_family < 1:
        raise ValueError("fit_per_family and eval_per_family must be positive")
    grouped: dict[str, list[LureCase]] = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    if not grouped:
        raise ValueError("cannot split an empty case collection")

    fit: list[LureCase] = []
    evaluate: list[LureCase] = []
    for family in sorted(grouped):
        family_cases = list(grouped[family])
        random.Random(f"{seed}:{family}").shuffle(family_cases)
        required = fit_per_family + eval_per_family
        if len(family_cases) < required:
            raise ValueError(
                f"family {family!r} has {len(family_cases)} cases; need {required}"
            )
        fit.extend(family_cases[:fit_per_family])
        evaluate.extend(family_cases[fit_per_family:required])

    return JLensCaseSplit(tuple(fit), tuple(evaluate))


def best_option_logit(logits: torch.Tensor, token_ids: Sequence[int]) -> tuple[int, float]:
    """Return the highest-logit token from one answer branch."""

    if logits.ndim != 1:
        raise ValueError(f"expected one logit vector, got shape {tuple(logits.shape)}")
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    ids = torch.tensor(tuple(token_ids), dtype=torch.long, device=logits.device)
    values = logits.index_select(0, ids)
    index = int(values.argmax().item())
    return int(ids[index].item()), float(values[index].detach().float().cpu().item())


def branch_margin(
    logits: torch.Tensor,
    spec: ConstrainedChoiceSpec,
) -> dict[str, float | int]:
    """Score lure-minus-correct at the protocol's first divergent token."""

    correct_id, correct_logit = best_option_logit(logits, spec.correct_options)
    lure_id, lure_logit = best_option_logit(logits, spec.lure_options)
    return {
        "correct_token_id": correct_id,
        "lure_token_id": lure_id,
        "correct_logit": correct_logit,
        "lure_logit": lure_logit,
        "margin": lure_logit - correct_logit,
    }


def token_rank(logits: torch.Tensor, token_id: int) -> int:
    """Return a one-indexed vocabulary rank without sorting the full vector."""

    if logits.ndim != 1:
        raise ValueError(f"expected one logit vector, got shape {tuple(logits.shape)}")
    value = logits[int(token_id)]
    return int((logits > value).sum().item()) + 1


def summarize_j_lens_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate readout rows by condition, layer, and relative token position."""

    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["condition"]), int(row["layer"]), int(row["position"]))].append(
            row
        )

    summaries: list[dict[str, Any]] = []
    for (condition, layer, position), group in sorted(grouped.items()):
        j_values = [float(row["j_margin"]) for row in group]
        raw_values = [float(row["logit_lens_margin"]) for row in group]
        final_values = [float(row["final_choice_margin"]) for row in group]
        lure_positive = [row for row in group if float(row["hostile_choice_margin"]) > 0]
        summaries.append(
            {
                "condition": condition,
                "layer": layer,
                "position": position,
                "n": len(group),
                "n_hostile_lure_positive": len(lure_positive),
                "mean_j_margin": sum(j_values) / len(j_values),
                "mean_logit_lens_margin": sum(raw_values) / len(raw_values),
                "mean_final_choice_margin": sum(final_values) / len(final_values),
                "j_lure_fraction": sum(value > 0 for value in j_values) / len(j_values),
                "finite": all(math.isfinite(value) for value in (*j_values, *raw_values)),
            }
        )
    return summaries


def _pearson(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("Pearson inputs must have the same non-zero length")
    first_mean = sum(first) / len(first)
    second_mean = sum(second) / len(second)
    first_centered = [value - first_mean for value in first]
    second_centered = [value - second_mean for value in second]
    denominator = math.sqrt(
        sum(value * value for value in first_centered)
        * sum(value * value for value in second_centered)
    )
    if denominator == 0:
        return float("nan")
    return sum(
        left * right for left, right in zip(first_centered, second_centered, strict=True)
    ) / denominator


def compare_j_lens_to_logit_lens(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each lens with the final choice on hostile evaluation prompts."""

    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["condition"] == "hostile":
            grouped[(int(row["layer"]), int(row["position"]))].append(row)

    comparisons: list[dict[str, Any]] = []
    for (layer, position), group in sorted(grouped.items()):
        final = [float(row["final_choice_margin"]) for row in group]
        jacobian = [float(row["j_margin"]) for row in group]
        logit = [float(row["logit_lens_margin"]) for row in group]
        comparisons.append(
            {
                "layer": layer,
                "position": position,
                "n": len(group),
                "j_sign_accuracy": sum(
                    (value > 0) == (target > 0)
                    for value, target in zip(jacobian, final, strict=True)
                )
                / len(group),
                "logit_lens_sign_accuracy": sum(
                    (value > 0) == (target > 0)
                    for value, target in zip(logit, final, strict=True)
                )
                / len(group),
                "j_final_correlation": _pearson(jacobian, final),
                "logit_lens_final_correlation": _pearson(logit, final),
            }
        )
    return comparisons


__all__ = [
    "JLensCaseSplit",
    "best_option_logit",
    "branch_margin",
    "compare_j_lens_to_logit_lens",
    "stratified_j_lens_split",
    "summarize_j_lens_rows",
    "token_rank",
]
