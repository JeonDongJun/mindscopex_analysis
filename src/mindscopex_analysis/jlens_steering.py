"""Dependency-light helpers for J-lens-localized contrast steering."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch


def answer_contrast_gradient(
    residual: torch.Tensor,
    jacobian: torch.Tensor,
    unembed: Any,
    correct_options: Sequence[int],
    lure_options: Sequence[int],
    *,
    use_jacobian: bool,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Gradient that raises the correct-minus-lure readout at one residual.

    The selected token in each answer branch is the highest-scoring option at
    the unedited residual.  This is a local *readout* direction, not a claim
    about the full model's causal gradient to its later answer position.
    """

    if residual.ndim != 1 or jacobian.shape != (residual.numel(), residual.numel()):
        raise ValueError("expected one residual and a matching square Jacobian")
    if not correct_options or not lure_options:
        raise ValueError("both answer branches need token options")
    x = residual.detach().float().to(jacobian.device).requires_grad_(True)
    transported = x @ jacobian.float().T if use_jacobian else x
    logits = unembed(transported).float().reshape(-1)
    correct_ids = torch.tensor(tuple(correct_options), device=logits.device)
    lure_ids = torch.tensor(tuple(lure_options), device=logits.device)
    correct_id = int(correct_ids[logits[correct_ids].argmax()].item())
    lure_id = int(lure_ids[logits[lure_ids].argmax()].item())
    margin = logits[correct_id] - logits[lure_id]
    gradient = torch.autograd.grad(margin, x)[0].detach().float().cpu()
    if not torch.isfinite(gradient).all() or gradient.norm() <= 0:
        raise ValueError("non-finite or zero answer-contrast gradient")
    return gradient, {
        "correct_token_id": correct_id,
        "lure_token_id": lure_id,
        "readout_correct_minus_lure": float(margin.detach().cpu()),
        "gradient_norm": float(gradient.norm()),
    }


def add_delta_at_positions(
    output: Any, positions: Sequence[int], delta: torch.Tensor
) -> Any:
    """Add one residual direction at explicit prefill positions in a block output."""

    if isinstance(output, torch.Tensor):
        hidden = output
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        hidden = output[0]
    else:
        raise TypeError(f"unsupported decoder output {type(output).__name__}")
    if hidden.ndim != 3:
        raise ValueError("decoder hidden state must be [batch, tokens, width]")
    valid = tuple(sorted({int(p) for p in positions if 0 <= p < hidden.shape[1]}))
    if not valid:
        return output
    patched = hidden.clone()
    patched[:, list(valid), :] += delta.to(hidden.device, hidden.dtype)
    if isinstance(output, torch.Tensor):
        return patched
    if isinstance(output, tuple):
        return (patched, *output[1:])
    return [patched, *output[1:]]


def robust_paired_direction(
    hostile_vectors: Sequence[torch.Tensor],
    control_vectors: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return an equal-pair-weighted hostile-minus-control direction.

    Pair differences are normalized before averaging so one unusually large
    wording change cannot dominate. The final unit vector is rescaled to the
    median original pair-difference norm, making alpha=1 a typical cue shift.
    """

    if len(hostile_vectors) != len(control_vectors) or not hostile_vectors:
        raise ValueError("hostile/control vectors must have the same non-zero length")
    differences = [
        hostile.detach().float().cpu().reshape(-1)
        - control.detach().float().cpu().reshape(-1)
        for hostile, control in zip(hostile_vectors, control_vectors, strict=True)
    ]
    width = differences[0].numel()
    if any(vector.numel() != width for vector in differences):
        raise ValueError("all paired vectors must have the same width")
    norms = torch.tensor([float(vector.norm().item()) for vector in differences])
    if torch.any(norms <= 0):
        raise ValueError("paired direction contains a zero-norm difference")
    units = torch.stack(
        [vector / norm for vector, norm in zip(differences, norms, strict=True)]
    )
    mean_unit = units.mean(dim=0)
    coherence = float(mean_unit.norm().item())
    if coherence <= 0:
        raise ValueError("paired directions cancel to zero")
    unit = mean_unit / mean_unit.norm()
    scale = float(norms.median().item())
    direction = unit * scale
    cosines = units @ unit
    return direction, {
        "n_pairs": float(len(differences)),
        "median_pair_norm": scale,
        "mean_pair_norm": float(norms.mean().item()),
        "direction_norm": float(direction.norm().item()),
        "mean_pair_cosine": float(cosines.mean().item()),
        "min_pair_cosine": float(cosines.min().item()),
    }


def select_calibration_alpha(
    rows: Sequence[dict[str, Any]],
    *,
    max_control_accuracy_drop: float = 0.05,
) -> tuple[float, list[dict[str, Any]]]:
    """Choose alpha using calibration rows only, prioritizing safe correction."""

    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["alpha"])].append(row)
    if not grouped:
        raise ValueError("calibration rows must not be empty")

    summaries: list[dict[str, Any]] = []
    for alpha, group in sorted(grouped.items()):
        hostile = [row for row in group if row["condition"] == "hostile"]
        control = [row for row in group if row["condition"] == "control"]
        if not hostile or not control:
            raise ValueError(f"alpha {alpha} needs hostile and control rows")

        def accuracy(
            items: Sequence[dict[str, Any]], field: str, *, positive_is_correct: bool
        ) -> float:
            return sum(
                (float(row[field]) > 0) == positive_is_correct for row in items
            ) / len(items)

        hostile_baseline = accuracy(
            hostile, "baseline_margin", positive_is_correct=False
        )
        hostile_edited = accuracy(hostile, "edited_margin", positive_is_correct=False)
        # The original lure value is the factually correct answer in matched controls.
        control_baseline = accuracy(control, "baseline_margin", positive_is_correct=True)
        control_edited = accuracy(control, "edited_margin", positive_is_correct=True)
        summaries.append(
            {
                "alpha": alpha,
                "hostile_accuracy": hostile_edited,
                "hostile_accuracy_gain": hostile_edited - hostile_baseline,
                "control_accuracy": control_edited,
                "control_accuracy_drop": control_baseline - control_edited,
                "mean_hostile_margin_delta": sum(
                    float(row["margin_delta"]) for row in hostile
                )
                / len(hostile),
                "mean_control_margin_delta": sum(
                    float(row["margin_delta"]) for row in control
                )
                / len(control),
            }
        )
    eligible = [
        item
        for item in summaries
        if item["control_accuracy_drop"] <= max_control_accuracy_drop
    ]
    pool = eligible or summaries
    selected = max(
        pool,
        key=lambda item: (
            item["hostile_accuracy_gain"],
            -item["mean_hostile_margin_delta"],
            -item["alpha"],
        ),
    )
    return float(selected["alpha"]), summaries


def summarize_steering_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate margins and preference flips by arm and alpha."""

    grouped: dict[tuple[str, float, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (str(row["arm"]), float(row["alpha"]), int(row.get("draw", -1)))
        ].append(row)
    output: list[dict[str, Any]] = []
    for (arm, alpha, draw), group in sorted(grouped.items()):
        deltas = [float(row["margin_delta"]) for row in group]
        output.append(
            {
                "arm": arm,
                "alpha": alpha,
                "draw": draw,
                "n": len(group),
                "mean_margin_delta": sum(deltas) / len(deltas),
                "correct_fraction": sum(
                    bool(
                        row.get(
                            "edited_task_correct", float(row["edited_margin"]) < 0
                        )
                    )
                    for row in group
                )
                / len(group),
                "lure_to_correct": sum(
                    not bool(
                        row.get(
                            "baseline_task_correct", float(row["baseline_margin"]) < 0
                        )
                    )
                    and bool(
                        row.get(
                            "edited_task_correct", float(row["edited_margin"]) < 0
                        )
                    )
                    for row in group
                ),
                "correct_to_lure": sum(
                    bool(
                        row.get(
                            "baseline_task_correct", float(row["baseline_margin"]) < 0
                        )
                    )
                    and not bool(
                        row.get(
                            "edited_task_correct", float(row["edited_margin"]) < 0
                        )
                    )
                    for row in group
                ),
                "finite": all(math.isfinite(value) for value in deltas),
            }
        )
    return output


__all__ = [
    "robust_paired_direction",
    "select_calibration_alpha",
    "summarize_steering_rows",
]
