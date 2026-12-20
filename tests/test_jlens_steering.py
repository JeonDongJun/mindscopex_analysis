import pytest
import torch

from mindscopex_analysis.jlens_steering import (
    add_delta_at_positions,
    answer_contrast_gradient,
    robust_paired_direction,
    select_calibration_alpha,
    summarize_steering_rows,
)


def test_answer_contrast_gradient_transports_correct_direction() -> None:
    residual = torch.tensor([0.5, -0.25])
    jacobian = torch.tensor([[2.0, 0.0], [0.0, 3.0]])

    def unembed(x: torch.Tensor) -> torch.Tensor:
        return torch.stack((x[0], x[1]))
    gradient, info = answer_contrast_gradient(
        residual, jacobian, unembed, (0,), (1,), use_jacobian=True
    )
    plain, _ = answer_contrast_gradient(
        residual, jacobian, unembed, (0,), (1,), use_jacobian=False
    )
    assert torch.allclose(gradient, torch.tensor([2.0, -3.0]))
    assert torch.allclose(plain, torch.tensor([1.0, -1.0]))
    assert info["correct_token_id"] == 0
    assert info["lure_token_id"] == 1


def test_add_delta_at_positions_only_changes_requested_prefill_tokens() -> None:
    hidden = torch.zeros(1, 4, 2)
    patched, cache = add_delta_at_positions((hidden, "cache"), (1, 2, 9), torch.tensor([2., -1.]))
    assert cache == "cache"
    assert torch.equal(patched[0, 0], torch.zeros(2))
    assert torch.equal(patched[0, 1], torch.tensor([2., -1.]))
    assert torch.equal(patched[0, 2], torch.tensor([2., -1.]))
    assert torch.equal(patched[0, 3], torch.zeros(2))
    assert torch.equal(hidden, torch.zeros_like(hidden))


def test_robust_paired_direction_equal_weights_pairs() -> None:
    hostile = [torch.tensor([10.0, 0.0]), torch.tensor([0.0, 1.0])]
    control = [torch.zeros(2), torch.zeros(2)]

    direction, diagnostics = robust_paired_direction(hostile, control)

    assert direction / direction.norm() == pytest.approx(
        torch.tensor([2**-0.5, 2**-0.5])
    )
    assert diagnostics["median_pair_norm"] == pytest.approx(1.0)


def test_select_alpha_prefers_safe_calibration_gain() -> None:
    rows = []
    for alpha, hostile, control in (
        (0.5, [-1.0, 0.2], [1.0, 1.0]),
        (1.0, [-1.0, -0.2], [1.0, 1.0]),
        (2.0, [-1.0, -0.4], [-0.1, 1.0]),
    ):
        rows.extend(
            {
                "alpha": alpha,
                "condition": "hostile",
                "baseline_margin": baseline,
                "edited_margin": edited,
                "margin_delta": edited - baseline,
            }
            for baseline, edited in zip([-1.0, 1.0], hostile, strict=True)
        )
        rows.extend(
            {
                "alpha": alpha,
                "condition": "control",
                "baseline_margin": 1.0,
                "edited_margin": edited,
                "margin_delta": edited - 1.0,
            }
            for edited in control
        )

    selected, summaries = select_calibration_alpha(rows)

    assert selected == 1.0
    assert len(summaries) == 3


def test_summarize_steering_rows_counts_both_flip_directions() -> None:
    rows = [
        {
            "arm": "target",
            "alpha": 1.0,
            "draw": -1,
            "baseline_margin": 1.0,
            "edited_margin": -1.0,
            "margin_delta": -2.0,
        },
        {
            "arm": "target",
            "alpha": 1.0,
            "draw": -1,
            "baseline_margin": -1.0,
            "edited_margin": 0.5,
            "margin_delta": 1.5,
        },
    ]

    summary = summarize_steering_rows(rows)[0]

    assert summary["correct_fraction"] == 0.5
    assert summary["lure_to_correct"] == 1
    assert summary["correct_to_lure"] == 1
