from __future__ import annotations

import pytest
import torch

from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.choice_scoring import ConstrainedChoiceSpec
from mindscopex_analysis.j_lens_analysis import (
    branch_margin,
    compare_j_lens_to_logit_lens,
    stratified_j_lens_split,
    summarize_j_lens_rows,
    token_rank,
)


def _case(family: str, index: int) -> LureCase:
    return LureCase(
        case_id=f"{family}_{index}",
        family=family,
        prompt="Question\nAnswer:",
        correct_answer=" 1",
        lure_answer=" 2",
        control_prompt="Control\nAnswer:",
    )


def test_stratified_j_lens_split_is_balanced_disjoint_and_deterministic() -> None:
    cases = [_case(family, index) for family in ("a", "b", "c") for index in range(6)]

    first = stratified_j_lens_split(cases, fit_per_family=2, eval_per_family=3, seed=42)
    second = stratified_j_lens_split(cases, fit_per_family=2, eval_per_family=3, seed=42)

    assert [case.case_id for case in first.fit] == [case.case_id for case in second.fit]
    assert {case.case_id for case in first.fit}.isdisjoint(
        case.case_id for case in first.evaluate
    )
    assert len(first.fit) == 6
    assert len(first.evaluate) == 9


def test_stratified_j_lens_split_rejects_too_small_family() -> None:
    with pytest.raises(ValueError, match="need 3"):
        stratified_j_lens_split(
            [_case("a", 0), _case("a", 1)],
            fit_per_family=1,
            eval_per_family=2,
            seed=0,
        )


def test_branch_margin_and_rank_use_first_branch_options() -> None:
    spec = ConstrainedChoiceSpec(
        correct_answer="1",
        lure_answer="2",
        common_prefix_ids=(),
        correct_options=(1, 2),
        lure_options=(3,),
    )
    logits = torch.tensor([0.0, 1.0, 4.0, 5.5, -1.0])

    score = branch_margin(logits, spec)

    assert score["correct_token_id"] == 2
    assert score["margin"] == pytest.approx(1.5)
    assert token_rank(logits, 2) == 2


def test_summarize_j_lens_rows_keeps_logit_lens_control() -> None:
    rows = [
        {
            "condition": "hostile",
            "layer": 5,
            "position": -1,
            "j_margin": value,
            "logit_lens_margin": value / 2,
            "final_choice_margin": 1.0,
            "hostile_choice_margin": 1.0,
        }
        for value in (1.0, -0.5)
    ]

    summary = summarize_j_lens_rows(rows)

    assert summary == [
        {
            "condition": "hostile",
            "layer": 5,
            "position": -1,
            "n": 2,
            "n_hostile_lure_positive": 2,
            "mean_j_margin": 0.25,
            "mean_logit_lens_margin": 0.125,
            "mean_final_choice_margin": 1.0,
            "j_lure_fraction": 0.5,
            "finite": True,
        }
    ]


def test_compare_j_lens_to_logit_lens_uses_hostile_rows_only() -> None:
    rows = []
    for j_value, raw_value, final_value in ((-2.0, 2.0, -1.0), (2.0, -2.0, 1.0)):
        rows.append(
            {
                "condition": "hostile",
                "layer": 5,
                "position": -1,
                "j_margin": j_value,
                "logit_lens_margin": raw_value,
                "final_choice_margin": final_value,
            }
        )
    rows.append({**rows[0], "condition": "control", "j_margin": 99.0})

    comparison = compare_j_lens_to_logit_lens(rows)

    assert comparison[0]["j_sign_accuracy"] == 1.0
    assert comparison[0]["logit_lens_sign_accuracy"] == 0.0
    assert comparison[0]["j_final_correlation"] == pytest.approx(1.0)
    assert comparison[0]["logit_lens_final_correlation"] == pytest.approx(-1.0)
