"""Behavior-trend screening stays exploratory and checks paired seeds."""

from pathlib import Path
from runpy import run_path

from mindscopex_analysis import load_lure_dataset

ANALYZER = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "analyze_behavior_trends_20261004.py")
)
_paired_success = ANALYZER["_paired_success"]
_tier = ANALYZER["_tier"]


def _counts(*, correct: int, lure: int, format_bad: int = 0) -> dict[str, int]:
    return {
        "correct": correct,
        "lure": lure,
        "other": 8 - correct - lure,
        "format_bad": format_bad,
        "reasoning": 0,
        "capped": 0,
    }


def test_tier_distinguishes_pair_signal_from_lure_only() -> None:
    assert _tier(_counts(correct=0, lure=7), _counts(correct=7, lure=1)) == (
        "strong_development"
    )
    assert _tier(_counts(correct=2, lure=5), _counts(correct=1, lure=6)) == (
        "lure_only"
    )
    assert _tier(_counts(correct=3, lure=5), _counts(correct=5, lure=0)) == (
        "directional_development"
    )


def test_paired_success_requires_both_conditions_on_same_seed() -> None:
    trap = [
        {"seed": 1, "answer_label": "lure"},
        {"seed": 2, "answer_label": "lure"},
    ]
    clean = [
        {"seed": 1, "answer_label": "correct"},
        {"seed": 2, "answer_label": "lure"},
    ]
    assert _paired_success(trap, clean) == 1


def test_rescue_recheck_uses_exact_same_prompts_as_prior_ab() -> None:
    old = {
        (case.pair_id.removesuffix("_ab"), case.condition): case
        for case in load_lure_dataset("trap_clean_rescue_ab_dev_v1")
        if case.condition in {"trap", "clean"}
    }
    new = {
        (case.pair_id, case.condition): case
        for case in load_lure_dataset("trap_clean_rescue_dev_v1")
    }
    assert old.keys() == new.keys()
    assert all(old[key].prompt == new[key].prompt for key in new)
