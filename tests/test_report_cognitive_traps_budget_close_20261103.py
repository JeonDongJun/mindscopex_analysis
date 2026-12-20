"""Integrity checks reject invented final success and injected-token accounting."""

from __future__ import annotations

import copy

import pytest

from experiments.jobs.cognitive_traps_budget_close_20261103 import budget_close_generate
from scripts import report_cognitive_traps_budget_close_20261103 as report


def row():
    calls = iter([[1, 2, 3], [65, 0]])
    result = budget_close_generate(
        [100], reasoning_budget=3, final_budget=2, close_ids=[7],
        insertion_ids=[5, 7, 6], eos_ids=[0], generate=lambda *_: next(calls)
    )
    return result | {
        "generation_policy": report.POLICY_ID, "enable_thinking": True, "status": "ok",
        "prompt": {"input_ids": [100]}, "reasoning_budget": 3, "final_budget": 2,
        "generation_stop_ids": [0], "close_marker_ids": [7], "outcome": "correct",
        "answer": "A", "correct_answer": "A", "lure_answer": "B",
        "score_text": "B\n</think>\n\nA",
    }


def test_valid_forced_final_passes_independent_provenance_and_final_parser():
    report.verify(row())


@pytest.mark.parametrize("change", [
    {"answer": "B"}, {"score_text": "A"}, {"outcome": "lure"},
    {"model_generated_tokens": 8}, {"model_generated_ids": [1, 2, 3, 5, 7, 6, 65, 0]},
    {"close_origin": "natural"}, {"phase2_prompt_ids_sha256": "changed"},
    {"continuation_ids_sha256": "changed"}, {"reasoning_budget": 4},
    {"final_budget_exhausted": True},
])
def test_tampered_success_or_provenance_rejected(change):
    with pytest.raises(ValueError):
        report.verify(copy.deepcopy(row()) | change)


def test_final_cap_keeps_truncation_even_if_visible_letter_is_gold():
    assert report.regrade("reason</think>A", "A", "B", True) == ("truncated", "A")
    assert report.regrade("reason</think>A", "A", "B", False) == ("correct", "A")


def test_open_or_malformed_think_cannot_supply_final_answer():
    assert report.regrade("A", "A", "B", False) == ("format_error", None)
    assert report.regrade("<think>A</think>A", "A", "B", False) == ("format_error", None)
