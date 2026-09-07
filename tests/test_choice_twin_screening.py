from __future__ import annotations

import unittest

from mindscopex_analysis.choice_twin_screening import (
    render_choice_twin_markdown,
    screen_choice_twins,
)


def _dataset() -> dict[str, object]:
    common = {
        "pair_id": "pair_a",
        "semantic_id": "semantic_a",
        "family": "family_a",
        "genre": "numeric_puzzle",
        "analysis_role": "primary",
    }
    return {
        "dataset_id": "example",
        "cases": [
            {**common, "case_id": "a_trap", "condition": "trap"},
            {**common, "case_id": "a_clean", "condition": "clean"},
        ],
    }


def _margins(
    trap_margin: float = 1.0,
    clean_margin: float = -1.0,
    trap_tokens: int = 100,
    clean_tokens: int = 101,
) -> list[dict[str, object]]:
    return [
        {
            "case_id": "a_trap",
            "choice_margin": trap_margin,
            "input_tokens": trap_tokens,
        },
        {
            "case_id": "a_clean",
            "choice_margin": clean_margin,
            "input_tokens": clean_tokens,
        },
    ]


class ScreenTests(unittest.TestCase):
    def test_selects_pair_that_passes_both_frozen_gates(self) -> None:
        report = screen_choice_twins(_dataset(), _margins())
        self.assertEqual(report["n_selected"], 1)
        self.assertEqual(report["n_primary_selected"], 1)
        self.assertEqual(report["selected_case_ids"], ["a_trap", "a_clean"])

    def test_margin_failure_has_specific_reason(self) -> None:
        report = screen_choice_twins(_dataset(), _margins(trap_margin=0.49))
        pair = report["pairs"][0]
        self.assertFalse(pair["selected"])
        self.assertIn("trap_margin_below_gate", pair["reasons"])

    def test_clean_must_prefer_correct(self) -> None:
        report = screen_choice_twins(_dataset(), _margins(clean_margin=-0.49))
        pair = report["pairs"][0]
        self.assertFalse(pair["selected"])
        self.assertIn("clean_margin_above_gate", pair["reasons"])

    def test_token_delta_and_ratio_are_both_required(self) -> None:
        report = screen_choice_twins(
            _dataset(),
            _margins(trap_tokens=90, clean_tokens=100),
            max_token_delta=20,
        )
        pair = report["pairs"][0]
        self.assertTrue(pair["token_gate"])

        report = screen_choice_twins(
            _dataset(),
            _margins(trap_tokens=89, clean_tokens=100),
            max_token_delta=20,
        )
        pair = report["pairs"][0]
        self.assertFalse(pair["token_gate"])
        self.assertIn("input_token_comparability_failed", pair["reasons"])

    def test_missing_margin_does_not_select(self) -> None:
        report = screen_choice_twins(_dataset(), _margins()[:1])
        pair = report["pairs"][0]
        self.assertFalse(pair["selected"])
        self.assertIn("missing_clean_margin", pair["reasons"])

    def test_rejects_duplicate_margin_rows(self) -> None:
        rows = _margins()
        with self.assertRaisesRegex(ValueError, "duplicate choice-margin row"):
            screen_choice_twins(_dataset(), rows + [rows[0]])

    def test_markdown_contains_outcome(self) -> None:
        report = screen_choice_twins(_dataset(), _margins())
        markdown = render_choice_twin_markdown(report)
        self.assertIn("selected: **1/1**", markdown)
        self.assertIn("semantic_a", markdown)


if __name__ == "__main__":
    unittest.main()
