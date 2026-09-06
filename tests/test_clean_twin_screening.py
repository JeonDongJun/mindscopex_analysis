from __future__ import annotations

import unittest

from mindscopex_analysis.clean_twin_screening import (
    render_markdown,
    screen_clean_twin_candidates,
)


def _dataset(*roles: str) -> dict:
    cases = []
    for index, role in enumerate(roles, start=1):
        pair_id = f"pair_{index}"
        common = {
            "pair_id": pair_id,
            "semantic_id": f"semantic_{index}",
            "family": f"family_{index}",
            "correct_answer": "1",
            "lure_answer": "2",
            "analysis_role": role,
        }
        cases.extend(
            [
                {
                    **common,
                    "case_id": f"{pair_id}__trap",
                    "condition": "trap",
                    "question": "trap",
                },
                {
                    **common,
                    "case_id": f"{pair_id}__clean_twin",
                    "condition": "clean_twin",
                    "question": "clean",
                },
            ]
        )
    return {"dataset_id": "fixture", "cases": cases}


def _margin(pair: int, trap_total: float, clean_total: float, trap_mean: float, clean_mean: float):
    return [
        {
            "case_id": f"pair_{pair}__trap",
            "family": f"family_{pair}",
            "baseline_margin": trap_total,
            "baseline_mean_margin": trap_mean,
        },
        {
            "case_id": f"pair_{pair}__clean_twin",
            "family": f"family_{pair}",
            "baseline_margin": clean_total,
            "baseline_mean_margin": clean_mean,
        },
    ]


def _response(
    case_id: str,
    label: str,
    *,
    thinking: bool = False,
    input_tokens: int = 100,
    seed: int = 42,
    hit_max_tokens: bool = False,
    thinking_completed: bool | None = None,
) -> dict:
    return {
        "model_id": "model",
        "case_id": case_id,
        "enable_thinking": thinking,
        "mode": "thinking" if thinking else "non_thinking",
        "evaluation_label": label,
        "input_tokens": input_tokens,
        "seed": seed,
        "hit_max_tokens": hit_max_tokens,
        "thinking_completed": thinking_completed,
        "reasoning_tokens": 32 if thinking else 0,
        "thinking_protocol_ok": True,
        "final_answer_format_ok": True,
    }


class CleanTwinScreeningTests(unittest.TestCase):
    def test_total_and_mean_gates_are_distinct_from_dataset_roles(self) -> None:
        margins = [
            *_margin(1, 0.6, -0.7, 0.1, -0.2),
            *_margin(2, 0.8, -0.9, -0.1, -0.2),
        ]

        result = screen_clean_twin_candidates(_dataset("primary", "sensitivity"), margins)

        self.assertEqual(result["summary"]["total_margin_pass"], 2)
        self.assertEqual(result["summary"]["mean_margin_pass"], 1)
        self.assertEqual(result["selected_pair_ids"], ["pair_1"])
        self.assertEqual(result["selected_primary_pair_ids"], ["pair_1"])
        self.assertEqual(result["selected_sensitivity_pair_ids"], [])
        self.assertEqual(result["summary"]["by_analysis_role"]["primary"]["pairs"], 1)
        self.assertEqual(result["summary"]["by_analysis_role"]["sensitivity"]["pairs"], 1)
        self.assertEqual(result["reasoning_selected_pair_ids"], [])

    def test_direct_behavior_and_comparable_tokens_complete_the_screen(self) -> None:
        responses = [
            _response("pair_1__trap", "lure", input_tokens=100),
            _response("pair_1__clean_twin", "correct", input_tokens=103),
        ]

        result = screen_clean_twin_candidates(
            _dataset("primary"),
            _margin(1, 0.6, -0.7, 0.1, -0.2),
            responses,
        )

        pair = result["pairs"][0]
        self.assertTrue(pair["behavior"]["pass"])
        self.assertTrue(pair["token_length"]["pass"])
        self.assertTrue(pair["selected"])
        self.assertEqual(result["model_id"], "model")

    def test_wrong_clean_behavior_or_large_token_gap_rejects_a_pair(self) -> None:
        wrong_behavior = [
            _response("pair_1__trap", "lure", input_tokens=100),
            _response("pair_1__clean_twin", "lure", input_tokens=103),
        ]
        large_gap = [
            _response("pair_1__trap", "lure", input_tokens=100),
            _response("pair_1__clean_twin", "correct", input_tokens=110),
        ]
        margins = _margin(1, 0.6, -0.7, 0.1, -0.2)

        behavior_result = screen_clean_twin_candidates(_dataset("primary"), margins, wrong_behavior)
        token_result = screen_clean_twin_candidates(_dataset("primary"), margins, large_gap)

        self.assertFalse(behavior_result["pairs"][0]["behavior"]["pass"])
        self.assertFalse(behavior_result["pairs"][0]["selected"])
        self.assertFalse(token_result["pairs"][0]["token_length"]["pass"])
        self.assertFalse(token_result["pairs"][0]["selected"])

    def test_supplied_but_incomplete_behavior_rows_fail_closed(self) -> None:
        result = screen_clean_twin_candidates(
            _dataset("primary"),
            _margin(1, 0.6, -0.7, 0.1, -0.2),
            [_response("pair_1__trap", "lure")],
        )

        self.assertTrue(result["pairs"][0]["behavior"]["required"])
        self.assertFalse(result["pairs"][0]["behavior"]["observed"])
        self.assertFalse(result["pairs"][0]["selected"])
        self.assertIn("NOT RUN", render_markdown(result))

    def test_thinking_recovery_is_separate_and_reports_cap_quality(self) -> None:
        direct = [
            _response("pair_1__trap", "lure", input_tokens=100),
            _response("pair_1__clean_twin", "correct", input_tokens=102),
        ]
        thinking = [
            _response(
                "pair_1__trap",
                "correct",
                thinking=True,
                seed=42,
                thinking_completed=True,
            ),
            _response(
                "pair_1__trap",
                "correct",
                thinking=True,
                seed=43,
                hit_max_tokens=True,
                thinking_completed=False,
            ),
            _response(
                "pair_1__trap",
                "lure",
                thinking=True,
                seed=44,
                thinking_completed=True,
            ),
        ]

        result = screen_clean_twin_candidates(
            _dataset("primary"),
            _margin(1, 0.6, -0.7, 0.1, -0.2),
            direct,
            thinking,
        )

        pair = result["pairs"][0]
        self.assertTrue(pair["selected"])
        self.assertTrue(pair["thinking"]["pass"])
        self.assertTrue(pair["reasoning_selected"])
        self.assertEqual(pair["thinking"]["quality"]["hit_max_tokens"], 1)
        self.assertEqual(pair["thinking"]["quality"]["incomplete"], 1)

    def test_multiple_models_require_an_explicit_choice(self) -> None:
        rows = [
            _response("pair_1__trap", "lure"),
            _response("pair_1__clean_twin", "correct"),
        ]
        rows[1]["model_id"] = "other-model"

        with self.assertRaisesRegex(ValueError, "multiple model_id"):
            screen_clean_twin_candidates(
                _dataset("primary"), _margin(1, 0.6, -0.7, 0.1, -0.2), rows
            )

    def test_duplicate_seed_rows_are_rejected(self) -> None:
        trap = _response("pair_1__trap", "lure")
        rows = [
            trap,
            dict(trap),
            _response("pair_1__clean_twin", "correct"),
        ]

        with self.assertRaisesRegex(ValueError, "duplicate response"):
            screen_clean_twin_candidates(
                _dataset("primary"), _margin(1, 0.6, -0.7, 0.1, -0.2), rows
            )

    def test_invalid_analysis_role_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "analysis_role"):
            screen_clean_twin_candidates(_dataset("exploratory"), _margin(1, 0.6, -0.7, 0.1, -0.2))

    def test_markdown_reports_role_counts_and_selected_ids(self) -> None:
        result = screen_clean_twin_candidates(_dataset("primary"), _margin(1, 0.6, -0.7, 0.1, -0.2))

        report = render_markdown(result)

        self.assertIn("By role: primary 1/1", report)
        self.assertIn("`pair_1`", report)
        self.assertIn("| Pair | Role |", report)


if __name__ == "__main__":
    unittest.main()
