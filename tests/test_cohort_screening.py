from __future__ import annotations

import unittest

from mindscopex_analysis.cohort_screening import render_markdown, screen_reasoning_cohorts

MODEL = "Qwen/Qwen3.5-27B"


def case(pair_id: str, condition: str, family: str = "family") -> dict:
    return {
        "case_id": f"{pair_id}__{condition}",
        "pair_id": pair_id,
        "condition": condition,
        "family": family,
    }


def pair(pair_id: str, condition: str, off: str, on: str) -> dict:
    return {
        "model": MODEL,
        "case_id": f"{pair_id}__{condition}",
        "pair_id": pair_id,
        "condition": condition,
        "off_label": off,
        "on_label": on,
        "on_thinking_completed": True,
        "on_hit_max_tokens": False,
    }


class CohortScreeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = {
            "dataset_id": "synthetic",
            "cases": [
                case("switch", "backgrounded", "switch_family"),
                case("switch", "focused", "switch_family"),
                case("persistent", "backgrounded", "hard_family"),
                case("clean", "backgrounded", "clean_family"),
                case("discordant", "backgrounded", "boundary_family"),
                case("switch", "original", "switch_family"),
            ],
        }
        self.reasoning = {
            "paired_off_to_on": {
                "pairs": [
                    pair("switch", "backgrounded", "lure", "correct"),
                    pair("switch", "focused", "correct", "correct"),
                    pair("persistent", "backgrounded", "lure", "lure"),
                    pair("clean", "backgrounded", "correct", "correct"),
                    pair("discordant", "backgrounded", "lure", "correct"),
                    pair("switch", "original", "correct", "correct"),
                ]
            }
        }
        self.margins = {
            "margins": {
                "27b": {
                    "per_seed": {
                        "switch": {
                            "backgrounded": 1.5,
                            "focused": -1.0,
                            "original": -3.0,
                        },
                        "persistent": {"backgrounded": 2.0},
                        "clean": {"backgrounded": -2.0},
                        "discordant": {"backgrounded": -1.0},
                    }
                }
            }
        }

    def test_classifies_outcomes_and_finds_strict_switch(self) -> None:
        report = screen_reasoning_cohorts(self.dataset, self.reasoning, self.margins)

        self.assertEqual(report["summary"]["cohorts"]["rescue"]["surfaces"], 1)
        self.assertEqual(report["summary"]["cohorts"]["persistent"]["surfaces"], 1)
        self.assertEqual(report["summary"]["cohorts"]["clean"]["surfaces"], 2)
        self.assertEqual(report["summary"]["cohorts"]["boundary"]["surfaces"], 1)
        self.assertEqual(report["summary"]["stable_original_controls"]["surfaces"], 1)
        self.assertEqual(report["summary"]["behavior_surface_switches"], 1)
        self.assertEqual(report["summary"]["strict_surface_switches"], 1)
        self.assertEqual(report["summary"]["strict_reasoning_switches"], 1)
        self.assertEqual(report["strict_surface_switches"][0]["pair_id"], "switch")
        self.assertFalse(report["readiness"]["causal_localization"]["ready"])
        self.assertFalse(report["readiness"]["sae_feature_search"]["ready"])

        boundary = report["cohorts"]["boundary"][0]
        self.assertIn("off_lure_but_margin_not_positive", boundary["boundary_reasons"])

    def test_aggregates_repeated_trials_with_two_thirds_gate(self) -> None:
        self.reasoning["paired_off_to_on"]["pairs"].extend(
            [
                pair("switch", "backgrounded", "lure", "correct"),
                pair("switch", "backgrounded", "correct", "lure"),
            ]
        )

        report = screen_reasoning_cohorts(
            self.dataset,
            self.reasoning,
            self.margins,
            min_trials=3,
        )

        rescue = report["cohorts"]["rescue"][0]
        self.assertEqual(rescue["case_id"], "switch__backgrounded")
        self.assertEqual(rescue["n_trials"], 3)
        self.assertAlmostEqual(rescue["off_lure_fraction"], 2 / 3)
        self.assertAlmostEqual(rescue["on_correct_fraction"], 2 / 3)

    def test_missing_margin_is_boundary(self) -> None:
        del self.margins["margins"]["27b"]["per_seed"]["persistent"]

        report = screen_reasoning_cohorts(self.dataset, self.reasoning, self.margins)

        row = next(
            item
            for item in report["cohorts"]["boundary"]
            if item["case_id"] == "persistent__backgrounded"
        )
        self.assertEqual(row["boundary_reasons"], ["missing_margin"])

    def test_requires_explicit_model_when_multiple_are_present(self) -> None:
        extra = dict(self.reasoning["paired_off_to_on"]["pairs"][0])
        extra["model"] = "another-model"
        self.reasoning["paired_off_to_on"]["pairs"].append(extra)

        with self.assertRaisesRegex(ValueError, "--model is required"):
            screen_reasoning_cohorts(self.dataset, self.reasoning, self.margins)

    def test_markdown_contains_gate_and_switch(self) -> None:
        report = screen_reasoning_cohorts(self.dataset, self.reasoning, self.margins)
        rendered = render_markdown(report)

        self.assertIn("행동 기준 CRT 코호트", rendered)
        self.assertIn("원인 위치 탐색: **보류**", rendered)
        self.assertIn("`switch`", rendered)


if __name__ == "__main__":
    unittest.main()
