from __future__ import annotations

import unittest
from pathlib import Path

from experiments.jobs import residual_direction_token_controls as job
from experiments.runners.config import load_toml
from mindscopex_analysis.choice_scoring import ConstrainedChoiceMargin

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "experiments"
    / "configs"
    / "canon_dead_cat_direction_token_controls_27b.toml"
)


def _score(correct: str, lure: str, correct_logit: float, lure_logit: float):
    return ConstrainedChoiceMargin(
        case_id="case",
        correct_answer=correct,
        lure_answer=lure,
        input_tokens=2,
        common_prefix_ids=(),
        correct_branch_token_id=4,
        lure_branch_token_id=5,
        correct_branch_logit=correct_logit,
        lure_branch_logit=lure_logit,
    )


class ResidualDirectionTokenControlTests(unittest.TestCase):
    def test_config_has_balanced_unambiguous_answer_mappings(self) -> None:
        config = load_toml(CONFIG)
        cases = job._control_cases(config)

        self.assertEqual(len(cases), 10)
        self.assertEqual(sum(case.correct_answer.strip() == "0" for case in cases), 5)
        self.assertEqual(sum(case.correct_answer.strip() == "50" for case in cases), 5)
        self.assertEqual(job._layers(config), (50,))
        self.assertEqual(job._alphas(config), (0.5, 1.0))
        self.assertTrue(
            all("do not include units or a percent sign" in case.prompt for case in cases)
        )

    def test_zero_advantage_has_the_same_orientation_for_both_answer_orders(self) -> None:
        zero_correct = _score("0", "50", 3.0, 1.0)
        fifty_correct = _score("50", "0", 1.0, 3.0)

        self.assertEqual(job._zero_minus_fifty(zero_correct), 2.0)
        self.assertEqual(job._zero_minus_fifty(fifty_correct), 2.0)

    def test_invalid_control_mapping_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly 0 and 50"):
            job._control_cases(
                {
                    "controls": [
                        {
                            "case_id": "bad",
                            "question": "Question",
                            "correct_answer": "0",
                            "lure_answer": "51",
                        }
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
