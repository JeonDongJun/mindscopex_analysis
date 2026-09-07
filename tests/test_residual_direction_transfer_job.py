from __future__ import annotations

import unittest
from pathlib import Path

from experiments.jobs import residual_direction_transfer as job
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "experiments"
    / "configs"
    / "canon_dead_cat_residual_direction_transfer_27b.toml"
)


def _row(recipient: str, sign: int, *, target_flip: bool) -> dict:
    return {
        "layer": 50,
        "recipient": recipient,
        "signed_alpha": float(sign),
        "alpha": 1.0,
        "direction_sign": sign,
        "margin_delta": -2.0 if recipient == "evaluation_trap" else 2.0,
        "target_flip": target_flip,
    }


class ResidualDirectionTransferJobTests(unittest.TestCase):
    def test_config_freezes_calibration_primary_layer_and_marks_duplicate_trap(self) -> None:
        config = load_toml(CONFIG)
        _, source_trap, _ = job._load_pair(config, "source_dataset")
        _, evaluation_trap, _ = job._load_pair(config, "evaluation_dataset")

        self.assertEqual(job._layers(config), (47, 49, 50, 51, 55))
        self.assertEqual(job._alphas(config), (0.25, 0.5, 0.75, 1.0))
        self.assertEqual(source_trap.prompt, evaluation_trap.prompt)
        self.assertEqual(config["intervention"]["primary_layer"], 50)

    def test_summary_does_not_call_an_identical_trap_arm_transfer_evidence(self) -> None:
        zero_rows = [
            {
                "layer": 50,
                "recipient": "evaluation_trap",
                "alpha": 0.0,
                "direction_sign": 0,
                "margin_delta": 0.0,
            },
            {
                "layer": 50,
                "recipient": "evaluation_clean",
                "alpha": 0.0,
                "direction_sign": 0,
                "margin_delta": 0.0,
            },
        ]
        result = {
            "source_trap_equals_evaluation_trap": True,
            "source_trap": {"baseline": {"preferred_answer": "lure"}},
            "source_clean": {"baseline": {"preferred_answer": "correct"}},
            "evaluation_trap": {"baseline": {"preferred_answer": "lure"}},
            "evaluation_clean": {"baseline": {"preferred_answer": "correct"}},
            "rows": [
                *zero_rows,
                _row("evaluation_trap", 1, target_flip=True),
                _row("evaluation_clean", -1, target_flip=True),
            ],
            "layer_diagnostics": [],
        }

        summary = job._summary(
            result,
            source_dataset="source",
            evaluation_dataset="evaluation",
            model_id="model",
            primary_layer=50,
            primary_alpha=1.0,
        )

        self.assertTrue(summary["primary_bidirectional_target_flip"])
        self.assertFalse(summary["primary_trap_arm_is_transfer"])
        self.assertTrue(summary["primary_clean_wording_arm_target_flip"])
        self.assertFalse(summary["primary_bidirectional_result_is_transfer_evidence"])


if __name__ == "__main__":
    unittest.main()
