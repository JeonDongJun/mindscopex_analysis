from __future__ import annotations

import unittest
from pathlib import Path

from experiments.jobs import semantic_token_patching as job
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = (
    ROOT
    / "experiments"
    / "configs"
    / "canon_dead_cat_semantic_token_patch_27b.toml"
)
CONFIRMATION = (
    ROOT
    / "experiments"
    / "configs"
    / "canon_dead_cat_semantic_token_patch_confirmation_27b.toml"
)


class SemanticTokenPatchingConfigTests(unittest.TestCase):
    def test_calibration_preregisters_semantic_and_control_targets(self) -> None:
        config = load_toml(CALIBRATION)
        targets = job._targets(config)
        components = job._components(config)

        self.assertEqual(
            [target.name for target in targets],
            ["died", "morning", "probability", "cat_prefix", "last_prompt"],
        )
        self.assertEqual(targets[0].role, "semantic_primary")
        self.assertEqual(targets[-1].special, "last_prompt")
        self.assertEqual(
            components["block"].layers,
            (15, 31, 39, 43, 47, 50, 55, 63),
        )
        self.assertEqual(components["attention"].layers, (43, 47))
        self.assertTrue(components["attention"].path_template.endswith(".self_attn"))
        self.assertTrue(components["mlp"].path_template.endswith(".mlp"))

    def test_confirmation_changes_only_run_and_sealed_dataset_selection(self) -> None:
        calibration = load_toml(CALIBRATION)
        confirmation = load_toml(CONFIRMATION)

        self.assertEqual(calibration["patch"], confirmation["patch"])
        self.assertEqual(calibration["targets"], confirmation["targets"])
        self.assertNotEqual(calibration["run"]["name"], confirmation["run"]["name"])
        self.assertNotEqual(calibration["dataset"]["id"], confirmation["dataset"]["id"])

    def test_invalid_target_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            job._targets(
                {
                    "targets": [
                        {
                            "name": "bad",
                            "text": "died",
                            "special": "last_prompt",
                        }
                    ]
                }
            )


class SemanticTokenPatchingSummaryTests(unittest.TestCase):
    def test_summary_chooses_best_two_direction_site(self) -> None:
        result = {
            "trap_case_id": "trap",
            "clean_case_id": "clean",
            "trap_baseline": {"choice_margin": 2.0, "preferred_answer": "lure"},
            "clean_baseline": {"choice_margin": -1.0, "preferred_answer": "correct"},
            "rows": [
                {
                    "component": "block",
                    "target": "died",
                    "layer": 43,
                    "clean_to_trap_delta": -0.2,
                    "trap_to_clean_delta": 0.3,
                    "expected_bidirectional_strength": 0.2,
                    "clean_to_trap_flip": False,
                    "trap_to_clean_flip": False,
                },
                {
                    "component": "block",
                    "target": "died",
                    "layer": 47,
                    "clean_to_trap_delta": -0.8,
                    "trap_to_clean_delta": 0.6,
                    "expected_bidirectional_strength": 0.6,
                    "clean_to_trap_flip": True,
                    "trap_to_clean_flip": True,
                },
            ],
        }

        summary = job._summary(result, dataset_id="dataset", model_id="model")
        site = summary["site_summaries"]["block:died"]
        self.assertEqual(site["best_layer"], 47)
        self.assertEqual(site["best_bidirectional_strength"], 0.6)
        self.assertEqual(site["bidirectional_flip_layers"], [47])
        self.assertTrue(summary["behavior_pair_valid"])


if __name__ == "__main__":
    unittest.main()
