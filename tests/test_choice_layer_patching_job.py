from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.jobs import choice_layer_patching as job
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "configs" / "canon_dead_cat_choice_layer_patch_27b.toml"


def _patch_result() -> dict:
    return {
        "trap_case_id": "clean_twin_calibration_dead_cat_appos__trap",
        "clean_case_id": "clean_twin_calibration_dead_cat_appos__clean_twin",
        "trap_input_tokens": 100,
        "clean_input_tokens": 101,
        "trap_common_prefix_tokens": 0,
        "clean_common_prefix_tokens": 0,
        "trap_patch_token_index": 99,
        "clean_patch_token_index": 100,
        "trap_baseline": {"choice_margin": 1.96, "preferred_answer": "lure"},
        "clean_baseline": {"choice_margin": -4.64, "preferred_answer": "correct"},
        "layers": [
            {
                "layer": 7,
                "trap_baseline_margin": 1.96,
                "clean_baseline_margin": -4.64,
                "clean_to_trap_margin": -0.5,
                "trap_to_clean_margin": 0.4,
                "clean_to_trap_delta": -2.46,
                "trap_to_clean_delta": 5.04,
                "clean_to_trap_preferred": "correct",
                "trap_to_clean_preferred": "lure",
                "clean_to_trap_flip": True,
                "trap_to_clean_flip": True,
                "residual_cosine": 0.9,
                "residual_l2_distance": 2.0,
            },
            {
                "layer": 15,
                "trap_baseline_margin": 1.96,
                "clean_baseline_margin": -4.64,
                "clean_to_trap_margin": 1.0,
                "trap_to_clean_margin": -3.0,
                "clean_to_trap_delta": -0.96,
                "trap_to_clean_delta": 1.64,
                "clean_to_trap_preferred": "lure",
                "trap_to_clean_preferred": "correct",
                "clean_to_trap_flip": False,
                "trap_to_clean_flip": False,
                "residual_cosine": 0.95,
                "residual_l2_distance": 1.0,
            },
        ],
    }


class ChoiceLayerPatchingConfigTests(unittest.TestCase):
    def test_dead_cat_config_selects_the_validated_pair_and_coarse_layers(self) -> None:
        config = load_toml(CONFIG)

        dataset_id, trap_case, clean_case = job._load_pair(config)

        self.assertEqual(dataset_id, "canonical_clean_twins_calibration_v1")
        self.assertEqual(trap_case.condition, "trap")
        self.assertEqual(clean_case.condition, "clean_twin")
        self.assertEqual(trap_case.correct_answer, clean_case.correct_answer)
        self.assertEqual(trap_case.lure_answer, clean_case.lure_answer)
        self.assertEqual(job._layers(config), (7, 15, 23, 31, 39, 47, 55, 63))

    def test_pair_selection_rejects_unknown_pairs_and_duplicate_conditions(self) -> None:
        with self.assertRaisesRegex(ValueError, "has no pair_id"):
            job._load_pair(
                {
                    "dataset": {
                        "id": "canonical_clean_twins_calibration_v1",
                        "pair_id": "missing",
                    }
                }
            )
        with self.assertRaisesRegex(ValueError, "must differ"):
            job._load_pair(
                {
                    "dataset": {
                        "id": "canonical_clean_twins_calibration_v1",
                        "pair_id": "clean_twin_calibration_dead_cat_appos",
                        "trap_condition": "trap",
                        "clean_condition": "trap",
                    }
                }
            )

    def test_layers_reject_invalid_or_duplicate_indices(self) -> None:
        for raw, message in (([], "non-empty"), ([0, -1], "non-negative"), ([1, 1], "duplicates")):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, message):
                    job._layers({"model": {"layers": raw}})
        with self.assertRaisesRegex(TypeError, "only integers"):
            job._layers({"model": {"layers": [0, "1"]}})


class ChoiceLayerPatchingRunTests(unittest.TestCase):
    def test_mocked_run_writes_auditable_json_csv_and_summary(self) -> None:
        model = mock.Mock()
        tokenizer = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(
                    job,
                    "load_qwen_text_generation_model",
                    return_value=(model, tokenizer),
                ),
                mock.patch.object(
                    job,
                    "use_fp32_output_head",
                    return_value={"applied": False, "reason": "test"},
                ),
                mock.patch.object(
                    job,
                    "bidirectional_choice_layer_patch",
                    return_value=_patch_result(),
                ) as patch,
                mock.patch.object(job, "clear_device_cache"),
            ):
                run_dir = job.run(CONFIG, root)

            patch.assert_called_once()
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            csv_text = (run_dir / "layer_patches.csv").read_text(encoding="utf-8")
            rows = list(csv.DictReader(csv_text.splitlines()))

        self.assertEqual(summary["bidirectional_flip_layers"], [7])
        self.assertEqual(summary["layers_probed"], [7, 15])
        self.assertTrue(summary["behavior_pair_valid"])
        self.assertEqual(summary["trap_common_prefix_tokens"], 0)
        model.eval.assert_called_once_with()
        self.assertEqual(
            manifest["patch_protocol"],
            "post_block_full_residual_last_prompt_token_bidirectional",
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["trap_case_id"], _patch_result()["trap_case_id"])
        self.assertEqual(set(rows[0]), set(job.PATCH_COLUMNS))


if __name__ == "__main__":
    unittest.main()
