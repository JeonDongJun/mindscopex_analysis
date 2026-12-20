from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from experiments.jobs import free_generation_layer_patching as job
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import QwenTextResponse


class FreeGenerationPatchJobTests(unittest.TestCase):
    def test_mocked_generation_run_including_identity_controls(self):
        model = nn.Module()
        model.layers = nn.ModuleList([nn.Identity()])
        pair = tuple(LureCase(
            case_id=condition, family="fixture", prompt=condition,
            correct_answer="3", lure_answer="2", pair_id="p", condition=condition,
        ) for condition in ("trap", "clean"))
        config = {
            "run": {"name": "fixture"},
            "model": {"id": "fake", "layers": [0], "dtype": "float32",
                      "block_path_template": "layers.{layer}"},
            "generation": {"seeds": [92, 100], "system_prompt": "numeric",
                           "max_new_tokens": 8},
        }

        def generate(_model, _tokenizer, case, **kwargs):
            hidden = torch.zeros(1, 3, 4)
            hidden[0, -1, 0] = 1. if case.condition == "clean" else -1.
            output = model.layers[0](hidden)
            answer = "3" if float(output[0, -1, 0]) > 0 else "2"
            # Simulate a cache decode step: it must not be patched a second time.
            decode = torch.zeros(1, 1, 4)
            assert model.layers[0](decode) is decode
            return QwenTextResponse(
                model_id="fake", case_id=case.case_id, family=case.family,
                enable_thinking=False, prompt=case.prompt, correct_answer="3", lure_answer="2",
                raw_text=answer, thinking="", answer=answer,
                answer_label="correct" if answer == "3" else "lure",
                input_tokens=3, output_tokens=1, elapsed_seconds=.1,
                seed=kwargs["seed"], hit_max_tokens=False, reasoning_tokens=0,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(job, "load_toml", return_value=config),
            mock.patch.object(job, "load_pairs", return_value=[pair]),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "prepare_qwen_inputs", return_value={
                "input_ids": torch.tensor([[1, 2, 3]])}),
            mock.patch.object(job, "generate_qwen_text_response", side_effect=generate),
        ):
            run_dir = job.run(Path("unused"), Path(tmp))
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["n_baselines"], 4)
            self.assertEqual(summary["n_interventions"], 12)
            self.assertEqual(summary["identity_mismatches"], 0)
            trap_swap = next(r for r in summary["groups"]
                             if r["condition"] == "trap" and r["arm"] == "swap")
            self.assertEqual(trap_swap["lure_to_correct"], 2)
            self.assertEqual(trap_swap["protocol_errors"], 0)
        self.assertFalse(model.layers[0]._forward_hooks)

    def test_real_configs_load_two_distinct_semantic_pairs(self):
        root = Path(__file__).resolve().parents[1]
        for size in ("9b", "27b"):
            config = job.load_toml(root / "experiments/configs" /
                                   f"free_state_patch_{size}_20261004.toml")
            pairs = job.load_pairs(config)
            self.assertEqual(len(pairs), 2)
            self.assertEqual({a.family for a, b in pairs}, {"race", "dead"})


if __name__ == "__main__":
    unittest.main()
