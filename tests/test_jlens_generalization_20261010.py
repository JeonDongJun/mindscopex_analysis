"""CPU checks for the bounded native J-Lens pilot and the versioned adapter."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.jobs import jlens_generalization_20261010 as original
from experiments.jobs import targeted_multimodel_behavior_v2 as behavior


class FakeProcessor:
    pad_token_id = 2

    def __init__(self):
        self.thinking = False

    def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
        self.thinking = enable_thinking
        return {"input_ids": torch.tensor([[9, 8, 7]]), "attention_mask": torch.ones(1, 3)}

    def encode(self, text, **kwargs):
        return {"8": [0], "6": [1], "<think>": [3], "</think>": [5]}.get(text, [4])

    def decode(self, ids, **kwargs):
        return "<think>brief reasoning</think>8<|im_end|>" if self.thinking else "8<|im_end|>"


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(2, 10, dtype=torch.bfloat16)
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(24)]
        )
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.calls = []

    def get_output_embeddings(self):
        return self.lm_head

    def generate(self, input_ids, **kwargs):
        self.calls.append(dict(kwargs))
        hidden = torch.ones((1, input_ids.shape[1], 2), dtype=torch.bfloat16)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        self.lm_head(hidden[:, -1:, :])
        generated = [3, 4, 5, 0, 2] if kwargs["max_new_tokens"] > 64 else [0, 2]
        return torch.cat((input_ids, torch.tensor([generated])), dim=1)


CASE = {
    "case_id": "cpu_control",
    "primary_type": "premise",
    "prompt": "How many legs?",
    "correct_answer": "8",
    "lure_answer": "6",
}


class NativeGenerateTests(unittest.TestCase):
    def test_original_ON_defaults_regression_is_detected(self):
        with self.assertRaises(TypeError):
            original.native_generate(FakeModel(), FakeProcessor(), CASE, "cpu", thinking=True)

    def test_versioned_adapter_OFF_and_both_ON_budgets(self):
        adapter = importlib.import_module("experiments.jobs.jlens_generalization_v2_20261010")
        original_defaults = behavior.generate_case.__defaults__
        original_policy = behavior.native.policy(True)
        for thinking, budget, expected in (
            (False, 1024, 64),
            (True, 1024, 1024),
            (True, 2048, 2048),
        ):
            model = FakeModel()
            row, _ = adapter.native_generate(
                model, FakeProcessor(), CASE, "cpu", thinking=thinking, budget=budget
            )
            self.assertEqual(model.calls[0]["max_new_tokens"], expected)
            self.assertFalse(model.calls[0]["do_sample"])
            self.assertTrue(model.calls[0]["use_cache"])
            self.assertEqual(row["effective_generation_policy"]["max_new_tokens"], expected)
            self.assertTrue(row["valid_complete_answer"])
            self.assertEqual(row["answer_label"], "correct")
            self.assertEqual(row["enable_thinking"], thinking)
            self.assertEqual(row["generation_calls"], 1)
            self.assertEqual(row["first_head_logits"]["head_logits_dtype"], "torch.bfloat16")
            self.assertEqual(behavior.generate_case.__defaults__, original_defaults)
            self.assertEqual(behavior.native.policy(True), original_policy)
            self.assertFalse(model.lm_head._forward_hooks)
            self.assertFalse(model.lm_head._forward_pre_hooks)

    def test_all_model_SAE_manifest_schemas(self):
        for model_id, layer in (
            ("Qwen/Qwen3.5-2B", 17),
            ("Qwen/Qwen3.5-9B", 23),
            ("Qwen/Qwen3.5-27B", 47),
            ("Qwen/Qwen3.5-35B-A3B", 29),
        ):
            entry = original.sae_checkpoint_entry(model_id, layer)
            self.assertEqual(len(entry["lfs_sha256"]), 64)
            self.assertEqual(len(entry["revision"]), 40)
            self.assertGreater(entry["file_bytes"], 0)

    def test_insufficient_family_count_never_loads_SAE_or_forces_direction(self):
        self.assertEqual(
            original.prepare_sae_candidate("Qwen/Qwen3.5-2B", 17, [], {}), (None, None)
        )
        self.assertIsNone(original.shared_direction([], {}, 0))

    def test_versioned_full_development_empty_candidate_path(self):
        """Run the real orchestration, file schema and identity path without GPUs."""
        adapter = importlib.import_module("experiments.jobs.jlens_generalization_v2_20261010")
        config = original.ROOT / "experiments/configs/research_20261010_jgen_v2_2b.toml"
        if not config.exists():
            self.skipTest("Versioned runtime config not sealed yet")
        model = FakeModel().eval().requires_grad_(False)
        proof = {"CPU_or_disk_offload": False}
        lens_info = {"status": "unavailable", "reason": "CPU_mock_only", "layers": []}
        with (
            tempfile.TemporaryDirectory(prefix="jlens_cpu_test_") as temp,
            patch.object(behavior, "load_model", return_value=(model, FakeProcessor(), proof)),
            patch.object(original, "token_regions", return_value=({"last_prefill": 2}, 3)),
            patch(
                "mindscopex_analysis.jlens_published_20261010.load_published_lens",
                return_value=lens_info,
            ),
        ):
            adapter.run(config, Path(temp))
            destination = next(Path(temp).iterdir())
            summary = json.loads((destination / "summary.json").read_text())
            policy = json.loads((destination / "policy.json").read_text())
            identities = json.loads((destination / "identity_checks.json").read_text())
            native_proof = json.loads((destination / "native_proof.json").read_text())
            self.assertEqual(summary["status"], "completed_development_FINAL_TEST_sealed")
            self.assertEqual(summary["development_baseline"]["generated"], 66)
            self.assertFalse(summary["FINAL_TEST_opened"])
            self.assertEqual(policy["status"], "frozen_identity_no_safe_candidate")
            self.assertTrue(identities["passed"])
            self.assertEqual(len(identities["checks"]), 3)
            self.assertTrue(native_proof["weights_unchanged"])
            self.assertEqual(json.loads((destination / "candidates.json").read_text()), [])


if __name__ == "__main__":
    unittest.main()
