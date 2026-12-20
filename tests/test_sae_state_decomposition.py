from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from experiments.jobs import sae_state_decomposition as job
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts.analyze_sae_state_decomposition import output_audit, summarize_run


class StateDecompositionTests(unittest.TestCase):
    def test_zero_parsed_reasoning_count_does_not_hide_raw_output_violations(self):
        rows = [
            {"raw_text": text, "strict_numeric_output": ok, "reasoning_tokens": 0}
            for text, ok in (
                ("3<|im_end|>", True),
                ("<think></think>50", False),
                ("Let me think about this problem", False),
                ("<|im_end|>", False),
            )
        ]
        audit = output_audit(rows)
        self.assertEqual(audit["parsed_reasoning_token_rows"], 0)
        self.assertEqual(audit["raw_think_tag_rows"], 1)
        self.assertEqual(audit["non_numeric_untagged_rows"], 2)

    def test_contrast_partition_is_signed_and_reconstructs_delta(self):
        decoder = torch.tensor([[1.0, 2.0, 0.0], [3.0, 0.0, 1.0]])
        parts, members = job.partition_contrast({0: 3.0, 1: 2.0}, {0: 1.0, 2: 4.0}, decoder)
        torch.testing.assert_close(parts["decrease"], -2 * decoder[:, 0] - 2 * decoder[:, 1])
        torch.testing.assert_close(parts["increase"], 4 * decoder[:, 2])
        self.assertEqual(len(members["decrease"]), 2)
        self.assertEqual(len(members["increase"]), 1)

    def test_components_recover_full_delta_without_assuming_orthogonality(self):
        own = torch.tensor([1.0, 2.0, 3.0])
        full = torch.tensor([2.0, 1.0, -3.0])
        sae = torch.tensor([3.0, 0.0, 0.5])
        edits = job.decomposed_edits(own, full, sae, [1, 2, 3])
        torch.testing.assert_close(edits["full_full"], own + full)
        torch.testing.assert_close(edits["sae_full"] + edits["error_full"] - own, own + full)
        for name in ("full", "sae", "error"):
            torch.testing.assert_close(
                edits[name + "_half"] - own, (edits[name + "_full"] - own) / 2
            )
            for seed in (1, 2, 3):
                torch.testing.assert_close(
                    (edits[f"{name}_random_{seed}"] - own).norm(),
                    (edits[name + "_full"] - own).norm(),
                )

    def test_zero_component_and_dtype(self):
        own = torch.ones(8, dtype=torch.bfloat16)
        edits = job.decomposed_edits(own, torch.zeros(8), torch.zeros(8), [1])
        for value in edits.values():
            self.assertEqual(value.dtype, own.dtype)
            torch.testing.assert_close(value, own)

    def test_mocked_pipeline_and_identity(self):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Identity()])
        model.config = SimpleNamespace(_commit_hash="fixture")
        pair = tuple(
            LureCase(c, "fixture", c, "3", "2", pair_id="pair", condition=c)
            for c in ("trap", "clean")
        )
        cfg = {
            "run": {"name": "fixture"},
            "model": {
                "id": "fake",
                "layer": 0,
                "dtype": "float32",
                "block_path_template": "layers.{layer}",
            },
            "sae": {"repo_id": "fake", "random_seeds": [1]},
            "generation": {"seeds": [1, 2], "system_prompt": "numeric", "max_new_tokens": 8},
        }
        sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 1)

        def generate(_model, _tokenizer, case, **kwargs):
            h = torch.tensor(
                [2.0, 0.0, 0.0] if case.condition == "trap" else [0.0, 1.0, 0.0]
            ).repeat(1, 3, 1)
            output = model.layers[0](h)
            answer = "2" if float(output[0, -1, 0]) > 1 else "3"
            return QwenTextResponse(
                model_id="fake",
                case_id=case.case_id,
                family=case.family,
                enable_thinking=False,
                prompt=case.prompt,
                correct_answer="3",
                lure_answer="2",
                raw_text=answer + "<|im_end|>",
                thinking="",
                answer=answer,
                answer_label="correct" if answer == "3" else "lure",
                input_tokens=3,
                output_tokens=2,
                elapsed_seconds=0.1,
                seed=kwargs["seed"],
                hit_max_tokens=False,
                reasoning_tokens=0,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(job, "load_toml", return_value=cfg),
            mock.patch.object(job, "load_pairs", return_value=[pair]),
            mock.patch.object(job, "transfer_probes", return_value=([], {})),
            mock.patch.object(job, "numeric_controls", return_value=[]),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
            mock.patch.object(
                job, "prepare_qwen_inputs", return_value={"input_ids": torch.tensor([[1, 2, 3]])}
            ),
            mock.patch.object(job, "generate_qwen_text_response", side_effect=generate),
        ):
            destination = job.run(Path("unused"), Path(tmp))
            summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(summary["n_interventions"], 40)
            self.assertEqual(summary["identity_mismatches"], 0)
            groups = {r["arm"]: r for r in summary["groups"] if r["case_id"] == "trap"}
            self.assertEqual(groups["full_full"]["correct"], 2)
            self.assertEqual(groups["sae_full"]["correct"], 2)
            self.assertEqual(groups["error_full"]["correct"], 0)
            inventory, comparisons = summarize_run(destination)
            self.assertEqual(inventory["identity_n"], 4)
            self.assertEqual(len(comparisons), 2)
            self.assertEqual(comparisons[0]["sae_full_correct"], 2)
            cfg["sae"]["partition_only"] = True
            destination = job.run(Path("unused"), Path(tmp))
            inventory, comparisons = summarize_run(destination)
            self.assertEqual(inventory["n_interventions"], 28)
            self.assertEqual(comparisons[0]["decrease_full_correct"], 2)
            self.assertEqual(comparisons[0]["increase_full_correct"], 0)
            self.assertTrue((destination / "partition_members.json").is_file())
        self.assertFalse(model.layers[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
