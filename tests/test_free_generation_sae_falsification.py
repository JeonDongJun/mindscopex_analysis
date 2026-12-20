from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from experiments.jobs import free_generation_sae_falsification as job
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.qwen_scope import QwenScopeSAE


class SAEFalsificationTests(unittest.TestCase):
    def test_numeric_stop_token_normalization_is_idempotent(self):
        for text in (
            "3<|im_end|><|endoftext|>",
            "3<|endoftext|><|im_end|>",
            "3 <|im_end|> <|im_end|>",
            "3<|im_end|>\n<|endoftext|>",
            "3<|endoftext|>\n<|im_end|>\n",
            "3\n<|im_end|>\n<|endoftext|>\n<|im_end|>\n",
        ):
            normalized = job.numeric_output_text(text)
            self.assertEqual(normalized, "3")
            self.assertEqual(job.numeric_output_text(normalized), normalized)
            self.assertTrue(job.strict_numeric_output(text))
            self.assertEqual(job.strict_numeric_label(text, "3", "2"), "correct")
        for text in (
            "3<|im_end|>garbage<|endoftext|>",
            "<think>3</think>3<|im_end|><|endoftext|>",
            "<|im_end|>3",
        ):
            self.assertFalse(job.strict_numeric_output(text))
            self.assertEqual(job.strict_numeric_label(text, "3", "2"), "other")

    def test_strict_numeric_scoring_never_accepts_substrings(self):
        self.assertEqual(job.strict_numeric_label("3<|im_end|>", "3", "2"), "correct")
        self.assertEqual(job.strict_numeric_label("0<|endoftext|>", "0", "50"), "correct")
        self.assertEqual(job.strict_numeric_label("<think>3</think>3<|im_end|>", "3", "2"), "other")
        for text in ("0.5", "50", "10", "The answer is 0", "0 or 50"):
            self.assertNotEqual(job.strict_numeric_label(text, "0", "50"), "correct")
        self.assertEqual(job.strict_numeric_label("0.0", "0", "50"), "correct")
        self.assertEqual(job.strict_numeric_label("32", "3", "2"), "other")
        self.assertEqual(job.strict_numeric_label("-3", "3", "2"), "other")
        self.assertEqual(job.strict_numeric_label("+3", "3", "2"), "correct")

    def test_mocked_full_job_removes_feature_and_saves_frozen_candidates(self):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Identity()])
        model.config = SimpleNamespace(to_json_string=lambda: "{}", _commit_hash="fixture")
        pair = tuple(
            LureCase(c, "fixture", c, "3", "2", pair_id="source", condition=c)
            for c in ("trap", "clean")
        )
        cfg = {
            "run": {"name": "fixture"},
            "model": {"id": "fake", "dtype": "float32", "block_path_template": "layers.{layer}"},
            "generation": {"system_prompt": "numeric", "seeds": [1, 2], "max_new_tokens": 8},
            "sae": {"repo_id": "fake", "layer": 0, "top_n_per_pair": 1, "random_seeds": [3]},
        }
        sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 1)

        def generate(_model, _tokenizer, case, **kwargs):
            hidden = torch.zeros(1, 3, 3)
            hidden[0, -1] = torch.tensor(
                [2.0, 0.0, 0.0] if case.condition == "trap" else [0.0, 1.0, 0.0]
            )
            edited = model.layers[0](hidden)
            answer = "2" if edited[0, -1, 0] > 0.5 else "3"
            return QwenTextResponse(
                model_id="fake",
                case_id=case.case_id,
                family=case.family,
                enable_thinking=False,
                prompt=case.prompt,
                correct_answer="3",
                lure_answer="2",
                raw_text=answer,
                thinking="",
                answer=answer,
                answer_label="correct" if answer == "3" else "lure",
                input_tokens=3,
                output_tokens=1,
                elapsed_seconds=0.1,
                seed=kwargs["seed"],
                hit_max_tokens=False,
                reasoning_tokens=0,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(job, "load_toml", return_value=cfg),
            mock.patch.object(job, "load_pairs", return_value=[pair]),
            mock.patch.object(job, "numeric_controls", return_value=[]),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
            mock.patch.object(
                job, "prepare_qwen_inputs", return_value={"input_ids": torch.tensor([[1, 2, 3]])}
            ),
            mock.patch.object(job, "generate_qwen_text_response", side_effect=generate),
        ):
            output = job.run(Path("unused"), Path(tmp))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["identity_mismatches"], 0)
            self.assertEqual(summary["n_candidates"], 1)
            self.assertEqual(summary["n_interventions"], 20)
            removal = next(
                r for r in summary["groups"] if r["case_id"] == "trap" and r["arm"] == "remove_full"
            )
            self.assertEqual(removal["lure_to_correct"], 2)
            reverse = next(
                r for r in summary["groups"] if r["case_id"] == "clean" and r["arm"] == "add_source"
            )
            self.assertEqual(reverse["correct_to_wrong"], 2)
            self.assertTrue((output / "candidates.json").is_file())
        self.assertFalse(model.layers[0]._forward_hooks)

    def test_topk_inactive_feature_is_noop_for_removal_and_random(self):
        own = torch.tensor([1.0, 2.0, 3.0])
        edits = job.feature_edits(
            own, torch.tensor([1.0, 0.0, 0.0]), 0.0, 2.0, random_seeds=[5, 6, 7]
        )
        for arm, value in edits.items():
            if arm != "add_source":
                torch.testing.assert_close(value, own)
        torch.testing.assert_close(edits["add_source"], torch.tensor([3.0, 2.0, 3.0]))

    def test_removal_preserves_residual_and_random_has_matched_norm(self):
        own = torch.tensor([5.0, 6.0, 7.0])
        edits = job.feature_edits(
            own, torch.tensor([1.0, 2.0, 0.0]), 2.0, 3.0, random_seeds=[5, 6, 7]
        )
        torch.testing.assert_close(edits["remove_full"], torch.tensor([3.0, 2.0, 7.0]))
        torch.testing.assert_close(edits["remove_half"], torch.tensor([4.0, 4.0, 7.0]))
        for arm in ["random_5", "random_6", "random_7"]:
            torch.testing.assert_close(
                (edits[arm] - own).norm(), (edits["remove_full"] - own).norm()
            )

    def test_selection_uses_only_source_activations_not_targets(self):
        pair = tuple(
            LureCase(c, "fixture", "prompt", "3", "2", pair_id="source", condition=c)
            for c in ("trap", "clean")
        )
        sparse = {
            "trap": {0: 2.0, 1: 5.0, 2: -1.0},
            "clean": {0: 3.0, 1: 1.0},
            "heldout": {0: 1000.0},
        }
        rows = job.select_candidates(pair, sparse, torch.eye(3), 3)
        self.assertEqual([r["feature_id"] for r in rows], [1])
        self.assertEqual(rows[0]["selection_score"], 4.0)
        sparse["heldout"] = {1: -999.0}
        self.assertEqual(rows, job.select_candidates(pair, sparse, torch.eye(3), 3))

    def test_controls_cover_both_source_answers_and_unrelated_answers(self):
        cases = job.numeric_controls()
        self.assertEqual({c.correct_answer for c in cases}, {"0", "50", "2", "3", "7", "12"})
        self.assertEqual(len({c.case_id for c in cases}), len(cases))


if __name__ == "__main__":
    unittest.main()
