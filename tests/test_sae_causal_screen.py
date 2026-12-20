from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from experiments.jobs import sae_causal_screen as job
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts.analyze_sae_causal_screen import summarize_run


class CausalScreenTests(unittest.TestCase):
    def test_selection_never_uses_confirmation_outcomes(self):
        rows = []
        for arm in ("remove_full", "add_source"):
            rows.append(
                {
                    "phase": "discovery",
                    "source_case": "trap",
                    "site": "last",
                    "feature_id": 1,
                    "arm": arm,
                    "baseline_label": "lure",
                    "answer_label": "correct",
                    "source_activation": 1.0,
                }
            )
        before = job.select_effects(rows)
        rows.extend([{**r, "phase": "confirmation", "feature_id": 99} for r in rows])
        self.assertEqual(job.select_effects(rows), before)
        self.assertEqual(before[0]["role"], "corrective")

    def test_direction_of_effect_distinguishes_protective_feature(self):
        rows = [
            {
                "phase": "discovery",
                "source_case": "trap",
                "site": "semantic",
                "feature_id": 1,
                "source_activation": 2.0,
                "arm": arm,
                "baseline_label": "correct",
                "answer_label": label,
            }
            for arm, label in (("remove_full", "lure"), ("add_source", "correct"))
        ]
        self.assertEqual(job.select_effects(rows)[0]["role"], "protective")

    def test_diagnostic_questions_have_resolvable_text_anchors(self):
        probes, anchors = job.transfer_probes()
        self.assertEqual(len(probes), 6)
        self.assertEqual(len({c.case_id for c in probes}), 6)
        for case in probes:
            self.assertIn(anchors[case.case_id], case.prompt)
        self.assertEqual({c.correct_answer for c in probes}, {"0", "2", "3", "5", "50"})

    def test_mocked_scan_and_automatic_confirmation_pipeline(self):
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
            "screen": {
                "sites": ["last", "semantic"],
                "sae_repo_id": "fake",
                "max_confirmation_candidates": 4,
                "random_seeds": [1],
            },
            "generation": {
                "discovery_seeds": [1, 2],
                "confirmation_seeds": [3, 4],
                "system_prompt": "numeric",
                "max_new_tokens": 8,
            },
        }
        sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 1)

        def generate(_model, _tokenizer, case, **kwargs):
            h = torch.tensor(
                [2.0, 0.0, 0.0] if case.condition == "trap" else [0.0, 1.0, 0.0]
            ).repeat(1, 3, 1)
            output = model.layers[0](h)
            answer = "2" if float(output[0, :, 0].sum()) > 5 else "3"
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
            mock.patch.object(job, "anchor_text", return_value="fixture"),
            mock.patch.object(
                job,
                "find_text_token_anchor",
                return_value=SimpleNamespace(token_index=1, as_row=lambda: {"token_index": 1}),
            ),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
            mock.patch.object(
                job, "prepare_qwen_inputs", return_value={"input_ids": torch.tensor([[1, 2, 3]])}
            ),
            mock.patch.object(job, "generate_qwen_text_response", side_effect=generate),
        ):
            destination = job.run(Path("unused"), Path(tmp))
            summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(summary["n_scan_features"], 2)
            self.assertEqual(summary["n_selected"], 2)
            self.assertEqual(summary["identity_mismatches"], 0)
            self.assertEqual(summary["n_interventions"], 56)
            self.assertTrue((destination / "selected_features.json").is_file())
            records = json.loads((destination / "responses.json").read_text())
            self.assertEqual({r["seed"] for r in records if r["phase"] == "confirmation"}, {3, 4})
            self.assertTrue(all(r["strict_numeric_output"] for r in records))
            inventory, comparisons = summarize_run(destination)
            self.assertEqual(inventory["phase_counts"]["confirmation"], 32)
            self.assertEqual(len(comparisons), 4)
            self.assertTrue(all(r["n"] == 2 for r in comparisons))
        self.assertFalse(model.layers[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
