"""CPU-only phase, alias, prefill and family-separation checks for follow-up."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_jlens_generalization_20261010 import FakeModel, FakeProcessor

from experiments.jobs import jlens_followup_20261010 as worker
from experiments.jobs import jlens_generalization_20261010 as original


class BudgetModel(FakeModel):
    def generate(self, input_ids, **kwargs):
        output = super().generate(input_ids, **kwargs)
        return output[:, : input_ids.shape[1] + kwargs["max_new_tokens"]]


def cases():
    result = []
    specs = [
        ("a_trap", "a", "trap", "Identical question.", "DISC", "family_a"),
        ("a_clean", "a", "clean", "Identical question.", "DISC", "family_a"),
        ("b_trap", "b", "trap", "Different question.", "DISC", "family_b"),
        ("b_clean", "b", "clean", "Clear question.", "DISC", "family_b"),
        ("v_trap", "v", "trap", "New question.", "VALID", "unseen_family"),
        ("v_clean", "v", "clean", "Clear new question.", "VALID", "unseen_family"),
    ]
    for cid, pid, condition, question, split, family in specs:
        result.append(
            {
                "case_id": cid,
                "pair_id": pid,
                "condition": condition,
                "question": question,
                "split": split,
                "semantic_lineage": family,
                "primary_type": "premise",
                "correct_answer": "8",
                "lure_answer": "6",
                "clean_style": "explicit_referent",
                "semantic_regions": {},
                "feature_selection_allowed": split == "DISC",
            }
        )
    return result


def fixture_config(temp, phase="clean_screen", parent=None):
    manifest_path = (
        original.ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    )
    manifest = json.loads(manifest_path.read_bytes())["models"]["Qwen/Qwen3.5-2B"]
    data = Path(temp) / "fixture.json"
    data.write_text(json.dumps({"cases": cases(), "n_cases": 6}))
    probe = {
        "phase": phase,
        "dataset_path": str(data),
        "dataset_sha256": original.sha(data),
        "model_manifest_path": str(manifest_path),
        "model_manifest_sha256": original.sha(manifest_path),
        "capture_layers": [0, 23],
        "max_solvability_pairs": 0,
    }
    if parent:
        probe.update(parent_result_path=str(parent), parent_result_sha256=original.sha(parent))
    return {
        "run": {"name": "cpu_" + phase, "job": worker.JOB},
        "model": {
            "id": manifest["id"],
            "revision": manifest["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "probe": probe,
        "provenance": {
            "job_source_sha256": original.sha(worker.__file__),
            "development_job_source_sha256": original.sha(original.__file__),
            "generation_adapter_sha256": original.sha(worker.adapter.__file__),
        },
    }


class FollowupTests(unittest.TestCase):
    def make_run(self, config, root, model):
        with (
            patch.object(worker, "load_toml", return_value=config),
            patch.object(worker, "checked_asset", side_effect=lambda path, _sha: Path(path)),
            patch.object(
                original.behavior,
                "load_model",
                return_value=(model, FakeProcessor(), {"CPU_or_disk_offload": False}),
            ),
            patch.object(
                original,
                "token_regions",
                side_effect=lambda _processor, case: (
                    {
                        "last_prefill": 2,
                        **(
                            {"decisive_premise": 1}
                            if case.get("semantic_regions", {}).get("decisive_premise")
                            else {}
                        ),
                    },
                    3,
                ),
            ),
        ):
            job = worker.Followup("fixture", root)
            job.run()
        return job

    def test_clean_screen_real_native_alias_accounting_and_DONE(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            result = json.loads((job.destination / "followup.json").read_text())
            self.assertTrue(result["complete"])
            self.assertEqual(result["n_cases"], 6)
            self.assertEqual(result["current_baselines_generated"], 5)
            self.assertEqual(result["current_baseline_aliases"], 1)
            self.assertEqual(result["actual_generation_calls"], 8)
            alias = next(r for r in result["behavior"] if r["case_id"] == "a_clean")
            self.assertEqual(alias["generation_calls"], 0)
            self.assertEqual(alias["generation_reused_from_case_id"], "a_trap")
            self.assertEqual(len(result["eligible_pairs"]), 0)
            self.assertTrue((job.destination / "stage_complete.json").is_file())
            self.assertTrue(job.proof["whole_weight_continuity_passed"])

    def test_parent_one_token_recapture_no_accuracy_repeat(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            model = BudgetModel()
            initial = self.make_run(fixture_config(temp), Path(temp) / "clean", model)
            config = fixture_config(temp, "causal_screen", initial.destination / "followup.json")
            job = self.make_run(config, Path(temp) / "causal", model)
            result = json.loads((job.destination / "summary.json").read_text())
            self.assertEqual(result["upstream_baselines_reused"], 6)
            self.assertEqual(result["current_baselines_generated"], 0)
            self.assertEqual(result["capture_instrumentation_calls"], 5)
            self.assertEqual(result["actual_generation_calls"], 8)
            self.assertEqual(len(job.interventions), 0)
            self.assertTrue(
                all(
                    r["effective_generation_policy"]["max_new_tokens"] == 1
                    for r in job.capture_rows
                )
            )
            self.assertTrue(all(r["parent_prefill_exactly_verified"] for r in job.capture_rows))

    def test_multiple_clean_styles_are_preserved_not_overwritten(self):
        prepared = worker.prepare_cases({"cases": cases(), "n_cases": 6})
        prepared.append({**prepared[1], "case_id": "another_clean", "clean_style": "near_question"})
        baseline = {
            c["case_id"]: {"valid_complete_answer": True, "answer_label": "correct"}
            for c in prepared
        }
        baseline["a_trap"]["answer_label"] = "other"
        candidates, styles = worker.eligible_pairs(prepared, baseline)
        self.assertEqual(len([x for x in styles if x["pair_id"] == "a"]), 2)
        self.assertEqual(candidates[0]["clean"], "a_clean")
        self.assertEqual(candidates[0]["primary_type"], "premise")

    def test_finished_ON_is_required_for_causal_pairs(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            self.assertEqual(job.pairs, [])
            require_fields = {
                "prompt_token_ids": [1],
                "first_head_input_sha256": "a",
                "first_head_logits": {"lure": 1},
            }
            with self.assertRaisesRegex(ValueError, "parent_head_exactly"):
                worker.validate_recapture(
                    {**require_fields, "prompt_token_ids": [2]}, require_fields
                )

    def test_final_inputs_and_source_drift_fail_before_load(self):
        data = cases()
        data[0]["split"] = "FINAL_TEST"
        with self.assertRaisesRegex(ValueError, "never_FINAL_TEST"):
            worker.prepare_cases({"cases": data})
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            config = fixture_config(temp)
            config["provenance"]["job_source_sha256"] = "0" * 64
            with patch.object(worker, "load_toml", return_value=config):
                with self.assertRaisesRegex(ValueError, "Worker_source_SHA"):
                    worker.Followup("fixture", Path(temp) / "output")

    def fitted_pairs(self):
        return [
            {
                "pair_id": "a",
                "trap": "a_trap",
                "clean": "a_clean",
                "family": "family_a",
                "primary_type": "premise",
                "completed_ON_solvability_verified": True,
            },
            {
                "pair_id": "b",
                "trap": "b_trap",
                "clean": "b_clean",
                "family": "family_b",
                "primary_type": "premise",
                "completed_ON_solvability_verified": True,
            },
        ]

    def test_direction_fits_same_type_DISC_and_applies_unseen_VALID_after_freeze(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            job.pairs = self.fitted_pairs()
            for layer in job.layers:
                for cid in ("a_trap", "b_trap"):
                    job.captures[cid][layer]["last_prefill"] = torch.zeros(2, dtype=torch.bfloat16)
                for cid in ("a_clean", "b_clean"):
                    job.captures[cid][layer]["last_prefill"] = torch.ones(2, dtype=torch.bfloat16)
            applied = []

            def receive(selected, candidate, _sae, _context, **kwargs):
                freeze = json.loads((job.destination / "candidate_freeze.json").read_text())
                self.assertTrue(freeze["frozen_before_VALID_generation"])
                self.assertEqual(
                    freeze["candidate_bank_sha256"],
                    original.sha(job.destination / "candidate_bank.pt"),
                )
                self.assertEqual(set(candidate["families"]), {"family_a", "family_b"})
                self.assertEqual(candidate["primary_type"], "premise")
                self.assertEqual({c["semantic_lineage"] for c in selected}, {"unseen_family"})
                self.assertEqual(kwargs["alphas"], [0.5])
                applied.append(candidate)

            with patch.object(job, "apply_candidate", side_effect=receive):
                job.direction_transfer()
            self.assertEqual(len(applied), 2)

    def test_SAE_banks_are_typed_and_frozen_before_validation(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            job.pairs = self.fitted_pairs()

            def prepare(_model, layer, fit, _states):
                self.assertEqual({p["primary_type"] for p in fit}, {"premise"})
                return (
                    {
                        "kind": "shared_SAE_positive_suppression",
                        "layer": layer,
                        "feature_ids": [4, 5],
                        "families": ["family_a", "family_b"],
                        "fit_pair_ids": ["a", "b"],
                        "feature_family_support": [2, 2],
                        "positive_family_mean_differences": [[1, 2], [2, 3]],
                    },
                    None,
                )

            def receive(selected, bank, _sae, _context):
                self.assertTrue((job.destination / "candidate_freeze.json").is_file())
                self.assertEqual({c["split"] for c in selected}, {"VALID"})
                self.assertEqual(bank["primary_type"], "premise")
                self.assertEqual(len(bank["feature_family_support"]), len(bank["feature_ids"]))
                self.assertEqual(
                    len(bank["positive_family_mean_differences"][0]), len(bank["feature_ids"])
                )

            with (
                patch.object(original, "prepare_sae_candidate", side_effect=prepare),
                patch.object(job, "apply_candidate", side_effect=receive) as apply,
            ):
                job.feature_scan()
            self.assertEqual(apply.call_count, 3)

    def test_actual_104_cohort_aliases_and_control_numeric_surfaces_parse(self):
        path = (
            original.ROOT
            / "experiments/assets/jlens_followup_20261010/development_r00_with_anchors.json"
        )
        if not path.exists():
            self.skipTest("Round asset not published yet")
        prepared = worker.prepare_cases(json.loads(path.read_bytes()))
        self.assertEqual(len(prepared), 104)
        self.assertEqual(sum(c["split"] == "VALID" for c in prepared), 24)
        keys = {
            (c["prompt"], c["correct_answer"], c["lure_answer"], c["primary_type"])
            for c in prepared
        }
        self.assertLessEqual(len(keys), len(prepared))

    def test_completed_ON_qualifies_behavior_candidate_but_truncation_does_not(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            job.baselines["a_trap"]["answer_label"] = "other"
            job.behavioral_candidates, _ = worker.eligible_pairs(job.cases, job.baselines)
            job.max_solvability = 1
            job.clean_screen()
            self.assertEqual(len(job.pairs), 1)
            self.assertTrue(job.pairs[0]["completed_ON_solvability_verified"])
            self.assertEqual(job.inventory["ON_budgets"], {"a_trap": [1024]})

    def test_lens_phase_runs_controls_and_new_DISC_map_without_GPU_download(self):
        class Lens:
            layers = (0,)
            metadata = {"test": "CPU_mock_only_not_published_scientific_evidence"}

            def readout(self, _h, _layer, ids, _model):
                return {
                    "j_logits": {str(i): float(i) for i in ids},
                    "logit_lens_logits": {str(i): float(-i) for i in ids},
                }

        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            model = BudgetModel()
            initial = self.make_run(fixture_config(temp), Path(temp) / "clean", model)
            config = fixture_config(temp, "lens_calibration", initial.destination / "followup.json")
            control_path = (
                original.ROOT
                / "experiments/assets/jlens_followup_20261010/positive_controls_v1.json"
            )
            config["probe"].update(
                controls_path=str(control_path), controls_sha256=original.sha(control_path)
            )
            config["provenance"]["jlens_helper_sha256"] = original.sha(
                original.ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"
            )
            with patch(
                "mindscopex_analysis.jlens_published_20261010.load_published_lens",
                return_value=Lens(),
            ):
                job = self.make_run(config, Path(temp) / "lens", model)
            mapped = json.loads((job.destination / "jlens_development_map.json").read_text())
            self.assertEqual(len(job.control_rows), 24)
            self.assertEqual(len(mapped), 4)
            self.assertTrue(
                all(not r["score_magnitude_is_causal_layer_importance"] for r in mapped)
            )
            self.assertTrue((job.destination / "control_token_preflight.json").is_file())

    def test_nonempty_causal_plane_uses_actual_post_observers_and_unique_slots(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            job.pairs = self.fitted_pairs()
            job.causal_screen()
            self.assertEqual(len(job.interventions), 8)
            self.assertEqual(len({r["slot_id"] for r in job.interventions}), 8)
            self.assertEqual(
                set(job.inventory["physical_intervention_keys"]),
                {r["slot_id"] for r in job.interventions},
            )
            self.assertTrue(all(r["actual_BF16_replacement_verified"] for r in job.interventions))
            self.assertTrue(all(r["actual_post_observer_calls"] == 1 for r in job.interventions))
            self.assertTrue(all(r["hooks_restored"] for r in job.interventions))

    def test_actual_candidate_and_random_physical_norm_control(self):
        with tempfile.TemporaryDirectory(prefix="followup_cpu_") as temp:
            job = self.make_run(fixture_config(temp), Path(temp) / "output", BudgetModel())
            candidate = {
                "candidate_id": "CPU_fixed",
                "kind": "shared_paired_direction",
                "layer": 0,
                "direction": torch.tensor([1.0, 0.0]),
                "families": ["family_a", "family_b"],
                "fit_pair_ids": ["a", "b"],
            }
            job.apply_candidate([job.lookup["v_trap"]], candidate, None, "CPU_probe", alphas=[0.5])
            self.assertEqual(len(job.interventions), 4)
            target = job.interventions[0]["actual_BF16_edit_l2"]
            self.assertGreater(target, 0)
            for row in job.interventions[1:]:
                if row["status"] == "unavailable":
                    self.assertEqual(row["generation_calls"], 0)
                    continue
                self.assertLessEqual(abs(row["actual_BF16_edit_l2"] - target) / target, 0.02)
                self.assertTrue(row["actual_BF16_replacement_verified"])


if __name__ == "__main__":
    unittest.main()
