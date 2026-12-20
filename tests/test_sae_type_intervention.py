from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from experiments.jobs import sae_type_intervention as job
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.qwen_scope import QwenScopeSAE


def pair(key, group, split, primary_type="relation"):
    result = {
        "pair_id": key,
        "dataset": "fixture",
        "primary_type": primary_type,
        "semantic_group": group,
        "split": split,
        "known_development": False,
    }
    for condition in ("trap", "clean"):
        result[condition] = {
            "case_id": key + "_" + condition,
            "prompt": key + "_" + condition,
            "correct_answer": "3",
            "lure_answer": "2",
        }
    return result


class TypeInterventionTests(unittest.TestCase):
    def test_generation_policy_preserves_sampled_defaults_and_resolves_greedy(self):
        sampled = job.generation_execution_policy({"seeds": [1, 2]})
        self.assertTrue(sampled["do_sample"])
        self.assertEqual(sampled["temperature"], 1.0)
        self.assertEqual((sampled["top_p"], sampled["top_k"]), (1.0, 20))
        self.assertEqual(sampled["generation_kwargs"], {"num_beams": 1})
        greedy = job.generation_execution_policy(
            {"seeds": [7], "do_sample": False, "temperature": 0, "num_beams": 1}
        )
        self.assertEqual(greedy["mode"], "greedy")
        self.assertFalse(greedy["sampling_parameters_applied"])
        self.assertIsNone(greedy["temperature"])
        self.assertIsNone(greedy["top_p"])
        self.assertIsNone(greedy["top_k"])
        self.assertEqual(greedy["generation_kwargs"], {"num_beams": 1})
        configured = job.generation_execution_policy({"seeds": [7], "temperature": 0.6})
        self.assertEqual(configured["temperature"], 0.6)
        self.assertEqual(configured["generation_kwargs"], {"num_beams": 1, "temperature": 0.6})

    def test_generation_policy_rejects_redundant_greedy_and_contradictory_sampling(self):
        invalid = (
            {"seeds": [1, 2], "do_sample": False},
            {"seeds": [1, 1]},
            {"seeds": []},
            {"seeds": [1], "do_sample": "false"},
            {"seeds": [1], "num_beams": 2},
            {"seeds": [1], "num_beams": True},
            {"seeds": [1], "num_beams": 1.0},
            {"seeds": [1], "temperature": 0},
            {"seeds": [1], "temperature": -1},
            {"seeds": [1], "temperature": float("nan")},
            {"seeds": [1], "temperature": True},
        )
        for generation in invalid:
            with self.subTest(generation=generation), self.assertRaises(ValueError):
                job.generation_execution_policy(generation)

    def test_scoring_separates_truncation_and_invalid_from_complete_numeric(self):
        for text, hit_max, expected in (
            ("3", True, "truncated"),
            ("$3", False, "invalid"),
            ("3", False, "correct"),
        ):
            response = SimpleNamespace(
                raw_text=text,
                correct_answer="3",
                lure_answer="2",
                as_dict=lambda text=text, hit_max=hit_max: {
                    "raw_text": text,
                    "answer_label": "correct",
                    "hit_max_tokens": hit_max,
                },
            )
            row = job.intervention_response_row(response)
            self.assertEqual(row["answer_label"], expected)
            self.assertEqual(row["valid_complete_answer"], expected == "correct")
            self.assertEqual(row["numeric_scoring_text"], text)

    def test_atomic_checkpoint_preserves_old_json_when_publish_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.json"
            job.write_json(path, {"old": 1})
            with mock.patch.object(job.os, "replace", side_effect=PermissionError("busy")):
                with self.assertRaises(PermissionError):
                    job.write_json(path, {"new": 2})
            self.assertEqual(json.loads(path.read_text()), {"old": 1})
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])
            job.write_json(path, {"new": 2})
            self.assertEqual(json.loads(path.read_text()), {"new": 2})

    def test_case_chunk_requires_full_pairs_and_preserves_split_metadata(self):
        cohort = {"pairs": [pair("a", "one", "discovery"), pair("b", "two", "heldout")]}
        cases, metadata = job.cohort_cases(cohort)
        selected, cases, metadata = job.select_case_inputs(
            cohort, cases, metadata, {"case_ids": ["b_trap", "b_clean"]}
        )
        self.assertEqual([p["pair_id"] for p in selected["pairs"]], ["b"])
        self.assertEqual({case.case_id for case in cases}, {"b_trap", "b_clean"})
        self.assertEqual(metadata["b_trap"]["split"], "heldout")
        self.assertEqual(len(cohort["pairs"]), 2)
        all_cases, all_metadata = job.cohort_cases(cohort)
        for ids in ([], ["b_trap"], ["b_trap", "b_trap"], ["unknown"]):
            with self.assertRaises(ValueError):
                job.select_case_inputs(cohort, all_cases, all_metadata, {"case_ids": ids})

    def test_nonpair_counterfactual_controls_have_no_training_pair(self):
        row = {
            "case_id": "alive",
            "prompt": "An alive cat.\nAnswer:",
            "correct_answer": "50",
            "lure_answer": "0",
            "primary_type": "premise",
            "condition": "counterfactual",
            "semantic_group": "cat",
        }
        cases, metadata = job.additional_case_inputs({"cases": [row]}, existing_ids=[])
        self.assertEqual(cases[0].correct_answer, "50")
        self.assertEqual(metadata["alive"]["split"], "control")
        self.assertEqual(metadata["alive"]["pair_id"], "")
        for changed in ({"correct_answer": "NaN"}, {"lure_answer": "50"}, {"prompt": ""}):
            with self.assertRaises(ValueError):
                job.additional_case_inputs({"cases": [{**row, **changed}]}, existing_ids=[])
        with self.assertRaises(ValueError):
            job.additional_case_inputs({"cases": [row]}, existing_ids=["alive"])

    def test_feature_bank_preserves_metadata_and_rejects_wrong_identity_or_ids(self):
        bank = {
            "layer": 55,
            "model_id": "model",
            "sae_repo_id": "sae",
            "selections": {
                "premise": {
                    "source_type": "premise",
                    "discovery_groups": ["original"],
                    "members": [{"feature_id": 0, "selection_score": 4.0}],
                },
                "role": {"members": []},
            },
        }
        selected = job.validated_feature_bank(
            bank, layer=55, model_id="model", sae_repo_id="sae", width=3
        )
        self.assertEqual(selected["premise"]["discovery_groups"], ["original"])
        selected["premise"]["members"][0]["selection_score"] = 999
        self.assertEqual(bank["selections"]["premise"]["members"][0]["selection_score"], 4.0)
        for changed in ({"layer": 54}, {"model_id": "other"}, {"sae_repo_id": "other"}):
            with self.assertRaises(ValueError):
                job.validated_feature_bank(
                    {**bank, **changed}, layer=55, model_id="model", sae_repo_id="sae", width=3
                )
        for ids in ([3], [-1], [0, 0], [True]):
            bad = {**bank, "selections": {"premise": {"members": [{"feature_id": f} for f in ids]}}}
            with self.assertRaises(ValueError):
                job.validated_feature_bank(
                    bad, layer=55, model_id="model", sae_repo_id="sae", width=3
                )

    def test_frozen_ids_require_matching_model_sae_and_layer(self):
        source = {"layer": 55, "model_id": "model", "sae_repo_id": "sae"}
        job.validate_frozen_source(source, layer=55, model_id="model", sae_repo_id="sae")
        for changed in ({"layer": 47}, {"model_id": "other"}, {"sae_repo_id": "other"}):
            with self.assertRaises(ValueError):
                job.validate_frozen_source(
                    {**source, **changed}, layer=55, model_id="model", sae_repo_id="sae"
                )

    def test_semantic_group_cannot_leak_across_split_and_answers_must_match(self):
        p = pair("a", "shared", "discovery")
        q = pair("b", "shared", "heldout")
        with self.assertRaisesRegex(ValueError, "Semantic group"):
            job.cohort_cases({"pairs": [p, q]})
        q["semantic_group"] = "other"
        q["clean"]["correct_answer"] = "2"
        with self.assertRaisesRegex(ValueError, "same-answer"):
            job.cohort_cases({"pairs": [p, q]})

    def test_selection_uses_discovery_equal_group_weights_not_variants_or_heldout(self):
        pairs = [
            pair("a", "one", "discovery"),
            pair("b", "two", "discovery"),
            pair("held", "three", "heldout"),
        ]
        sparse = {
            "a_trap": {0: 3.0, 1: 2.0},
            "a_clean": {},
            "b_trap": {0: 1.0},
            "b_clean": {1: 3.0},
            "held_trap": {2: 100000.0},
            "held_clean": {},
        }
        inventory = [{"pair_id": p["pair_id"], "behavior_eligible": True} for p in pairs]
        selected = job.discover_type_features(
            pairs, sparse, torch.eye(3), inventory, top_n=3, min_group_support=2
        )
        members = selected["relation"]["members"]
        self.assertEqual([r["feature_id"] for r in members], [0])
        self.assertEqual(members[0]["mean_group_contrast"], 2.0)
        duplicate = pair("a_variant", "one", "discovery")
        pairs.append(duplicate)
        sparse["a_variant_trap"] = {0: 3.0, 1: 2.0}
        sparse["a_variant_clean"] = {}
        inventory.append({"pair_id": "a_variant", "behavior_eligible": True})
        selected2 = job.discover_type_features(
            pairs, sparse, torch.eye(3), inventory, top_n=3, min_group_support=2
        )
        self.assertEqual(selected2["relation"]["members"], members)

    def test_behavior_gate_and_empty_type_remain_visible(self):
        pairs = [pair("a", "one", "discovery"), pair("b", "two", "discovery", "premise")]
        baselines = [
            {"case_id": "a_trap", "answer_label": "lure"},
            {"case_id": "a_clean", "answer_label": "correct"},
            {"case_id": "b_trap", "answer_label": "correct"},
            {"case_id": "b_clean", "answer_label": "correct"},
        ]
        inventory = job.behavior_inventory(pairs, baselines)
        self.assertTrue(inventory[0]["behavior_eligible"])
        self.assertFalse(inventory[1]["behavior_eligible"])
        sparse = {"a_trap": {0: 1.0}, "a_clean": {}, "b_trap": {1: 9000.0}, "b_clean": {}}
        selected = job.discover_type_features(
            pairs, sparse, torch.eye(2), inventory, min_group_support=1
        )
        self.assertEqual(selected["premise"]["members"], [])
        self.assertEqual(selected["premise"]["n_discovery_groups"], 0)

    def test_adaptive_suppression_bounds_and_inactive_noop(self):
        own = torch.tensor([10.0, 20.0, 30.0])
        directions = {0: torch.tensor([1.0, 2.0, 0.0]), 1: torch.tensor([0.0, 1.0, 0.0])}
        edited, active = job.adaptive_suppression(
            own, {0: 2.0, 1: -4.0}, directions, [0, 1, 9, 0], 0.5
        )
        torch.testing.assert_close(edited, own - torch.tensor([1.0, 2.0, 0.0]))
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["removed"], 1.0)
        noop, _ = job.adaptive_suppression(own, {}, directions, [9], 1.0)
        torch.testing.assert_close(noop, own)
        for fraction in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                job.adaptive_suppression(own, {}, directions, [], fraction)

    def test_operation_validation_requires_frozen_amplification_without_extra_candidates(self):
        self.assertEqual(job.sae_operation({}), "suppress")
        self.assertEqual(job.sae_operation({"operation": "suppress"}), "suppress")
        self.assertEqual(
            job.sae_operation({"operation": "amplify", "feature_bank_path": "bank.json"}),
            "amplify",
        )
        for config in (
            {"operation": "invalid"},
            {"operation": None},
            {"operation": "amplify"},
            {
                "operation": "amplify",
                "feature_bank_path": "bank.json",
                "frozen_feature_ids": [0],
            },
            {
                "operation": "amplify",
                "feature_bank_path": "bank.json",
                "frozen_feature_path": "other.json",
            },
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                job.sae_operation(config)

    def test_amplification_is_opposite_immutable_and_positive_recipient_only(self):
        own = torch.tensor([10.0, 20.0, 30.0])
        sparse = {0: 2.0, 1: -4.0}
        directions = {0: torch.tensor([1.0, 2.0, 0.0]), 1: torch.tensor([0.0, 1.0, 0.0])}
        original = own.clone()
        original_sparse = dict(sparse)
        original_directions = {key: value.clone() for key, value in directions.items()}
        suppressed, legacy_active = job.adaptive_suppression(
            own, sparse, directions, [0, 1, 9, 0], 0.5
        )
        generic_suppressed, generic_active = job.adaptive_feature_edit(
            own, sparse, directions, [0, 1, 9, 0], 0.5
        )
        amplified, active = job.adaptive_feature_edit(
            own, sparse, directions, [0, 1, 9, 0], 0.5, operation="amplify"
        )
        self.assertTrue(torch.equal(suppressed, generic_suppressed))
        self.assertEqual(legacy_active, generic_active)
        self.assertEqual(legacy_active, [{"feature_id": 0, "activation": 2.0, "removed": 1.0}])
        self.assertEqual(active, [{"feature_id": 0, "activation": 2.0, "added": 1.0}])
        torch.testing.assert_close(amplified - own, -(suppressed - own))
        torch.testing.assert_close((amplified - own).norm(), (suppressed - own).norm())
        # The same original reconstruction error is retained by either edit.
        reconstruction = sparse[0] * directions[0]
        error = own - reconstruction
        torch.testing.assert_close(amplified - 1.5 * reconstruction, error)
        torch.testing.assert_close(suppressed - 0.5 * reconstruction, error)
        self.assertTrue(torch.equal(own, original))
        self.assertEqual(sparse, original_sparse)
        for key, direction in directions.items():
            self.assertTrue(torch.equal(direction, original_directions[key]))
        for recipient in (torch.float32, torch.bfloat16):
            noop, empty = job.adaptive_feature_edit(
                own.to(recipient), sparse, directions, [1, 9], 1.0, operation="amplify"
            )
            self.assertTrue(torch.equal(noop, own.to(recipient)))
            self.assertEqual(empty, [])
        zero, active = job.adaptive_feature_edit(
            own, sparse, directions, [0], 0.0, operation="amplify"
        )
        self.assertTrue(torch.equal(zero, own))
        self.assertEqual(active[0]["added"], 0.0)
        for operation in ("wrong", None, True):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                job.adaptive_feature_edit(own, {}, directions, [], 0.5, operation=operation)
        for fraction in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                job.adaptive_feature_edit(
                    own, sparse, directions, [0], fraction, operation="amplify"
                )

    def test_legacy_suppression_matches_original_arithmetic_and_payload_exactly(self):
        generator = torch.Generator().manual_seed(118)
        directions = {feature: torch.randn(17, generator=generator) for feature in (0, 1, 3)}
        sparse = {0: 0.125, 1: -2.0, 3: 37.625}
        ids = [3, 1, 0, 3, 99]
        for dtype in (torch.float32, torch.bfloat16):
            own = torch.randn(17, generator=generator).to(dtype)
            for fraction in (0.0, 0.25, 0.5, 1.0):
                # Exact original implementation, not the new generic helper.
                delta = torch.zeros_like(own, dtype=torch.float32, device="cpu")
                active = []
                for feature in sorted(set(ids)):
                    coefficient = max(0.0, float(sparse.get(feature, 0.0)))
                    if coefficient == 0:
                        continue
                    removed = fraction * coefficient
                    delta -= removed * directions[feature].float().cpu()
                    active.append({
                        "feature_id": feature, "activation": coefficient, "removed": removed
                    })
                reference = (own.float().cpu() + delta).to(own.dtype)
                edited, actual_active = job.adaptive_suppression(
                    own, sparse, directions, ids, fraction
                )
                with self.subTest(dtype=dtype, fraction=fraction):
                    self.assertTrue(torch.equal(edited, reference))
                    self.assertEqual(actual_active, active)

    def test_random_active_control_matches_without_negative_coefficients(self):
        own, directions = torch.zeros(3), {i: torch.eye(3)[:, i] for i in range(3)}
        target, _ = job.adaptive_suppression(own, {0: 2.0}, directions, [0], 1.0)
        control, audit = job.random_active_control(
            own, {0: 2.0, 1: 3.0, 2: 3.0}, directions, [0], target, seed=42
        )
        self.assertTrue(audit["matched"])
        self.assertLessEqual(audit["scale"], 1)
        self.assertNotIn(0, audit["feature_ids"])
        torch.testing.assert_close((control - own).norm(), (target - own).norm())
        impossible, audit = job.random_active_control(
            own, {0: 2.0, 1: 1.0}, directions, [0], target, seed=42
        )
        self.assertIsNone(impossible)
        self.assertFalse(audit["matched"])
        self.assertIn("cannot_match", audit["reason"])
        impossible, audit = job.random_active_control(
            own,
            {0: 1.0, 1: 1.0, 2: 3.0},
            directions,
            [0, 1],
            own - torch.tensor([1.0, 1.0, 0.0]),
            seed=42,
        )
        self.assertIsNone(impossible)
        self.assertFalse(audit["count_matched"])
        self.assertIn("count_match", audit["reason"])

    def test_random_active_amplification_matches_count_norm_and_positive_direction(self):
        own = torch.zeros(4)
        directions = {i: torch.eye(4)[:, i] for i in range(4)}
        sparse = {0: 2.0, 1: 3.0, 2: 3.0, 3: -4.0}
        target, _ = job.adaptive_feature_edit(
            own, sparse, directions, [0], 1.0, operation="amplify"
        )
        control, audit = job.random_active_control(
            own, sparse, directions, [0], target, seed=42, operation="amplify"
        )
        self.assertTrue(audit["matched"])
        self.assertTrue(audit["count_matched"])
        self.assertEqual(audit["sae_operation"], "amplify")
        self.assertEqual(audit["target_active_count"], 1)
        self.assertEqual(audit["control_active_count"], 1)
        self.assertNotIn(0, audit["feature_ids"])
        self.assertNotIn(3, audit["feature_ids"])
        self.assertTrue(torch.all(control - own >= 0))
        torch.testing.assert_close((control - own).norm(), (target - own).norm())
        for active in audit["active_features"]:
            self.assertNotIn("removed", active)
            self.assertGreater(active["added"], 0)
            self.assertLessEqual(active["added"], active["activation"])
        impossible, audit = job.random_active_control(
            own, {0: 2.0, 1: 1.0}, directions, [0], target, seed=42, operation="amplify"
        )
        self.assertIsNone(impossible)
        self.assertFalse(audit["matched"])
        self.assertIn("cannot_match", audit["reason"])
        impossible, audit = job.random_active_control(
            own,
            {0: 1.0, 1: 1.0, 2: 3.0},
            directions,
            [0, 1],
            own + torch.tensor([1.0, 1.0, 0.0, 0.0]),
            seed=42,
            operation="amplify",
        )
        self.assertIsNone(impossible)
        self.assertFalse(audit["count_matched"])
        noop, audit = job.random_active_control(
            own, sparse, directions, [9], own, seed=42, operation="amplify"
        )
        self.assertTrue(torch.equal(noop, own))
        self.assertEqual(audit["active_features"], [])
        with self.assertRaises(ValueError):
            job.random_active_control(
                own, sparse, directions, [0], target, seed=42, operation="bad"
            )

    def test_heldout_feature_reading_and_overlap_keep_frozen_selection(self):
        pairs = [pair("a", "one", "discovery"), pair("held", "two", "heldout")]
        sparse = {
            "a_trap": {0: 1000.0},
            "a_clean": {},
            "held_trap": {0: 2.0},
            "held_clean": {0: 1.0},
        }
        selections = {
            "relation": {"members": [{"feature_id": 0}]},
            "premise": {"members": [{"feature_id": 0}, {"feature_id": 1}]},
            "empty": {"members": []},
        }
        trends = job.heldout_feature_trends(pairs, sparse, selections)
        relation = next(r for r in trends if r["source_type"] == "relation")
        self.assertEqual(relation["mean_group_contrast"], 1.0)
        self.assertEqual(relation["n_heldout_groups"], 1)
        overlap = next(
            r
            for r in job.feature_overlaps(selections)
            if r["source_type_a"] == "premise" and r["source_type_b"] == "relation"
        )
        self.assertEqual(overlap["shared_ids"], [0])
        self.assertEqual(overlap["jaccard"], 0.5)

    def test_mocked_pipeline_heldout_clean_and_identity(self):
        pairs = [
            pair("a", "one", "discovery"),
            pair("b", "two", "discovery"),
            pair("held", "three", "heldout"),
        ]
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Identity()])
        model.config = SimpleNamespace(_commit_hash="fixture")
        model.generation_config = SimpleNamespace(min_p=0.04)
        sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 2)
        config = {
            "run": {"name": "fixture"},
            "model": {
                "id": "fake",
                "layer": 0,
                "dtype": "float32",
                "block_path_template": "layers.{layer}",
            },
            "generation": {"seeds": [1, 2], "system_prompt": "numeric", "max_new_tokens": 8},
            "sae": {
                "repo_id": "fake",
                "top_n_per_type": 1,
                "min_group_support": 2,
                "fractions": [1.0],
                "random_seeds": [42],
            },
        }

        def generate(_model, _tokenizer, case, **kwargs):
            state = torch.tensor([2.0, 3.0, 0.0] if case.condition == "trap" else [0.0, 3.0, 0.0])
            output = model.layers[0](state.repeat(1, 3, 1))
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
            mock.patch.object(job, "load_toml", return_value=config),
            mock.patch.object(job, "load_cohort", return_value={"pairs": pairs}),
            mock.patch.object(job, "numeric_controls", return_value=[]),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
            mock.patch.object(
                job, "prepare_qwen_inputs", return_value={"input_ids": torch.tensor([[1, 2, 3]])}
            ),
            mock.patch.object(
                job, "generate_qwen_text_response", side_effect=generate
            ) as generator,
        ):
            destination = job.run(Path("unused"), Path(tmp))
            summary = json.loads((destination / "summary.json").read_text())
            rows = json.loads((destination / "responses.json").read_text())
            self.assertEqual(summary["identity_mismatches"], 0)
            self.assertEqual(summary["n_baselines"], 12)
            self.assertEqual(summary["n_interventions"], 24)
            self.assertEqual(summary["effective_generation_policy"]["mode"], "sampled")
            self.assertEqual(summary["sae_operation"], "suppress")
            self.assertTrue(all(row["sae_operation"] == "suppress" for row in rows))
            self.assertEqual(summary["effective_generation_policy"]["min_p"], 0.04)
            self.assertFalse(summary["effective_generation_policy"]["model_training"])
            self.assertTrue(all(call.kwargs["do_sample"] for call in generator.call_args_list))
            self.assertTrue(
                all(
                    call.kwargs["generation_kwargs"] == {"num_beams": 1}
                    for call in generator.call_args_list
                )
            )
            suppression = [r for r in rows if r["arm"] == "suppress"]
            self.assertEqual({r["split"] for r in suppression}, {"heldout"})
            self.assertTrue(all(r["answer_label"] == "correct" for r in suppression))
            self.assertTrue(
                any(r["condition"] == "clean" and r["generation_reused_noop"] for r in suppression)
            )
            selected = summary["selections"]["relation"]
            self.assertEqual(selected["discovery_groups"], ["one", "two"])
            self.assertEqual(selected["members"][0]["feature_id"], 0)
            self.assertTrue((destination / "edit_deltas.pt").exists())
            self.assertTrue((destination / "progress.json").exists())
            bank_path = Path(tmp) / "bank.json"
            bank_path.write_text(
                json.dumps(
                    {
                        "model_id": "fake",
                        "layer": 0,
                        "sae_repo_id": "fake",
                        "selections": {
                            "frozen_premise": {
                                "source_type": "frozen_premise",
                                "members": [{"feature_id": 0, "original_rank": 7}],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            config["sae"]["feature_bank_path"] = str(bank_path)
            with mock.patch.object(
                job,
                "discover_type_features",
                side_effect=AssertionError("Confirmation must not rerank"),
            ):
                destination = job.run(Path("unused"), Path(tmp))
            confirmation = json.loads((destination / "summary.json").read_text())
            self.assertEqual(confirmation["selection_mode"], "frozen_confirmation")
            self.assertEqual(
                confirmation["selections"]["frozen_premise"]["members"][0]["original_rank"], 7
            )
            self.assertTrue((destination / "feature_bank_source.json").exists())
            selection_path = Path(tmp) / "cases.json"
            selection_path.write_text(json.dumps({"case_ids": ["held_trap", "held_clean"]}))
            config["probe"] = {
                "case_selection_path": str(selection_path),
                "evaluation_role": "development",
            }
            destination = job.run(Path("unused"), Path(tmp))
            chunk = json.loads((destination / "summary.json").read_text())
            self.assertEqual(chunk["n_cases"], 2)
            self.assertEqual(chunk["n_pairs"], 1)
            self.assertEqual(chunk["n_baselines"], 4)
            self.assertEqual(chunk["evaluation_role"], "development")
            self.assertEqual(chunk["original_n_cases"], 6)
            self.assertTrue(
                all(
                    row["evaluation_role"] == "development"
                    for row in json.loads((destination / "responses.json").read_text())
                )
            )
            self.assertTrue(
                all(
                    row["known_development"] and not row["source_known_development"]
                    for row in json.loads((destination / "responses.json").read_text())
                )
            )
            config["generation"].update({"do_sample": False, "temperature": 0, "seeds": [1]})
            generator.reset_mock()
            destination = job.run(Path("unused"), Path(tmp))
            greedy = json.loads((destination / "summary.json").read_text())
            self.assertEqual(greedy["n_baselines"], 2)
            policy = greedy["effective_generation_policy"]
            self.assertEqual(policy["mode"], "greedy")
            self.assertEqual(policy["generation_seeds"], [1])
            self.assertIsNone(policy["temperature"])
            self.assertIsNone(policy["min_p"])
            self.assertTrue(
                all(
                    not call.kwargs["do_sample"]
                    and call.kwargs["generation_kwargs"] == {"num_beams": 1}
                    for call in generator.call_args_list
                )
            )
            greedy_rows = json.loads((destination / "responses.json").read_text())
            self.assertTrue(
                all(row["effective_generation_policy"] == policy for row in greedy_rows)
            )
            self.assertTrue(any(row["generation_reused_noop"] for row in greedy_rows))
            for filename in ("runtime.json", "config_snapshot.json"):
                saved = json.loads((destination / filename).read_text())
                self.assertEqual(saved["effective_generation_policy"], policy)
            self.assertEqual(config["sae"]["random_seeds"], [42])
            config["generation"] = {
                "seeds": [1, 2], "system_prompt": "numeric", "max_new_tokens": 8
            }
            config["probe"] = {"baseline_only": True}
            destination = job.run(Path("unused"), Path(tmp))
            summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(summary["n_baselines"], 12)
            self.assertEqual(summary["n_interventions"], 0)
            self.assertIsNone(summary["identity_mismatches"])
            self.assertEqual(summary["mode"], "baseline_only")
            self.assertEqual(
                json.loads((destination / "progress.json").read_text())["stage"], "complete"
            )
        self.assertFalse(model.layers[0]._forward_hooks)

    def test_mocked_amplification_uses_frozen_bank_positive_controls_and_greedy(self):
        pairs = [pair("active", "one", "heldout"), pair("inactive", "two", "heldout")]
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Identity()])
        model.config = SimpleNamespace(_commit_hash="fixture")
        model.generation_config = SimpleNamespace(min_p=0.04)
        sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 2)
        config = {
            "run": {"name": "amplify_fixture"},
            "model": {
                "id": "fake", "layer": 0, "dtype": "float32",
                "block_path_template": "layers.{layer}",
            },
            "generation": {
                "seeds": [7], "system_prompt": "numeric", "max_new_tokens": 8,
                "do_sample": False, "temperature": 0,
            },
            "sae": {
                "repo_id": "fake", "operation": "amplify", "fractions": [1.0],
                "random_seeds": [42],
            },
        }

        def generate(_model, _tokenizer, case, **kwargs):
            coefficient = 0.0 if case.case_id.startswith("inactive") else (
                4.0 if case.condition == "trap" else 2.0
            )
            state = torch.tensor([coefficient, 3.0, 0.0])
            output = model.layers[0](state.repeat(1, 3, 1))
            answer = "2" if float(output[0, -1, 0]) > 3 else "3"
            return QwenTextResponse(
                model_id="fake", case_id=case.case_id, family=case.family,
                enable_thinking=False, prompt=case.prompt, correct_answer="3", lure_answer="2",
                raw_text=answer + "<|im_end|>", thinking="", answer=answer,
                answer_label="correct" if answer == "3" else "lure",
                input_tokens=3, output_tokens=2, elapsed_seconds=0.1, seed=kwargs["seed"],
                hit_max_tokens=False, reasoning_tokens=0,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(job, "load_toml", return_value=config),
            mock.patch.object(job, "load_cohort", return_value={"pairs": pairs}),
            mock.patch.object(job, "numeric_controls", return_value=[]),
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
            mock.patch.object(
                job, "prepare_qwen_inputs", return_value={"input_ids": torch.tensor([[1, 2, 3]])}
            ),
            mock.patch.object(
                job, "generate_qwen_text_response", side_effect=generate
            ) as generator,
            mock.patch.object(
                job, "discover_type_features", side_effect=AssertionError("Frozen bank only")
            ),
        ):
            bank_path = Path(tmp) / "bank.json"
            bank_path.write_text(
                json.dumps({
                    "model_id": "fake", "layer": 0, "sae_repo_id": "fake",
                    "selections": {
                        "cat_group": {
                            "source_type": "cat_group",
                            "members": [{"feature_id": 0, "original_rank": 3}],
                        }
                    },
                }),
                encoding="utf-8",
            )
            config["sae"]["feature_bank_path"] = str(bank_path)
            config["provenance"] = {
                "feature_bank_path": str(bank_path),
                "feature_bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            }
            destination = job.run(Path("unused"), Path(tmp))
            summary = json.loads((destination / "summary.json").read_text())
            rows = json.loads((destination / "responses.json").read_text())
            audit = json.loads((destination / "random_active_audit.json").read_text())
            self.assertEqual(summary["selection_mode"], "frozen_confirmation")
            self.assertEqual(summary["selections"]["cat_group"]["members"][0]["original_rank"], 3)
            self.assertEqual(summary["sae_operation"], "amplify")
            self.assertEqual(summary["effective_generation_policy"]["mode"], "greedy")
            self.assertEqual(summary["identity_mismatches"], 0)
            receipt = json.loads((destination / "provenance_validation.json").read_text())
            self.assertEqual(
                receipt["feature_bank"]["sha256"], config["provenance"]["feature_bank_sha256"]
            )
            self.assertTrue(all(row["sae_operation"] == "amplify" for row in rows))
            self.assertTrue(all(not call.kwargs["do_sample"] for call in generator.call_args_list))
            self.assertTrue(all(
                call.kwargs["generation_kwargs"] == {"num_beams": 1}
                for call in generator.call_args_list
            ))
            main = [row for row in rows if row["arm"] == "amplify"]
            self.assertEqual(len(main), 4)
            active_clean = next(row for row in main if row["case_id"] == "active_clean")
            self.assertEqual(active_clean["baseline_label"], "correct")
            self.assertEqual(active_clean["answer_label"], "lure")
            self.assertEqual(active_clean["active_features"], [
                {"feature_id": 0, "activation": 2.0, "added": 2.0}
            ])
            for row in main:
                if row["case_id"].startswith("inactive"):
                    self.assertTrue(row["generation_reused_noop"])
                    self.assertEqual(row["prefill_patch_count"], 0)
                    self.assertEqual(row["raw_text"], row["baseline_raw_text"])
            random_clean = next(
                row for row in rows
                if row["case_id"] == "active_clean" and row["arm"] == "random_active_42"
            )
            self.assertEqual(random_clean["answer_label"], "correct")
            self.assertEqual(random_clean["control_metadata"]["sae_operation"], "amplify")
            self.assertEqual(random_clean["active_features"], [
                {"feature_id": 1, "activation": 3.0, "added": 2.0}
            ])
            self.assertTrue(all(row["sae_operation"] == "amplify" for row in audit))
            for filename in ("runtime.json", "config_snapshot.json", "summary.json"):
                saved = json.loads((destination / filename).read_text())
                self.assertEqual(saved["sae_operation"], "amplify")
            clean_summary = next(
                row for row in summary["per_case"]
                if row["case_id"] == "active_clean" and row["arm"] == "amplify"
            )
            self.assertEqual(clean_summary["correct_to_lure"], 1)
            self.assertEqual(clean_summary["correct_to_wrong"], 1)
        self.assertFalse(model.layers[0]._forward_hooks)

    def test_provenance_failure_precedes_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "bank.json"
            asset.write_text("{}", encoding="utf-8")
            config = {
                "sae": {"feature_bank_path": str(asset)},
                "provenance": {"feature_bank_path": str(asset), "feature_bank_sha256": "0" * 64},
            }
            with (
                mock.patch.object(job, "load_toml", return_value=config),
                mock.patch.object(job, "load_qwen_text_generation_model") as loader,
                self.assertRaisesRegex(ValueError, "SHA256 mismatch"),
            ):
                job.run(Path("unused"), Path(tmp) / "output")
            loader.assert_not_called()
            self.assertFalse((Path(tmp) / "output").exists())


if __name__ == "__main__":
    unittest.main()
