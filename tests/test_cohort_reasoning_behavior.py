from __future__ import annotations

import copy
import hashlib
import json
import re
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from experiments.jobs import cohort_reasoning_behavior as job
from mindscopex_analysis.generation import QwenTextResponse
from tests.test_sae_type_intervention import pair


def response(*, thinking=False, raw="3<|im_end|>", answer="3", truncated=False):
    return QwenTextResponse(
        model_id="fake",
        case_id="fixture",
        family="relation",
        enable_thinking=thinking,
        prompt="fixture",
        correct_answer="3",
        lure_answer="2",
        raw_text=raw,
        thinking="Compute three." if thinking else "",
        answer=answer,
        answer_label="correct",
        input_tokens=20,
        output_tokens=12 if thinking else 2,
        elapsed_seconds=0.5,
        seed=1,
        hit_max_tokens=truncated,
        reasoning_tokens=8 if thinking else 0,
    )


class CohortReasoningBehaviorTests(unittest.TestCase):
    def fixture(self):
        config = {
            "run": {"name": "fixture", "resume": True},
            "model": {"id": "fake", "dtype": "float32"},
            "generation": {"seeds": [1, 2], "enable_thinking": [False, True],
                           "max_new_tokens": 64, "thinking_max_new_tokens": 2048},
            "probe": {},
        }
        cohort = {"pairs": [pair("a", "one", "discovery"), pair("held", "two", "heldout")]}
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture"), eval=lambda: None)

        def generate(_model, _tokenizer, case, **kwargs):
            thinking = kwargs["enable_thinking"]
            return replace(
                response(thinking=thinking, raw="<think>Compute.</think>3" if thinking else "3"),
                case_id=case.case_id, family=case.family, prompt=case.prompt, seed=kwargs["seed"],
            )
        return config, cohort, model, generate

    def test_generation_policy_preserves_sampling_and_rejects_misleading_greedy_settings(self):
        config, _, _, _ = self.fixture()
        gen = config["generation"]
        self.assertTrue(job.effective_generation_policy(gen)["do_sample"])
        for field, value in (("do_sample", "false"), ("num_beams", True),
                             ("num_beams", 2), ("temperature", 0.7)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                job.effective_generation_policy({**gen, field: value})
        with self.assertRaisesRegex(ValueError, "exactly one seed"):
            job.effective_generation_policy({**gen, "do_sample": False})
        policy = job.effective_generation_policy(
            {**gen, "seeds": [1], "do_sample": False, "num_beams": 1, "temperature": 0}
        )
        self.assertEqual(policy["decoding"], "greedy")
        self.assertIsNone(policy["temperature"])

    def test_greedy_exact_attempt_retry_records_actual_policy_and_one_beam(self):
        config, cohort, model, generate = self.fixture()
        config["generation"].update(seeds=[2], do_sample=False, num_beams=1,
                                    temperature=0, enable_thinking=[True])
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)
              as generation):
            selection = Path(tmp) / "selection.json"
            job.write_json(selection, {"case_ids": ["a_trap"], "attempt_keys": [
                {"case_id": "a_trap", "enable_thinking": True, "seed": 2}]})
            config["probe"]["case_selection_path"] = str(selection)
            destination = job.run(Path("unused"), Path(tmp))
            self.assertEqual(generation.call_count, 1)
            self.assertFalse(generation.call_args.kwargs["do_sample"])
            self.assertEqual(generation.call_args.kwargs["generation_kwargs"], {"num_beams": 1})
            for filename in ("summary.json", "runtime.json"):
                saved = json.loads((destination / filename).read_text())
                self.assertEqual(saved["effective_generation_policy"]["decoding"], "greedy")
            rows = json.loads((destination / "baselines.json").read_text())
            self.assertEqual(rows[0]["effective_generation_policy"]["num_beams"], 1)
            manifest = json.loads((destination / "checkpoint_manifest.json").read_text())
            self.assertFalse(manifest["identity"]["settings"]["effective_generation_policy"]
                             ["do_sample"])
            # A missing historical sampling declaration can never become greedy.
            rows[0].pop("effective_generation_policy")
            job.write_json(destination / "baselines.json", rows)
            generation.reset_mock()
            with self.assertRaisesRegex(ValueError, "decoding policy mismatch"):
                job.run(Path("unused"), Path(tmp))
            generation.assert_not_called()

    def test_original_sampling_manifest_remains_compatible_only_with_sampling(self):
        config, cohort, _, _ = self.fixture()
        cases, metadata = job.cohort_cases(cohort)
        manifest = job.checkpoint_manifest(config, cases, metadata)
        old = copy.deepcopy(manifest)
        old["identity"]["settings"].pop("effective_generation_policy")
        encoded = json.dumps(old["identity"], ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"))
        old["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
        self.assertTrue(job.checkpoint_manifest_matches(old, manifest))
        config["generation"].update(do_sample=False, seeds=[1])
        greedy = job.checkpoint_manifest(config, cases, metadata)
        self.assertFalse(job.checkpoint_manifest_matches(old, greedy))

    def test_atomic_checkpoint_retries_replace_without_truncating_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baselines.json"
            job.write_json(path, ["old"])
            real_replace = job.os.replace
            with (
                mock.patch.object(job.os, "replace", side_effect=[PermissionError(), real_replace])
                as replace_mock,
                mock.patch.object(job.time, "sleep"),
            ):
                # Return values cannot invoke real_replace; explicitly exercise
                # one denied replace and then forward to the actual syscall.
                count = 0

                def intermittent(source, destination):
                    nonlocal count
                    count += 1
                    if count == 1:
                        self.assertEqual(json.loads(path.read_text()), ["old"])
                        raise PermissionError("sharing violation")
                    return real_replace(source, destination)

                replace_mock.side_effect = intermittent
                job.write_json(path, ["new"])
            self.assertEqual(json.loads(path.read_text()), ["new"])
            with (mock.patch.object(job.os, "replace", side_effect=PermissionError()),
                  mock.patch.object(job.time, "sleep")):
                with self.assertRaises(PermissionError):
                    job.write_json(path, ["lost"], replace_attempts=2)
            self.assertEqual(json.loads(path.read_text()), ["new"])
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_crash_midcase_resumes_exact_missing_keys_and_complete_run_skips_model_load(self):
        config, cohort, model, generate = self.fixture()
        calls = 0

        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise RuntimeError("simulated GPU disconnect")
            return generate(*args, **kwargs)

        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None))
              as load_model,
              mock.patch.object(job, "generate_qwen_text_response", side_effect=interrupted)
              as generation):
            destination = Path(tmp) / "fixture"
            with self.assertRaisesRegex(RuntimeError, "disconnect"):
                job.run(Path("unused"), Path(tmp))
            saved = json.loads((destination / "baselines.json").read_text())
            self.assertEqual(len(saved), 3)
            progress = json.loads((destination / "progress.json").read_text())
            self.assertEqual(progress["completed"], 3)
            old_keys = {job.completed_key(row) for row in saved}
            generation.side_effect = generate
            generation.reset_mock()
            job.run(Path("unused"), Path(tmp))
            self.assertEqual(generation.call_count, 13)
            new_keys = {(call.args[2].case_id, call.kwargs["enable_thinking"], call.kwargs["seed"])
                        for call in generation.call_args_list}
            self.assertTrue(old_keys.isdisjoint(new_keys))
            rows = json.loads((destination / "baselines.json").read_text())
            self.assertEqual(len(rows), len({job.completed_key(row) for row in rows}))
            summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(
                (summary["resumed_responses"], summary["new_responses_this_invocation"]), (3, 13)
            )
            generation.reset_mock()
            load_model.reset_mock()
            job.run(Path("unused"), Path(tmp))
            generation.assert_not_called()
            load_model.assert_not_called()

    def test_resume_rejects_changed_identity_before_writes_or_gpu_load(self):
        config, cohort, model, generate = self.fixture()
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config) as load_config,
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None))
              as load_model,
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)):
            destination = job.run(Path("unused"), Path(tmp))
            baseline = (destination / "baselines.json").read_bytes()
            snapshot = (destination / "config_snapshot.json").read_bytes()
            for mutation in ("model", "budget", "seeds", "modes", "system"):
                changed = copy.deepcopy(config)
                if mutation == "model":
                    changed["model"]["id"] = "another-model"
                elif mutation == "budget":
                    changed["generation"]["thinking_max_new_tokens"] = 8192
                elif mutation == "seeds":
                    changed["generation"]["seeds"] = [1, 3]
                elif mutation == "modes":
                    changed["generation"]["enable_thinking"] = [False]
                else:
                    changed["generation"]["system_prompt"] = "Different instruction"
                load_config.return_value = changed
                load_model.reset_mock()
                with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "changed"):
                    job.run(Path("unused"), Path(tmp))
                load_model.assert_not_called()
                self.assertEqual((destination / "baselines.json").read_bytes(), baseline)
                self.assertEqual((destination / "config_snapshot.json").read_bytes(), snapshot)
            load_config.return_value = config
            for field in ("prompt", "correct_answer"):
                previous = cohort["pairs"][0]["trap"][field]
                if field == "prompt":
                    cohort["pairs"][0]["trap"][field] = "A changed question"
                else:
                    # Preserve same-answer pairing to isolate the resume guard.
                    cohort["pairs"][0]["trap"][field] = "4"
                    cohort["pairs"][0]["clean"][field] = "4"
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed"):
                    job.run(Path("unused"), Path(tmp))
                cohort["pairs"][0]["trap"][field] = previous
                if field == "correct_answer":
                    cohort["pairs"][0]["clean"][field] = previous

    def test_resume_rejects_duplicate_unconfigured_corrupt_and_incomplete_records(self):
        config, cohort, model, generate = self.fixture()
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None))
              as load_model,
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)):
            destination = job.run(Path("unused"), Path(tmp))
            rows = json.loads((destination / "baselines.json").read_text())
            bad_rows = [[rows[0], rows[0]], [{**rows[0], "seed": 99}],
                        [{**rows[0], "enable_thinking": 0}],
                        [{**rows[0], "seed": True}],
                        [{**rows[0], "raw_text": None}],
                        [{**rows[0], "scoring_status": "pending"}]]
            for bad in bad_rows:
                job.write_json(destination / "baselines.json", bad)
                load_model.reset_mock()
                with self.subTest(bad=bad[0].get("seed")), self.assertRaises(ValueError):
                    job.run(Path("unused"), Path(tmp))
                load_model.assert_not_called()
            (destination / "baselines.json").write_text("[unfinished", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                job.run(Path("unused"), Path(tmp))

    def test_legacy_and_explicit_source_resume_keep_saved_attempts(self):
        config, cohort, model, generate = self.fixture()
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)
              as generation):
            source = job.run(Path("unused"), Path(tmp))
            rows = json.loads((source / "baselines.json").read_text())
            job.write_json(source / "baselines.json", rows[:3])
            (source / "checkpoint_manifest.json").unlink()
            config["run"].update(name="continued", resume_from=str(source))
            generation.reset_mock()
            destination = job.run(Path("unused"), Path(tmp))
            self.assertEqual(generation.call_count, 13)
            self.assertEqual(len(json.loads((source / "baselines.json").read_text())), 3)
            self.assertEqual(len(json.loads((destination / "baselines.json").read_text())), 16)
            self.assertTrue((destination / "checkpoint_manifest.json").exists())

    def test_exact_attempt_allowlist_retries_only_requested_truncated_seed(self):
        config, cohort, model, generate = self.fixture()
        config["generation"]["enable_thinking"] = True
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)
              as generation):
            selection = Path(tmp) / "selection.json"
            job.write_json(selection, {"case_ids": ["a_trap"], "attempt_keys": [
                {"case_id": "a_trap", "enable_thinking": True, "seed": 2}]})
            config["probe"]["case_selection_path"] = str(selection)
            destination = job.run(Path("unused"), Path(tmp))
            self.assertEqual(generation.call_count, 1)
            self.assertEqual(generation.call_args.kwargs["seed"], 2)
            self.assertEqual(json.loads((destination / "progress.json").read_text())["total"], 1)
            cases, _ = job.cohort_cases(cohort)
            for attempts in ([], [{"case_id": "a_trap", "enable_thinking": True, "seed": 99}],
                             [{"case_id": "a_trap", "enable_thinking": 1, "seed": 2}]):
                with self.assertRaises(ValueError):
                    job.requested_response_keys(config, cases[:1], {"attempt_keys": attempts})

    def test_model_revision_mismatch_prevents_mixing_partial_generation(self):
        config, cohort, model, generate = self.fixture()
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(job, "load_toml", return_value=config),
              mock.patch.object(job, "load_cohort", return_value=cohort),
              mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
              mock.patch.object(job, "generate_qwen_text_response", side_effect=generate)
              as generation):
            destination = job.run(Path("unused"), Path(tmp))
            rows = json.loads((destination / "baselines.json").read_text())
            job.write_json(destination / "baselines.json", rows[:3])
            model.config._commit_hash = "different-weights"
            generation.reset_mock()
            with self.assertRaisesRegex(ValueError, "revision changed"):
                job.run(Path("unused"), Path(tmp))
            generation.assert_not_called()
            self.assertEqual(json.loads((destination / "baselines.json").read_text()), rows[:3])

    def test_case_allowlist_accepts_partial_pair_but_rejects_unknown_empty_and_duplicate(self):
        cases, metadata = job.cohort_cases({"pairs": [pair("a", "one", "discovery")]})
        selected, selected_meta = job.select_case_allowlist(
            cases, metadata, {"case_ids": ["a_trap"]}
        )
        self.assertEqual([c.case_id for c in selected], ["a_trap"])
        self.assertEqual(set(selected_meta), {"a_trap"})
        for selection in (
            {"case_ids": []},
            {"case_ids": ["unknown"]},
            {"case_ids": ["a_trap", "a_trap"]},
            {"case_ids": "a_trap"},
        ):
            with self.assertRaises(ValueError):
                job.select_case_allowlist(cases, metadata, selection)

    def test_on_scores_whole_final_answer_not_numbers_inside_reasoning(self):
        r = response(
            thinking=True, raw="<think>The result is 3, not 2.</think>2<|im_end|>", answer="2"
        )
        row = job.numeric_behavior_row(r)
        self.assertEqual(row["answer_label"], "lure")
        self.assertEqual(row["scored_text"], "2")
        self.assertTrue(row["valid_complete_answer"])
        r = replace(r, answer="Answer: 3")
        self.assertEqual(job.numeric_behavior_row(r)["answer_label"], "invalid")

    def test_off_rejects_empty_think_blocks_and_substring_numbers(self):
        row = job.numeric_behavior_row(response(raw="<think></think>3<|im_end|>"))
        self.assertEqual(row["scoring_status"], "invalid_protocol")
        self.assertTrue(row["raw_contains_think_open"])
        row = job.numeric_behavior_row(response(raw="30<|im_end|>", answer="30"))
        self.assertEqual(row["answer_label"], "other")
        self.assertTrue(row["valid_complete_answer"])

    def test_budget_exhaustion_never_counts_correct_even_if_final_digits_exist(self):
        row = job.numeric_behavior_row(
            response(thinking=True, raw="<think>Compute.</think>3", truncated=True)
        )
        self.assertEqual(row["strict_final_label"], "correct")
        self.assertEqual(row["answer_label"], "truncated")
        self.assertFalse(row["valid_complete_answer"])
        r = response(thinking=True, raw="<think>Unfinished 3", answer="", truncated=True)
        self.assertEqual(job.numeric_behavior_row(r)["scoring_status"], "truncated")

    def test_pair_changes_keep_invalids_distinct_from_completed_wrong(self):
        off = {
            **job.numeric_behavior_row(response(raw="2", answer="2")),
            "target_type": "role",
            "semantic_group": "one",
            "condition": "trap",
        }
        on = {
            **job.numeric_behavior_row(response(thinking=True, raw="<think>Compute.</think>3")),
            "target_type": "role",
            "semantic_group": "one",
            "condition": "trap",
        }
        changes = job.paired_mode_changes([off, on])
        self.assertTrue(changes[0]["lure_to_correct"])
        self.assertFalse(changes[0]["correct_to_wrong"])
        summary = job.summarize_behavior([off, on], ("target_type",))
        self.assertEqual(summary[0]["n_responses"], 2)
        self.assertEqual(summary[0]["n_cases"], 1)
        self.assertEqual(summary[0]["n_semantic_groups"], 1)

    def test_mocked_both_modes_pipeline_checkpoints_and_empty_interventions(self):
        config = {
            "run": {"name": "fixture"},
            "model": {"id": "fake", "dtype": "float32"},
            "generation": {
                "seeds": [1, 2],
                "enable_thinking": [False, True],
                "max_new_tokens": 64,
                "thinking_max_new_tokens": 2048,
            },
            "probe": {"include_role_extension": True},
        }
        cohort = {"pairs": [pair("a", "one", "discovery"), pair("held", "two", "heldout")]}
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture"), eval=lambda: None)

        def generate(_model, _tokenizer, case, **kwargs):
            thinking = kwargs["enable_thinking"]
            answer = "2" if case.condition == "trap" and not thinking else "3"
            raw = f"<think>Compute.</think>{answer}" if thinking else answer
            return replace(
                response(thinking=thinking, raw=raw, answer=answer),
                case_id=case.case_id,
                family=case.family,
                prompt=case.prompt,
                seed=kwargs["seed"],
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(job, "load_toml", return_value=config),
            mock.patch.object(job, "load_cohort", return_value=cohort) as load,
            mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
            mock.patch.object(
                job, "generate_qwen_text_response", side_effect=generate
            ) as generation,
        ):
            destination = job.run(Path("unused"), Path(tmp))
            rows = json.loads((destination / "baselines.json").read_text())
            summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(len(rows), 16)
            self.assertEqual(summary["n_interventions"], 0)
            self.assertEqual(summary["paired_n"], 8)
            self.assertEqual(summary["paired_lure_to_correct"], 4)
            self.assertIsNone(summary["identity_mismatches"])
            self.assertEqual(json.loads((destination / "responses.json").read_text()), [])
            self.assertEqual(
                json.loads((destination / "progress.json").read_text())["stage"], "complete"
            )
            load.assert_called_once_with(seed=20261004, include_role_extension=True)
            budgets = {call.kwargs["max_new_tokens"] for call in generation.call_args_list}
            self.assertEqual(budgets, {64, 2048})
            selection_path = Path(tmp) / "selected.json"
            selection_path.write_text(json.dumps({"case_ids": ["held_trap"]}), encoding="utf-8")
            config["probe"]["case_selection_path"] = str(selection_path)
            config["generation"]["enable_thinking"] = True
            config["generation"]["thinking_max_new_tokens"] = 8192
            generation.reset_mock()
            destination = job.run(Path("unused"), Path(tmp))
            selected_rows = json.loads((destination / "baselines.json").read_text())
            selected_summary = json.loads((destination / "summary.json").read_text())
            self.assertEqual(len(selected_rows), 2)
            self.assertEqual({r["case_id"] for r in selected_rows}, {"held_trap"})
            self.assertEqual(selected_summary["n_pairs"], 1)
            self.assertEqual(selected_summary["n_semantic_groups"], 1)
            self.assertEqual(selected_summary["original_n_cases"], 4)
            self.assertEqual(generation.call_count, 2)
            self.assertEqual(
                {call.kwargs["max_new_tokens"] for call in generation.call_args_list}, {8192}
            )


class ResearchCommonDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asset = job.ROOT / "experiments/assets/research_20261006_common_dev_cohort.json"
        cls.cohort = json.loads(cls.asset.read_text(encoding="utf-8"))

    def test_four_types_same_answer_complete_pairs_and_groupwise_development_splits(self):
        cases, metadata = job.cohort_cases(self.cohort)
        self.assertEqual((len(cases), len(self.cohort["pairs"])), (60, 30))
        self.assertEqual(len({pair["pair_id"] for pair in self.cohort["pairs"]}), 30)
        counts = Counter(pair["primary_type"] for pair in self.cohort["pairs"])
        self.assertEqual(dict(counts), {"relation": 8, "premise": 8, "role": 8, "familiar": 6})
        splits = defaultdict(set)
        for pair_row in self.cohort["pairs"]:
            splits[pair_row["semantic_group"]].add(pair_row["split"])
            self.assertEqual(pair_row["evaluation_role"], "development")
            for condition in ("trap", "clean"):
                row = pair_row[condition]
                self.assertEqual(row["evaluation_role"], "development")
                self.assertEqual(row["split"], pair_row["split"])
                self.assertEqual(row["prompt"], row["question"] + "\nAnswer:")
            self.assertEqual(pair_row["trap"]["correct_answer"],
                             pair_row["clean"]["correct_answer"])
            if pair_row["dataset"] == "role_target_extension_dev_20261004":
                self.assertIn("no labeled lure", pair_row["behavior_evidence_note"])
        self.assertEqual(len(splits), 28)
        self.assertTrue(all(len(value) == 1 for value in splits.values()))
        self.assertEqual({row["semantic_group"] for row in metadata.values()}, set(splits))
        for pair_row in self.cohort["pairs"]:
            if pair_row["semantic_group"] in {
                "lily_changed_interval_or_target", "sock_specific_colour"
            }:
                self.assertEqual((pair_row["source_split"], pair_row["split"]),
                                 ("discovery", "heldout"))
                self.assertEqual(pair_row["development_split"], "validation")

    def test_added_source_traps_are_verbatim_and_ground_truth_independently_derivable(self):
        added = [pair_row for pair_row in self.cohort["pairs"]
                 if pair_row["dataset"] == "research_20261006_relation_source_twins"]
        self.assertEqual(len(added), 5)
        self.assertEqual(len({row["semantic_group"] for row in added}), 5)
        for row in added:
            provenance = row["source_provenance"]
            path = job.ROOT / provenance["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), provenance["sha256"])
            source = json.loads(path.read_text(encoding="utf-8"))
            original = next(case for case in source["cases"]
                            if case["case_id"] == provenance["case_id"])
            self.assertEqual(original["question"], row["trap"]["source_question"])
            for label in ("correct_answer", "lure_answer"):
                self.assertEqual(Decimal(original[label].split()[0]), Decimal(row["trap"][label]))
            # Same explicit numeric facts are kept; this does not assert that
            # lexical form, sequence length, or all presuppositions are equal.
            def numeric_facts(question):
                return sorted(re.findall(r"\d+(?:\.\d+)?", question))
            self.assertEqual(numeric_facts(row["trap"]["question"]),
                             numeric_facts(row["clean"]["question"]))
            specification = row["ground_truth_derivation"]
            kind = specification["kind"]
            if kind == "shared_rate":
                answer = Decimal(1) / sum(Decimal(1) / days
                                         for days in specification["solo_days"])
            elif kind == "overlapping_ranks":
                answer = specification["from_high"] + specification["from_low"] - 1
            elif kind == "trade_profit":
                answer = sum(specification["sales"]) - sum(specification["purchases"])
            elif kind == "event_intervals":
                answer = (Decimal(specification["reference_seconds"])
                          * (specification["target_event_count"] - 1)
                          / (specification["reference_event_count"] - 1))
            elif kind == "sequential_percent":
                answer = (Decimal(specification["initial"])
                          * (1 - Decimal(specification["drop_percent"]) / 100)
                          * (1 + Decimal(specification["rise_percent"]) / 100))
            else:
                self.fail(f"Unknown ground-truth mechanism: {kind}")
            self.assertEqual(Decimal(answer), Decimal(row["trap"]["correct_answer"]))
            self.assertIn("Local", provenance["clean_authorship"])

    def test_clean_rewrites_remove_solution_leakage_and_unit_output_conflicts(self):
        prohibited = ("p + $100", "one minute before full coverage", "moves back one place",
                      "Kai is ahead of Nia again", "Tavi is ahead of Sol", "a fourth man")
        for pair_row in self.cohort["pairs"]:
            for phrase in prohibited:
                self.assertNotIn(phrase, pair_row["clean"]["question"])
            for condition in ("trap", "clean"):
                row = pair_row[condition]
                self.assertIsInstance(row["source_question"], str)
                self.assertTrue(row["source_question"])
                self.assertNotRegex(row["question"], r"Answer (?:in|as a number followed by)")
                self.assertTrue(row["question"].endswith("Give one number only.")
                                or row["question"].endswith("without writing the unit."))
                if row["output_unit"]:
                    self.assertIn(row["output_unit"], row["question"])
        self.assertFalse(self.cohort["prompt_review"]["behavior_verified_after_rewrite"])

    def test_chunks_are_complete_disjoint_and_primary_model_configs_are_matched(self):
        cases, metadata = job.cohort_cases(self.cohort)
        selected_ids = []
        for chunk in range(1, 6):
            suffix = f"{chunk:02d}"
            selection_path = job.ROOT / (
                f"experiments/assets/research_20261006_common_dev_chunk{suffix}.json"
            )
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            selected, selected_meta = job.select_case_allowlist(cases, metadata, selection)
            self.assertEqual(len(selected), 12)
            self.assertEqual(len({case.pair_id for case in selected}), 6)
            self.assertEqual({row["target_type"] for row in selected_meta.values()},
                             {"relation", "premise", "role", "familiar"})
            self.assertFalse(selection["behavior_results_used_for_selection"])
            selected_ids.extend(case.case_id for case in selected)
            primary_settings = []
            for size in ("9b", "27b", "0p8b", "2b", "4b", "35b_a3b"):
                path = job.ROOT / "experiments/configs" / (
                    f"research_20261006_behavior_{size}_common_chunk{suffix}_budget2048.toml"
                )
                config = job.load_toml(path)
                self.assertTrue(config["run"]["resume"])
                self.assertEqual(job.ROOT / config["probe"]["cohort_path"], self.asset)
                self.assertEqual(job.ROOT / config["probe"]["case_selection_path"], selection_path)
                settings = job.execution_settings(config)
                self.assertEqual(settings["modes"], [False, True])
                self.assertEqual(settings["budgets"], {"False": 64, "True": 2048})
                primary = size in {"9b", "27b"}
                self.assertEqual(settings["seeds"], [400, 401, 402, 403] if primary else [400, 401])
                if primary:
                    settings.pop("model")
                    primary_settings.append(settings)
                    retry = job.load_toml(path.with_name(
                        path.name.replace("budget2048", "budget8192_retry")))
                    self.assertIs(retry["generation"]["enable_thinking"], True)
                    self.assertEqual(retry["generation"]["thinking_max_new_tokens"], 8192)
                    self.assertEqual(retry["generation"]["seeds"], config["generation"]["seeds"])
                    self.assertIn("overnight_generated", retry["probe"]["case_selection_path"])
            self.assertEqual(primary_settings[0], primary_settings[1])
        self.assertEqual(len(selected_ids), len(set(selected_ids)))
        self.assertEqual(set(selected_ids), {case.case_id for case in cases})

    def test_frozen_validation_has_two_distinct_groups_per_type_and_numeric_controls(self):
        path = job.ROOT / "experiments/assets/research_20261006_common_validation_cases.json"
        selection = json.loads(path.read_text(encoding="utf-8"))
        pairs = [row for row in self.cohort["pairs"] if row["pair_id"] in selection["pair_ids"]]
        self.assertEqual(len(pairs), 8)
        counts = defaultdict(set)
        for row in pairs:
            self.assertEqual(row["split"], "heldout")
            counts[row["primary_type"]].add(row["semantic_group"])
        self.assertEqual({key: len(value) for key, value in counts.items()},
                         {"relation": 2, "premise": 2, "role": 2, "familiar": 2})
        expected = {row[condition]["case_id"] for row in pairs for condition in ("trap", "clean")}
        expected.update(case.case_id for case in job.numeric_controls())
        self.assertEqual(set(selection["case_ids"]), expected)
        self.assertEqual(len(expected), 22)
        self.assertTrue(selection["selection_frozen_before_new_results"])
        self.assertEqual(selection["evaluation_role"], "development")

    def test_sampling_confirmations_freeze_source_pairs_and_use_only_new_seeds(self):
        for size in ("9b", "27b", "0p8b", "2b", "4b", "35b_a3b"):
            for chunk in range(1, 6):
                source_name = (
                    f"research_20261006_behavior_{size}_common_chunk{chunk:02d}_budget2048"
                )
                source = job.load_toml(job.ROOT / "experiments/configs" / (source_name + ".toml"))
                confirmation_name = source_name.replace("budget2048", "sampling_confirmation")
                path = job.ROOT / "experiments/configs" / (confirmation_name + ".toml")
                confirmation = job.load_toml(path)
                self.assertEqual(confirmation["model"], source["model"])
                self.assertTrue(confirmation["run"]["resume"])
                self.assertEqual(confirmation["generation"]["seeds"], list(range(600, 616)))
                self.assertTrue(set(confirmation["generation"]["seeds"]).isdisjoint(
                    source["generation"]["seeds"]))
                self.assertEqual(confirmation["generation"]["enable_thinking"], [False, True])
                self.assertEqual(confirmation["generation"]["thinking_max_new_tokens"], 2048)
                self.assertEqual(confirmation["generation"]["non_thinking_max_new_tokens"], 64)
                self.assertTrue(confirmation["probe"]["case_selection_path"].endswith(
                    source_name + "_lure_pair_cases.json"))
                self.assertIn("DEV", path.read_text())


if __name__ == "__main__":
    unittest.main()
