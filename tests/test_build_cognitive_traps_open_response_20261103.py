"""Check lossless provenance, paired meanings, and answer-free OR stimuli."""

import json
import unittest
from collections import Counter

from scripts import build_cognitive_traps_open_response_20261103 as builder


class OpenResponseDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = builder.build_outputs()
        cls.partitions = {
            path: json.loads(cls.outputs[path])["cases"]
            for path in ("en/core.json", "ko/core.json", "en/adaptive_development.json",
                         "en/iterative_development.json")
        }

    def test_complete_bilingual_world_quartets(self):
        for path in ("en/core.json", "ko/core.json"):
            cases = self.partitions[path]
            self.assertEqual(len(cases), 192)
            self.assertEqual(len({x["scenario_id"] for x in cases}), 48)
            self.assertEqual(Counter(x["family"] for x in cases),
                             {x[0]: 16 for x in builder.TYPES})
            for world in {x["scenario_id"] for x in cases}:
                self.assertEqual(
                    {x["condition"] for x in cases if x["scenario_id"] == world},
                    {"trap", "clean", "counterfactual", "counterfactual_clean"})

    def test_only_disclosed_work_rate_premises_change(self):
        changed = []
        for cases in self.partitions.values():
            for case in cases:
                source = next(x for x in builder.read_cases(case["source"]["dataset_path"])
                              if x["case_id"] == case["source"]["case_id"])
                if case["family"] == "work_rate":
                    changed.append(case)
                    sentence = builder.UTILIZATION[case["language"]]
                    self.assertEqual(case["question"].count(sentence), 1)
                    self.assertIn(sentence, case["atomic_facts"])
                    self.assertTrue(case["oracle"]["facts"]["explicit_full_utilization"])
                    marker = "- " if case["condition"].endswith("clean") else ""
                    restored = case["question"].replace(marker + sentence + "\n", "", 1)
                    self.assertEqual(restored, source["question"])
                else:
                    self.assertEqual(case["question"], source["question"])
                    self.assertEqual(case["oracle"], source["oracle"])
                    self.assertFalse(case["semantic_edits"])
        self.assertEqual(len(changed), 32)

    def test_model_inputs_are_exactly_one_item_without_private_annotations(self):
        for path, cases in self.partitions.items():
            inputs = [json.loads(x) for x in
                      self.outputs[path.replace(".json", "_inputs.jsonl")].splitlines()]
            self.assertEqual(len(inputs), len(cases))
            for case, item in zip(cases, inputs, strict=True):
                self.assertEqual(set(item), {"case_id", "messages"})
                self.assertEqual([m["role"] for m in item["messages"]], ["system", "user"])
                self.assertEqual(item["messages"][1], {"role": "user", "content": case["question"]})
                self.assertNotIn("A–D", item["messages"][0]["content"])
                self.assertNotIn("options", case)
                self.assertNotIn("correct_answer", case)

    def test_bilingual_answers_and_cf_shortcut_meanings(self):
        english = {(x["scenario_id"], x["condition"]): x
                   for x in self.partitions["en/core.json"]}
        for ko in self.partitions["ko/core.json"]:
            en = english[ko["scenario_id"], ko["condition"]]
            self.assertEqual(en["oracle"], ko["oracle"])
            for role in ("gold", "lure", "shortcut"):
                self.assertEqual(builder.target_signature(en["answer_spec"][role]),
                                 builder.target_signature(ko["answer_spec"][role]))
            self.assertEqual(ko["shortcut_is_correct"],
                             ko["condition"].startswith("counterfactual"))

    def test_no_inherited_mcq_outcomes_or_false_coverage(self):
        cases = [x for rows in self.partitions.values() for x in rows]
        self.assertEqual(len(cases), 630)
        self.assertTrue(all(x["evaluation_status"] == "not_run_open_response" for x in cases))
        manifest = json.loads(self.outputs["manifest.json"])
        self.assertEqual(manifest["n_unique_english_questions_across_partitions"], 391)
        self.assertFalse(manifest["legacy_observations_transferred"])
        self.assertEqual(manifest["n_excluded_source_rows"], 10)
        core_worlds = {x["scenario_id"] for x in self.partitions["en/core.json"]}
        self.assertTrue(all(x["scenario_id"] in core_worlds for x in cases))

    def test_private_targets_distinguish_absence_and_undetermined(self):
        for case in self.partitions["en/core.json"]:
            gold = case["answer_spec"]["gold"]
            if case["family"] == "false_premise" and case["condition"] in {"trap", "clean"}:
                self.assertEqual(gold["type"], "no_such_event")
                self.assertNotIn("Cannot be determined", gold["aliases"])
            if case["family"] in {"conditional_direction", "belief_bias", "quantifier_scope"}:
                self.assertEqual(gold["type"], "logical_status")
                self.assertNotIn("possibly true", gold["aliases"])

    def test_declared_count_units_have_valid_singulars(self):
        target = builder.represent("25 parking passes", "irrelevant_number", "en")
        self.assertIn("parking pass", target["unit_aliases"])
        self.assertNotIn("parking passe", target["unit_aliases"])


if __name__ == "__main__":
    unittest.main()
