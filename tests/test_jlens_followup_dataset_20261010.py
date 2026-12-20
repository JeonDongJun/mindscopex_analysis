"""CPU-only checks for immutable development rounds and numeric lens controls."""

from __future__ import annotations

import json
import re
import unittest
from collections import Counter

from scripts import prepare_jlens_followup_dataset_20261010 as dataset


class FollowupDatasetTests(unittest.TestCase):
    def test_materialized_first_assets_are_exact_rebuilds(self):
        for path, expected in dataset.build_assets(0).items():
            self.assertEqual(
                (dataset.ROOT / path).read_text(encoding="utf-8"), dataset.encoded(expected)
            )

    def test_rounds_have_new_inputs_not_new_family_claims(self):
        prior_questions = set()
        for round_index in range(12):
            asset = dataset.build_round(round_index)
            self.assertEqual(dataset.validate(asset)["n_cases"], 96)
            self.assertEqual(asset["n_mechanisms"], 8)
            self.assertEqual(len(dataset.group_pairs(asset["cases"])), 24)
            originals = [row["question"] for row in asset["cases"] if row["condition"] == "trap"]
            self.assertEqual(len(set(originals)), 24)
            self.assertFalse(prior_questions.intersection(originals))
            prior_questions.update(originals)
            self.assertNotIn("FINAL_TEST", {row["split"] for row in asset["cases"]})
        self.assertEqual(len(prior_questions), 288)

    def test_first_combined_anchors_are_exact_known_traps(self):
        asset = dataset.build_first_round_with_anchors()
        self.assertEqual(dataset.validate(asset)["n_cases"], 104)
        self.assertEqual(asset["split_counts"], {"DISC": 80, "VALID": 24})
        base = dataset.build_round(0)
        self.assertEqual(asset["cases"][:96], base["cases"])
        source = json.loads(
            (
                dataset.ROOT
                / "src/mindscopex_analysis/data/canonical_clean_twins_calibration_v1.json"
            ).read_text(encoding="utf-8")
        )
        anchors = [
            row
            for row in asset["cases"]
            if row.get("known_repo_anchor") and row["condition"] == "trap"
        ]
        self.assertEqual(len(anchors), 2)
        for anchor in anchors:
            original = next(
                row
                for row in source["cases"]
                if row["case_id"] == anchor["source"]["source_case_id"]
            )
            self.assertEqual(anchor["question"], original["question"])
            self.assertEqual(anchor["correct_answer"], original["correct_answer"])
            self.assertEqual(anchor["lure_answer"], original["lure_answer"])
            self.assertFalse(anchor["independent_final_test"])

    def test_premise_mechanisms_separate_DISC_and_VALID(self):
        asset = dataset.build_round(0)
        groups = {"DISC": set(), "VALID": set()}
        for row in asset["cases"]:
            if row["primary_type"] == "premise":
                groups[row["split"]].add(row["semantic_lineage"])
        self.assertEqual(len(groups["DISC"]), 2)
        self.assertEqual(len(groups["VALID"]), 2)
        self.assertFalse(groups["DISC"].intersection(groups["VALID"]))
        for rows in dataset.group_pairs(asset["cases"]).values():
            self.assertEqual(len({row["question"] for row in rows}), 4)
            self.assertEqual(len({row["correct_answer"] for row in rows}), 1)
            self.assertEqual(len({dataset.encoded(row["facts"]) for row in rows}), 1)

    def test_positive_controls_have_unstated_single_token_middle(self):
        asset = dataset.build_positive_controls()
        self.assertEqual(len(asset["cases"]), 24)
        self.assertEqual(len(dataset.group_pairs(asset["cases"])), 12)
        self.assertEqual(len({row["concept_family"] for row in asset["cases"]}), 6)
        self.assertTrue(asset["tokenizer_preflight"]["exactly_one_token_bare"])
        self.assertFalse(asset["tokenizer_preflight"]["other_model_tokenizers_verified"])
        words = {
            "2": "two",
            "3": "three",
            "4": "four",
            "5": "five",
            "6": "six",
            "8": "eight",
        }
        for row in asset["cases"]:
            self.assertFalse(row["concept_in_input"])
            self.assertFalse(row["concept_in_final_answer"])
            self.assertFalse(
                re.search(
                    r"\b" + words[row["expected_intermediate_concept"]] + r"\b",
                    row["question"],
                    flags=re.I,
                )
            )
            self.assertNotEqual(row["correct_answer"], row["lure_answer"])
            self.assertNotEqual(
                row["expected_intermediate_concept"], row["foil_intermediate_concept"]
            )
            dataset.verify_positive(
                row["concept_family"],
                row["probe_region"]["text"],
                row["intermediate_value"],
                row["correct_answer"],
            )
        counts = Counter(row["pair_id"] for row in asset["cases"])
        self.assertEqual(set(counts.values()), {2})

    def test_curriculum_bounds_are_finite(self):
        for index in (-1, 12, 100):
            with self.assertRaises(ValueError):
                dataset.build_round(index)


if __name__ == "__main__":
    unittest.main()
