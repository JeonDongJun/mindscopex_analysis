"""CPU-only invariant tests for overlap-priority development augmentation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import re
import unittest
from collections import Counter

from scripts import prepare_jlens_followup_dataset_20261010 as base
from scripts import prepare_jlens_overlap_followup_20261010 as overlap


class OverlapFollowupTests(unittest.TestCase):
    def test_new_assets_are_exact_and_earlier_assets_unchanged(self):
        # Only four historical annotations are needed, not the complete model logs.
        if all((overlap.ROOT / p).is_file() for p in overlap.HISTORY.values()):
            assets = overlap.build_assets(1)
        else:
            fixture = Path(__file__).parent / "fixtures/jlens_history_20261010.json"
            history = json.loads(fixture.read_bytes())
            self.assertEqual({r["model_id"]: r["source_path"] for r in history}, overlap.HISTORY)
            with patch.object(overlap, "historical_observations", return_value=history):
                assets = overlap.build_assets(1)
        for path, expected in assets.items():
            self.assertEqual(
                (overlap.ROOT / path).read_text(encoding="utf-8"), overlap.encoded(expected)
            )
        pinned = {
            "development_r00.json": (
                "33e7be01afaf3da21df9cf00ff0d855ba91082d25165bbb6fe46ff8e4b549029"
            ),
            "development_r00_with_anchors.json": (
                "ce9f68fb33257d9aa1647f6dbe869668b16dfa45086d9ba75ce9b358624ba83e"
            ),
            "positive_controls_v1.json": (
                "b82c9a465b69f2d6c2b5ce35110225520b171de5409eca208a50fa65c8178327"
            ),
        }
        for name, expected in pinned.items():
            self.assertEqual(
                hashlib.sha256((overlap.ROOT / overlap.ASSETS / name).read_bytes()).hexdigest(),
                expected,
            )

    def test_first_priority_anchor_uses_original_question_and_honest_foils(self):
        asset = overlap.build_supplement(1)
        anchor = next(
            row for row in asset["cases"] if row["known_repo_anchor"] and row["condition"] == "trap"
        )
        receipt = asset["source_receipt"]
        self.assertEqual(anchor["question"], receipt["exact_original_question"])
        self.assertEqual(anchor["correct_answer"], "7")
        self.assertEqual(anchor["lure_answer"], "10")
        self.assertEqual(anchor["source"]["legacy_designated_foil"], "12")
        self.assertFalse(anchor["source"]["designation_chosen_from_observed_answers"])
        for record in asset["history"]:
            if record["status"] == "read_only_archived_observation":
                rows = {row["condition"]: row for row in record["rows"]}
                self.assertEqual(rows["trap"]["answer"], "4")
                self.assertEqual(rows["trap"]["behavior_label"], "other")
                self.assertEqual(rows["clean"]["answer"], "7")

    def test_rule_flip_and_item_enumeration_agree_over_all_small_valid_tables(self):
        for total in range(3, 21):
            for dropped in range(2, total):
                for shared in range(1, dropped):
                    facts = {"faulty": total, "dropped": dropped, "overlap": shared}
                    self.assertEqual(overlap.simulate(facts), total - dropped)
                    self.assertEqual(
                        overlap.simulate(facts, counterfactual=True), total - dropped + shared
                    )
                    self.assertEqual(overlap.simulate(facts, ordinary=True), total)

    def test_clean_keeps_facts_and_answer_without_numeric_answer_hints(self):
        asset = overlap.build_supplement(1)
        overlap.validate_supplement(asset)
        groups = base.group_pairs(asset["cases"])
        for rows in groups.values():
            if rows[0]["condition"] == "ordinary":
                self.assertTrue(all(row["primary_type"] == "numeric_control" for row in rows))
                self.assertTrue(all(overlap.RULE not in row["question"] for row in rows))
                self.assertTrue(all(overlap.CF_RULE not in row["question"] for row in rows))
                continue
            trap = next(row for row in rows if row["condition"] == "trap")
            for row in rows:
                self.assertEqual(row["facts"], trap["facts"])
                if row["condition"] == "clean":
                    self.assertEqual(row["correct_answer"], trap["correct_answer"])
                    self.assertFalse(
                        re.search(r"\b" + row["correct_answer"] + r"\b", row["question"])
                    )
                if row["condition"] == "counterfactual":
                    self.assertEqual(row["correct_answer"], trap["lure_answer"])
                    self.assertEqual(row["lure_answer"], trap["correct_answer"])

    def test_all_baseline_inputs_across_twelve_rounds_are_unique(self):
        questions = [row["question"] for row in base.build_first_round_with_anchors()["cases"]]
        for index in range(1, 12):
            asset = overlap.build_round(index)
            expected = 128 if index == 1 else 124
            self.assertEqual(len(asset["cases"]), expected)
            self.assertEqual(asset["split_counts"], {"DISC": expected - 24, "VALID": 24})
            self.assertEqual(asset["legacy_mechanism_names"], overlap.LEGACY_MECHANISMS)
            self.assertEqual(
                asset["mechanism_names"], [*overlap.LEGACY_MECHANISMS, overlap.MECHANISM]
            )
            self.assertEqual(asset["n_mechanisms"], 9)
            prior_valid = [
                row for row in base.build_round(index)["cases"] if row["split"] == "VALID"
            ]
            actual_valid = [row for row in asset["cases"] if row["split"] == "VALID"]
            self.assertEqual(actual_valid, prior_valid)
            self.assertFalse(any(row["split"] == "FINAL_TEST" for row in asset["cases"]))
            if index > 1:
                self.assertFalse(
                    any(
                        row["known_repo_anchor"] for row in overlap.build_supplement(index)["cases"]
                    )
                )
            questions.extend(row["question"] for row in asset["cases"])
        self.assertEqual(len(questions), 1472)
        self.assertTrue(all(count == 1 for count in Counter(questions).values()))

    def test_wrapper_cannot_replace_first_frozen_round(self):
        for index in (0, -1, 12):
            with self.assertRaises(ValueError):
                overlap.build_round(index)


if __name__ == "__main__":
    unittest.main()
