"""CPU-only checks for prespecified, type-specific developmental transfer VALID."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import re
import unittest
from collections import Counter
from decimal import Decimal

from scripts import prepare_jlens_followup_dataset_20261010 as base
from scripts import prepare_jlens_overlap_followup_20261010 as overlap
from scripts import prepare_jlens_transfer_followup_20261010 as transfer


class TransferFollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rounds = {index: transfer.build_round(index) for index in range(1, 12)}

    def test_new_assets_exact_and_previous_asset_bytes_preserved(self):
        # Only four historical annotations are needed, not the complete model logs.
        if all((overlap.ROOT / p).is_file() for p in overlap.HISTORY.values()):
            assets = transfer.build_assets(2)
        else:
            fixture = Path(__file__).parent / "fixtures/jlens_history_20261010.json"
            history = json.loads(fixture.read_bytes())
            self.assertEqual({r["model_id"]: r["source_path"] for r in history}, overlap.HISTORY)
            with patch.object(overlap, "historical_observations", return_value=history):
                assets = transfer.build_assets(2)
        for path, expected in assets.items():
            self.assertEqual(
                (transfer.ROOT / path).read_text(encoding="utf-8"), transfer.encoded(expected)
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
            "overlap_supplement_r01.json": (
                "30331abe0fd2900231d97bdfe30a3ef274f36b83cbfe7dcb7b67f379580f619d"
            ),
            "development_overlap_r01.json": (
                "4a76565d04b2292ed9f82403ed4e79e250bdfe39745f706efe57d27532850e60"
            ),
            "transfer_valid_supplement_r02.json": (
                "ee8adb64846bb80bb21f448a7c783557278bac759387d68ac53c924a2d1f7d1c"
            ),
            "development_transfer_r02.json": (
                "4202860beb1b968327e1e23708f4101ec81c1433c6f377af47a88a1299143b82"
            ),
        }
        for name, expected in pinned.items():
            self.assertEqual(
                hashlib.sha256((transfer.ROOT / transfer.ASSETS / name).read_bytes()).hexdigest(),
                expected,
            )

    def test_first_overlap_round_returned_exactly_and_bounds_enforced(self):
        self.assertEqual(transfer.encoded(self.rounds[1]), overlap.encoded(overlap.build_round(1)))
        for index in (0, -1, 12):
            with self.assertRaises(ValueError):
                transfer.build_round(index)
        with self.assertRaises(ValueError):
            transfer.build_supplement(1)

    def test_new_rounds_preserve_all_prior_rows_and_separate_operator_holdouts(self):
        new_mechanisms = {row[0] for row in transfer.MECHANISMS}
        for index in range(2, 12):
            asset = self.rounds[index]
            prior = overlap.build_round(index)
            self.assertEqual(asset["cases"][:124], prior["cases"])
            self.assertEqual(len(asset["cases"]), 172)
            self.assertEqual(asset["split_counts"], {"DISC": 100, "VALID": 72})
            self.assertEqual(asset["n_mechanisms"], 13)
            self.assertEqual(asset["pre_transfer_mechanism_names"], prior["mechanism_names"])
            disc_mechanisms = {
                row["semantic_lineage"] for row in asset["cases"] if row["split"] == "DISC"
            }
            self.assertTrue(new_mechanisms.isdisjoint(disc_mechanisms))
            self.assertEqual(
                [row for row in asset["cases"] if row["split"] == "DISC"],
                [row for row in prior["cases"] if row["split"] == "DISC"],
            )
            self.assertEqual(
                [
                    row
                    for row in asset["cases"]
                    if row["split"] == "VALID" and row["primary_type"] == "premise"
                ],
                [row for row in prior["cases"] if row["split"] == "VALID"],
            )
            self.assertFalse(any(row["split"] == "FINAL_TEST" for row in asset["cases"]))
            self.assertEqual(asset["n_case_groups"], 56)
            self.assertEqual(asset["n_noncontrol_scenarios"], 36)
            self.assertEqual(asset["ordinary_control_scenarios"], 20)

    def test_exactly_24_VALID_each_type_with_eight_neutral_controls_and_no_fitting(self):
        for index in range(2, 12):
            rows = self.rounds[index]["cases"][124:]
            transfer.validate_supplement(transfer.build_supplement(index))
            self.assertEqual(
                Counter(row["primary_type"] for row in rows), {"relation": 24, "role": 24}
            )
            for primary_type in ("relation", "role"):
                typed = [row for row in rows if row["primary_type"] == primary_type]
                ordinary = [row for row in typed if row["condition"] == "ordinary"]
                core = [row for row in typed if row["condition"] != "ordinary"]
                self.assertEqual(len(ordinary), 8)
                self.assertEqual(len(core), 16)
                self.assertEqual(len({row["semantic_lineage"] for row in core}), 2)
                self.assertEqual(len({row["pair_id"] for row in core}), 4)
                self.assertEqual(len({row["pair_id"] for row in ordinary}), 8)
                self.assertTrue(
                    all(row["source"]["kind"] == "synthetic_neutral_control" for row in ordinary)
                )
                self.assertTrue(
                    all(row["trap_type"] == "neutral_numeric_control" for row in ordinary)
                )
            for row in rows:
                self.assertEqual(row["phase"], "DEVELOPMENT")
                self.assertEqual(row["split"], "VALID")
                self.assertFalse(row["feature_selection_allowed"])
                self.assertFalse(row["steering_direction_fit_allowed"])
                self.assertFalse(row["hyperparameter_selection_allowed"])
                self.assertFalse(row["external_validation"])
                self.assertFalse(row["independent_final_test"])

    def test_clean_preserves_facts_scope_and_numeric_literal_multiset(self):
        for index in range(2, 12):
            rows = self.rounds[index]["cases"][124:]
            for group in base.group_pairs(rows).values():
                if group[0]["condition"] == "ordinary":
                    self.assertEqual(len(group), 1)
                    continue
                original = next(row for row in group if row["condition"] == "trap")
                self.assertEqual(len(group), 4)
                self.assertEqual({row["clean_style"] for row in group}, set(base.STYLES))
                for row in group:
                    self.assertEqual(row["facts"], original["facts"])
                    self.assertEqual(row["correct_answer"], original["correct_answer"])
                    self.assertEqual(row["lure_answer"], original["lure_answer"])
                    self.assertEqual(
                        Counter(re.findall(r"\b\d+(?:\.\d+)?\b", row["question"])),
                        Counter(re.findall(r"\b\d+(?:\.\d+)?\b", original["question"])),
                    )
                    self.assertTrue(
                        row["clean_contract"]["no_computed_answer_or_intermediate_added"]
                    )
                    self.assertEqual(
                        base.number(transfer.simulate(row["semantic_lineage"], row["facts"])),
                        row["correct_answer"],
                    )
                    for span in row["semantic_regions"].values():
                        self.assertEqual(
                            row["question"][span["char_start"] : span["char_end"]], span["text"]
                        )

    def test_concrete_oracles_match_small_independent_expectations(self):
        self.assertEqual(
            transfer.simulate(
                "weighted_individual_average", {"a": 10, "b": 90, "n_a": 1, "n_b": 3}
            ),
            Decimal(70),
        )
        for initial in (100, 200, 500, 1000):
            for percent in (10, 20, 50):
                expected = (
                    Decimal(initial) * (1 - Decimal(percent) / 100) * (1 + Decimal(percent) / 100)
                )
                self.assertEqual(
                    transfer.simulate(
                        "successive_percentage_base", {"initial": initial, "percent": percent}
                    ),
                    expected,
                )
        for start, swaps, expected in ((1, [[1, 2], [2, 3]], 3), (2, [[2, 3], [3, 1]], 1)):
            self.assertEqual(
                transfer.simulate("swapped_object_location", {"start": start, "swaps": swaps}),
                expected,
            )
        self.assertEqual(
            transfer.simulate(
                "reported_claim_scope",
                {
                    "claims": [["Mira", "Tomas", 3], ["Tomas", "Sana", 5]],
                    "inventory": {"Tomas": 8, "Sana": 12},
                    "query_speaker": "Tomas",
                    "query_target": "Sana",
                },
            ),
            5,
        )

    def test_all_1952_baseline_questions_across_finite_curriculum_unique(self):
        questions = [row["question"] for row in base.build_first_round_with_anchors()["cases"]]
        for index in range(1, 12):
            questions.extend(row["question"] for row in self.rounds[index]["cases"])
        self.assertEqual(len(questions), 1952)
        self.assertEqual(len(set(questions)), len(questions))


if __name__ == "__main__":
    unittest.main()
