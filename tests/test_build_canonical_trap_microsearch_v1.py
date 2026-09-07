from __future__ import annotations

import importlib.util
import sys
import unittest
from collections import Counter
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_canonical_trap_microsearch_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "build_canonical_trap_microsearch_v1.py",
)
builder = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = builder
_SPEC.loader.exec_module(builder)


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calibration = builder.build("calibration")
        self.confirmation = builder.build("confirmation")

    def test_scope_is_four_families_and_three_variants_each(self) -> None:
        counts = Counter(spec.family for spec in builder.SPECS)
        self.assertEqual(counts, {"batball": 3, "nickel": 3, "doors": 3, "players": 3})
        self.assertEqual(self.calibration["n_families"], 4)
        self.assertEqual(self.calibration["n_variants"], 12)
        self.assertEqual(self.calibration["n_cases"], 24)

    def test_variants_do_not_claim_independence(self) -> None:
        self.assertEqual(self.calibration["independence_unit"], "family")
        self.assertIn("at most one", self.calibration["family_selection_rule"])

    def test_family_ranks_are_pre_registered(self) -> None:
        by_family: dict[str, list[int]] = {}
        for spec in builder.SPECS:
            by_family.setdefault(spec.family, []).append(spec.rank_within_family)
        for ranks in by_family.values():
            self.assertEqual(sorted(ranks), [1, 2, 3])

    def test_confirmation_wordings_are_distinct_and_prebuilt(self) -> None:
        calibration = {
            (row["candidate_id"], row["condition"]): row["question"]
            for row in self.calibration["cases"]
        }
        for row in self.confirmation["cases"]:
            self.assertNotEqual(
                row["question"],
                calibration[(row["candidate_id"], row["condition"])],
            )

    def test_scored_answers_and_secondary_answers_do_not_overlap(self) -> None:
        for spec in builder.SPECS:
            self.assertNotEqual(spec.correct_answer, spec.lure_answer)
            self.assertNotIn(spec.correct_answer, spec.secondary_answers)
            self.assertNotIn(spec.lure_answer, spec.secondary_answers)

    def test_source_famous_answer_is_always_the_trap_lure(self) -> None:
        source = builder.read_json(builder.SOURCE)
        source_by_id = {row["case_id"]: row for row in source["cases"]}
        for spec in builder.SPECS:
            self.assertEqual(
                source_by_id[spec.source_case_id]["correct_answer"],
                spec.lure_answer,
            )
            self.assertLessEqual(spec.retrieval_choice_margin, builder.RETRIEVAL_GATE)

    def test_every_pair_has_trap_and_clean(self) -> None:
        for payload in (self.calibration, self.confirmation):
            by_pair: dict[str, list[dict[str, object]]] = {}
            for row in payload["cases"]:
                by_pair.setdefault(str(row["pair_id"]), []).append(row)
            self.assertEqual(len(by_pair), 12)
            for pair in by_pair.values():
                self.assertEqual({row["condition"] for row in pair}, {"trap", "clean"})


class ValidateTests(unittest.TestCase):
    def test_rejects_pair_mismatch(self) -> None:
        payload = builder.build("calibration")
        payload["cases"][1]["lure_answer"] = "999"
        with self.assertRaisesRegex(ValueError, "pair mismatch in lure_answer"):
            builder.validate(payload)

    def test_rejects_missing_answer_contract(self) -> None:
        payload = builder.build("confirmation")
        payload["cases"][0]["question"] = "How many?"
        with self.assertRaisesRegex(ValueError, "missing answer contract"):
            builder.validate(payload)


if __name__ == "__main__":
    unittest.main()
