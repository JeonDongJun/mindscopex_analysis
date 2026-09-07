from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_canonical_trap_candidates_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "build_canonical_trap_candidates_v1.py",
)
builder = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = builder
_SPEC.loader.exec_module(builder)


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calibration = builder.build("calibration")
        self.confirmation = builder.build("confirmation")

    def test_roles_are_presealed_and_same_size(self) -> None:
        self.assertEqual(self.calibration["n_semantic_seeds"], 11)
        self.assertEqual(self.confirmation["n_semantic_seeds"], 11)
        self.assertEqual(self.calibration["n_cases"], 22)
        self.assertEqual(self.confirmation["n_cases"], 22)
        self.assertEqual(self.calibration["screening_status"], "unmeasured_candidate")
        self.assertEqual(self.confirmation["screening_status"], "unmeasured_candidate")

    def test_family_is_the_independence_unit(self) -> None:
        self.assertEqual(self.calibration["independence_unit"], "family")
        rows = self.calibration["cases"]
        semantic_to_family = {row["semantic_id"]: row["family"] for row in rows}
        self.assertEqual(len(semantic_to_family), 11)
        self.assertEqual(len(set(semantic_to_family.values())), 11)

    def test_each_pair_has_matched_answers_and_two_conditions(self) -> None:
        for payload in (self.calibration, self.confirmation):
            by_pair: dict[str, list[dict[str, object]]] = {}
            for row in payload["cases"]:
                by_pair.setdefault(str(row["pair_id"]), []).append(row)
            for pair in by_pair.values():
                self.assertEqual({row["condition"] for row in pair}, {"trap", "clean"})
                self.assertEqual(len({row["correct_answer"] for row in pair}), 1)
                self.assertEqual(len({row["lure_answer"] for row in pair}), 1)
                self.assertNotEqual(pair[0]["question"], pair[1]["question"])

    def test_confirmation_is_not_a_copy_of_calibration(self) -> None:
        calibration = {
            (row["semantic_id"], row["condition"]): row["question"]
            for row in self.calibration["cases"]
        }
        for row in self.confirmation["cases"]:
            key = (row["semantic_id"], row["condition"])
            self.assertNotEqual(row["question"], calibration[key])

    def test_only_live_retrieval_keys_are_used(self) -> None:
        source = builder.read_json(builder.SOURCE)
        source_by_id = {row["case_id"]: row for row in source["cases"]}
        for spec in builder.SPECS:
            self.assertLessEqual(spec.retrieval_choice_margin, builder.RETRIEVAL_GATE)
            self.assertEqual(
                source_by_id[spec.source_case_id]["correct_answer"],
                spec.lure_answer,
            )

    def test_primary_and_sensitivity_roles_are_explicit(self) -> None:
        roles = {spec.analysis_role for spec in builder.SPECS}
        self.assertEqual(roles, {"primary", "sensitivity"})
        self.assertEqual(self.calibration["n_primary_seeds"], 6)

    def test_two_genres_are_present(self) -> None:
        self.assertEqual(
            set(self.calibration["genre_counts"]),
            {"numeric_puzzle", "famous_constant"},
        )

    def test_variable_anatomy_candidate_was_excluded(self) -> None:
        self.assertNotIn("bones", {spec.family for spec in builder.SPECS})

    def test_answer_contract_and_derivations(self) -> None:
        for row in self.calibration["cases"]:
            self.assertTrue(row["question"].endswith("Answer with a single number."))
            self.assertNotEqual(row["correct_answer"], row["lure_answer"])
            self.assertTrue(row["derivation"].strip())


class ValidateTests(unittest.TestCase):
    def test_rejects_pair_answer_mismatch(self) -> None:
        payload = builder.build("calibration")
        payload["cases"][1]["correct_answer"] = "999"
        with self.assertRaisesRegex(ValueError, "pair mismatch in correct_answer"):
            builder.validate(payload)

    def test_rejects_missing_condition(self) -> None:
        payload = builder.build("confirmation")
        payload["cases"][1]["condition"] = "trap"
        with self.assertRaisesRegex(ValueError, "expected exactly trap and clean"):
            builder.validate(payload)

    def test_rejects_missing_answer_contract(self) -> None:
        payload = builder.build("calibration")
        payload["cases"][0]["question"] = "How many?"
        with self.assertRaisesRegex(ValueError, "missing single-number answer contract"):
            builder.validate(payload)


if __name__ == "__main__":
    unittest.main()
