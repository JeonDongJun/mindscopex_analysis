from __future__ import annotations

import copy
import sys
import unittest
from fractions import Fraction
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import cognitive_trap_extensions_20261102 as extension  # noqa: E402


class ExtensionContractTests(unittest.TestCase):
    def test_all_scenarios_have_four_distinct_options_and_one_decisive_edit(self) -> None:
        for family in extension.FAMILIES:
            for variant in range(4):
                with self.subTest(family=family, variant=variant):
                    original, changed, shortcut, extras, hypothesis = extension.scenario_spec(
                        family, variant
                    )
                    original_answer = extension.oracle_answer(original)
                    self.assertEqual(original["kind"], family)
                    self.assertEqual(changed["kind"], family)
                    self.assertEqual(len({original_answer, shortcut, *extras}), 4)
                    self.assertEqual(len(extras), 2)
                    self.assertNotEqual(original_answer, shortcut)
                    self.assertEqual(extension.oracle_answer(changed), shortcut)
                    self.assertEqual(extension.heuristic_answer(original), shortcut)
                    self.assertEqual(extension.heuristic_answer(changed), shortcut)
                    edits = [
                        (section, key)
                        for section in ("facts", "query")
                        for key in original[section]
                        if original[section][key] != changed[section][key]
                    ]
                    self.assertEqual(len(edits), 1)
                    self.assertTrue(hypothesis)

    def test_clean_keeps_every_atomic_fact_in_order_and_the_identical_query(self) -> None:
        for family in extension.FAMILIES:
            for variant in range(4):
                original, changed, *_ = extension.scenario_spec(family, variant)
                for oracle in (original, changed):
                    prose, facts, query = extension.render(oracle, False)
                    clean, clean_facts, clean_query = extension.render(oracle, True)
                    self.assertEqual(facts, clean_facts)
                    self.assertEqual(query, clean_query)
                    self.assertEqual(prose, " ".join(facts) + "\n" + query)
                    self.assertEqual(clean, "\n".join("- " + f for f in facts) + "\n" + query)

    def test_calls_do_not_mutate_or_share_scenario_objects(self) -> None:
        original, changed, *_ = extension.scenario_spec("quantifier_scope", 0)
        snapshot = copy.deepcopy(original)
        extension.oracle_answer(original)
        extension.heuristic_answer(original)
        extension.render(original, True)
        self.assertEqual(original, snapshot)
        changed["facts"]["participants"][0] = "수정"
        self.assertEqual(original, snapshot)
        again, *_ = extension.scenario_spec("quantifier_scope", 0)
        self.assertEqual(again, original)

    def test_unknown_family_and_out_of_range_variants_are_rejected(self) -> None:
        for variant in (-1, 4, True, "0"):
            with self.assertRaises(ValueError):
                extension.scenario_spec("work_rate", variant)
        with self.assertRaises(ValueError):
            extension.scenario_spec("unknown", 0)


class NumericOracleTests(unittest.TestCase):
    def test_work_rate_uses_worker_minutes_and_independent_items(self) -> None:
        expected_original = [36, 96, 100, 180]
        expected_elapsed = [12, 24, 20, 30]
        for variant in range(4):
            oracle, changed, *_ = extension.scenario_spec("work_rate", variant)
            self.assertEqual(extension.oracle_answer(oracle), f"{expected_original[variant]}분")
            self.assertEqual(extension.oracle_answer(changed), f"{expected_elapsed[variant]}분")
        oracle, *_ = extension.scenario_spec("work_rate", 0)
        oracle["query"]["workers"] = 2
        self.assertEqual(extension.oracle_answer(oracle), "18분")
        oracle["query"]["workers"] = 4
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            extension.oracle_answer(oracle)

    def test_sequential_discount_recomputes_multiplication_and_basis_switch(self) -> None:
        for variant, expected, changed_expected in (
            (0, 6000, 5500),
            (1, 7200, 6600),
            (2, 12600, 12000),
            (3, 3600, 2800),
        ):
            oracle, changed, *_ = extension.scenario_spec("sequential_percentage", variant)
            self.assertEqual(extension.oracle_answer(oracle), f"{expected}원")
            self.assertEqual(extension.oracle_answer(changed), f"{changed_expected}원")
        oracle, *_ = extension.scenario_spec("sequential_percentage", 0)
        oracle["facts"]["price"] = 20000
        self.assertEqual(extension.oracle_answer(oracle), "12000원")
        self.assertEqual(extension.heuristic_answer(oracle), "11000원")

    def test_base_rate_uses_the_requested_closed_world_denominator(self) -> None:
        for variant, precision, recall in ((0, 20, 80), (1, 20, 75), (2, 40, 80), (3, 30, 75)):
            oracle, changed, *_ = extension.scenario_spec("base_rate", variant)
            self.assertEqual(extension.oracle_answer(oracle), f"{precision}%")
            self.assertEqual(extension.oracle_answer(changed), f"{recall}%")
        oracle, *_ = extension.scenario_spec("base_rate", 0)
        oracle["facts"]["unmarked_flagged"] = 20
        self.assertEqual(extension.oracle_answer(oracle), "50%")
        self.assertEqual(extension.heuristic_answer(oracle), "80%")
        oracle["facts"]["marked"] = 10
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            extension.oracle_answer(oracle)

    def test_exact_fraction_helper_rejects_rounding_instead_of_hiding_it(self) -> None:
        oracle, *_ = extension.scenario_spec("base_rate", 0)
        oracle["facts"]["unmarked_flagged"] = 7
        self.assertEqual(Fraction(100 * 20, 27).denominator, 27)
        with self.assertRaisesRegex(ValueError, "exact integer"):
            extension.oracle_answer(oracle)


class QuantifierOracleTests(unittest.TestCase):
    def test_countermodels_separate_each_some_from_one_shared_course(self) -> None:
        for variant in range(4):
            original, changed, *_ = extension.scenario_spec("quantifier_scope", variant)
            worlds = extension.enumerate_enrollments(original)
            changed_worlds = extension.enumerate_enrollments(changed)
            self.assertEqual(len(worlds), 4)
            self.assertEqual(len(changed_worlds), 1)
            person, course = original["query"]["person"], original["query"]["course"]
            # Explicit witnesses establish that the premise permits both outcomes.
            self.assertTrue(any(course in world[person] for world in worlds))
            self.assertTrue(any(course not in world[person] for world in worlds))
            self.assertTrue(all(course in world[person] for world in changed_worlds))
            self.assertEqual(extension.oracle_answer(original), extension.UNKNOWN)
            self.assertEqual(extension.oracle_answer(changed), extension.TRUE)

    def test_opposite_course_becomes_false_and_inconsistent_records_are_distinct(self) -> None:
        _, changed, *_ = extension.scenario_spec("quantifier_scope", 0)
        changed["query"]["course"] = changed["facts"]["courses"][1]
        self.assertEqual(extension.oracle_answer(changed), extension.FALSE)
        target = changed["query"]["person"]
        changed["facts"]["observed_enrollments"].append(
            {"person": target, "course": changed["facts"]["courses"][1]}
        )
        self.assertEqual(extension.oracle_answer(changed), extension.CONTRADICTORY)


if __name__ == "__main__":
    unittest.main()
