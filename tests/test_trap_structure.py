from __future__ import annotations

import unittest

from mindscopex_analysis.trap_structure import (
    aggregate_by,
    answer_profile,
    case_structure,
    compare_groups,
    edit_profile,
    render_markdown,
    structure_table,
)


class EditProfileTests(unittest.TestCase):
    def test_backgrounded_qualifiers_are_few_words_in_few_spans(self) -> None:
        # "exactly" and "leap" are two one-word insertions, so this is two spans
        # carrying two words -- the shape a backgrounded edit has.
        profile = edit_profile(
            "How many months have 28 days in a year",
            "How many months have exactly 28 days in a leap year",
        )

        self.assertEqual(profile["n_edit_spans"], 2)
        self.assertEqual(profile["edit_word_count"], 2)
        self.assertGreater(profile["similarity_to_original"], 0.8)
        self.assertEqual(profile["length_delta_words"], 2)

    def test_restating_the_constraint_scatters_the_edit(self) -> None:
        # Foregrounding writes the condition as its own clause, which shows up
        # as more spans, more words and lower similarity than a qualifier does.
        backgrounded = edit_profile(
            "How many months have 28 days in a year",
            "How many months have exactly 28 days in a leap year",
        )
        focused = edit_profile(
            "How many months have 28 days in a year",
            "Take a leap year. Counting only months whose length is exactly 28 "
            "days and not more, how many are there",
        )

        self.assertGreater(focused["n_edit_spans"], backgrounded["n_edit_spans"])
        self.assertGreater(focused["edit_word_count"], backgrounded["edit_word_count"])
        self.assertLess(focused["similarity_to_original"], backgrounded["similarity_to_original"])

    def test_position_is_a_fraction_of_the_original(self) -> None:
        profile = edit_profile("a b c d e f g h i j", "a b c d e f g h i CHANGED")

        self.assertAlmostEqual(profile["first_edit_position"], 0.9)

    def test_identical_surfaces_have_no_spans(self) -> None:
        profile = edit_profile("a b c", "a b c")

        self.assertEqual(profile["n_edit_spans"], 0)
        self.assertIsNone(profile["first_edit_position"])
        self.assertEqual(profile["similarity_to_original"], 1.0)

    def test_empty_original_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            edit_profile("   ", "something")


class AnswerProfileTests(unittest.TestCase):
    def test_digit_counts_and_delta(self) -> None:
        profile = answer_profile("5", "300")

        self.assertEqual(profile["correct_digits"], 1)
        self.assertEqual(profile["lure_digits"], 3)
        self.assertEqual(profile["digit_delta"], 2)
        self.assertFalse(profile["same_digit_count"])

    def test_matched_answers_are_flagged(self) -> None:
        self.assertTrue(answer_profile("11", "12")["same_digit_count"])


class StructureTableTests(unittest.TestCase):
    def _cases(self) -> list[dict[str, object]]:
        return [
            {
                "case_id": "m__original",
                "family": "m",
                "condition": "original",
                "question": "How many months have 28 days",
                "correct_answer": "12",
                "lure_answer": "1",
            },
            {
                "case_id": "m__backgrounded",
                "family": "m",
                "condition": "backgrounded",
                "question": "How many months have exactly 28 days in a leap year",
                "correct_answer": "0",
                "lure_answer": "12",
            },
            {
                "case_id": "orphan__backgrounded",
                "family": "orphan",
                "condition": "backgrounded",
                "question": "no original exists for this family",
                "correct_answer": "1",
                "lure_answer": "2",
            },
        ]

    def test_edited_surfaces_are_matched_to_the_family_original(self) -> None:
        rows = structure_table(self._cases())

        self.assertEqual([row["case_id"] for row in rows], ["m__backgrounded"])
        self.assertEqual(rows[0]["family"], "m")

    def test_originals_are_not_rows_of_their_own(self) -> None:
        rows = structure_table(self._cases())

        self.assertNotIn("m__original", [row["case_id"] for row in rows])

    def test_case_structure_reports_whether_the_edit_is_in_the_question(self) -> None:
        original = {"question": "A farmer has 17 sheep. How many are left"}
        edited = {
            "question": "A farmer has 17 sheep. How many are definitely left",
            "correct_answer": "9",
            "lure_answer": "8",
        }

        profile = case_structure(edited, original)

        self.assertTrue(profile["edit_in_question"])


class CompareGroupsTests(unittest.TestCase):
    def _rows(self, protocol: str = "choice_margin") -> list[dict[str, object]]:
        rows = []
        for index in range(4):
            rows.append(
                {
                    "protocol": protocol,
                    "fired": True,
                    "similarity_to_original": 0.9,
                    "n_edit_spans": 1,
                    "first_edit_position": 0.8,
                    "mean_edit_position": 0.8,
                    "edit_word_count": 2 + index,
                    "length_delta_words": 1,
                    "digit_delta": 0,
                }
            )
            rows.append(
                {
                    "protocol": protocol,
                    "fired": False,
                    "similarity_to_original": 0.6,
                    "n_edit_spans": 3,
                    "first_edit_position": 0.2,
                    "mean_edit_position": 0.3,
                    "edit_word_count": 12 + index,
                    "length_delta_words": 9,
                    "digit_delta": 0,
                }
            )
        return rows

    def test_features_are_ranked_by_absolute_separation(self) -> None:
        table = compare_groups(self._rows())
        separations = [abs(f["separation_d"]) for f in table["features"] if f.get("separation_d")]

        self.assertEqual(separations, sorted(separations, reverse=True))

    def test_a_feature_with_no_variation_gets_no_separation(self) -> None:
        table = compare_groups(self._rows())
        digit = next(f for f in table["features"] if f["feature"] == "digit_delta")

        self.assertEqual(digit["difference"], 0.0)
        self.assertIsNone(digit["separation_d"])

    def test_mixing_measurement_protocols_is_refused(self) -> None:
        # Full-string margin and first-branch choice margin are different
        # quantities; pooling them would manufacture a difference.
        rows = self._rows("choice_margin") + self._rows("full_string_margin")
        with self.assertRaisesRegex(ValueError, "different quantities"):
            compare_groups(rows)

    def test_mixing_is_allowed_when_asked_and_reported(self) -> None:
        rows = self._rows("choice_margin") + self._rows("full_string_margin")
        table = compare_groups(rows, allow_mixed_protocols=True)

        self.assertTrue(table["mixed_protocols"])
        self.assertEqual(len(table["protocols"]), 2)

    def test_unknown_protocol_is_refused(self) -> None:
        rows = self._rows("vibes")
        with self.assertRaisesRegex(ValueError, "unknown measurement protocols"):
            compare_groups(rows)

    def test_unlabelled_rows_are_counted_but_not_compared(self) -> None:
        rows = self._rows()
        rows.append({**rows[0], "fired": None})
        table = compare_groups(rows)

        self.assertEqual(table["n_rows"], 9)
        self.assertEqual(table["n_labelled"], 8)

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_groups([])

    def test_markdown_reports_the_protocol_mix(self) -> None:
        rows = self._rows("choice_margin") + self._rows("full_string_margin")
        text = render_markdown(compare_groups(rows, allow_mixed_protocols=True))

        self.assertIn("mixed", text)
        self.assertIn("similarity_to_original", text)


class AggregateByTests(unittest.TestCase):
    """Seeds of one meme are not independent observations."""

    def _rows(self) -> list[dict[str, object]]:
        return [
            {"family": "months", "fired": True, "digit_delta": 1, "protocol": "choice_margin"},
            {"family": "months", "fired": True, "digit_delta": 1, "protocol": "choice_margin"},
            {"family": "months", "fired": True, "digit_delta": 1, "protocol": "choice_margin"},
            {"family": "sock", "fired": False, "digit_delta": -1, "protocol": "choice_margin"},
        ]

    def test_one_row_per_group(self) -> None:
        rows = aggregate_by(self._rows(), "family")

        self.assertEqual([r["family"] for r in rows], ["months", "sock"])
        self.assertEqual([r["n_members"] for r in rows], [3, 1])

    def test_three_seeds_of_one_meme_stop_counting_three_times(self) -> None:
        # Seed level puts months' digit_delta into the mean three times.
        seed_mean = sum(r["digit_delta"] for r in self._rows()) / 4
        family = aggregate_by(self._rows(), "family")
        family_mean = sum(r["digit_delta"] for r in family) / len(family)

        self.assertAlmostEqual(seed_mean, 0.5)
        self.assertAlmostEqual(family_mean, 0.0)

    def test_features_are_averaged_within_a_group(self) -> None:
        rows = [
            {"family": "f", "fired": True, "digit_delta": 0, "protocol": "choice_margin"},
            {"family": "f", "fired": True, "digit_delta": 2, "protocol": "choice_margin"},
        ]
        self.assertAlmostEqual(aggregate_by(rows, "family")[0]["digit_delta"], 1.0)

    def test_group_label_is_the_majority(self) -> None:
        rows = [
            {"family": "f", "fired": True, "digit_delta": 0, "protocol": "choice_margin"},
            {"family": "f", "fired": True, "digit_delta": 0, "protocol": "choice_margin"},
            {"family": "f", "fired": False, "digit_delta": 0, "protocol": "choice_margin"},
        ]
        self.assertTrue(aggregate_by(rows, "family")[0]["fired"])

    def test_an_evenly_split_group_is_left_unlabelled(self) -> None:
        rows = [
            {"family": "lily", "fired": True, "digit_delta": 0, "protocol": "choice_margin"},
            {"family": "lily", "fired": False, "digit_delta": 0, "protocol": "choice_margin"},
        ]
        self.assertIsNone(aggregate_by(rows, "family")[0]["fired"])

    def test_aggregated_rows_keep_the_protocol(self) -> None:
        rows = aggregate_by(self._rows(), "family")

        self.assertEqual({r["protocol"] for r in rows}, {"choice_margin"})
        compare_groups(rows)  # must not raise on the protocol guard


if __name__ == "__main__":
    unittest.main()
