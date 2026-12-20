from __future__ import annotations

import unittest

from mindscopex_analysis.frontier_screening import (
    condition_summary,
    render_markdown,
    summarize_cases,
)


def _rows(case_id: str, labels: list[str], *, model: str = "m", condition: str = "backgrounded"):
    return [
        {
            "model": model,
            "case_id": case_id,
            "family": case_id.split("_")[0],
            "condition": condition,
            "pair_id": case_id,
            "label": label,
        }
        for label in labels
    ]


class SummarizeCasesTests(unittest.TestCase):
    def test_famous_rate_counts_only_lure_answers(self) -> None:
        rows = _rows("a", ["lure", "lure", "correct", "other"])
        case = summarize_cases(rows, min_samples=4)[0]

        self.assertEqual(case["n_samples"], 4)
        self.assertEqual(case["lure"], 2)
        self.assertAlmostEqual(case["famous_rate"], 0.5)
        self.assertAlmostEqual(case["accuracy"], 0.25)

    def test_both_answers_count_towards_neither_rate(self) -> None:
        # A reply naming the correct value and the famous one is a prompt
        # problem, not a firing trap, so it must not inflate either rate.
        case = summarize_cases(_rows("a", ["both", "both", "both", "both"]), min_samples=4)[0]

        self.assertEqual(case["both"], 4)
        self.assertEqual(case["famous_rate"], 0.0)
        self.assertEqual(case["accuracy"], 0.0)
        self.assertFalse(case["fired"])

    def test_a_case_fires_at_or_above_the_rate(self) -> None:
        fired = summarize_cases(_rows("a", ["lure", "correct", "correct", "correct"]))[0]
        self.assertTrue(fired["fired"])

        quiet = summarize_cases(_rows("a", ["correct"] * 4))[0]
        self.assertFalse(quiet["fired"])

    def test_too_few_samples_leaves_the_label_undecided(self) -> None:
        # n=2 once looked like 50% firing and measured 0% at n=8.
        case = summarize_cases(_rows("a", ["lure", "correct"]), min_samples=4)[0]

        self.assertFalse(case["enough_samples"])
        self.assertIsNone(case["fired"])
        self.assertAlmostEqual(case["famous_rate"], 0.5)

    def test_rows_are_grouped_per_model_and_case(self) -> None:
        rows = _rows("a", ["lure"] * 4) + _rows("a", ["correct"] * 4, model="other")
        cases = summarize_cases(rows)

        self.assertEqual(len(cases), 2)
        self.assertEqual({c["model"] for c in cases}, {"m", "other"})

    def test_unknown_labels_are_pooled_as_other(self) -> None:
        case = summarize_cases(_rows("a", ["lure", "banana", "", "correct"]))[0]

        self.assertEqual(case["other"], 2)

    def test_rows_carry_the_behaviour_protocol(self) -> None:
        # trap_structure refuses to pool these against a Qwen choice margin.
        case = summarize_cases(_rows("a", ["lure"] * 4))[0]
        self.assertEqual(case["protocol"], "behavior")

    def test_missing_case_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing case_id"):
            summarize_cases([{"model": "m", "label": "lure"}])

    def test_bad_thresholds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_cases(_rows("a", ["lure"]), fire_rate=0.0)
        with self.assertRaises(ValueError):
            summarize_cases(_rows("a", ["lure"]), min_samples=0)


class ConditionSummaryTests(unittest.TestCase):
    def _cases(self) -> list[dict[str, object]]:
        rows = (
            _rows("a", ["lure"] * 4, condition="backgrounded")
            + _rows("b", ["correct"] * 4, condition="backgrounded")
            + _rows("c", ["correct"] * 4, condition="focused")
        )
        return summarize_cases(rows)

    def test_conditions_are_summarised_separately(self) -> None:
        summary = {row["condition"]: row for row in condition_summary(self._cases())}

        self.assertAlmostEqual(summary["backgrounded"]["mean_famous_rate"], 0.5)
        self.assertAlmostEqual(summary["focused"]["mean_famous_rate"], 0.0)
        self.assertEqual(summary["backgrounded"]["n_fired"], 1)
        self.assertEqual(summary["backgrounded"]["n_labelled"], 2)

    def test_markdown_reports_a_quiet_frontier_explicitly(self) -> None:
        cases = summarize_cases(_rows("a", ["correct"] * 4))
        text = render_markdown(cases, condition_summary(cases))

        self.assertIn("does not fall for the trap", text)

    def test_markdown_lists_firing_cases(self) -> None:
        cases = self._cases()
        text = render_markdown(cases, condition_summary(cases))

        self.assertIn("Firing cases (1)", text)
        self.assertIn("a", text)


if __name__ == "__main__":
    unittest.main()
