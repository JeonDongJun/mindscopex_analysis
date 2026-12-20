import unittest

from scripts import report_cognitive_traps_open_response_2b9b_20261103 as report


def row(world, condition, outcome, possible=None):
    return {
        "scenario_id": world,
        "condition": condition,
        "family": "example",
        "analysis_split": "feature_discovery",
        "outcome": outcome,
        "generated_tokens": 2,
        "elapsed_seconds": 0.1,
        "review": {"outcome": outcome, "possible_outcomes": possible or [outcome]},
    }


class ReportTests(unittest.TestCase):
    def test_pair_and_strict_signature_use_situations_not_inputs(self):
        rows = [
            row("a", "trap", "lure"),
            row("a", "clean", "correct"),
            row("a", "counterfactual", "correct"),
            row("a", "counterfactual_clean", "correct"),
            row("b", "trap", "lure"),
            row("b", "clean", "correct"),
            row("b", "counterfactual", "other_incorrect"),
            row("b", "counterfactual_clean", "correct"),
        ]
        stats = report.summarize_worlds(report.situation_metrics(rows))
        self.assertEqual(stats["n_base_situations"], 2)
        self.assertEqual(stats["lure_clean_pair_min"], 2)
        self.assertEqual(stats["strict_signature_min"], 1)

    def test_ambiguous_clean_changes_possible_not_confirmed_pair(self):
        rows = [
            row("a", "trap", "lure"),
            row("a", "clean", "manual_review", ["correct", "other_incorrect"]),
            row("a", "counterfactual", "correct"),
            row("a", "counterfactual_clean", "correct"),
        ]
        stats = report.summarize_worlds(report.situation_metrics(rows))
        self.assertEqual((stats["lure_clean_pair_min"], stats["lure_clean_pair_max"]), (0, 1))
        self.assertEqual((stats["strict_signature_min"], stats["strict_signature_max"]), (0, 1))

    def test_accuracy_upper_does_not_count_ambiguity_that_cannot_be_correct(self):
        rows = [
            row("a", "trap", "correct"),
            row("a", "clean", "manual_review", ["lure", "other_incorrect"]),
            row("a", "counterfactual", "manual_review", ["correct", "other_incorrect"]),
        ]
        stats = report.counts(rows)
        self.assertEqual(stats["correct_min"], 1)
        self.assertEqual(stats["correct_max"], 2)
        self.assertEqual(stats["review_ambiguous"], 2)


if __name__ == "__main__":
    unittest.main()
