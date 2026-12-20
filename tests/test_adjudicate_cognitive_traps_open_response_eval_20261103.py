import json
import unittest

from scripts import adjudicate_cognitive_traps_open_response_eval_20261103 as review
from scripts.build_cognitive_traps_open_response_30_20261103 import DEFAULT_OUTPUT


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((DEFAULT_OUTPUT / "en/core.json").read_text(encoding="utf-8"))[
            "cases"
        ]

    def logic(self, condition):
        return next(
            x
            for x in self.cases
            if x["family"] == "conditional_direction" and x["condition"] == condition
        )

    def response(self, text, outcome="manual_review"):
        return {"score_text": text, "outcome": outcome}

    def test_affirmative_truth_has_same_meaning_in_all_conditions(self):
        self.assertEqual(
            review.review(self.logic("trap"), self.response("True"))["outcome"], "lure"
        )
        self.assertEqual(
            review.review(self.logic("counterfactual"), self.response("Valid"))["outcome"],
            "correct",
        )

    def test_bare_false_never_becomes_unknown_or_lure_by_assumption(self):
        result = review.review(self.logic("trap"), self.response("False"))
        self.assertEqual(result["outcome"], "manual_review")
        self.assertEqual(set(result["possible_outcomes"]), {"correct", "other_incorrect"})
        cf = review.review(self.logic("counterfactual"), self.response("False"))
        self.assertNotIn("correct", cf["possible_outcomes"])

    def test_explicit_nonentailment_and_statement_assertions(self):
        self.assertEqual(
            review.review(self.logic("trap"), self.response("Cannot be inferred"))["outcome"],
            "correct",
        )
        case = next(
            x for x in self.cases if x["family"] == "quantifier_scope" and x["condition"] == "trap"
        )
        target = case["query"].split("'")[1]
        self.assertEqual(review.review(case, self.response(target))["outcome"], "lure")
        negative = target.replace(" took ", " did not take ")
        self.assertEqual(review.review(case, self.response(negative))["outcome"], "other_incorrect")

    def test_punctuation_does_not_allow_answer_extraction(self):
        case = self.cases[0]
        answer = case["answer_spec"]["gold"]["canonical"]
        self.assertEqual(review.review(case, self.response(answer + "."))["outcome"], "correct")
        self.assertEqual(
            review.review(case, self.response(answer + ", because I calculated it"))["outcome"],
            "manual_review",
        )
        self.assertEqual(
            review.review(case, self.response(answer, "truncated"))["outcome"], "truncated"
        )


if __name__ == "__main__":
    unittest.main()
