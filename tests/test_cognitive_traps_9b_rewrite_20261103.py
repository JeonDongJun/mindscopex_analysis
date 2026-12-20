import unittest

from scripts import cognitive_traps_9b_rewrite_20261103 as engine
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grading
from scripts import drive_cognitive_traps_9b_rewrite_20261103 as driver


class RewriteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.selection = driver.select_sources()

    def test_selection_is_175_discovery_controls_across_12_types(self):
        self.assertEqual(len(self.cases), 175)
        self.assertEqual(len({c["family"] for c in self.cases}), 12)
        self.assertTrue(
            all(
                c["analysis_design"]["analysis_split"] == "feature_discovery"
                and c["condition"] == "clean"
                for c in self.cases
            )
        )

    def test_all_six_operations_preserve_oracle_answer_and_premise_coverage(self):
        for case in self.cases:
            parent = engine.root_node(case)
            original = engine.render(parent)[0]
            variants = []
            for op in engine.OPS:
                node = engine.child(parent, op, 1)
                engine.validate_node(node)
                row = engine.as_case(node)
                self.assertNotEqual(row["question"], original)
                self.assertEqual(row["oracle"], case["oracle"])
                self.assertEqual(row["answer_spec"], case["answer_spec"])
                variants.append(row["question"])
            self.assertEqual(len(set(variants)), 6, case["case_id"])

    def test_composed_edits_keep_exact_lexical_segments_in_matched_control(self):
        for case in self.cases:
            node = engine.root_node(case)
            for i, op in enumerate(engine.OPS, 1):
                node = engine.child(node, op, i)
            engine.validate_node(node)
            _, a, q1 = engine.render(node)
            _, b, q2 = engine.render(node, matched=True)
            self.assertEqual(a, b)
            self.assertEqual(q1, q2)
            self.assertTrue(a[-1]["redundant_copy"])

    def test_reordering_preserves_exchange_order_and_dependent_group_mentions(self):
        for case in self.cases:
            order = engine.safe_order(case["family"], len(case["atomic_facts"]))
            self.assertEqual(set(order), set(range(len(case["atomic_facts"]))))
            if case["family"] == "state_tracking":
                self.assertEqual([x for x in order if x >= 2], list(range(2, len(order))))
            if case["family"] == "denominator_switch":
                self.assertEqual(order.index(1), order.index(0) + 1)
            if case["family"] == "sequential_percentage":
                self.assertLess(order.index(1), order.index(2))

    def test_heldout_sources_and_repeated_operations_are_rejected(self):
        case = dict(self.cases[0])
        case["analysis_design"] = dict(case["analysis_design"], analysis_split="reserved_test")
        with self.assertRaises(ValueError):
            engine.root_node(case)
        node = engine.child(engine.root_node(self.cases[0]), engine.OPS[0], 1)
        with self.assertRaises(ValueError):
            engine.child(node, engine.OPS[0], 2)

    def test_semantic_grade_does_not_force_bare_false_to_correct(self):
        case = next(c for c in self.cases if c["family"] == "belief_bias")
        r = grading.grade(case, "False", [1, 99], [99])
        self.assertEqual(r["outcome"], "manual_review")
        self.assertEqual(grading.grade(case, "True", [1, 99], [99])["outcome"], "lure")
        event = next(c for c in self.cases if c["family"] == "false_premise")
        self.assertEqual(grading.grade(event, "None", [1, 99], [99])["outcome"], "correct")
        self.assertEqual(grading.grade(case, "True", [1] * 64, [99])["outcome"], "truncated")

    def test_parent_ranking_uses_actual_lure_before_auxiliary_confidence(self):
        a = {"outcome": "correct", "mean_generated_logprob": -0.1, "case_id": "a"}
        b = {"outcome": "lure", "mean_generated_logprob": -4, "case_id": "b"}
        self.assertLess(driver.rank(b), driver.rank(a))
        self.assertLess(driver.rank(dict(a, mean_generated_logprob=-2)), driver.rank(a))

    def test_semantic_qualification_excludes_entire_base_rate_branches(self):
        case = next(c for c in self.cases if c["family"] == "base_rate")
        root = engine.root_node(case)
        self.assertTrue(driver.semantically_eligible(engine.child(root, "role_scope_rephrase", 1)))
        invalid = engine.child(root, "late_question_restriction", 1)
        self.assertFalse(driver.semantically_eligible(invalid))
        self.assertFalse(
            driver.semantically_eligible(engine.child(invalid, "redundant_distractor", 2))
        )
        self.assertFalse(driver.semantically_eligible(engine.child(root, "safe_record_order", 1)))


if __name__ == "__main__":
    unittest.main()
