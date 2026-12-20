"""Meaningful invariants for fixed cross-model transfer and isolated prompts."""

import json
import unittest
from collections import Counter

from experiments.jobs import cognitive_traps_four_model_transfer_20261103 as worker
from scripts import build_cognitive_traps_four_model_transfer_20261103 as builder
from scripts import report_cognitive_traps_four_model_transfer_20261103 as report
from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (builder.PREVIOUS / "report/selected_all_cases.json").exists():
            cls.data = builder.build_dataset()
        else:
            cls.data = json.loads((builder.ASSET / "all.json").read_bytes())
        cls.public = builder.public_inputs(cls.data)

    def test_panel_is_fixed_and_has_baseline_and_position_controls(self):
        self.assertEqual(self.data["n_source_situations"], 175)
        self.assertEqual(len(self.data["cases"]), 962)
        self.assertEqual(len({c["case_id"] for c in self.data["cases"]}), 962)
        counts = Counter(c["rewrite_role"] for c in self.data["cases"])
        self.assertEqual(counts["original_trap"], 175)
        for role in ("source_control", "matched_control", "candidate", "wrapper_replication"):
            self.assertEqual(counts[role], 175)
        self.assertEqual(counts["paragraph_question_last"], 29)
        self.assertEqual(len(self.data["fixed_prior_9b_position_robust_worlds"]), 4)

    def test_every_public_prompt_is_one_question_without_private_labels(self):
        for case, row in zip(self.data["cases"], self.public, strict=True):
            self.assertEqual(set(row), {"case_id", "messages"})
            self.assertEqual(
                row["messages"],
                [
                    {"role": "system", "content": builder.SYSTEM},
                    {"role": "user", "content": case["question"]},
                ],
            )
            self.assertEqual(case["analysis_design"]["analysis_split"], "feature_discovery")
            self.assertNotIn("options", case)

    def test_loaded_frozen_panel_and_tamper_detection(self):
        root = builder.ROOT
        path = root / "results/cognitive_traps_four_model_transfer_20261103/frozen_plan.json"
        plan = json.loads((path if path.exists() else builder.ASSET / "input_manifest.json").read_bytes())
        cases, public = worker.validate_inputs(
            plan, builder.ASSET / "all.json", builder.ASSET / "inputs.jsonl"
        )
        self.assertEqual(len(cases), len(public))
        with self.assertRaises(ValueError):
            worker.validate_inputs(
                dict(plan, dataset_sha256="0" * 64),
                builder.ASSET / "all.json",
                builder.ASSET / "inputs.jsonl",
            )

    def test_trap_signature_requires_solved_controls_and_position_replication(self):
        def row(outcome):
            return {"outcome": outcome}

        group = {r: row("correct") for r in ("source_control", "matched_control", "original_trap")}
        group.update({r: row("lure") for r in ("candidate", "wrapper_replication")})
        self.assertTrue(report.signature(group))
        self.assertFalse(report.world_metrics(group)["position_robust_signature"])
        group.update(
            {r: row("lure") for r in ("paragraph_question_last", "paragraph_question_last_wrapper")}
        )
        self.assertTrue(report.world_metrics(group)["position_robust_signature"])
        group["matched_control"] = row("other_incorrect")
        self.assertFalse(report.signature(group))

    def test_ambiguity_is_only_in_possible_signature(self):
        group = {r: {"outcome": "correct"} for r in ("source_control", "matched_control")}
        group.update({r: {"outcome": "lure"} for r in ("candidate", "wrapper_replication")})
        group["matched_control"] = {
            "outcome": "manual_review",
            "semantic_review": {"possible_outcomes": ["correct", "other_incorrect"]},
        }
        self.assertFalse(report.signature(group))
        self.assertTrue(report.signature(group, upper=True))
        group["candidate"] = group["matched_control"]
        self.assertFalse(report.signature(group, upper=True))

    def test_secondary_review_keeps_bare_negative_and_vague_nothing_ambiguous(self):
        case = next(c for c in self.data["cases"] if c["family"] == "conditional_direction")
        for answer in ("False", "Nothing", "Nothing follows"):
            self.assertIsNone(
                secondary.review(
                    case,
                    {
                        "score_text": answer,
                        "outcome": "manual_review",
                        "truncated": False,
                    },
                )
            )

    def test_secondary_no_ticket_review_requires_empty_closed_record(self):
        case = next(c for c in self.data["cases"] if c["family"] == "false_premise")
        row = {"score_text": "No ticket applies", "outcome": "manual_review", "truncated": False}
        self.assertEqual(secondary.review(case, row)["outcome"], "correct")
        changed = json.loads(json.dumps(case))
        query = changed["oracle"]["query"]
        changed["oracle"]["facts"]["complete_entries"].append(
            {"person": query["person"], "door": query["door"], "ticket": 1}
        )
        self.assertIsNone(secondary.review(changed, row))


if __name__ == "__main__":
    unittest.main()
