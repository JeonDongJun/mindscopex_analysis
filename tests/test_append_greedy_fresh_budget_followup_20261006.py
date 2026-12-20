from __future__ import annotations

import copy
import json
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import append_greedy_fresh_budget_followup_20261006 as builder
from scripts.append_greedy_fresh_transfer_20261006 import COHORT_PATH, build_jobs

ROOT = Path(__file__).resolve().parents[1]


class FreshBudgetFollowupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        assets = self.root / COHORT_PATH
        assets.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / COHORT_PATH, assets)
        for layer, bank in ((47, "l47"), (55, "l55")):
            relative = f"experiments/configs/research_20261006_greedy_{bank}_type_matrix.toml"
            source = tomllib.loads((ROOT / relative).read_text(encoding="utf-8"))
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
            bank_path = source["sae"]["feature_bank_path"]
            (self.root / bank_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / bank_path, self.root / bank_path)
        entries = build_jobs(self.root)
        self.queue = self.root / "queue.json"
        self.plan = {"deadline": "2026-10-06T23:00:00+09:00", "sessions": ["own-a"],
                     "session_prefix": "own", "jobs": entries, "custom": {"keep": True}}
        self.queue.write_text(json.dumps(self.plan), encoding="utf-8")

    def test_exact_conditional_greedy_policy_and_original_denominator(self):
        entries = builder.build_jobs(self.root)
        self.assertEqual(len(entries), 2)
        for entry in entries:
            config = tomllib.loads((self.root / entry["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["generation"]["enable_thinking"], True)
            self.assertEqual(config["generation"]["thinking_max_new_tokens"], 8192)
            self.assertIs(config["generation"]["do_sample"], False)
            self.assertEqual(config["generation"]["seeds"], [42])
            self.assertEqual(entry["when"]["job"], entry["source_job"])
            self.assertEqual(entry["original_pair_cases"], 24)
            self.assertIs(entry["independent_generalization"], False)
            self.assertIs(entry["feature_selection_allowed"], False)

    def test_append_is_idempotent_and_preserves_all_existing_jobs(self):
        with patch.object(builder, "validate_plan", side_effect=lambda plan, root: plan):
            builder.prepare(self.queue, root=self.root, apply=True)
            first = json.loads(self.queue.read_text(encoding="utf-8"))
            builder.prepare(self.queue, root=self.root, apply=True)
        self.assertEqual(first, json.loads(self.queue.read_text(encoding="utf-8")))
        self.assertEqual(first["jobs"][:len(self.plan["jobs"])], self.plan["jobs"])
        self.assertEqual(first["custom"], {"keep": True})

    def test_proposal_does_not_mutate_queue(self):
        original = self.queue.read_bytes()
        with patch.object(builder, "validate_plan", side_effect=lambda plan, root: plan):
            result = builder.prepare(self.queue, root=self.root)
        self.assertFalse(result["applied"])
        self.assertEqual(self.queue.read_bytes(), original)

    def test_reject_changed_main_prompt_and_policy(self):
        path = self.root / "experiments/configs" / (
            "research_20261006_greedy_fresh_behavior_27b_4096.toml"
        )
        original = path.read_text(encoding="utf-8")
        for changed in (
            original.replace("do_sample = false", "do_sample = true"),
            original.replace("in the final answer.", "during reasoning."),
            original.replace("seeds = [42]", "seeds = [43]"),
            original.replace("thinking_max_new_tokens = 4096", "thinking_max_new_tokens = 8192"),
        ):
            with self.subTest(changed=changed != original):
                path.write_text(changed, encoding="utf-8")
                with self.assertRaises(ValueError):
                    builder.build_jobs(self.root)
                path.write_text(original, encoding="utf-8")

    def test_reject_missing_source_job(self):
        altered = copy.deepcopy(self.plan)
        altered["jobs"] = altered["jobs"][1:]
        self.queue.write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "main jobs"):
            builder.prepare(self.queue, root=self.root, apply=True)
        self.assertEqual(json.loads(self.queue.read_text(encoding="utf-8")), altered)


if __name__ == "__main__":
    unittest.main()
