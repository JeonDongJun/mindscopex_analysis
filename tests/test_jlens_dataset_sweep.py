"""Selection and summary guards for the quality-tiered J-Lens sweep."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from experiments.jobs.jlens_dataset_sweep import novel_terms, select_cases, summarize
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/jlens_dataset_sweep_9b_2026_10_04.toml"


class JLensDatasetSweepTests(unittest.TestCase):
    def test_selection_preserves_pairs_and_quality_tiers(self) -> None:
        config = load_toml(CONFIG)
        selected = select_cases(config["datasets"], seed=42)
        counts = Counter(metadata["dataset"] for _, metadata in selected)
        self.assertEqual(counts["crt_fresh_v2"], 30)
        self.assertEqual(counts["canonical_traps_v1"], 46)
        self.assertEqual(counts["goal_affordance_traps_v1"], 120)
        self.assertEqual(counts["goal_affordance_dose_v2"], 129)
        self.assertEqual(counts["hagendorff_semantic_illusion"], 50)
        self.assertTrue(all(metadata["tier"] for _, metadata in selected))
        pair_conditions: dict[tuple[str, str], set[str]] = {}
        for _, metadata in selected:
            if metadata["comparison"] == "same_answer":
                key = (metadata["dataset"], metadata["pair_id"])
                pair_conditions.setdefault(key, set()).add(metadata["condition"])
        self.assertTrue(all(len(conditions) == 2 for conditions in pair_conditions.values()))

    def test_lexical_novelty_excludes_prompt_and_answer(self) -> None:
        case = SimpleNamespace(
            prompt="A boat and a potato cost $110. Answer:",
            correct_answer=" $5", lure_answer=" $10",
        )
        tokens = json.dumps([" boat", " half", " $10", " remainder", "?"])
        self.assertEqual(novel_terms(tokens, case), ["half", "remainder"])

    def test_same_answer_delta_keeps_pair_unit(self) -> None:
        base = {
            "dataset": "example", "pair_id": "one", "family": "race",
            "layer": 15, "position": 0, "comparison": "same_answer",
            "trap_condition": "trap", "clean_condition": "clean",
            "correct_answer": " 3", "lure_answer": " 2",
            "j_novel_terms": "[]", "logit_novel_terms": "[]",
        }
        trap = {**base, "condition": "trap", "j_margin": 2.0,
                "logit_lens_margin": 1.0, "final_choice_margin": 3.0}
        clean = {**base, "condition": "clean", "j_margin": -1.0,
                 "logit_lens_margin": -2.0, "final_choice_margin": -3.0}
        groups, deltas = summarize([trap, clean])
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]["delta_j_margin"], 3.0)
        self.assertEqual(deltas[0]["delta_final_margin"], 6.0)


if __name__ == "__main__":
    unittest.main()
