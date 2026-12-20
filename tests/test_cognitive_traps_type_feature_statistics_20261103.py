"""Independent situations, blind feature selection, and exact inference invariants."""

import copy
import math
import unittest

from scripts import cognitive_traps_type_feature_statistics_20261103 as stats


def metadata():
    rows = []
    for family in range(12):
        for world in range(30):
            split = stats.SPLITS[0 if world < 18 else 1 if world < 24 else 2]
            for condition in sorted(stats.CONDITIONS):
                rows.append(
                    {
                        "index": len(rows),
                        "scenario_id": f"f{family}_w{world:02d}",
                        "family": f"f{family}",
                        "condition": condition,
                        "analysis_split": split,
                        "prompt_length": 100 + world,
                    }
                )
    return {"cases": rows}


class TypeStatisticsTests(unittest.TestCase):
    def test_four_conditions_are_one_situation_and_cannot_cross_splits(self):
        sample = metadata()
        design = stats.build_design(sample)
        self.assertEqual(len(design), 360)
        self.assertEqual(design[0]["case_indices"], [0, 1, 2, 3])
        sample["cases"][0]["analysis_split"] = "reserved_test"
        with self.assertRaises(ValueError):
            stats.build_design(sample)

    def test_three_conditions_required_for_world_feature_hit(self):
        import numpy as np

        design = stats.build_design(metadata())
        indices = np.zeros((1440, 3, 1), dtype="int32")
        values = np.zeros((1440, 3, 1), dtype="float32")
        values[:3, 0, 0] = 1
        values[4:6, 0, 0] = 1
        hits = stats.world_hits(indices, values, design, 1)
        self.assertTrue(hits[0, 0])
        self.assertFalse(hits[1, 0])

    def test_unseen_only_feature_cannot_enter_discovery_selection(self):
        import numpy as np

        design = stats.build_design(metadata())
        hits = np.zeros((360, 2), dtype="bool")
        for i, world in enumerate(design):
            if world["family"] == "f0":
                hits[i, 0 if world["split"] == stats.SPLITS[0] else 1] = True
        receipt = {
            "model_key": "test",
            "top_k": 50,
            "layer": 0,
            "checkpoint_id": "test",
            "repo_id": "test",
            "revision": "a" * 40,
            "fit_qualified": True,
        }
        rows = stats.discovery_candidates(hits, design, receipt)
        self.assertEqual([r["feature_id"] for r in rows if r["family"] == "f0"], [0])
        altered = copy.deepcopy(rows)
        selected = stats.select_across_layers(rows)
        self.assertEqual(rows, altered)
        self.assertEqual(len(selected), 1)

    def test_exact_fisher_and_holm_arbitrary_dependence_control(self):
        self.assertAlmostEqual(stats.fisher_greater(6, 6, 0, 66), 1 / math.comb(72, 6))
        self.assertEqual(stats.fisher_greater(0, 6, 66, 66), 1)
        adjusted = stats.holm_adjust([0.04, 0.001, 0.01])
        for actual, expected in zip(adjusted, [0.04, 0.003, 0.02], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_length_controls_stay_in_partition_and_exclude_target_type(self):
        design = stats.build_design(metadata())
        active = [w["family"] == "f0" for w in design]
        row = stats.split_metrics(active, design, "f0", "reserved_test")
        self.assertEqual(row["positive_hits"], 6)
        self.assertEqual(row["matched_negative_n"], 18)
        self.assertEqual(len(set(row["length_matched_worlds"])), 18)
        mapping = {w["scenario_id"]: w for w in design}
        self.assertTrue(
            all(
                mapping[w]["split"] == "reserved_test" and mapping[w]["family"] != "f0"
                for w in row["length_matched_worlds"]
            )
        )


if __name__ == "__main__":
    unittest.main()
