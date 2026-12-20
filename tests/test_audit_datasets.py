from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from audit_datasets import audit  # noqa: E402


class DatasetAuditTests(unittest.TestCase):
    def test_committed_catalog_has_no_integrity_errors(self) -> None:
        report = audit()

        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["datasets"]), 36)
        self.assertEqual(report["total_cases"], 2404)

    def test_known_exact_overlaps_remain_explicit(self) -> None:
        report = audit()
        overlap_sets = [
            {(dataset_id, case_id) for dataset_id, case_id in group}
            for group in report["exact_overlaps"]
        ]

        self.assertIn(
            {
                ("crt7_classic", "crt7_001"),
                ("crt_pilot", "bat_ball_original"),
            },
            overlap_sets,
        )
        self.assertIn(
            {
                ("crt7_classic", "crt7_002"),
                ("crt_pilot", "machines_widgets"),
            },
            overlap_sets,
        )
        self.assertIn(
            {
                (
                    "canonical_clean_twins_calibration_v1",
                    "clean_twin_calibration_race_third__trap",
                ),
                (
                    "canonical_clean_twins_confirmation_v1",
                    "clean_twin_confirmation_race_third__trap",
                ),
                ("canonical_traps_v1", "race_third__backgrounded"),
                ("trap_clean_rescue_ab_dev_v1", "clean_twin_confirmation_race_third_rescue_v1_ab__trap"),
                ("trap_clean_rescue_dev_v1", "clean_twin_confirmation_race_third_rescue_v1__trap"),
            },
            overlap_sets,
        )


if __name__ == "__main__":
    unittest.main()
