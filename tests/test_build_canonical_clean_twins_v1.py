from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_canonical_clean_twins_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "build_canonical_clean_twins_v1.py",
)
builder = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = builder
_SPEC.loader.exec_module(builder)


class CleanTwinBuilderTests(unittest.TestCase):
    def test_both_roles_are_complete_and_keep_answer_mapping(self) -> None:
        for role in ("calibration", "confirmation"):
            payload = builder.build(role)
            self.assertEqual(payload["n_cases"], 14)
            self.assertEqual(payload["n_semantic_seeds"], 7)
            self.assertEqual(payload["n_primary_seeds"], 5)
            by_pair: dict[str, dict[str, dict]] = {}
            for row in payload["cases"]:
                by_pair.setdefault(row["pair_id"], {})[row["condition"]] = row
            self.assertEqual(len(by_pair), 7)
            for pair_id, surfaces in by_pair.items():
                self.assertEqual(set(surfaces), {"trap", "clean_twin"}, pair_id)
                trap, clean = surfaces["trap"], surfaces["clean_twin"]
                self.assertEqual(trap["correct_answer"], clean["correct_answer"])
                self.assertEqual(trap["lure_answer"], clean["lure_answer"])
                self.assertNotEqual(trap["question"], clean["question"])

    def test_traps_are_exact_source_replays(self) -> None:
        source = builder.read_json(builder.SOURCE)
        source_by_id = {row["case_id"]: row for row in source["cases"]}
        payload = builder.build("calibration", source)

        for row in payload["cases"]:
            if row["condition"] != "trap":
                continue
            self.assertEqual(
                row["question"],
                source_by_id[row["source_case_id"]]["question"],
                row["case_id"],
            )

    def test_confirmation_is_frozen_as_a_distinct_wording(self) -> None:
        calibration = builder.build("calibration")
        confirmation = builder.build("confirmation")
        cal_by_semantic = {
            row["semantic_id"]: row["question"]
            for row in calibration["cases"]
            if row["condition"] == "clean_twin"
        }
        confirm_by_semantic = {
            row["semantic_id"]: row["question"]
            for row in confirmation["cases"]
            if row["condition"] == "clean_twin"
        }

        self.assertEqual(set(cal_by_semantic), set(confirm_by_semantic))
        for semantic_id in cal_by_semantic:
            self.assertNotEqual(
                cal_by_semantic[semantic_id],
                confirm_by_semantic[semantic_id],
                semantic_id,
            )

    def test_widgets_uses_the_actual_rescue_surface_and_is_sensitivity_only(self) -> None:
        payload = builder.build("calibration")
        rows = [row for row in payload["cases"] if row["semantic_id"] == "widgets_per_machine"]

        self.assertEqual({row["source_condition"] for row in rows}, {"focused"})
        self.assertEqual({row["analysis_role"] for row in rows}, {"sensitivity"})

    def test_main_can_write_both_datasets_to_an_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            original_parse_args = builder.parse_args
            try:
                builder.parse_args = lambda: type("Args", (), {"output_dir": output})()
                builder.main()
            finally:
                builder.parse_args = original_parse_args

            for path in builder.OUTPUTS.values():
                self.assertTrue((output / path.name).is_file())


if __name__ == "__main__":
    unittest.main()
