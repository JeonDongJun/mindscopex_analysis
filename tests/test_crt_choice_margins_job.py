from __future__ import annotations

import unittest

from experiments.jobs.crt_choice_margins import _load_cases, _model_id


class ChoiceMarginJobTests(unittest.TestCase):
    def test_case_ids_select_in_config_order(self) -> None:
        wanted = [
            "clean_twin_confirmation_dead_cat_appos__clean_twin",
            "clean_twin_confirmation_dead_cat_appos__trap",
        ]

        dataset_id, cases = _load_cases(
            {
                "dataset": {
                    "id": "canonical_clean_twins_confirmation_v1",
                    "case_ids": wanted,
                }
            }
        )

        self.assertEqual(dataset_id, "canonical_clean_twins_confirmation_v1")
        self.assertEqual([case.case_id for case in cases], wanted)

    def test_exactly_one_model_is_required(self) -> None:
        self.assertEqual(_model_id({"model": {"ids": ["model"]}}), "model")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            _model_id({"model": {"ids": ["a", "b"]}})


if __name__ == "__main__":
    unittest.main()
