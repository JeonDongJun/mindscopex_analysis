"""Pure-logic tests for case selection in the CRT response job."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load_job():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    path = ROOT / "experiments" / "jobs" / "crt_text_responses.py"
    spec = importlib.util.spec_from_file_location("crt_text_responses_job", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


job = _load_job()


def _cases(*case_ids: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(case_id=case_id) for case_id in case_ids]


class CaseIdFilterTests(unittest.TestCase):
    def test_clean_twin_presets_are_registered(self) -> None:
        for role in ("calibration", "confirmation"):
            dataset_id = f"canonical_clean_twins_{role}_v1"
            cases, preset, dataset, _reference = job._load_cases(
                {"dataset": {"preset": dataset_id}}
            )

            self.assertEqual(preset, dataset_id)
            self.assertEqual(dataset, dataset_id)
            self.assertEqual(len(cases), 14)

    def test_preserves_the_explicit_config_order(self) -> None:
        selected = job._filter_cases_by_ids(_cases("a", "b", "c"), ["c", "a"])

        self.assertEqual([case.case_id for case in selected], ["c", "a"])

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, r"duplicate IDs.*'b'"):
            job._filter_cases_by_ids(_cases("a", "b"), ["b", "a", "b"])

    def test_rejects_ids_unavailable_after_the_broader_filters(self) -> None:
        with self.assertRaisesRegex(ValueError, r"families/limit_per_family.*'filtered-out'"):
            job._filter_cases_by_ids(_cases("kept"), ["filtered-out"])

    def test_requires_a_list_containing_only_strings(self) -> None:
        for invalid in ("a", ("a",), ["a", 2]):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(TypeError, r"list of strings"):
                    job._filter_cases_by_ids(_cases("a"), invalid)

    def test_load_cases_applies_case_ids_after_family_and_limit_filters(self) -> None:
        filtered = _cases("first-after-filter", "second-after-filter")
        config = {
            "dataset": {
                "preset": "canonical_traps_v1",
                "families": ["months"],
                "limit_per_family": 2,
                "case_ids": ["second-after-filter", "first-after-filter"],
            }
        }
        info = SimpleNamespace(source={"project_url": "https://example.test/dataset"})

        with (
            mock.patch.object(job, "lure_dataset_cases", return_value=filtered) as load_cases,
            mock.patch.object(job, "lure_dataset_info", return_value=info),
        ):
            selected, preset, dataset, reference = job._load_cases(config)

        load_cases.assert_called_once_with(
            "canonical_traps_v1", families=("months",), limit_per_family=2
        )
        self.assertEqual(
            [case.case_id for case in selected],
            ["second-after-filter", "first-after-filter"],
        )
        self.assertEqual(preset, "canonical_traps_v1")
        self.assertEqual(dataset, "canonical_traps_v1")
        self.assertEqual(reference, "https://example.test/dataset")


if __name__ == "__main__":
    unittest.main()
