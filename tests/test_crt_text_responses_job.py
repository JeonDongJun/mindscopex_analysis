"""Pure-logic tests for case selection in the CRT response job."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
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
    def test_decoding_policy_keeps_protocol_defaults_and_validates_greedy(self) -> None:
        native = job.PROTOCOLS["qwen_native"]
        self.assertTrue(job._generation_policy({}, native, [42, 43])["do_sample"])
        greedy = job._generation_policy(
            {"do_sample": False, "num_beams": 1, "temperature": 0}, native, [42]
        )
        self.assertEqual(greedy["decoding"], "greedy")
        self.assertIsNone(greedy["temperature"])
        self.assertFalse(job._generation_policy(
            {}, job.PROTOCOLS["deterministic_replication"], [42]
        )["do_sample"])
        for settings, seeds in (({"do_sample": "false"}, [42]),
                                ({"num_beams": 2}, [42]),
                                ({"num_beams": True}, [42]),
                                ({"do_sample": False}, [42, 43]),
                                ({"temperature": 0.7}, [42])):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                job._generation_policy(settings, native, seeds)

    def test_retry_allowlist_preserves_original_case_ids_and_exact_attempt_keys(self) -> None:
        case_id = "hagendorff_crt_difference_001"
        selection = {"case_ids": [case_id], "source_model_id": "Qwen/fake", "attempt_keys": [
            {"case_id": case_id, "enable_thinking": True, "seed": 640}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "retry.json"
            path.write_text(json.dumps(selection), encoding="utf-8")
            config = {"dataset": {"preset": "hagendorff_full", "case_selection_path": str(path)}}
            cases, _, _, _ = job._load_cases(config)
            self.assertEqual([case.case_id for case in cases], [case_id])
            job._validate_retry_selection(selection, cases, ["Qwen/fake"], [True], [640])
            for models, modes, seeds in ((["another"], [True], [640]),
                                         (["Qwen/fake"], [False, True], [640]),
                                         (["Qwen/fake"], [True], [641])):
                with self.subTest(models=models, modes=modes), self.assertRaises(ValueError):
                    job._validate_retry_selection(selection, cases, models, modes, seeds)
            selection["attempt_keys"][0]["seed"] = True
            with self.assertRaises(ValueError):
                job._validate_retry_selection(selection, cases, ["Qwen/fake"], [True], [640])

    def test_greedy_native_protocol_forwards_actual_policy_and_records_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                '[run]\nname="greedy_fixture"\n[model]\nids=["fake"]\ndtype="float32"\n'
                '[generation]\ndo_sample=false\nnum_beams=1\nseeds=[640]\n'
                'thinking_modes=[false,true]\nmax_new_tokens=2048\n', encoding="utf-8",
            )
            with (
                mock.patch.object(
                    job, "_load_cases", return_value=(_cases("a"), "pilot", "crt_pilot", "source")
                ),
                mock.patch.object(
                    job, "load_qwen_text_generation_model", return_value=(object(), object())
                ),
                mock.patch.object(job, "generate_crt_response_suite") as generate,
                mock.patch.object(job, "_save_response_checkpoint"),
                mock.patch.object(job, "save_crt_markdown_report"),
                mock.patch.object(job, "_save_figures", return_value=[]),
                mock.patch.object(job, "_git_value", return_value="fixture"),
            ):
                destination = job.run(path, Path(tmp) / "out")
            self.assertEqual(generate.call_count, 1)
            self.assertFalse(generate.call_args.kwargs["do_sample"])
            self.assertEqual(generate.call_args.kwargs["generation_kwargs"], {"num_beams": 1})
            self.assertEqual(generate.call_args.kwargs["max_retries"], 0)
            manifest = json.loads((destination / "manifest.json").read_text())
            self.assertEqual(manifest["effective_generation_policy"]["decoding"], "greedy")
            self.assertEqual(manifest["sampling_parameters_by_mode"], {"False": {}, "True": {}})

    def test_frontier_matched_candidate_preset_and_selection(self) -> None:
        case_id = "frontier_synth_wolf_openai_gpt_5_6_sol_two_stall_canoe_09__trap"
        cases, preset, dataset, _reference = job._load_cases(
            {
                "dataset": {
                    "preset": "frontier_qwen_matched_candidates_v1",
                    "case_ids": [case_id],
                }
            }
        )

        self.assertEqual(preset, "frontier_qwen_matched_candidates_v1")
        self.assertEqual(dataset, "frontier_qwen_matched_candidates_v1")
        self.assertEqual([case.case_id for case in cases], [case_id])

    def test_clean_twin_presets_are_registered(self) -> None:
        for role in ("calibration", "confirmation"):
            dataset_id = f"canonical_clean_twins_{role}_v1"
            cases, preset, dataset, _reference = job._load_cases(
                {"dataset": {"preset": dataset_id}}
            )

            self.assertEqual(preset, dataset_id)
            self.assertEqual(dataset, dataset_id)
            self.assertEqual(len(cases), 14)

    def test_trap_clean_rescue_ab_preset_is_registered(self) -> None:
        cases, preset, dataset, _reference = job._load_cases(
            {"dataset": {"preset": "trap_clean_rescue_ab_dev_v1"}}
        )
        self.assertEqual(preset, "trap_clean_rescue_ab_dev_v1")
        self.assertEqual(dataset, preset)
        self.assertEqual(len(cases), 39)
        self.assertEqual(
            {case.condition for case in cases}, {"trap", "old_clean", "clean"}
        )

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
