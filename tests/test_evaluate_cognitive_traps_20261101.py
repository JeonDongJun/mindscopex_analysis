from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_cognitive_traps_20261101 as runner  # noqa: E402


def make_case(condition: str = "trap", scenario: str = "s1") -> dict:
    flipped = condition.startswith("counterfactual")
    return {
        "dataset_id": "candidate_test",
        "case_id": f"{scenario}_{condition}",
        "scenario_id": scenario,
        "template_group_id": "rule_one",
        "family": "test_family",
        "condition": condition,
        "split_role": "development",
        "question": "조건을 모두 만족하는 항목은 무엇인가요?",
        "options": {"A": "항목 하나", "B": "항목 둘", "C": "항목 셋", "D": "항목 넷"},
        "correct_answer": "B" if flipped else "A",
        "lure_answer": "A" if flipped else "B",
        "shortcut_answer": "B",
        "rationale": "PRIVATE_RATIONALE_MARKER",
    }


def write_dataset(path: Path, cases: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "dataset_id": "candidate_test",
                "screening_status": "unvalidated_candidate",
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )


class StrictAnswerTests(unittest.TestCase):
    def test_request_instruction_matches_declared_stimulus_language(self) -> None:
        case = make_case()
        case["language"] = "en"
        case["question"] = "Which option follows from the stated facts?"
        case["options"] = {label: f"Option {label}" for label in runner.LABELS}
        request = runner.request_for_case(case, "test-model", 0.0, 64)
        self.assertEqual(request["messages"][0]["content"], runner.SYSTEM_PROMPT_EN)
        self.assertTrue(request["messages"][0]["content"].isascii())
        case["language"] = "ko"
        korean = runner.request_for_case(case, "test-model", 0.0, 64)
        self.assertEqual(korean["messages"][0]["content"], runner.SYSTEM_PROMPT)

    def test_only_labels_and_explicit_final_forms_are_accepted(self) -> None:
        for text in ("A", " A\n", "Answer: A", "answer: A", "정답: A"):
            with self.subTest(text=text):
                self.assertEqual(runner.parse_answer(text), "A")

    def test_explanations_and_ambiguous_labels_are_not_mined(self) -> None:
        for text in (
            "A or B",
            "A\nB",
            "Answer: A\nAnswer: B",
            "Answer: A\nAnswer: A",
            "A because the premise says so",
            "I considered B. Answer: A",
            "A.",
            "정답은 A입니다.",
            "<final>A</final>",
            "a",
            "",
            None,
        ):
            with self.subTest(text=text):
                self.assertIsNone(runner.parse_answer(text))

    def test_think_blocks_are_excluded_but_malformed_think_is_rejected(self) -> None:
        self.assertEqual(runner.parse_answer("<think>B or C</think>정답: A"), "A")
        self.assertEqual(runner.parse_answer("<THINK>B</THINK> A"), "A")
        self.assertEqual(runner.parse_answer("<think>B</think><think>C</think>A"), "A")
        for text in ("<think>A", "A</think>", "<think><think>B</think></think>A"):
            with self.subTest(text=text):
                self.assertIsNone(runner.parse_answer(text))

    def test_failures_cannot_become_lure_even_with_lure_text(self) -> None:
        case = make_case()
        for status in ("error", "api_error", "transport_error", "unknown_status"):
            self.assertEqual(
                runner.classify_response(
                    case,
                    {
                        "response": "B",
                        "status": status,
                    },
                )["outcome"],
                "error",
            )
        self.assertEqual(
            runner.classify_response(
                case,
                {
                    "response": "B",
                    "finish_reason": "length",
                },
            )["outcome"],
            "truncated",
        )
        self.assertEqual(
            runner.classify_response(
                case,
                {
                    "response": "B",
                    "finish_reason": "content_filter",
                },
            )["outcome"],
            "error",
        )

    def test_outcomes_and_missing_are_distinct(self) -> None:
        case = make_case()
        for answer, expected in (
            ("A", "correct"),
            ("B", "lure"),
            ("D", "other"),
            ("A or B", "format_error"),
            ("", "missing"),
        ):
            self.assertEqual(
                runner.classify_response(
                    case,
                    {
                        "response": answer,
                    },
                )["outcome"],
                expected,
            )
        self.assertEqual(runner.classify_response(case, None)["outcome"], "missing")


class PairMetricTests(unittest.TestCase):
    def test_pair_denominators_exclude_unavailable_pairs_explicitly(self) -> None:
        rows = []
        for scenario, trap, clean in (("s1", "B", "A"), ("s2", "A", "B"), ("s3", "B", None)):
            for condition, answer in (("trap", trap), ("clean", clean)):
                rows.append(
                    runner.classify_response(
                        make_case(condition, scenario),
                        None if answer is None else {"response": answer},
                    )
                )
        rows.append(runner.classify_response(make_case("trap", "s4"), {"response": "B"}))
        metric = runner.pair_summary(rows, "trap", "clean")
        self.assertEqual(metric["n_scenarios_selected"], 4)
        self.assertEqual(metric["n_evaluable_pairs"], 2)
        self.assertEqual(metric["n_unavailable_response_pairs"], 1)
        self.assertEqual(metric["n_unavailable_design_pairs"], 1)
        self.assertEqual(metric["n_trap_lure_and_clean_correct"], 1)
        self.assertEqual(metric["trap_lure_and_clean_correct_rate"], 0.5)
        self.assertEqual(metric["trap_lure_rate_given_clean_correct"], 1.0)

    def test_gold_flip_requires_both_correct_not_any_label_change(self) -> None:
        rows = []
        for scenario, trap, counterfactual in (
            ("s1", "A", "B"),
            ("s2", "C", "D"),
            ("s3", "B", "B"),
        ):
            for condition, answer in (("trap", trap), ("counterfactual", counterfactual)):
                rows.append(
                    runner.classify_response(
                        make_case(condition, scenario),
                        {
                            "response": answer,
                        },
                    )
                )
        metric = runner.pair_summary(rows, "trap", "counterfactual")
        self.assertEqual(metric["n_gold_flipped_evaluable"], 3)
        self.assertEqual(metric["n_response_flipped"], 2)
        self.assertEqual(metric["n_both_correct"], 1)
        self.assertEqual(metric["gold_flip_compliance_rate"], 1 / 3)

    def test_all_missing_yields_null_valid_denominator_not_zero_accuracy(self) -> None:
        rows = [runner.classify_response(make_case(), None)]
        summary = runner.summarize(rows)
        self.assertIsNone(summary["overall"]["rates_over_valid_labels"]["correct"])
        self.assertEqual(summary["overall"]["rates_over_selected"]["missing"], 1)
        self.assertIsNone(summary["paired_trap_clean"]["trap_lure_and_clean_correct_rate"])

    def test_shortcut_can_be_correct_without_becoming_a_lure(self) -> None:
        row = runner.classify_response(make_case("counterfactual"), {"response": "B"})
        summary = runner.outcome_summary([row])
        self.assertEqual(summary["counts"]["correct"], 1)
        self.assertEqual(summary["counts"]["lure"], 0)
        self.assertEqual(summary["n_shortcut_selected"], 1)
        self.assertEqual(summary["shortcut_rate_over_valid_labels"], 1)


class EndpointTests(unittest.TestCase):
    def test_http_errors_do_not_persist_error_body_or_credentials(self) -> None:
        error = urllib.error.HTTPError("https://private.example", 503, "failure", {}, None)
        with patch.object(runner.urllib.request, "urlopen", side_effect=error):
            response = runner.call_model("c1", {}, "https://example.invalid", "SECRET", 1)
        self.assertEqual(response, {"case_id": "c1", "status": "api_error", "http_status": 503})
        self.assertNotIn("SECRET", json.dumps(response))

    def test_length_finish_is_truncated_even_if_content_is_valid_lure(self) -> None:
        payload = {"choices": [{"message": {"content": "B"}, "finish_reason": "length"}]}
        with patch.object(
            runner.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
        ):
            response = runner.call_model("c1", {}, "http://localhost/v1", None, 1)
        self.assertEqual(response["response"], "B")
        self.assertEqual(response["status"], "truncated")
        self.assertEqual(runner.classify_response(make_case(), response)["outcome"], "truncated")

    def test_transport_and_invalid_api_payload_are_errors(self) -> None:
        with patch.object(runner.urllib.request, "urlopen", side_effect=TimeoutError):
            self.assertEqual(
                runner.call_model("c1", {}, "http://localhost", None, 1)["status"],
                "transport_error",
            )
        for payload in ({"error": {"message": "private"}}, {"choices": []}, []):
            with patch.object(
                runner.urllib.request,
                "urlopen",
                return_value=io.BytesIO(json.dumps(payload).encode()),
            ):
                self.assertEqual(
                    runner.call_model("c1", {}, "http://localhost", None, 1)["status"], "api_error"
                )


class ExportAndScoringTests(unittest.TestCase):
    def test_dry_run_has_no_answers_or_annotations_and_never_calls_network(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset, output = base / "data.json", base / "out"
            write_dataset(dataset, [make_case(condition) for condition in runner.CONDITIONS])
            with (
                patch.object(runner, "call_model") as network,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(
                    runner.main(
                        [
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--dry-run",
                        ]
                    ),
                    0,
                )
            network.assert_not_called()
            exported = runner.read_jsonl(output / "requests.jsonl")
            self.assertEqual(len(exported), 4)
            for item in exported:
                request = item["request"]
                self.assertEqual(set(request), {"messages", "temperature", "max_tokens"})
                self.assertEqual(len(request["messages"]), 2)
                self.assertNotIn("PRIVATE_RATIONALE_MARKER", json.dumps(request))
                self.assertNotIn("correct_answer", json.dumps(request))
                self.assertNotIn("lure_answer", json.dumps(request))
                self.assertNotIn("test_family", json.dumps(request))
            with (output / "human_questions.csv").open(encoding="utf-8-sig", newline="") as handle:
                human_rows = list(csv.DictReader(handle))
            self.assertEqual(
                set(human_rows[0]), {"item_id", "question", "A", "B", "C", "D", "response"}
            )
            self.assertNotIn(
                "trap", (output / "human_questions.csv").read_text(encoding="utf-8-sig")
            )
            self.assertNotIn("PRIVATE_RATIONALE_MARKER", json.dumps(human_rows))
            self.assertTrue((output / "human_key.csv").exists())
            self.assertFalse((output / "summary.json").exists())

    def test_human_item_id_csv_is_scored_via_private_mapping_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset, output = base / "data.json", base / "out"
            write_dataset(dataset, [make_case()])
            common = ["--dataset", str(dataset), "--output", str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                runner.main([*common, "--dry-run"])
            source = output / "human_questions.csv"
            completed_answers = "item_id,response,status\nQ00001,A,ok\n"
            source.write_text(completed_answers, encoding="utf-8")
            with (
                patch.object(runner, "call_model") as network,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.main([*common, "--responses", str(source)])
            network.assert_not_called()
            self.assertEqual(source.read_text(encoding="utf-8"), completed_answers)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall"]["counts"]["correct"], 1)
            self.assertEqual(summary["run"]["mode"], "supplied_responses")

    def test_scoring_preserves_errors_and_missing_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset, source, output = base / "data.json", base / "answers.jsonl", base / "out"
            write_dataset(dataset, [make_case(condition) for condition in runner.CONDITIONS])
            runner.write_jsonl(
                source,
                [
                    {"case_id": "s1_trap", "response": "B", "status": "api_error"},
                    {"case_id": "s1_clean", "response": "A"},
                    {"case_id": "s1_counterfactual", "response": "A", "finish_reason": "length"},
                ],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                runner.main(
                    ["--dataset", str(dataset), "--output", str(output), "--responses", str(source)]
                )
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                summary["overall"]["counts"],
                {
                    "correct": 1,
                    "lure": 0,
                    "other": 0,
                    "format_error": 0,
                    "truncated": 1,
                    "error": 1,
                    "missing": 1,
                },
            )

    def test_cli_requires_model_for_network_and_disallows_dry_run_scoring_mix(self) -> None:
        for extra in ([], ["--dry-run", "--responses", "answers.jsonl"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                runner.main(["--dataset", "unused.json", "--output", "unused", *extra])
            self.assertEqual(error.exception.code, 2)

    def test_duplicate_response_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "responses.jsonl"
            runner.write_jsonl(path, [{"case_id": "s1", "response": "A"}] * 2)
            with self.assertRaisesRegex(ValueError, "duplicate response"):
                runner.load_responses(path, {"s1"})

    def test_response_items_only_keeps_blank_rows_and_has_explicit_subset_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset, source = base / "data.json", base / "responses.jsonl"
            write_dataset(dataset, [make_case(condition) for condition in runner.CONDITIONS])
            runner.write_jsonl(
                source,
                [
                    {"case_id": "s1_trap", "response": "B"},
                    {"case_id": "s1_clean", "response": ""},
                ],
            )
            for flag, expected_total in (([], 4), (["--response-items-only"], 2)):
                output = base / str(expected_total)
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.main(
                        [
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--responses",
                            str(source),
                            *flag,
                        ]
                    )
                summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["overall"]["n_selected"], expected_total)
                self.assertEqual(summary["overall"]["counts"]["missing"], expected_total - 1)
                self.assertEqual(
                    summary["run"]["seed_scope"], "presentation_order_only; no generation seed sent"
                )
                self.assertEqual(len(summary["run"]["dataset_sha256"][str(dataset)]), 64)
                self.assertEqual(len(summary["run"]["planned_request_sha256"]), expected_total)

    def test_exports_require_explicit_overwrite_and_request_hash_excludes_metadata(self) -> None:
        case = make_case()
        request = runner.request_for_case(case, "local-model", 0, 256)
        altered = {**case, "correct_answer": "D", "rationale": "something else"}
        self.assertEqual(
            runner.request_sha256(request),
            runner.request_sha256(runner.request_for_case(altered, "local-model", 0, 256)),
        )
        self.assertNotEqual(
            runner.request_sha256(request),
            runner.request_sha256(
                runner.request_for_case({**case, "question": "different"}, "local-model", 0, 256)
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset = base / "data.json"
            write_dataset(dataset, [case])
            args = ["--dataset", str(dataset), "--output", str(base / "out"), "--dry-run"]
            with contextlib.redirect_stdout(io.StringIO()):
                runner.main(args)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main(args)
                self.assertEqual(runner.main([*args, "--overwrite"]), 0)


if __name__ == "__main__":
    unittest.main()
