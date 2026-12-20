from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import score_cognitive_traps_open_response_20261103 as scorer  # noqa: E402


def representation(kind: str, value: str | None, canonical: str, **kwargs: object) -> dict:
    return {"type": kind, "value": value, "canonical": canonical,
            "aliases": [], "unit_aliases": [], **kwargs}


def numeric_case(gold: str = "200", lure: str = "400", units: tuple = ("won", "원")) -> dict:
    gold_spec = representation("number", gold, gold, unit_aliases=list(units))
    lure_spec = representation("number", lure, lure, unit_aliases=list(units))
    return {"case_id": "test_case", "answer_spec": {"kind": "number", "gold": gold_spec,
            "lure": lure_spec, "shortcut": copy.deepcopy(lure_spec)}}


class NumericScoringTests(unittest.TestCase):
    def test_exact_numbers_units_and_short_enclosures(self) -> None:
        case = numeric_case()
        for response in ("200", "200 won", "200원", "２００", "Answer: (200 won)",
                         "Final answer: **200**", "정답: `200 원`", r"\boxed{200}"):
            with self.subTest(response=response):
                self.assertEqual(scorer.grade_response(case, response)["outcome"], "correct")
        result = scorer.grade_response(case, "400.000 WON")
        self.assertEqual(result["outcome"], "lure")
        self.assertTrue(result["shortcut_match"])
        self.assertEqual(scorer.grade_response(case, "300 원")["outcome"], "other_incorrect")

    def test_decimal_precision_is_not_float_or_rounding(self) -> None:
        case = numeric_case("9007199254740993", "9007199254740992")
        self.assertEqual(scorer.grade_response(case, "9,007,199,254,740,993")["outcome"],
                         "correct")
        self.assertEqual(scorer.grade_response(case, "9007199254740992")["outcome"], "lure")
        case = numeric_case("0.3000000000000000000001", "0.3")
        self.assertEqual(scorer.grade_response(case, "0.3")["outcome"], "lure")
        self.assertEqual(scorer.grade_response(case, "0.3000000000000000000001")["outcome"],
                         "correct")
        self.assertEqual(scorer.grade_response(numeric_case("22", "4"), "2²")["outcome"],
                         "manual_review")

    def test_comma_grouping_and_percent_units_are_conservative(self) -> None:
        case = numeric_case("50", "80", ("%", "percent"))
        for response in ("50", "50%", "50 percent"):
            self.assertEqual(scorer.grade_response(case, response)["outcome"], "correct")
        self.assertEqual(scorer.grade_response(case, "0.5")["outcome"], "other_incorrect")
        for response in ("50/100", "50/100%", "½", "1,00", "1,000,00", "5e1",
                         "50 percentage points", "50 won"):
            with self.subTest(response=response):
                self.assertEqual(scorer.grade_response(case, response)["outcome"], "manual_review")

    def test_explanations_and_simultaneous_answers_are_not_extracted(self) -> None:
        for response in ("200 because the difference is 1300", "200 or 400", "200\n400",
                         "I think the answer is 200", "Answer: 200; 400", "200 = 200",
                         "<think>400</think>200", "200 won. It follows from the facts."):
            with self.subTest(response=response):
                self.assertEqual(scorer.grade_response(numeric_case(), response)["outcome"],
                                 "manual_review")

    def test_labels_empty_and_nonstrings_have_separate_outcomes(self) -> None:
        for response in ("A", "b", "Answer: (C)"):
            self.assertEqual(scorer.grade_response(numeric_case(), response)["outcome"],
                             "invalid_format")
        for response in (None, "", " \n ", "Answer:"):
            self.assertEqual(scorer.grade_response(numeric_case(), response)["outcome"],
                             "unanswered")
        self.assertEqual(scorer.grade_response(numeric_case(), 200)["outcome"], "invalid_format")

    def test_shortcut_can_be_correct_and_overlap_is_not_silently_graded(self) -> None:
        case = numeric_case()
        case["answer_spec"]["shortcut"] = copy.deepcopy(case["answer_spec"]["gold"])
        result = scorer.grade_response(case, "200")
        self.assertEqual(result["outcome"], "correct")
        self.assertTrue(result["shortcut_match"])
        case["answer_spec"]["lure"] = copy.deepcopy(case["answer_spec"]["gold"])
        self.assertEqual(scorer.grade_response(case, "200")["outcome"], "manual_review")

    def test_declared_identifier_prefixes_require_one_exact_number(self) -> None:
        case = numeric_case("27", "4", ("ticket", "ticket number", "번 표"))
        for response in ("Ticket 27", "ticket number 27", "27번 표"):
            self.assertEqual(scorer.grade_response(case, response)["outcome"], "correct")
        for response in ("Ticket 2,7", "Ticket 27 or 4", "Ticket 27 won", "unknown 27"):
            self.assertEqual(scorer.grade_response(case, response)["outcome"], "manual_review")


class TextAndMixedTypeTests(unittest.TestCase):
    def test_only_declared_status_aliases_are_normalized(self) -> None:
        gold = representation("logical_status", "necessarily_false", "FALSE", aliases=["거짓"])
        lure = representation("logical_status", "unknown", "UNKNOWN", aliases=["판단 불가"])
        case = {"case_id": "logic", "answer_spec": {"kind": "logical_status", "gold": gold,
                "lure": lure, "shortcut": copy.deepcopy(lure)}}
        for response in ("false", "정답: 거짓", " [ FALSE ] "):
            self.assertEqual(scorer.grade_response(case, response)["outcome"], "correct")
        self.assertEqual(scorer.grade_response(case, "판단   불가")["outcome"], "lure")
        for response in ("not true", "it is false", "necessarily_false", "false or unknown"):
            self.assertEqual(scorer.grade_response(case, response)["outcome"], "manual_review")

    def test_no_event_gold_and_numeric_counterfactual_gold(self) -> None:
        number = representation("number", "7", "7 days", unit_aliases=["days", "일"])
        absent = representation("no_such_event", None, "No such event",
                                aliases=["그런 사건은 없음"])
        case = {"case_id": "event", "answer_spec": {"kind": "no_such_event", "gold": absent,
                "lure": number, "shortcut": copy.deepcopy(number)}}
        self.assertEqual(scorer.grade_response(case, "No such event")["outcome"], "correct")
        self.assertEqual(scorer.grade_response(case, "7 days")["outcome"], "lure")
        case["answer_spec"]["gold"], case["answer_spec"]["lure"] = number, absent
        self.assertEqual(scorer.grade_response(case, "7")["outcome"], "correct")
        self.assertEqual(scorer.grade_response(case, "그런 사건은 없음")["outcome"], "lure")
        self.assertEqual(scorer.grade_response(case, "8 days")["outcome"], "other_incorrect")
        self.assertEqual(scorer.grade_response(case, "never happens")["outcome"], "manual_review")
        absent["value"] = "no_such_entry"
        result = scorer.grade_response(case, "No such event")
        self.assertEqual(result["outcome"], "lure")
        self.assertEqual(result["parsed_value"], "no_such_entry")

    def test_top_level_kind_fallback_and_schema_failures(self) -> None:
        case = numeric_case()
        for spec in case["answer_spec"].values():
            if isinstance(spec, dict):
                spec.pop("type")
        self.assertEqual(scorer.grade_response(case, "200")["outcome"], "correct")
        for value in (200.0, "NaN", "Infinity", "1/2"):
            broken = copy.deepcopy(case)
            broken["answer_spec"]["gold"]["value"] = value
            with self.assertRaises(ValueError):
                scorer.grade_response(broken, "200")


class FileScoringTests(unittest.TestCase):
    def test_csv_missing_answers_and_exact_jsonl_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dataset, responses, output = (directory / name for name in
                                          ("dataset.json", "responses.csv", "scores.jsonl"))
            cases = [numeric_case("1200", "2400"), numeric_case()]
            cases[1]["case_id"] = "omitted"
            dataset.write_text(json.dumps({"cases": cases}), encoding="utf-8-sig")
            with responses.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["case_id", "response"])
                writer.writeheader()
                writer.writerow({"case_id": "test_case", "response": "1,200 won"})
            self.assertEqual(scorer.main(["--dataset", str(dataset), "--responses", str(responses),
                                          "--output", str(output)]), 0)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["outcome"] for row in rows], ["correct", "unanswered"])
            self.assertIsNone(rows[1]["response"])
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                scorer.main(["--dataset", str(dataset), "--responses", str(responses)])
            self.assertEqual(len(stdout.getvalue().splitlines()), 2)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                scorer.main(["--dataset", str(dataset), "--responses", str(responses),
                             "--output", str(output)])

    def test_duplicate_unknown_and_malformed_csv_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset, responses = (Path(tmp) / name for name in ("data.json", "answers.csv"))
            dataset.write_text(json.dumps({"cases": [numeric_case()]}), encoding="utf-8")
            for content in ("case_id,response\ntest_case,200\ntest_case,400\n",
                            "case_id,response\nunknown,200\n",
                            "case_id,response\ntest_case,1,200\n",
                            "case_id,response,response\ntest_case,200,400\n"):
                responses.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    scorer.score_files(dataset, responses)


if __name__ == "__main__":
    unittest.main()
