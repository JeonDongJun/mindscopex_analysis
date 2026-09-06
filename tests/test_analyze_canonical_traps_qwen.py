from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "analyze_canonical_traps_qwen",
    Path(__file__).resolve().parents[1] / "scripts" / "analyze_canonical_traps_qwen.py",
)
analyze = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyze)


META = {
    "case_a": {
        "seed": "seed_a",
        "condition": "backgrounded",
        "family": "family_a",
        "status": "validated_firing",
    },
    "case_b": {
        "seed": "seed_b",
        "condition": "focused",
        "family": "family_b",
        "status": "silent_probe",
    },
}


def response(
    case_id: str,
    thinking: bool,
    label: str,
    *,
    text: str = "",
    completed: bool | None = None,
    hit_max: bool = False,
    source: int = 0,
) -> dict:
    return {
        "model_id": "Qwen/Qwen3.5-27B",
        "case_id": case_id,
        "seed": 42,
        "enable_thinking": thinking,
        "answer_label": label,
        "thinking": text,
        "thinking_completed": completed,
        "hit_max_tokens": hit_max,
        "_response_file_index": source,
    }


def find_cell(rows: list[dict], **wanted: object) -> dict:
    return next(
        row
        for row in rows
        if all(row.get(key) == value for key, value in wanted.items())
    )


class ModeCellsTests(unittest.TestCase):
    def test_splits_mode_status_and_condition_with_pooled_cells(self) -> None:
        rows = [
            response("case_a", False, "lure"),
            response("case_a", True, "correct", text="checked", completed=True),
            response("case_b", False, "correct"),
            response("case_b", True, "lure", text="wrong", completed=True),
        ]

        cells = analyze.mode_status_condition_cells(rows, META)
        firing_off = find_cell(
            cells,
            mode="non_thinking",
            status="firing_pool",
            condition="backgrounded",
        )
        self.assertEqual(firing_off["n"], 1)
        self.assertEqual(firing_off["lure_rate"], 1.0)
        pooled_on = find_cell(cells, mode="thinking", status="all", condition="all")
        self.assertEqual(pooled_on["n"], 2)
        self.assertEqual(pooled_on["accuracy"], 0.5)
        modified_on = find_cell(cells, mode="thinking", status="all", condition="modified")
        self.assertEqual(modified_on["n"], 2)
        self.assertEqual(modified_on["accuracy"], 0.5)


class PairedTransitionTests(unittest.TestCase):
    def test_reports_recovery_and_regression(self) -> None:
        rows = [
            response("case_a", False, "lure"),
            response("case_a", True, "correct"),
            response("case_b", False, "correct"),
            response("case_b", True, "lure"),
        ]

        report = analyze.paired_off_to_on(rows, META)
        pooled = find_cell(report["cells"], status="all", condition="all")
        self.assertEqual(report["n_pairs"], 2)
        self.assertEqual(pooled["transitions"]["lure_to_correct"], 1)
        self.assertEqual(pooled["transitions"]["correct_to_lure"], 1)
        self.assertEqual(pooled["lure_recovery_rate"], 1.0)
        self.assertEqual(pooled["correct_regression_rate"], 1.0)
        self.assertEqual(pooled["accuracy_delta_on_minus_off"], 0.0)
        self.assertEqual(pooled["n_improved"], 1)
        self.assertEqual(pooled["n_regressed"], 1)
        self.assertEqual(pooled["mcnemar_exact_p"], 1.0)
        self.assertEqual(report["pairs"][0]["transition"], "lure_to_correct")
        self.assertEqual(report["pairs"][0]["raw_status"], "validated_firing")
        modified = find_cell(report["cells"], status="all", condition="modified")
        self.assertEqual(modified["n_pairs"], 2)

    def test_never_pairs_independent_response_files(self) -> None:
        rows = [
            response("case_a", False, "lure", source=0),
            response("case_a", True, "correct", source=1),
        ]

        report = analyze.paired_off_to_on(rows, META)
        self.assertEqual(report["n_pairs"], 0)
        self.assertEqual(report["unpaired_non_thinking"], 1)
        self.assertEqual(report["unpaired_thinking"], 1)


class ThinkingQualityTests(unittest.TestCase):
    def test_completion_hit_max_and_character_lengths(self) -> None:
        rows = [
            response("case_a", True, "correct", text="abcd", completed=True),
            response(
                "case_b",
                True,
                "lure",
                text="0123456789",
                completed=False,
                hit_max=True,
            ),
        ]
        rows[0]["reasoning_tokens"] = 2
        rows[1]["reasoning_tokens"] = 6

        cells = analyze.thinking_quality_cells(rows, META)
        pooled = find_cell(cells, mode="thinking", status="all", condition="all")
        self.assertEqual(pooled["thinking_completion_rate"], 0.5)
        self.assertEqual(pooled["hit_max_tokens_rate"], 0.5)
        self.assertEqual(pooled["reasoning_tokens_mean"], 4)
        self.assertEqual(pooled["reasoning_tokens_median"], 4)
        self.assertEqual(pooled["reasoning_tokens_max"], 6)
        self.assertEqual(pooled["reasoning_chars_mean"], 7)
        self.assertEqual(pooled["reasoning_chars_median"], 7)
        self.assertEqual(pooled["reasoning_chars_max"], 10)


class OutputCompatibilityTests(unittest.TestCase):
    def test_default_reasoning_report_name(self) -> None:
        output = Path("results/example/qwen_report.json")
        self.assertEqual(
            analyze.default_reasoning_output(output),
            Path("results/example/qwen_reasoning_gap_report.json"),
        )

    def test_run_keeps_historical_report_and_writes_separate_detail(self) -> None:
        case_id = "months_exact28_leap__backgrounded"
        row = {
            "model_id": "Qwen/Qwen3.5-27B",
            "case_id": case_id,
            "seed": 42,
            "enable_thinking": False,
            "answer_label": "lure",
            "thinking": "",
            "thinking_completed": None,
            "hit_max_tokens": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            responses = base / "responses.json"
            responses.write_text(json.dumps([row]), encoding="utf-8")
            output = base / "legacy.json"
            detail = base / "detail.json"
            args = argparse.Namespace(
                margins=[],
                responses=[responses],
                output=output,
                reasoning_output=detail,
            )

            analyze.run(args)

            legacy = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                set(legacy),
                {"dataset", "margins", "behavioral_thinking_off", "reading"},
            )
            detailed = json.loads(detail.read_text(encoding="utf-8"))
            self.assertEqual(detailed["n_responses"], 1)
            self.assertIn("paired_off_to_on", detailed)
            self.assertIn("thinking_quality", detailed)


if __name__ == "__main__":
    unittest.main()
