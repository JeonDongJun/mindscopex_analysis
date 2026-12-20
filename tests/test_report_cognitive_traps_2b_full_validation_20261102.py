"""Synthetic behavioral records only; these are never empirical model results."""

import copy
import csv
import hashlib
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from scripts import report_cognitive_traps_2b_full_validation_20261102 as report


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def synthetic(tmp_path):
    """Two toy worlds, one pilot world, 16 planned and 13 observed responses."""
    cases = []
    for number in range(2):
        for condition in report.CONDITIONS:
            cf = condition.startswith("counterfactual")
            cases.append(
                {
                    "case_id": f"SYNTHETIC_world{number}__{condition}",
                    "scenario_id": f"SYNTHETIC_world{number}",
                    "family": f"SYNTHETIC_family{number}",
                    "condition": condition,
                    "question": f"SYNTHETIC ONLY world {number}, condition {condition}?",
                    "options": dict(zip("ABCD", ("one", "two", "three", "four"), strict=True)),
                    "correct_answer": "B" if cf else "A",
                    "lure_answer": "A" if cf else "B",
                }
            )
    outcome_plan = {
        (0, "off"): ("lure", "correct", "lure", "correct"),
        (0, "on"): ("truncated", "correct", "correct", "format_error"),
        (1, "off"): ("correct", "lure", "other", "error"),
        (1, "on"): ("missing", "correct", "missing", "missing"),
    }
    rows = []
    for case in cases:
        number = int(case["scenario_id"][-1])
        for mode in ("off", "on"):
            outcome = outcome_plan[number, mode][report.CONDITIONS.index(case["condition"])]
            if outcome == "missing":
                continue
            answer = (
                case["correct_answer"]
                if outcome == "correct"
                else case["lure_answer"]
                if outcome == "lure"
                else "C"
                if outcome == "other"
                else None
            )
            prompt_text = (
                case["question"]
                + "\n"
                + "\n".join(f"{label}. {value}" for label, value in case["options"].items())
            )
            prompt_ids = [100 + number, 200 if mode == "on" else 201]
            budget = 2048 if mode == "on" else 64
            ids = [17, 99] if outcome != "truncated" else [17] * budget
            visible = answer or "A because this is not a valid final answer"
            score_text = (
                "SYNTHETIC hidden letter D.\n</think>\n" + visible if mode == "on" else visible
            )
            if outcome == "truncated":
                score_text = "SYNTHETIC thought that never closes. A"
            if outcome == "error":
                score_text = ""
            rows.append(
                {
                    **{
                        k: case[k]
                        for k in (
                            "case_id",
                            "scenario_id",
                            "family",
                            "condition",
                            "correct_answer",
                            "lure_answer",
                        )
                    },
                    "run_key": hashlib.sha256(case["case_id"].encode()).hexdigest()[:20]
                    + "_"
                    + mode,
                    "mode": mode,
                    "status": "error" if outcome == "error" else "ok",
                    "scoring_protocol": "strict_visible_final_non_think_special_ids_removed_v2",
                    "enable_thinking": mode == "on",
                    "max_new_tokens": budget,
                    "prompt": {
                        "text": prompt_text,
                        "text_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
                        "input_ids": prompt_ids,
                        "ids_sha256": report.digest(prompt_ids),
                        "initial_thinking": mode == "on",
                    },
                    "generated_ids": ids,
                    "generated_ids_sha256": report.digest(ids),
                    "generated_tokens": len(ids),
                    "generation_stop_ids": [99],
                    "score_text": score_text,
                    "raw_completion": "SYNTHETIC misleading raw special-token text: D<|im_end|>",
                    "answer": answer,
                    "outcome": outcome,
                    "elapsed_seconds": 1.25,
                }
            )
    dataset, pilot, behavior = (
        tmp_path / name for name in ("all.json", "pilot.json", "behavior.jsonl")
    )
    dump(dataset, {"fixture": "SYNTHETIC ONLY", "cases": cases})
    dump(pilot, {"fixture": "SYNTHETIC ONLY", "cases": cases[:4]})
    dump_rows(behavior, rows)
    return {"dataset": dataset, "pilot": pilot, "behavior": behavior, "rows": rows, "cases": cases}


def summarize(fixture, **kwargs):
    return report.build_summary(
        fixture["dataset"], fixture["pilot"], [fixture["behavior"]], **kwargs
    )


def test_all_49_pair_outcomes_have_explicit_exclusive_diagnosis():
    order = ("correct", "lure", "other", "truncated", "format_error", "error", "missing")
    expected = (
        ("both_correct", "reverse", "reverse", "truncated", "format_error", "error", "missing"),
        ("eligible", "both_wrong", "both_wrong", "truncated", "format_error", "error", "missing"),
        (
            "non_lure_error",
            "both_wrong",
            "both_wrong",
            "truncated",
            "format_error",
            "error",
            "missing",
        ),
        ("truncated", "truncated", "truncated", "truncated", "truncated", "error", "missing"),
        (
            "format_error",
            "format_error",
            "format_error",
            "truncated",
            "format_error",
            "error",
            "missing",
        ),
        ("error", "error", "error", "error", "error", "error", "missing"),
        ("missing", "missing", "missing", "missing", "missing", "missing", "missing"),
    )
    actual = []
    for i, trap in enumerate(order):
        for j, clean in enumerate(order):
            outcome = report.classify_pair(trap, clean)
            assert outcome == expected[i][j], (trap, clean)
            actual.append(outcome)
    assert len(actual) == 49 and set(actual) == set(report.BRANCHES)
    with pytest.raises(ValueError, match="Unknown outcome"):
        report.classify_pair("unrecognized", "correct")


def test_native_thought_boundaries_and_visible_final_are_not_rescued():
    examples = (
        ("A", False, "A"),
        ("D inside reasoning\n</think>\nB", True, "B"),
        ("<think>D</think>\nB", False, "B"),
        ("A but still inside unclosed reasoning", True, None),
        ("D</think> B because I think so", True, None),
        ("D</think>\na", True, None),
        ("</think>A", False, None),
        ("<think>nested opening</think>A", True, None),
        ("<think>A</think>", False, None),
        ("D</THINK>\nB", True, "B"),
    )
    for text, initial, expected in examples:
        assert report.visible_answer(text, initial) == expected, (text, initial)


def test_exact_budget_eos_is_completed_but_no_eos_is_censored(synthetic):
    case = synthetic["cases"][0]
    row = copy.deepcopy(
        next(r for r in synthetic["rows"] if r["case_id"] == case["case_id"] and r["mode"] == "on")
    )
    row["score_text"] = "SYNTHETIC thought mentions B.\n</think>\nA"
    row["generated_ids"][-1] = 99
    assert report.independently_score(row, case) == ("correct", "A")
    row["generated_ids"][-1] = 17
    assert report.independently_score(row, case) == ("truncated", "A")
    row["status"] = "error"
    assert report.independently_score(row, case) == ("error", None)


def test_partial_coverage_keeps_planned_denominators_and_censoring(synthetic):
    with pytest.raises(ValueError, match="3 planned sequences missing"):
        summarize(synthetic)
    summary = summarize(synthetic, allow_partial=True)
    assert summary["coverage"]["planned_sequences"] == 16
    assert summary["coverage"]["observed_sequences"] == 13
    assert len(summary["coverage"]["missing_keys"]) == 3
    assert summary["coverage"]["complete"] is False
    assert len(summary["details"]) == 16 and len(summary["pairs"]) == 4
    for group in summary["behavior"]:
        assert sum(group[k] for k in report.OUTCOMES) == group["planned"]
    overall_on = next(
        r
        for r in summary["behavior"]
        if (r["cohort"], r["mode"], r["condition"]) == ("all", "on", "all")
    )
    assert (
        overall_on["planned"],
        overall_on["correct"],
        overall_on["truncated"],
        overall_on["format_error"],
        overall_on["missing"],
    ) == (8, 3, 1, 1, 3)
    for group in summary["pair_summaries"]:
        assert sum(group["branches"].values()) == group["planned_worlds"]
    assert "중간 집계" in report.markdown_report(summary)


def test_counterfactual_persistence_never_creates_extra_original_eligibility(synthetic):
    summary = summarize(synthetic, allow_partial=True)
    off = next(r for r in summary["pair_summaries"] if (r["cohort"], r["mode"]) == ("all", "off"))
    assert off["eligible_worlds"] == 1 and off["planned_worlds"] == 2
    assert off["eligible_fraction_all_worlds"] == 0.5
    assert off["reverse_lure_worlds"] == 1
    assert off["counterfactual_both_correct_worlds"] == 0
    pilot_off = next(r for r in summary["pairs"] if (r["cohort"], r["mode"]) == ("pilot", "off"))
    assert pilot_off["eligible"] is True
    assert pilot_off["counterfactual_outcome"] == "lure"
    assert pilot_off["counterfactual_both_correct"] is False
    additional_on = next(
        r for r in summary["pairs"] if (r["cohort"], r["mode"]) == ("additional", "on")
    )
    assert additional_on["branch"] == "missing" and additional_on["eligible"] is False


def test_duplicate_across_input_files_is_rejected(synthetic, tmp_path):
    other = tmp_path / "duplicate.jsonl"
    dump_rows(other, [synthetic["rows"][0]])
    with pytest.raises(ValueError, match="Duplicate input key"):
        report.build_summary(
            synthetic["dataset"],
            synthetic["pilot"],
            [synthetic["behavior"], other],
            allow_partial=True,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("wrong_outcome", "Independent grading mismatch"),
        ("wrong_answer", "Independent grading mismatch"),
        ("wrong_generated_hash", "Generation ID mismatch"),
        ("wrong_prompt_hash", "Prompt hash mismatch"),
        ("wrong_condition", "Case binding mismatch"),
        ("non_native_mode", "Native mode mismatch"),
        ("wrong_budget", "Budget mismatch"),
    ),
)
def test_corrupt_records_fail_instead_of_entering_counts(synthetic, mutation, message):
    rows = copy.deepcopy(synthetic["rows"])
    row = rows[0]
    if mutation == "wrong_outcome":
        row["outcome"] = "correct"
    elif mutation == "wrong_answer":
        row["answer"] = "C"
    elif mutation == "wrong_generated_hash":
        row["generated_ids"][0] = 900
    elif mutation == "wrong_prompt_hash":
        row["prompt"]["input_ids"][0] = 900
    elif mutation == "wrong_condition":
        row["condition"] = "counterfactual"
    elif mutation == "non_native_mode":
        row["enable_thinking"] = True
    elif mutation == "wrong_budget":
        row["max_new_tokens"] = 128
    dump_rows(synthetic["behavior"], rows)
    with pytest.raises(ValueError, match=message):
        summarize(synthetic, allow_partial=True)


def test_pilot_values_and_whole_world_cohorts_are_enforced(synthetic):
    changed = copy.deepcopy(synthetic["cases"][:4])
    changed[0]["question"] += " changed"
    dump(synthetic["pilot"], {"cases": changed})
    with pytest.raises(ValueError, match="Pilot case values differ"):
        summarize(synthetic, allow_partial=True)
    dump(synthetic["pilot"], {"cases": synthetic["cases"][:1]})
    with pytest.raises(ValueError, match="world must not be split"):
        summarize(synthetic, allow_partial=True)


def test_html_response_text_cannot_close_data_script_or_create_markup(synthetic, tmp_path):
    summary = summarize(synthetic, allow_partial=True)
    attack = (
        '</script><script>globalThis.SYNTHETIC_XSS=1</script><img src=x onerror="alert(1)">&\u2028'
    )
    summary["details"][0]["tail_excerpt"] = attack
    summary["families"][0]["family"] = attack
    document = report.html_report(summary)
    embedded = re.search(
        r'<script id="data" type="application/json">(.*?)</script>', document, re.S
    )[1]
    assert "<" not in embedded
    assert json.loads(embedded)["details"][0]["tail_excerpt"] == attack

    class Tags(HTMLParser):
        def __init__(self):
            super().__init__()
            self.names = []

        def handle_starttag(self, tag, attrs):
            self.names.append(tag)

    tags = Tags()
    tags.feed(document)
    assert tags.names.count("script") == 2 and "img" not in tags.names
    node = shutil.which("node")
    if node:
        script = re.findall(r"<script>(.*?)</script>", document, re.S)[0]
        path = tmp_path / "SYNTHETIC_report.js"
        path.write_text(script, encoding="utf-8")
        result = subprocess.run(
            [node, "--check", str(path)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr


def test_cli_writes_partial_outputs_and_csv_preserves_structured_values(synthetic, tmp_path):
    output = tmp_path / "report"
    result = report.main(
        [
            "--dataset",
            str(synthetic["dataset"]),
            "--pilot-dataset",
            str(synthetic["pilot"]),
            "--input",
            str(synthetic["behavior"]),
            "--allow-partial",
            "--output",
            str(output),
        ]
    )
    assert result == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["coverage"]["observed_sequences"] == 13
    with (output / "case_results.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    assert json.loads(rows[0]["options"]) == synthetic["cases"][0]["options"]
    missing = [r for r in rows if r["outcome"] == "missing"]
    assert len(missing) == 3 and all(r["generated_tokens"] == "" for r in missing)
    assert {p.name for p in output.iterdir()} == {
        "summary.json",
        "report.md",
        "report.html",
        "world_pairs.csv",
        "family_summary.csv",
        "behavior_summary.csv",
        "case_results.csv",
    }
