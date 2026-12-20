from __future__ import annotations

import copy
import hashlib

import pytest

from scripts import report_cognitive_traps_adaptive_screen_20261103 as report


def details():
    outcomes = {
        "clean_recheck": ["correct"] * 4, "matched_scope_control": ["correct"] * 4,
        "question_first": ["lure", "lure", "lure", "correct"],
        "embedded_relation": ["other"] * 4,
        "question_interleaved": ["lure", "correct", "lure", "other"],
    }
    return [{"case_id": f"{variant}_{rotation}", "source_world_id": "world",
             "family": "family", "variant": variant, "rotation": rotation,
             "outcome": outcome, "answer": "A" if outcome == "correct" else "B",
             "answer_semantics": "gold" if outcome == "correct" else outcome}
            for variant, values in outcomes.items() for rotation, outcome in enumerate(values)]


def test_all_attempts_retained_and_four_order_rule_counts_world_variant_units():
    summary, attempts, candidates, _ = report.analyze(details())
    assert len(attempts) == 12 and len(candidates) == 3
    assert summary["primary_eligible_candidate_responses"] == 5
    assert summary["worlds_with_any_primary_eligible_any_order"] == 1
    assert summary["n_robust_development_candidates"] == 1
    assert summary["robust_development_candidates"][0]["variant"] == "question_first"
    assert summary["n_responses"] == 20 and summary["n_candidate_responses"] == 12


def test_exact_recheck_failure_cannot_be_hidden_by_successful_matched_control():
    rows = details()
    next(r for r in rows if r["variant"] == "clean_recheck" and r["rotation"] == 3)[
        "outcome"
    ] = "lure"
    summary, _, _, _ = report.analyze(rows)
    assert summary["n_robust_development_candidates"] == 0


def test_format_or_execution_failures_are_never_designated_lure_successes():
    rows = details()
    for row in rows:
        if row["variant"] in report.VARIANTS:
            row["outcome"] = "format_error"
    summary, attempts, _, _ = report.analyze(rows)
    assert summary["primary_eligible_candidate_responses"] == 0
    assert len(attempts) == 12 and summary["all_outcomes"]["format_error"] == 12


def test_duplicate_or_missing_responses_fail_before_scoring():
    with pytest.raises(ValueError):
        report.score_rows([{"case_id": "a"}], [])
    with pytest.raises(ValueError):
        report.score_rows([{"case_id": "a"}], [{"case_id": "a"}] * 2)
    rows = details()
    with pytest.raises(ValueError):
        report.analyze(copy.deepcopy(rows) + [copy.deepcopy(rows[0])])


def valid_pair():
    case = {"case_id": "a", "scenario_id": "world", "family": "family", "condition": "clean",
            "question": "Choose one.",
            "options": dict(zip("ABCD", ("one", "two", "three", "four"))),
            "correct_answer": "A", "lure_answer": "B", "gold_semantic_value": "one",
            "lure_semantic_value": "two", "base_adaptive_case_id": "base",
            "parent_english_scenario_id": "sourceworld", "variant_name": "clean_recheck",
            "screen_rotation": 0}
    text = report.prompt_text(case)
    row = {k: case[k] for k in ("case_id", "scenario_id", "family", "condition",
                               "correct_answer", "lure_answer")}
    row.update(run_key=hashlib.sha256(b"a").hexdigest()[:20] + "_off", status="ok",
               scoring_protocol=report.SCORING_PROTOCOL, mode="off", enable_thinking=False,
               max_new_tokens=64, generation_stop_ids=[248044, 248046], score_text="A",
               outcome="correct", answer="A", generated_ids=[32, 248046], generated_tokens=2,
               generated_ids_sha256=report.digest([32, 248046]), eos_terminated=True,
               prompt={"text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "input_ids": [1, 2], "ids_sha256": report.digest([1, 2]),
                       "enable_thinking": False, "initial_thinking": False})
    return case, row


def test_valid_native_off_row_is_independently_regraded():
    case, row = valid_pair()
    assert report.score_rows([case], [row])[0]["outcome"] == "correct"


@pytest.mark.parametrize("change", [
    {"scoring_protocol": "guess_any_letter"}, {"run_key": "different"}, {"status": "unknown"},
    {"generated_ids": [32] * 65}, {"generated_ids": [True, 248046]},
    {"generated_ids": [248046, 32]}, {"eos_terminated": False},
])
def test_wrong_protocol_or_generation_provenance_is_rejected(change):
    case, row = valid_pair()
    with pytest.raises(ValueError):
        report.score_rows([case], [row | change])
