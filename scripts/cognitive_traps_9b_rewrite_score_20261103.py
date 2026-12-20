"""Frozen semantic grading for the new 9B rewrite experiment, before generation."""

import re

from scripts import adjudicate_cognitive_traps_open_response_eval_20261103 as semantic
from scripts import score_cognitive_traps_open_response_20261103 as source

PROTOCOL = "ct_or_9b_rewrite_semantic_review_v1"


def grade(case, text, generated_ids, stop_ids, budget=64):
    primary = source.grade_response(case, text)
    row = {"score_text": text, "outcome": primary["outcome"]}
    review = semantic.review(case, row)
    body = source.short_answer(text)
    body = body.rstrip(".!。").strip() if body is not None else None
    if review["outcome"] == "manual_review" and body is not None:
        if case["family"] == "false_premise" and body in {
            "none",
            "no ticket",
            "no such entry",
            "no entry",
        }:
            f, q = case["oracle"]["facts"], case["oracle"]["query"]
            matches = [
                r
                for r in f["complete_entries"]
                if (r["person"], r["door"]) == (q["person"], q["door"])
            ]
            if not matches:
                review = review | {
                    "outcome": "correct",
                    "reason": "closed_record_empty_entry_result",
                    "possible_outcomes": ["correct"],
                }
        elif case["answer_spec"]["gold"]["type"] == "logical_status":
            quotes = re.findall(r"'([^']+)'", case["query"])
            target = source.normalize(quotes[-1]) if quotes else ""
            asserted = body in {
                "it follows",
                "it follows necessarily",
                "the conclusion follows",
                "validated",
                "established",
                "it has been inspected",
            }
            if body.startswith("it is ") and body[6:] in semantic.PREDICATES and body[6:] in target:
                asserted = True
            if asserted:
                outcome = semantic.outcome_for_status(case, "necessarily_true")
                review = review | {
                    "outcome": outcome,
                    "reason": "explicit_affirmation_of_queried_proposition",
                    "possible_outcomes": [outcome],
                }
    ended = bool(generated_ids and generated_ids[-1] in stop_ids)
    truncated = len(generated_ids) >= budget and not ended
    if truncated:
        outcome = "truncated"
    elif "<think>" in text or "</think>" in text:
        outcome = "manual_review"
    else:
        outcome = review["outcome"]
    return {
        "source_grade": primary,
        "semantic_review": review,
        "outcome": outcome,
        "eos_terminated": ended,
        "truncated": truncated,
        "finish_reason": "eos" if ended else "length" if truncated else "other",
        "scoring_protocol": PROTOCOL,
    }
