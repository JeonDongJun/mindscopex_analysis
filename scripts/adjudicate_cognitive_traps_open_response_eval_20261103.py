"""Uniform semantic review over preserved conservative grades, with uncertainty.

This does not change the dataset or raw source grades. Bare negative answers to
an underdetermined logical statement remain ambiguous between falsehood and
non-entailment. No model calls or external judge are used.
"""

from __future__ import annotations

import re

from scripts import score_cognitive_traps_open_response_20261103 as source

PROTOCOL = "ct_or_semantic_review_with_explicit_ambiguity_v1"
KNOWN = {"correct", "lure", "other_incorrect", "invalid_format", "unanswered", "truncated", "error"}
POSITIVE = {
    "true",
    "valid",
    "yes",
    "the statement is true",
    "the statement is valid",
    "logically valid",
    "entailed",
    "the statement follows",
    "necessarily follows",
}
NEGATIVE_AMBIGUOUS = {"false", "invalid", "no", "not valid", "the statement is false"}
UNDETERMINED = {
    "undetermined",
    "not necessarily true",
    "not guaranteed",
    "not entailed",
    "cannot be inferred",
    "cannot be concluded",
    "does not necessarily follow",
    "not enough information",
    "insufficient information",
    "cannot determine",
    "not determinable",
    "uncertain",
    "unknown",
}
PREDICATES = {"active", "approved", "confirmed", "connected", "inspected", "running", "sealed"}


def outcome_for_status(case, status):
    for role, outcome in (("gold", "correct"), ("lure", "lure")):
        target = case["answer_spec"][role]
        if target["type"] == "logical_status" and target["value"] == status:
            return outcome
    return "other_incorrect"


def review(case, row):
    original = row["outcome"]
    result = {
        "protocol": PROTOCOL,
        "source_outcome": original,
        "outcome": original,
        "reason": "source_grade_retained",
        "possible_outcomes": [original],
    }
    if original != "manual_review":
        return result
    text = source.short_answer(row["score_text"])
    if text is None:
        return result | {
            "reason": "long_or_multiline_free_text_requires_individual_review",
            "possible_outcomes": ["correct", "lure", "other_incorrect"],
        }
    body = text.rstrip(".。!").strip()
    # Terminal punctuation only; never extract a number from a longer sentence.
    punctuated = source.grade_response(case, body)
    if body != text and punctuated["outcome"] in KNOWN:
        return result | {
            "outcome": punctuated["outcome"],
            "reason": "terminal_punctuation_only",
            "possible_outcomes": [punctuated["outcome"]],
        }
    if case["answer_spec"]["gold"]["type"] == "logical_status":
        status = None
        if body in POSITIVE:
            status = "necessarily_true"
        elif body in UNDETERMINED:
            status = "undetermined"
        elif body in NEGATIVE_AMBIGUOUS:
            # A bare false can be a truth-value assertion or an invalidity verdict.
            options = {outcome_for_status(case, x) for x in ("necessarily_false", "undetermined")}
            if len(options) == 1:
                only = next(iter(options))
                return result | {
                    "outcome": only,
                    "reason": "both_negative_readings_are_incorrect",
                    "possible_outcomes": [only],
                }
            return result | {
                "reason": "bare_negative_truth_vs_nonentailment_ambiguous",
                "possible_outcomes": sorted(options),
            }
        else:
            quoted = re.findall(r"'([^']+)'", case["query"])
            target = source.normalize(quoted[-1]).rstrip(".") if quoted else ""
            if target and body == target:
                status = "necessarily_true"
            elif target and body in {
                target.replace(" took ", " did not take ", 1),
                target.replace(" is ", " is not ", 1),
                target.replace(" are ", " are not ", 1),
            } - {target}:
                status = "necessarily_false"
            elif (
                case["family"] == "conditional_direction"
                and body in PREDICATES
                and re.search(r"\b" + re.escape(body) + r"\b", target)
            ):
                status = "necessarily_true"
            elif body.startswith("the statement is ") and body[17:] in UNDETERMINED:
                status = "undetermined"
        if status is not None:
            outcome = outcome_for_status(case, status)
            return result | {
                "outcome": outcome,
                "reason": "explicit_logical_semantic_paraphrase",
                "semantic_status": status,
                "possible_outcomes": [outcome],
            }
    return result | {
        "reason": "requires_individual_semantic_review",
        "possible_outcomes": ["correct", "lure", "other_incorrect"],
    }
