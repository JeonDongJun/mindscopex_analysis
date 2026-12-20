"""Secondary post-hoc review of explicit paraphrases, applied uniformly to all sizes.

The original frozen protocol and every raw outcome remain available. Bare False,
Nothing, and Nothing follows remain ambiguous; no model-specific rules are used.
"""

from __future__ import annotations

import hashlib

from scripts import cognitive_traps_9b_rewrite_score_20261103 as frozen

PROTOCOL = "ct_or_four_model_explicit_paraphrase_review_v1"


def review(case, row):
    if row["outcome"] != "manual_review" or row["truncated"]:
        return None
    body = frozen.source.short_answer(row["score_text"])
    if body is None:
        return None
    body = body.rstrip(".!。").strip()
    outcome = reason = None
    if case["family"] == "false_premise" and body in {
        "no ticket applies",
        "no ticket number applies",
        "no such entry exists",
        "no ticket used",
        "no ticket was used",
        "no such entry was recorded",
        "no such entry is recorded",
        "no ticket number",
        "no such ticket",
    }:
        facts, query = case["oracle"]["facts"], case["oracle"]["query"]
        matches = [
            r
            for r in facts["complete_entries"]
            if (r["person"], r["door"]) == (query["person"], query["door"])
        ]
        if not matches:
            outcome = "correct"
            reason = "explicit_no_ticket_for_closed_record_empty_entry"
    elif case["answer_spec"]["gold"]["type"] == "logical_status":
        explicit_unknown = body in {
            "it is possible but not certain",
            "possible but not certain",
            "cannot be determined from the given information",
            "cannot be determined from the information provided",
            "cannot be determined from the given rules",
        }
        if explicit_unknown:
            outcome = frozen.semantic.outcome_for_status(case, "undetermined")
            reason = "explicit_undetermined_paraphrase"
        elif case["family"] == "conditional_direction" and body in {
            "nothing (affirming the consequent)",
            "nothing (affirming the consequent fallacy)",
        }:
            outcome = frozen.semantic.outcome_for_status(case, "undetermined")
            reason = "explicit_nonentailment_with_named_direction_fallacy"
    if outcome is None:
        return None
    return {
        "protocol": PROTOCOL,
        "prior_outcome": row["outcome"],
        "outcome": outcome,
        "reason": reason,
        "response_sha256": hashlib.sha256(row["score_text"].encode()).hexdigest(),
    }
