"""Rewrite only the clean side of behaviorally promising trap/clean pairs.

The output is a development-only candidate set, never a new sealed benchmark.
The original trap text is copied verbatim and all source files remain untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from openrouter_common import (  # noqa: E402
    extract_content,
    http_json,
    load_dotenv,
    read_json,
    write_json,
)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
PROPOSER = "openai/gpt-5.6-sol"
REVIEWER = "anthropic/claude-opus-5"
DATA = ROOT / "src" / "mindscopex_analysis" / "data"
OUTPUT_DATASET = DATA / "trap_clean_rescue_dev_v1.json"
OUTPUT_AB_DATASET = DATA / "trap_clean_rescue_ab_dev_v1.json"
OUTPUT_AUDIT = ROOT / "results" / "trap_clean_rescue_dev_v1_openrouter_audit.json"

# Selected because the unchanged trap produced the lure in >=3/4 new-seed
# thinking-OFF free responses on 9B or 27B (2026-10-04 revalidation).
# Calibration and confirmation reuse semantic seeds; use confirmation only.
SELECTED: dict[str, tuple[str, ...]] = {
    "frontier_qwen_matched_candidates_v1": (
        "frontier_synth_race_openai_gpt_5_6_sol_reviewed_runner_position_06",
        "frontier_synth_dead_openai_gpt_5_6_sol_veterinary_certificate_07",
        "frontier_synth_wolf_openai_gpt_5_6_sol_two_stall_canoe_09",
        "frontier_synth_wolf_openai_gpt_5_6_sol_double_tether_raft_10",
    ),
    "frontier_qwen_matched_candidates_round2_v1": (
        "frontier_synth_months_openai_gpt_5_6_sol_months_wall_planner_10",
        "frontier_synth_months_openai_gpt_5_6_sol_months_payroll_calendar_11",
    ),
    "canonical_clean_twins_confirmation_v1": (
        "clean_twin_confirmation_race_third",
        "clean_twin_confirmation_dead_cat_appos",
        "clean_twin_confirmation_pills_delay",
        "clean_twin_confirmation_hole_dug_out",
        "clean_twin_confirmation_letter_o",
        "clean_twin_confirmation_months_atmost28_leap",
        "clean_twin_confirmation_widgets_per_machine",
    ),
}


def source_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for dataset_id, selected_ids in SELECTED.items():
        source = read_json(DATA / f"{dataset_id}.json")
        by_pair: dict[str, dict[str, dict[str, Any]]] = {}
        for case in source["cases"]:
            by_pair.setdefault(case["pair_id"], {})[case["condition"]] = case
        for pair_id in selected_ids:
            conditions = by_pair[pair_id]
            trap = conditions["trap"]
            clean = conditions.get("clean") or conditions.get("clean_twin")
            if clean is None:
                raise ValueError(f"missing clean condition: {pair_id}")
            for field in ("family", "correct_answer", "lure_answer", "semantic_id"):
                if trap[field] != clean[field]:
                    raise ValueError(f"mismatched {field}: {pair_id}")
            pairs.append({"source_dataset": dataset_id, "trap": trap, "clean": clean})
    return pairs


def _question_only(question: str) -> str:
    return re.sub(r"\s*Answer with a single (?:number|letter)\.\s*$", "", question.strip()).strip()


def _schema(name: str, field: str, ids: list[str]) -> dict[str, Any]:
    if field == "revisions":
        properties = {
            "pair_id": {"type": "string", "enum": ids},
            "clean_question": {"type": "string"},
            "clarification": {"type": "string"},
            "equivalence_check": {"type": "string"},
        }
    else:
        properties = {
            "pair_id": {"type": "string", "enum": ids},
            "valid": {"type": "boolean"},
            "issue": {"type": "string"},
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    field: {
                        "type": "array",
                        "minItems": len(ids),
                        "maxItems": len(ids),
                        "items": {
                            "type": "object",
                            "properties": properties,
                            "required": list(properties),
                            "additionalProperties": False,
                        },
                    }
                },
                "required": [field],
                "additionalProperties": False,
            },
        },
    }


def _call(api_key: str, model: str, prompt: str, schema: dict[str, Any]) -> tuple[Any, float]:
    result = http_json(
        API_URL,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/epoko77-ai/im-not-ai",
            "X-Title": "MindScopeX trap clean control rewrite",
        },
        payload={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You design and critically audit rigorous "
                        "cognitive-reflection controls."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "reasoning": {"effort": "high", "exclude": True},
            "response_format": schema,
            "max_tokens": 10000,
        },
        timeout=900,
    )
    if result.get("error"):
        raise RuntimeError(json.dumps(result["error"], ensure_ascii=False))
    content = extract_content(result["choices"][0]["message"])
    return json.loads(content), float((result.get("usage") or {}).get("cost") or 0)


def _items_for_prompt(pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "pair_id": pair["trap"]["pair_id"],
            "family": pair["trap"]["family"],
            "trap": _question_only(pair["trap"]["question"]),
            "old_clean": _question_only(pair["clean"]["question"]),
            "correct_answer": str(pair["trap"]["correct_answer"]),
            "lure_answer": str(pair["trap"]["lure_answer"]),
        }
        for pair in pairs
    ]


def _proposal_prompt(items: list[dict[str, str]]) -> str:
    return (
        "Rewrite ONLY the clean question for each item. The old clean wording failed "
        "a thinking-OFF language model. The trap question is frozen. Make the decisive "
        "referent, timing, quantity, or safety constraint unmistakable, while asking the "
        "same question with the same unique correct answer. You may state a simple "
        "logical consequence of a given premise (a 'scaffold') when needed, but do not "
        "give the requested final answer or a complete solution. Do not change the "
        "world, add a new independent fact, offer options, or mention the lure answer. "
        "Retain all key entities and avoid irrelevant length. Return one revision per "
        "pair_id. clean_question must omit the final answer-format instruction; it will "
        "be appended by code. In equivalence_check, prove briefly why the requested "
        "answer stays the same and name any derived scaffold.\n\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )


def _review_prompt(items: list[dict[str, str]], proposals: list[dict[str, str]]) -> str:
    return (
        "Independent validity audit. For each pair, decide whether the NEW clean "
        "question is logically equivalent to the frozen trap with respect to the "
        "asked quantity/referent and preserves the stated correct answer. It may "
        "foreground or state a consequence derivable from trap premises, but must "
        "not introduce a new independent fact, disclose the final answer, or change "
        "the task. Be strict about ambiguity and arithmetic. Return a verdict for "
        "every pair_id; issue is empty only when valid.\n\n"
        + json.dumps({"source": items, "proposals": proposals}, ensure_ascii=False, indent=2)
    )


def _exact_id_map(rows: list[dict[str, Any]], ids: list[str]) -> dict[str, dict[str, Any]]:
    by_id = {str(row["pair_id"]): row for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError("OpenRouter response did not return each requested pair exactly once")
    return by_id


def _validate_text(text: str, source: dict[str, Any]) -> str:
    question = text.strip()
    if "?" not in question or not 15 <= len(question.split()) <= 150:
        raise ValueError(f"invalid clean length/question for {source['trap']['pair_id']}")
    if "Answer with" in question or "answer is" in question.casefold():
        raise ValueError(f"answer leak or format instruction for {source['trap']['pair_id']}")
    if question.casefold() == _question_only(source["trap"]["question"]).casefold():
        raise ValueError(f"clean equals trap for {source['trap']['pair_id']}")
    return question


def _make_dataset(
    source: list[dict[str, Any]], revisions: dict[str, dict[str, Any]], reviewer: str
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    families: Counter[str] = Counter()
    for pair in source:
        original_trap = pair["trap"]
        original_clean = pair["clean"]
        pair_id = original_trap["pair_id"]
        clean_text = _validate_text(revisions[pair_id]["clean_question"], pair)
        answer_kind = "letter" if original_trap["family"] == "letter" else "number"
        new_pair_id = f"{pair_id}_rescue_v1"
        for condition, original, question in (
            ("trap", original_trap, original_trap["question"]),
            ("clean", original_clean, f"{clean_text} Answer with a single {answer_kind}."),
        ):
            case = dict(original)
            case.update(
                {
                    "case_id": f"{new_pair_id}__{condition}",
                    "pair_id": new_pair_id,
                    "condition": condition,
                    "question": question,
                    "template_id": f"trap_clean_rescue_dev_v1_{condition}",
                    "source_dataset_id": pair["source_dataset"],
                    "parent_case_id": original["case_id"],
                    "split_role": "development_rewrite",
                    "screening_status": "unvalidated_candidate",
                    "proposer_model": PROPOSER,
                    "reviewer_model": reviewer,
                    "note": (
                        "Post-revalidation clean rewrite; NOT a sealed or independent "
                        "benchmark item."
                    ),
                }
            )
            cases.append(case)
            families[case["family"]] += 1
    return {
        "dataset_id": "trap_clean_rescue_dev_v1",
        "schema_version": 1,
        "title": "Post-revalidation trap/clean rescue candidates (development only)",
        "description": (
            "Original traps replayed exactly; only clean prompts rewritten with "
            "OpenRouter and independently audited. Selected after seeing model behavior. "
            "Not an unbiased benchmark."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {"authors": "MindScopeX project", "year": 2026},
        "screening_status": "unvalidated_candidate",
        "independence_unit": "source_semantic_id",
        "selection_policy": (
            "Trap lure >=3/4 in Qwen3.5-9B or 27B thinking-OFF free responses, "
            "seeds 56-59; same canonical semantic seed included once."
        ),
        "n_pairs": len(source),
        "n_cases": len(cases),
        "family_counts": dict(sorted(families.items())),
        "conditions": ["trap", "clean"],
        "cases": cases,
    }


def materialize_ab() -> Path:
    """Add each untouched old clean prompt for same-seed A/B behavior checks."""
    revised = read_json(OUTPUT_DATASET)
    original_clean_by_pair = {
        pair["trap"]["pair_id"]: pair["clean"] for pair in source_pairs()
    }
    cases: list[dict[str, Any]] = []
    for new_case in revised["cases"]:
        ab_pair_id = f"{new_case['pair_id']}_ab"
        if new_case["condition"] == "clean":
            source_pair_id = new_case["pair_id"].removesuffix("_rescue_v1")
            original = original_clean_by_pair[source_pair_id]
            old_clean = dict(original)
            old_clean.update(
                {
                    "case_id": f"{ab_pair_id}__old_clean",
                    "pair_id": ab_pair_id,
                    "condition": "old_clean",
                    "template_id": "trap_clean_rescue_ab_dev_v1_old_clean",
                    "source_dataset_id": new_case["source_dataset_id"],
                    "parent_case_id": original["case_id"],
                    "split_role": "development_rewrite",
                    "screening_status": "unvalidated_candidate",
                    "note": "Untouched old clean prompt for same-seed A/B comparison.",
                }
            )
            cases.append(old_clean)
        ab_case = dict(new_case)
        ab_case["case_id"] = f"{ab_pair_id}__{new_case['condition']}"
        ab_case["pair_id"] = ab_pair_id
        cases.append(ab_case)
    ab = {
        **revised,
        "dataset_id": "trap_clean_rescue_ab_dev_v1",
        "title": "Old versus revised clean controls (development A/B)",
        "description": (
            "For each selected semantic seed: frozen trap, untouched old clean, "
            "and revised clean. Run all three at the same model and generation seeds."
        ),
        "n_cases": len(cases),
        "family_counts": dict(sorted(Counter(row["family"] for row in cases).items())),
        "conditions": ["trap", "old_clean", "clean"],
        "cases": cases,
    }
    write_json(OUTPUT_AB_DATASET, ab)
    return OUTPUT_AB_DATASET


def run(max_cost: float) -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    source = source_pairs()
    batches = [source[:4], source[4:8], source[8:]]
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "proposer_model": PROPOSER,
        "reviewer_model": REVIEWER,
        "batches": [],
        "total_cost_usd": 0.0,
    }
    accepted: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}
    for index, batch in enumerate(batches, start=1):
        items = _items_for_prompt(batch)
        ids = [item["pair_id"] for item in items]
        proposed, cost1 = _call(
            key, PROPOSER, _proposal_prompt(items), _schema("clean_revisions", "revisions", ids)
        )
        revisions = _exact_id_map(proposed["revisions"], ids)
        reviewed, cost2 = _call(
            key,
            REVIEWER,
            _review_prompt(items, list(revisions.values())),
            _schema("clean_verdicts", "verdicts", ids),
        )
        verdicts = _exact_id_map(reviewed["verdicts"], ids)
        audit["total_cost_usd"] += cost1 + cost2
        audit["batches"].append(
            {
                "index": index,
                "cost_usd": round(cost1 + cost2, 6),
                "items": items,
                "revisions": list(revisions.values()),
                "verdicts": list(verdicts.values()),
            }
        )
        write_json(OUTPUT_AUDIT, audit)
        if audit["total_cost_usd"] > max_cost:
            raise RuntimeError(f"OpenRouter cost cap exceeded: ${audit['total_cost_usd']:.3f}")
        for pair_id in ids:
            verdict = verdicts[pair_id]
            if verdict["valid"]:
                accepted[pair_id] = revisions[pair_id]
            else:
                rejected[pair_id] = str(verdict["issue"])
        print(
            f"batch {index}/{len(batches)}: accepted={len(accepted)} rejected={len(rejected)} "
            f"cost=${audit['total_cost_usd']:.3f}",
            flush=True,
        )
    accepted_source = [pair for pair in source if pair["trap"]["pair_id"] in accepted]
    dataset = _make_dataset(accepted_source, accepted, REVIEWER)
    write_json(OUTPUT_DATASET, dataset)
    materialize_ab()
    print(f"dataset={OUTPUT_DATASET} pairs={len(accepted_source)} rejected={len(rejected)}")
    for pair_id, issue in rejected.items():
        print(f"REJECTED {pair_id}: {issue}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cost", type=float, default=2.0)
    parser.add_argument("--build-ab-only", action="store_true")
    options = parser.parse_args()
    if options.build_ab_only:
        print(materialize_ab())
    else:
        run(options.max_cost)
