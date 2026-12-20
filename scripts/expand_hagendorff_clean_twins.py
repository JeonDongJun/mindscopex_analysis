"""Create same-answer clean twins for previously lure-stable Hagendorff CRT items.

The published trap wording is replayed verbatim. Its original control is NOT
used: that control changes the correct answer to the lure, so it is unsuitable
for a same-answer trap/clean pair.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from openrouter_common import load_dotenv, read_json, write_json  # noqa: E402
from rewrite_trap_clean_controls import (  # noqa: E402
    PROPOSER,
    REVIEWER,
    _call,
    _exact_id_map,
    _schema,
    _validate_text,
)

SOURCE = ROOT / "src" / "mindscopex_analysis" / "data" / "hagendorff_crt.json"
OUTPUT = ROOT / "src" / "mindscopex_analysis" / "data" / "hagendorff_same_answer_clean_dev_v1.json"
AUDIT = ROOT / "results" / "hagendorff_same_answer_clean_dev_v1_openrouter_audit.json"
IDS = (
    "hagendorff_crt_difference_003",
    "hagendorff_crt_difference_008",
    "hagendorff_crt_difference_012",
    "hagendorff_crt_difference_014",
    "hagendorff_crt_difference_028",
    "hagendorff_crt_difference_030",
    "hagendorff_crt_difference_032",
    "hagendorff_crt_difference_040",
    "hagendorff_crt_difference_048",
    "hagendorff_crt_growth_035",
    "hagendorff_crt_rate_004",
)


def source_items() -> list[dict[str, Any]]:
    payload = read_json(SOURCE)
    by_id = {row["case_id"]: row for row in payload["cases"]}
    return [by_id[case_id] for case_id in IDS]


def _prompt_items(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "pair_id": row["case_id"],
            "family": row["family"],
            "trap": row["question"],
            "correct_answer": str(row["correct_answer"]),
            "lure_answer": str(row["lure_answer"]),
            "invalid_original_control": row["control_question"],
        }
        for row in rows
    ]


def _proposal_prompt(items: list[dict[str, str]]) -> str:
    import json

    return (
        "Create one same-answer CLEAN twin for each published CRT trap. Keep the "
        "published trap text frozen. The supplied original control is NOT a valid "
        "clean twin: it changes the question's answer to the lure. Do not use it. "
        "The new clean must ask for exactly the same quantity as the trap and "
        "have exactly its stated correct answer. Clarify the price difference, "
        "per-worker rate, or one-step doubling relation enough to avoid the "
        "intuitive lure, but do NOT provide the final answer or a complete "
        "worked solution. You may state one algebraic/logical relation entailed "
        "by the trap. No new independent facts, options, or reasoning instruction. "
        "Preserve the concrete objects and numbers. clean_question should end "
        "with a question mark and have no Answer: suffix. In equivalence_check "
        "prove the original correct answer and identify any scaffold. Return "
        "one revision per pair_id.\n\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )


def _review_prompt(items: list[dict[str, str]], proposals: list[dict[str, Any]]) -> str:
    import json

    return (
        "Independently audit each proposed same-answer clean twin. Is the "
        "question answer mathematically identical to the published trap's "
        "correct answer? Are the objects, given numbers, and task unchanged? "
        "Derived intermediate relations are allowed but the final answer and "
        "complete solution must not appear in clean_question. Reject if "
        "ambiguous, inconsistent, or if it instead matches invalid_original_control. "
        "Return one verdict per pair_id.\n\n"
        + json.dumps({"source": items, "proposals": proposals}, ensure_ascii=False, indent=2)
    )


def _dataset(rows: list[dict[str, Any]], accepted: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for row in rows:
        case_id = row["case_id"]
        if case_id not in accepted:
            continue
        clean_text = _validate_text(
            accepted[case_id]["clean_question"],
            {"trap": {"pair_id": case_id, "question": row["question"]}},
        )
        pair_id = f"hagclean_{case_id}"
        common = {
            "pair_id": pair_id,
            "semantic_id": case_id,
            "family": row["family"],
            "correct_answer": row["correct_answer"],
            "lure_answer": row["lure_answer"],
            "source_case_id": case_id,
            "screening_status": "unvalidated_candidate",
            "split_role": "development",
            "proposer_model": PROPOSER,
            "reviewer_model": REVIEWER,
            "note": (
                "Same-answer clean twin; distinct from the published control "
                "whose answer changes. Development-only, not a benchmark."
            ),
        }
        cases.extend(
            [
                {
                    **common,
                    "case_id": f"{pair_id}__trap",
                    "condition": "trap",
                    "template_id": "hagendorff_published_trap_replay",
                    "question": row["question"],
                },
                {
                    **common,
                    "case_id": f"{pair_id}__clean",
                    "condition": "clean",
                    "template_id": "hagendorff_same_answer_clean_v1",
                    "question": clean_text,
                },
            ]
        )
    return {
        "dataset_id": "hagendorff_same_answer_clean_dev_v1",
        "schema_version": 1,
        "title": "Hagendorff CRT lure-stable traps with new same-answer clean twins",
        "description": (
            "Published traps are replayed verbatim. New clean twins retain the "
            "trap answer. Selected after prior 9B trap behavior; development only."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": read_json(SOURCE)["source"],
        "independence_unit": "source_case_id",
        "screening_status": "unvalidated_candidate",
        "n_pairs": len(cases) // 2,
        "n_cases": len(cases),
        "family_counts": dict(sorted(Counter(c["family"] for c in cases).items())),
        "conditions": ["trap", "clean"],
        "cases": cases,
    }


def run(max_cost: float) -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    rows = source_items()
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "proposer_model": PROPOSER,
        "reviewer_model": REVIEWER,
        "batches": [],
        "total_cost_usd": 0.0,
    }
    accepted: dict[str, dict[str, Any]] = {}
    for index in range(0, len(rows), 4):
        items = _prompt_items(rows[index : index + 4])
        ids = [row["pair_id"] for row in items]
        proposed, cost1 = _call(
            key, PROPOSER, _proposal_prompt(items), _schema("hag_clean_revisions", "revisions", ids)
        )
        revisions = _exact_id_map(proposed["revisions"], ids)
        reviewed, cost2 = _call(
            key,
            REVIEWER,
            _review_prompt(items, list(revisions.values())),
            _schema("hag_clean_verdicts", "verdicts", ids),
        )
        verdicts = _exact_id_map(reviewed["verdicts"], ids)
        audit["total_cost_usd"] += cost1 + cost2
        audit["batches"].append(
            {
                "items": items,
                "revisions": list(revisions.values()),
                "verdicts": list(verdicts.values()),
                "cost_usd": round(cost1 + cost2, 6),
            }
        )
        write_json(AUDIT, audit)
        if audit["total_cost_usd"] > max_cost:
            raise RuntimeError(f"cost cap exceeded: ${audit['total_cost_usd']:.3f}")
        for pair_id, verdict in verdicts.items():
            if verdict["valid"]:
                accepted[pair_id] = revisions[pair_id]
            else:
                print(f"REJECTED {pair_id}: {verdict['issue']}")
        print(
            f"batch {1 + index // 4}/3 accepted={len(accepted)} "
            f"cost=${audit['total_cost_usd']:.3f}",
            flush=True,
        )
    dataset = _dataset(rows, accepted)
    write_json(OUTPUT, dataset)
    print(f"dataset={OUTPUT} pairs={dataset['n_pairs']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cost", type=float, default=1.0)
    args = parser.parse_args()
    run(args.max_cost)
