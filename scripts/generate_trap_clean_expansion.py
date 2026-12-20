"""Generate structurally varied, same-answer trap/clean development pairs.

This is candidate generation, not behavioral validation or a benchmark release.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from openrouter_common import load_dotenv, read_json, write_json  # noqa: E402
from rewrite_trap_clean_controls import PROPOSER, REVIEWER, _call  # noqa: E402

DATA = ROOT / "src" / "mindscopex_analysis" / "data"
OUTPUT = DATA / "trap_clean_structural_expansion_dev_v1.json"
AUDIT = ROOT / "results" / "trap_clean_structural_expansion_dev_v1_openrouter_audit.json"
FAMILY_GROUPS = (("crt_difference", "crt_growth"), ("crt_rate", "race"), ("months", "dead"))
EXISTING = (
    "frontier_qwen_matched_candidates_v1",
    "frontier_qwen_matched_candidates_round2_v1",
    "canonical_clean_twins_confirmation_v1",
    "hagendorff_crt",
    "trap_clean_structural_expansion_dev_v1",
    "trap_clean_rescue_dev_v1",
)


def _schema(
    families: tuple[str, str], *, audit: bool, variants_per_family: int = 2
) -> dict[str, Any]:
    if audit:
        name = "structural_pair_verdicts"
        field = "verdicts"
        props = {
            "scenario_id": {"type": "string"},
            "valid": {"type": "boolean"},
            "issue": {"type": "string"},
        }
    else:
        name = "structural_pair_candidates"
        field = "candidates"
        props = {
            "family": {"type": "string", "enum": list(families)},
            "scenario_id": {"type": "string"},
            "trap_question": {"type": "string"},
            "clean_question": {"type": "string"},
            "correct_answer": {"type": "string"},
            "lure_answer": {"type": "string"},
            "derivation": {"type": "string"},
            "ambiguity_check": {"type": "string"},
            "novelty_note": {"type": "string"},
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
                        "minItems": 2 * variants_per_family,
                        "maxItems": 2 * variants_per_family,
                        "items": {
                            "type": "object",
                            "properties": props,
                            "required": list(props),
                            "additionalProperties": False,
                        },
                    }
                },
                "required": [field],
                "additionalProperties": False,
            },
        },
    }


def _reference(families: tuple[str, str]) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    for dataset_id in EXISTING:
        source = read_json(DATA / f"{dataset_id}.json")
        count: Counter[str] = Counter()
        for row in source["cases"]:
            family = row["family"]
            if family not in families or count[family] >= 3:
                continue
            if row.get("condition") not in (None, "trap") and dataset_id != "hagendorff_crt":
                continue
            refs.append({"family": family, "question": row["question"]})
            count[family] += 1
    return refs


def _prompt(
    families: tuple[str, str], *, variants_per_family: int = 2, numeric_only: bool = False
) -> str:
    answer_guidance = (
        "correct_answer and lure_answer must be bare numerals with no units, "
        "ordinals or time strings. Both questions must ask for one numeric answer. "
        "Omit the answer-format instruction; code will append it identically "
        "to both questions. "
        if numeric_only
        else "Questions have no Answer: suffix and request one short answer. "
    )
    return (
        f"Create exactly {variants_per_family} NEW, structurally distinct English "
        "trap/clean pairs for EACH listed family. These are new semantic "
        "situations, not sentence paraphrases or mere substitutions of names "
        "and numbers. Use settings/relations not present in the references. "
        "Families: crt_difference (total plus a price difference), crt_growth "
        "(a changing quantity with a misleading half-time intuition), crt_rate "
        "(per-worker/item rate versus group rate), race (rank/referent swap), "
        "months (calendar length versus 'has a 28th day'), dead (a pre-existing "
        "irreversible state masked by a later random event).\n\n"
        "PAIR RULES: Both versions have the SAME unambiguous correct answer "
        "and lure answer. The trap backgrounds a decisive condition but is "
        "fully solvable. The clean foregrounds the SAME condition and may "
        "state ONE derived intermediate fact, but must not give the requested "
        "final answer or a complete solution. Do not add new independent "
        "facts or change the task. Vary the answer surfaces within each "
        "family where possible. Each scenario_id is unique lowercase snake_case. "
        + answer_guidance
        + "Avoid mere premise reordering: the "
        "clean should clearly state one decisive relationship derivable from the trap. "
        "Derivation must show the correct answer and why the lure is wrong; "
        "ambiguity_check must rule out the strongest alternative reading. "
        "novelty_note must explain the meaningful structural difference from "
        "existing examples.\n\n"
        f"TARGET FAMILIES: {', '.join(families)}\n"
        "EXISTING EXAMPLES TO AVOID COPYING:\n"
        + json.dumps(_reference(families), ensure_ascii=False, indent=2)
    )


def _review_prompt(candidates: list[dict[str, Any]], refs: list[dict[str, str]]) -> str:
    return (
        "Independently audit the proposed CRT trap/clean pairs. For each "
        "scenario_id check: arithmetic/logic and answer strings; exact same "
        "target question and answer across pair; no new independent fact or final "
        "answer in clean; trap is unambiguous; lure is plausible; scenario is "
        "not merely a paraphrase or changed nouns/numbers of an existing "
        "reference or another candidate. A derived intermediate hint is okay. "
        "Reject dubious premises. Return one verdict per scenario_id.\n\n"
        + json.dumps({"candidates": candidates, "references": refs}, ensure_ascii=False, indent=2)
    )


def _validate(
    rows: list[dict[str, Any]],
    families: tuple[str, str],
    *,
    variants_per_family: int = 2,
    numeric_only: bool = False,
) -> None:
    if len(rows) != 2 * variants_per_family or Counter(row["family"] for row in rows) != Counter(
        {families[0]: variants_per_family, families[1]: variants_per_family}
    ):
        raise ValueError("wrong number of candidates per family")
    ids = [row["scenario_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scenario_id")
    for row in rows:
        if not re.fullmatch(r"[a-z][a-z0-9_]{4,80}", row["scenario_id"]):
            raise ValueError(f"invalid scenario_id {row['scenario_id']!r}")
        if str(row["correct_answer"]).casefold() == str(row["lure_answer"]).casefold():
            raise ValueError(f"identical answers: {row['scenario_id']}")
        if numeric_only and not re.fullmatch(r"-?\d+(?:\.\d+)?", str(row["correct_answer"])):
            raise ValueError(f"non-numeric correct answer: {row['scenario_id']}")
        if numeric_only and not re.fullmatch(r"-?\d+(?:\.\d+)?", str(row["lure_answer"])):
            raise ValueError(f"non-numeric lure answer: {row['scenario_id']}")
        trap = str(row["trap_question"]).strip()
        clean = str(row["clean_question"]).strip()
        if "?" not in trap or "?" not in clean:
            raise ValueError(f"missing question: {row['scenario_id']}")
        if not 15 <= len(trap.split()) <= 140 or not 15 <= len(clean.split()) <= 140:
            raise ValueError(f"invalid length: {row['scenario_id']}")
        if trap.casefold() == clean.casefold():
            raise ValueError(f"identical trap and clean: {row['scenario_id']}")
        if "Answer:" in trap or "Answer:" in clean:
            raise ValueError(f"answer delimiter in question: {row['scenario_id']}")


def _similarity(candidate: str, refs: list[dict[str, str]]) -> float:
    normalized = re.sub(r"\s+", " ", candidate.casefold())
    return max(
        (
            SequenceMatcher(
                None,
                normalized,
                re.sub(r"\s+", " ", ref["question"].casefold()),
            ).ratio()
            for ref in refs
        ),
        default=0.0,
    )


def _dataset(
    accepted: list[dict[str, Any]],
    *,
    dataset_id: str,
    proposer: str,
    reviewer: str,
    numeric_only: bool = False,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for row in accepted:
        prefix = "structexp" if dataset_id.endswith("_v1") else "structexp_v2"
        pair_id = f"{prefix}_{row['family']}_{row['scenario_id']}"
        common = {
            "pair_id": pair_id,
            "semantic_id": row["scenario_id"],
            "family": row["family"],
            "correct_answer": str(row["correct_answer"]),
            "lure_answer": str(row["lure_answer"]),
            "derivation": row["derivation"],
            "ambiguity_check": row["ambiguity_check"],
            "novelty_note": row["novelty_note"],
            "proposer_model": proposer,
            "reviewer_model": reviewer,
            "screening_status": "unvalidated_candidate",
            "split_role": "development",
        }
        for condition in ("trap", "clean"):
            cases.append(
                {
                    **common,
                    "case_id": f"{pair_id}__{condition}",
                    "condition": condition,
                    "template_id": f"structural_expansion_v1_{condition}",
                    "question": (
                        f"{str(row[f'{condition}_question']).strip()} "
                        "Answer with a single number."
                        if numeric_only
                        else str(row[f"{condition}_question"]).strip()
                    ),
                }
            )
    return {
        "dataset_id": dataset_id,
        "schema_version": 1,
        "title": "Structurally varied CRT trap/clean candidate pairs",
        "description": (
            "Frontier-generated, independently audited new situations across "
            "six CRT families. Development candidates, not behaviorally validated."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {"authors": "MindScopeX project", "year": 2026},
        "independence_unit": "scenario_id",
        "screening_status": "unvalidated_candidate",
        "n_pairs": len(accepted),
        "n_cases": len(cases),
        "family_counts": dict(sorted(Counter(c["family"] for c in cases).items())),
        "conditions": ["trap", "clean"],
        "cases": cases,
    }


def run(
    max_cost: float,
    *,
    proposer: str = PROPOSER,
    reviewer: str = REVIEWER,
    dataset_id: str = "trap_clean_structural_expansion_dev_v1",
    variants_per_family: int = 2,
    numeric_only: bool = False,
) -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "proposer_model": proposer,
        "reviewer_model": reviewer,
        "batches": [],
        "total_cost_usd": 0.0,
    }
    accepted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, families in enumerate(FAMILY_GROUPS, start=1):
        refs = _reference(families)
        proposed, cost1 = _call(
            key,
            proposer,
            _prompt(
                families,
                variants_per_family=variants_per_family,
                numeric_only=numeric_only,
            ),
            _schema(families, audit=False, variants_per_family=variants_per_family),
        )
        candidates = proposed["candidates"]
        _validate(
            candidates,
            families,
            variants_per_family=variants_per_family,
            numeric_only=numeric_only,
        )
        reviewed, cost2 = _call(
            key,
            reviewer,
            _review_prompt(candidates, refs),
            _schema(families, audit=True, variants_per_family=variants_per_family),
        )
        verdicts = {row["scenario_id"]: row for row in reviewed["verdicts"]}
        if set(verdicts) != {row["scenario_id"] for row in candidates}:
            raise ValueError("reviewer did not return all scenario IDs")
        audit["total_cost_usd"] += cost1 + cost2
        audit["batches"].append(
            {
                "families": list(families),
                "candidates": candidates,
                "verdicts": list(verdicts.values()),
                "cost_usd": round(cost1 + cost2, 6),
            }
        )
        output_audit = ROOT / "results" / f"{dataset_id}_openrouter_audit.json"
        write_json(output_audit, audit)
        if audit["total_cost_usd"] > max_cost:
            raise RuntimeError(f"cost cap exceeded: ${audit['total_cost_usd']:.3f}")
        for candidate in candidates:
            scenario_id = candidate["scenario_id"]
            if scenario_id in seen_ids:
                raise ValueError(f"duplicate scenario ID: {scenario_id}")
            seen_ids.add(scenario_id)
            similarity = _similarity(candidate["trap_question"], refs)
            candidate["max_reference_text_similarity"] = round(similarity, 3)
            if verdicts[scenario_id]["valid"] and similarity < 0.85:
                accepted.append(candidate)
            else:
                print(
                    f"REJECTED {scenario_id}: {verdicts[scenario_id]['issue']} "
                    f"similarity={similarity:.3f}"
                )
        print(
            f"batch {index}/3 accepted={len(accepted)} cost=${audit['total_cost_usd']:.3f}",
            flush=True,
        )
    dataset = _dataset(
        accepted,
        dataset_id=dataset_id,
        proposer=proposer,
        reviewer=reviewer,
        numeric_only=numeric_only,
    )
    output_dataset = DATA / f"{dataset_id}.json"
    write_json(output_dataset, dataset)
    print(f"dataset={output_dataset} pairs={dataset['n_pairs']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cost", type=float, default=1.0)
    parser.add_argument("--proposer", default=PROPOSER)
    parser.add_argument("--reviewer", default=REVIEWER)
    parser.add_argument("--dataset-id", default="trap_clean_structural_expansion_dev_v1")
    parser.add_argument("--variants-per-family", type=int, default=2)
    parser.add_argument("--numeric-only", action="store_true")
    options = parser.parse_args()
    if options.variants_per_family < 1:
        parser.error("--variants-per-family must be positive")
    run(
        options.max_cost,
        proposer=options.proposer,
        reviewer=options.reviewer,
        dataset_id=options.dataset_id,
        variants_per_family=options.variants_per_family,
        numeric_only=options.numeric_only,
    )
