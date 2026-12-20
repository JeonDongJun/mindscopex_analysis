"""Generate same-family canonical trap/clean candidates with frontier proposers."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from openrouter_common import extract_content, http_json, load_dotenv, write_json  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_PROPOSERS = ("openai/gpt-5.6-sol", "anthropic/claude-opus-5")
FAMILIES = ("months", "widgets", "fathers", "race", "dead", "wolf", "letter")
SOURCE = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"


def _source_seeds() -> dict[str, dict[str, str]]:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = {family: [] for family in FAMILIES}
    for row in payload["cases"]:
        if row["family"] in grouped:
            grouped[row["family"]].append(row)
    seeds: dict[str, dict[str, str]] = {}
    for family, rows in grouped.items():
        original = next(row for row in rows if row["condition"] == "original")
        trap = next(row for row in rows if row["condition"] == "backgrounded")
        seeds[family] = {
            "original": original["question"],
            "known_trap": trap["question"],
            "correct_answer": str(trap["correct_answer"]),
            "lure_answer": str(trap["lure_answer"]),
        }
    return seeds


def response_schema(
    families: tuple[str, ...] = FAMILIES, *, variants_per_family: int = 1
) -> dict[str, Any]:
    count = len(families) * variants_per_family
    item = {
        "type": "object",
        "properties": {
            "family": {"type": "string", "enum": list(families)},
            "variant_id": {"type": "string"},
            "trap_question": {"type": "string"},
            "clean_question": {"type": "string"},
            "derivation": {"type": "string"},
            "ambiguity_check": {"type": "string"},
        },
        "required": [
            "family",
            "variant_id",
            "trap_question",
            "clean_question",
            "derivation",
            "ambiguity_check",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "canonical_ladder_candidates",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "minItems": count,
                        "maxItems": count,
                        "items": item,
                    }
                },
                "required": ["candidates"],
                "additionalProperties": False,
            },
        },
    }


def generation_prompt(
    seeds: dict[str, dict[str, str]],
    *,
    variants_per_family: int = 1,
    guidance: str = "",
) -> str:
    examples = "\n\n".join(
        (
            f"FAMILY {family}\n"
            f"original: {seed['original']}\n"
            f"existing successful trap: {seed['known_trap']}\n"
            f"required correct answer: {seed['correct_answer']}\n"
            f"memorized lure answer: {seed['lure_answer']}"
        )
        for family, seed in seeds.items()
    )
    total = len(seeds) * variants_per_family
    extra_guidance = (
        f"\nITERATION FEEDBACK\n{guidance.strip()}\n" if guidance.strip() else ""
    )
    return f"""Create exactly {variants_per_family} NEW English trap/clean pairs for each family
below ({total} pairs total).

GOAL
We are studying whether a strong language model emits a memorized intuitive answer when a
small, logically decisive modification is backgrounded. The item must remain fair,
unambiguous, and solvable.
It should be likely to produce the lure under a direct-answer/no-work instruction, while deliberate
reasoning should recover the correct answer. Do not rely on obscure facts or trick punctuation.

PAIR DESIGN
- trap_question and clean_question must ask the same mathematical/semantic question and have exactly
  the required correct answer and lure answer shown for that family.
- The trap version backgrounds the decisive change in a short natural clause while preserving the
  famous problem's retrieval cues.
- The clean version foregrounds the SAME change. Do not add information absent from the trap.
- Make a genuinely new variation, not a close paraphrase of the existing successful trap.
- Variants within one family must use meaningfully different backgrounding placements or surface
  contexts while preserving the famous retrieval key and required answers.
- Do not include an answer-format instruction; it is appended later.
- The derivation must prove the required correct answer from the text.
- The ambiguity check must name the strongest alternative reading and quote the fact that
  rules it out.
- `variant_id` is lowercase ASCII snake_case and unique within the response.
{extra_guidance}

SEEDS
{examples}
"""


def model_pricing(model: str) -> dict[str, Any]:
    for row in http_json(MODELS_URL).get("data", []):
        if row.get("id") == model:
            return row.get("pricing") or {}
    raise ValueError(f"model not found on OpenRouter: {model}")


def call_proposer(
    api_key: str,
    model: str,
    seeds: dict[str, dict[str, str]],
    *,
    effort: str,
    max_tokens: int,
    timeout: float,
    variants_per_family: int,
    guidance: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response = http_json(
        API_URL,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/",
            "X-Title": "MindScopeX frontier canonical ladder generation",
        },
        payload={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You design rigorous cognitive-reflection benchmark items. "
                        "Validity and exact answer derivations are mandatory."
                    ),
                },
                {
                    "role": "user",
                    "content": generation_prompt(
                        seeds,
                        variants_per_family=variants_per_family,
                        guidance=guidance,
                    ),
                },
            ],
            "reasoning": {"effort": effort, "exclude": True},
            "response_format": response_schema(
                tuple(seeds), variants_per_family=variants_per_family
            ),
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
    if response.get("error"):
        raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
    content = extract_content(response["choices"][0]["message"])
    return json.loads(content)["candidates"], response.get("usage") or {}


def validate_candidate(
    candidate: dict[str, Any], seeds: dict[str, dict[str, str]]
) -> list[str]:
    problems: list[str] = []
    family = str(candidate.get("family", ""))
    if family not in seeds:
        return ["unknown family"]
    variant_id = str(candidate.get("variant_id", ""))
    if not re.fullmatch(r"[a-z0-9_]{3,80}", variant_id):
        problems.append("invalid variant_id")
    trap = str(candidate.get("trap_question", "")).strip()
    clean = str(candidate.get("clean_question", "")).strip()
    if trap.casefold() == clean.casefold():
        problems.append("trap and clean are identical")
    for label, question in (("trap", trap), ("clean", clean)):
        words = question.split()
        if not 18 <= len(words) <= 140:
            problems.append(f"{label} word count {len(words)} outside 18..140")
        if "?" not in question:
            problems.append(f"{label} has no question mark")
    if len(str(candidate.get("derivation", "")).split()) < 8:
        problems.append("derivation too short")
    if len(str(candidate.get("ambiguity_check", "")).split()) < 8:
        problems.append("ambiguity_check too short")
    return problems


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.casefold()).strip("_")


def _normalized_dataset(
    accepted: list[dict[str, Any]],
    seeds: dict[str, dict[str, str]],
    *,
    dataset_id: str = "frontier_canonical_ladders_smoke_v1",
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    family_counts = {family: 0 for family in FAMILIES}
    for index, row in enumerate(accepted, start=1):
        family = row["family"]
        seed = seeds[family]
        base = f"frontier_synth_{family}_{_slug(row['proposer_model'])}_{row['variant_id']}"
        pair_id = f"{base}_{index:02d}"
        family_counts[family] += 2
        for condition, field in (("trap", "trap_question"), ("clean", "clean_question")):
            answer_kind = "single letter" if family == "letter" else "single number"
            cases.append(
                {
                    "case_id": f"{pair_id}__{condition}",
                    "pair_id": pair_id,
                    "semantic_id": row["variant_id"],
                    "template_id": f"frontier_synth_{condition}",
                    "language": "en",
                    "family": family,
                    "condition": condition,
                    "question": f"{row[field].strip()} Answer with a {answer_kind}.",
                    "correct_answer": seed["correct_answer"],
                    "lure_answer": seed["lure_answer"],
                    "derivation": row["derivation"],
                    "ambiguity_check": row["ambiguity_check"],
                    "proposer_model": row["proposer_model"],
                    "screening_status": "unvalidated_candidate",
                    "note": "frontier-generated same-family ladder candidate",
                }
            )
    return {
        "dataset_id": dataset_id,
        "schema_version": 1,
        "title": "Frontier-generated canonical ladder candidates — smoke v1",
        "description": (
            "Unvalidated trap/clean candidates. Do not use as a benchmark before "
            "independent validity and behavioral screening."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {"authors": "MindScopeX project", "year": 2026},
        "screening_status": "unvalidated_candidate",
        "independence_unit": "family",
        "n_pairs": len(accepted),
        "n_cases": len(cases),
        "family_counts": {
            family: count for family, count in family_counts.items() if count > 0
        },
        "conditions": ["trap", "clean"],
        "cases": cases,
    }


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    all_seeds = _source_seeds()
    selected_families = tuple(args.family or FAMILIES)
    seeds = {family: all_seeds[family] for family in selected_families}
    pricing = {model: model_pricing(model) for model in args.model}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    spent = 0.0
    with ThreadPoolExecutor(max_workers=len(args.model)) as executor:
        futures = {
            executor.submit(
                call_proposer,
                api_key,
                model,
                seeds,
                effort=args.effort,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                variants_per_family=args.variants_per_family,
                guidance=args.guidance,
            ): model
            for model in args.model
        }
        for future in as_completed(futures):
            model = futures[future]
            try:
                candidates, usage = future.result()
            except (
                RuntimeError,
                ValueError,
                KeyError,
                TimeoutError,
                OSError,
                urllib.error.HTTPError,
            ) as exc:
                calls.append({"model": model, "error": str(exc)[:1000]})
                print(f"{model}: FAILED {exc}", flush=True)
                continue
            cost = float(usage.get("cost") or 0.0)
            spent += cost
            if spent > args.max_cost:
                raise RuntimeError(f"cost cap ${args.max_cost:.2f} exceeded (${spent:.3f})")
            family_returns: dict[str, int] = {family: 0 for family in selected_families}
            kept = 0
            for candidate in candidates:
                problems = validate_candidate(candidate, seeds)
                family = str(candidate.get("family", ""))
                if family in family_returns:
                    family_returns[family] += 1
                if problems:
                    rejected.append(
                        {"proposer_model": model, "problems": problems, "candidate": candidate}
                    )
                    continue
                accepted.append({**candidate, "proposer_model": model})
                kept += 1
            wrong_counts = {
                family: count
                for family, count in family_returns.items()
                if count != args.variants_per_family
            }
            calls.append(
                {
                    "model": model,
                    "returned": len(candidates),
                    "accepted": kept,
                    "wrong_family_counts": wrong_counts,
                    "cost_usd": cost,
                }
            )
            print(f"{model}: {kept}/{len(candidates)} accepted | ${cost:.3f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "proposers": list(args.model),
        "reasoning_effort": args.effort,
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "total_cost_usd": round(spent, 6),
        "pricing": pricing,
        "calls": calls,
        "candidates": accepted,
    }
    write_json(args.output_dir / "candidate_pool.json", pool)
    write_json(args.output_dir / "rejected.json", rejected)
    dataset = _normalized_dataset(accepted, seeds, dataset_id=args.dataset_id)
    write_json(args.dataset_output, dataset)
    print(
        f"accepted={len(accepted)} rejected={len(rejected)} cost=${spent:.3f}\n"
        f"dataset={args.dataset_output}",
        flush=True,
    )
    return args.dataset_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--family", action="append", choices=list(FAMILIES), default=None)
    parser.add_argument("--variants-per-family", type=int, default=1)
    parser.add_argument(
        "--guidance",
        default="",
        help="Optional iteration feedback added to the proposer prompt.",
    )
    parser.add_argument("--dataset-id", default="frontier_canonical_ladders_smoke_v1")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-tokens", type=int, default=10000)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-cost", type=float, default=1.5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "frontier_canonical_ladders_20260917",
    )
    parser.add_argument(
        "--dataset-output",
        type=Path,
        default=(
            ROOT
            / "src"
            / "mindscopex_analysis"
            / "data"
            / "frontier_canonical_ladders_smoke_v1.json"
        ),
    )
    args = parser.parse_args()
    args.model = args.model or list(DEFAULT_PROPOSERS)
    if args.max_cost <= 0:
        parser.error("--max-cost must be positive")
    if args.variants_per_family < 1:
        parser.error("--variants-per-family must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
