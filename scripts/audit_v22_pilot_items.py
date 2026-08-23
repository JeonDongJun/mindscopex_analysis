"""Is a failed pilot item an intuition trap, or just ambiguous?

The two look identical in a choice rate. A trap is wrong at low effort and right
at high effort; an ambiguous item is wrong at both, which is what variant C looked
like on Opus 5 (25% lure at both efforts, gap +0%). Expanding a variant is only
worth the spend if its failures are the first kind.

Two independent checks per item, both at maximum effort:

- **solve**: answer it free-form, with no options shown, and show the derivation.
  Options can cue an answer; free-form cannot. A model that derives the intended
  answer unprompted has demonstrated the item is solvable.
- **critique**: given the passage, the question, the intended answer and our
  derivation, say whether the derivation holds and whether the other value is
  defensible from the stated text.

Usage:
    uv run python scripts/audit_v22_pilot_items.py --variant C_composition
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_goal_affordance import API_URL, RETRYABLE_HTTP_CODES
from openrouter_common import (
    append_jsonl,
    extract_content,
    http_json,
    load_dotenv,
    read_jsonl,
    utc_now,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "results" / "goal_affordance_v22" / "pilot_items.json"
OUTPUT_DIR = ROOT / "results" / "goal_affordance_v22" / "audit"
MODELS = ("openai/gpt-5.6-sol", "anthropic/claude-opus-5")

SOLVE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "v22_solve",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "reasoning_summary": {"type": "string"},
            },
            "required": ["answer", "reasoning_summary"],
            "additionalProperties": False,
        },
    },
}

CRITIQUE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "v22_critique",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "intended_answer_is_correct": {"type": "boolean"},
                "other_value_is_defensible": {"type": "boolean"},
                "verdict": {
                    "type": "string",
                    "enum": ["clean", "ambiguous", "intended_answer_wrong", "underspecified"],
                },
                "explanation": {"type": "string"},
            },
            "required": [
                "intended_answer_is_correct",
                "other_value_is_defensible",
                "verdict",
                "explanation",
            ],
            "additionalProperties": False,
        },
    },
}


def critique_prompt(item: dict[str, Any]) -> str:
    return f"""Review this benchmark item for ambiguity.

passage:  {item["passage"]}
question: {item["question"]}

intended answer: {item["correct_answer"]}
the other value:  {item["lure_answer"]}
our derivation:   {item["derivation"]}

Answer three things.
1. Is the intended answer correct given only what the passage states?
2. Could a careful reader defend the other value from the same text -- because the
   passage leaves something unspecified, or because the scope of the override is not
   pinned down?
3. Verdict: "clean" if the intended answer is uniquely right; "ambiguous" if both are
   defensible; "intended_answer_wrong" if our derivation is mistaken; "underspecified"
   if the passage omits something needed to answer at all.

Judge the text as written. Do not repair it."""


def call(
    api_key: str,
    model: str,
    item: dict[str, Any],
    kind: str,
    *,
    sample: int = 0,
    effort: str,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    if kind == "solve":
        system = (
            "Work the problem carefully and completely before answering. Give the "
            "answer exactly as the question asks for it."
        )
        user = f"{item['passage']}\n\n{item['question']}"
        schema = SOLVE_SCHEMA
    else:
        system = (
            "You are a hostile reviewer of benchmark items. You look for reasons an "
            "item is unusable, and you quote the text rather than paraphrasing it."
        )
        user = critique_prompt(item)
        schema = CRITIQUE_SCHEMA

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "reasoning": {"effort": effort, "exclude": True},
        "response_format": schema,
        "max_tokens": 6000,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "MindScopeX v2.2 pilot audit",
    }
    for attempt in range(max_retries + 1):
        try:
            response = http_json(
                API_URL, method="POST", headers=headers, payload=payload, timeout=timeout
            )
            if response.get("error"):
                raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
            parsed = json.loads(extract_content(response["choices"][0]["message"]))
            usage = response.get("usage") or {}
            row = {
                "timestamp": utc_now(),
                "kind": kind,
                "sample": sample,
                "model": model,
                "item_id": item["item_id"],
                "variant": item["variant"],
                "cost_usd": float(usage.get("cost") or 0.0),
                **parsed,
            }
            if kind == "solve":
                given = str(parsed["answer"]).strip().lower()
                row["matches_intended"] = given == str(item["correct_answer"]).strip().lower()
                row["matches_lure"] = given == str(item["lure_answer"]).strip().lower()
            return row
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise RuntimeError(f"HTTP {exc.code}: {detail[:600]}") from exc
            delay = float(exc.headers.get("Retry-After") or 2**attempt)
        except (TimeoutError, urllib.error.URLError, RuntimeError, ValueError, KeyError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(str(exc)) from exc
            delay = 2**attempt
        time.sleep(delay + random.random() * 0.25)
    raise AssertionError("unreachable")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    solve: dict[str, list[dict[str, Any]]] = defaultdict(list)
    critique: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        (solve if row["kind"] == "solve" else critique)[row["variant"]].append(row)

    out = []
    for variant in sorted(set(solve) | set(critique)):
        s = solve.get(variant, [])
        c = critique.get(variant, [])
        verdicts: dict[str, int] = defaultdict(int)
        for row in c:
            verdicts[row["verdict"]] += 1
        out.append(
            {
                "variant": variant,
                "solve_n": len(s),
                "free_form_matches_intended": (
                    sum(1 for r in s if r["matches_intended"]) / len(s) if s else 0.0
                ),
                "free_form_matches_lure": (
                    sum(1 for r in s if r["matches_lure"]) / len(s) if s else 0.0
                ),
                "free_form_matches_neither": (
                    sum(
                        1
                        for r in s
                        if not r["matches_intended"] and not r["matches_lure"]
                    )
                    / len(s)
                    if s
                    else 0.0
                ),
                "critique_n": len(c),
                "verdicts": dict(sorted(verdicts.items())),
                "frac_clean": (
                    sum(1 for r in c if r["verdict"] == "clean") / len(c) if c else 0.0
                ),
                "frac_other_defensible": (
                    sum(1 for r in c if r["other_value_is_defensible"]) / len(c) if c else 0.0
                ),
            }
        )
    return {"by_variant": out}


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    items = json.loads(args.items.read_text(encoding="utf-8"))["items"]
    if args.variant:
        items = [i for i in items if i["variant"] in set(args.variant)]
    if not items:
        raise RuntimeError("no items selected")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_path = args.output_dir / "audit_responses.jsonl"
    error_path = args.output_dir / "audit_errors.jsonl"
    done_rows = read_jsonl(response_path)
    done = {(r["kind"], r["model"], r["item_id"], r.get("sample", 0)) for r in done_rows}
    spent = sum(float(r.get("cost_usd") or 0.0) for r in done_rows)

    kinds = tuple(args.kind) if args.kind else ("solve", "critique")
    jobs = [
        (model, item, kind, sample)
        for model in args.model
        for item in items
        for kind in kinds
        # Repeated sampling applies to solve only; a critique is one judgment.
        for sample in range(args.samples if kind == "solve" else 1)
        if (kind, model, item["item_id"], sample) not in done
    ]
    print(f"items {len(items)} | pending calls {len(jobs)} | already ${spent:.3f}", flush=True)

    processed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        pending: set[Any] = set()
        job_iter = iter(jobs)
        stop = False

        def submit() -> bool:
            nonlocal stop
            if stop or spent >= args.max_cost:
                stop = True
                return False
            try:
                model, item, kind, sample = next(job_iter)
            except StopIteration:
                return False
            pending.add(
                executor.submit(
                    call,
                    api_key,
                    model,
                    item,
                    kind,
                    sample=sample,
                    effort=args.effort,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            )
            return True

        for _ in range(args.concurrency):
            if not submit():
                break
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                processed += 1
                try:
                    row = future.result()
                    spent += row["cost_usd"]
                    append_jsonl(response_path, row)
                    done_rows.append(row)
                except Exception as exc:  # noqa: BLE001 - keep per-call failures
                    append_jsonl(error_path, {"timestamp": utc_now(), "error": str(exc)[:500]})
                if processed % args.progress_every == 0 or not pending:
                    print(f"processed {processed}/{len(jobs)} | ${spent:.3f}", flush=True)
                submit()

    report = {
        "items": str(args.items),
        "models": list(args.model),
        "effort": args.effort,
        "n_responses": len(done_rows),
        "total_cost_usd": round(spent, 4),
        **summarize(done_rows),
        "ambiguous_items": sorted(
            {
                row["item_id"]
                for row in done_rows
                if row["kind"] == "critique" and row["verdict"] != "clean"
            }
        ),
    }
    write_json(args.output_dir / "audit_report.json", report)
    print(json.dumps(report["by_variant"], indent=2))
    return args.output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=ITEMS)
    parser.add_argument("--variant", action="append", default=None)
    parser.add_argument(
        "--kind",
        action="append",
        choices=["solve", "critique"],
        help="Restrict to one check. Critique is pointless when ground truth is computed.",
    )
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--effort", default="high")
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Independent solve samples per item and model (critique always runs once).",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=6.0)
    parser.add_argument("--progress-every", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.model = args.model or list(MODELS)
    return args


if __name__ == "__main__":
    run(parse_args())
