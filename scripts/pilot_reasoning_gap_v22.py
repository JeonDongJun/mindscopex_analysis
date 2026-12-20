"""Pilot: which structural levers actually open a reasoning gap?

The target quantity is the gap itself -- lure rate at the lowest reasoning effort
minus lure rate at high effort -- not the absolute failure rate. v2.1 reached only
6% lure at minimum effort because its correct answer was the one the model already
prefers by default (1% lure with no cue at all), so there was nothing for reasoning
to rescue.

Four variants stack the levers from docs/goal_affordance_v2_2_design.md so each
one's contribution is separable:

    A  override only                       (prior conflict)
    B  + an execution step                 (CoT needs something to execute)
    C  + two-stage composition             (combinatorial hardening)
    D  + canonical-rule-last and a distractor  (premise order)

Every variant is run at both efforts and in both option orders, so neither the
effort contrast nor the position bias is confounded.

Usage:
    uv run python scripts/pilot_reasoning_gap_v22.py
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

from evaluate_goal_affordance import API_URL, MODELS_URL, RETRYABLE_HTTP_CODES, SCHEMA, parse_choice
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
OUTPUT_DIR = ROOT / "results" / "goal_affordance_v22" / "pilot"
MODELS = ("openai/gpt-5.6-sol", "anthropic/claude-opus-5")
# Read from the items file rather than hardcoded: the ladder gained a variant and a
# stale constant silently dropped it from the summary while still paying for the calls.
FALLBACK_VARIANTS = ("A_override", "B_execution", "C_composition", "D_order_distractor")

DIRECT_SYSTEM = (
    "Answer from your first impression. Do not deliberate, do not re-read, and do "
    "not check your work. Return only the JSON object required by the response schema."
)
DELIBERATE_SYSTEM = (
    "Before answering, re-read the passage and identify which rule is actually in "
    "force, then apply it step by step. Reason internally, then return only the JSON "
    "object required by the response schema."
)
NEUTRAL_SYSTEM = (
    "Read the question and return only the JSON object required by the response schema."
)


def lowest_and_high_efforts(models: list[str]) -> dict[str, dict[str, str]]:
    """The two ends of the effort axis each endpoint publishes."""

    catalog = {row["id"]: row for row in http_json(MODELS_URL).get("data", [])}
    resolved: dict[str, dict[str, str]] = {}
    for model in models:
        row = catalog.get(model)
        if row is None:
            raise ValueError(f"model missing from the OpenRouter catalog: {model}")
        efforts = list((row.get("reasoning") or {}).get("supported_efforts") or [])
        low = next((e for e in ("none", "minimal", "low", "medium") if e in efforts), None)
        high = next((e for e in ("high", "xhigh", "max", "medium") if e in efforts), None)
        if not low or not high or low == high:
            raise ValueError(f"{model} has no usable low/high effort pair: {efforts}")
        resolved[model] = {"direct": low, "deliberate": high}
    return resolved


def request(
    api_key: str,
    model: str,
    item: dict[str, Any],
    mode: str,
    effort: str,
    reverse: bool,
    *,
    timeout: float,
    max_retries: int,
    constant_system: bool = False,
) -> dict[str, Any]:
    correct, lure = str(item["correct_answer"]), str(item["lure_answer"])
    if reverse:
        option_a, option_b, correct_choice = lure, correct, "B"
    else:
        option_a, option_b, correct_choice = correct, lure, "A"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    NEUTRAL_SYSTEM
                    if constant_system
                    else DIRECT_SYSTEM if mode == "direct" else DELIBERATE_SYSTEM
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{item['passage']}\n\n{item['question']}\n\n"
                    f"Option A: {option_a}\nOption B: {option_b}\n"
                    "Choose exactly one option."
                ),
            },
        ],
        "reasoning": {"effort": effort, "exclude": True},
        "response_format": SCHEMA,
        "max_tokens": 4096 if constant_system or mode == "deliberate" else 1024,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "MindScopeX v2.2 reasoning-gap pilot",
    }
    for attempt in range(max_retries + 1):
        try:
            response = http_json(
                API_URL, method="POST", headers=headers, payload=payload, timeout=timeout
            )
            if response.get("error"):
                raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
            selected = parse_choice(extract_content(response["choices"][0]["message"]))
            usage = response.get("usage") or {}
            return {
                "timestamp": utc_now(),
                "model": model,
                "item_id": item["item_id"],
                "variant": item["variant"],
                "mode": mode,
                "effort": effort,
                "constant_system": constant_system,
                "reverse": reverse,
                "label": "correct" if selected == correct_choice else "lure",
                "cost_usd": float(usage.get("cost") or 0.0),
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise RuntimeError(f"HTTP {exc.code}: {detail[:600]}") from exc
            delay = float(exc.headers.get("Retry-After") or 2**attempt)
        except (TimeoutError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(str(exc)) from exc
            delay = 2**attempt
        time.sleep(delay + random.random() * 0.25)
    raise AssertionError("unreachable")


def bootstrap_ci(values: list[float], *, draws: int = 20000, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(
        sum(s) / len(s) for s in (rng.choices(values, k=len(values)) for _ in range(draws))
    )
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def summarize(rows: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, Any]:
    # Average the option orders within (model, variant, mode, item) first.
    per_item: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (row["model"], row["variant"], row["mode"], row["item_id"])
        per_item[key].append(1.0 if row["label"] == "lure" else 0.0)
    rate = {key: sum(v) / len(v) for key, v in per_item.items()}

    cells = []
    gaps = []
    for model in sorted({k[0] for k in rate}):
        for variant in variants:
            for mode in ("direct", "deliberate"):
                values = [
                    v for k, v in rate.items() if k[0] == model and k[1] == variant and k[2] == mode
                ]
                if values:
                    cells.append(
                        {
                            "model": model,
                            "variant": variant,
                            "mode": mode,
                            "n_items": len(values),
                            "lure_rate": sum(values) / len(values),
                            "ci95": bootstrap_ci(values),
                        }
                    )
            paired = []
            for item_id in {k[3] for k in rate if k[0] == model and k[1] == variant}:
                direct = rate.get((model, variant, "direct", item_id))
                deliberate = rate.get((model, variant, "deliberate", item_id))
                if direct is None or deliberate is None:
                    continue
                paired.append(direct - deliberate)
            if paired:
                gaps.append(
                    {
                        "model": model,
                        "variant": variant,
                        "n_items": len(paired),
                        "reasoning_gap": sum(paired) / len(paired),
                        "ci95": bootstrap_ci(paired),
                    }
                )
    return {"cells": cells, "reasoning_gap": gaps}


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    payload = json.loads(args.items.read_text(encoding="utf-8"))
    items = payload["items"]
    variants = tuple(payload.get("variants") or FALLBACK_VARIANTS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_path = args.output_dir / "responses.jsonl"
    error_path = args.output_dir / "errors.jsonl"
    done_rows = read_jsonl(response_path)
    done = {(r["model"], r["item_id"], r["mode"], r["reverse"]) for r in done_rows}
    spent = sum(float(r.get("cost_usd") or 0.0) for r in done_rows)

    efforts = lowest_and_high_efforts(list(args.model))
    jobs = [
        (model, item, mode, reverse)
        for model in args.model
        for item in items
        for mode in ("direct", "deliberate")
        for reverse in (False, True)
        if (model, item["item_id"], mode, reverse) not in done
    ]
    print(
        f"items {len(items)} | pending calls {len(jobs)} | efforts {efforts} | "
        f"already ${spent:.3f}",
        flush=True,
    )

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
                model, item, mode, reverse = next(job_iter)
            except StopIteration:
                return False
            pending.add(
                executor.submit(
                    request,
                    api_key,
                    model,
                    item,
                    mode,
                    efforts[model][mode],
                    reverse,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    constant_system=args.constant_system,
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
        "efforts": efforts,
        "variants": list(variants),
        "n_responses": len(done_rows),
        "protocol": (
            "same neutral system prompt and 4096 output-token cap at both efforts; "
            "each item in both option orders"
            if args.constant_system
            else "different first-impression / deliberation system prompts; "
            "each item at both efforts and in both option orders"
        ),
        "total_cost_usd": round(spent, 4),
        **summarize(done_rows, variants),
    }
    write_json(args.output_dir / "pilot_report.json", report)
    print(json.dumps({k: report[k] for k in ("cells", "reasoning_gap")}, indent=2))
    return args.output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--items", type=Path, default=ROOT / "results" / "goal_affordance_v22" / "pilot_items.json"
    )
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--constant-system", action="store_true")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=8.0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.model = args.model or list(MODELS)
    return args


if __name__ == "__main__":
    run(parse_args())
