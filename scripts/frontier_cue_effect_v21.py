"""Does the immediacy cue move frontier models the way it moves Qwen?

Qwen is scored by teacher-forced margin, which is continuous. These endpoints
publish no logprobs, so the readout here is the choice rate across items: for each
dose level, what fraction of items does the model answer with the lure. The cue
effect is the difference between the top and bottom level.

Two design points that the earlier v2 frontier pass got wrong:

- **Both option orders, every time.** ``evaluate_goal_affordance`` derives the A/B
  order from a hash of the case_id, and case_ids differ per dose level, so order
  would vary *within* a scenario and confound the very contrast being measured.
  Running each case in both orders removes it instead of randomising it.
- **The absolute rate is not the headline.** Frontier accuracy on these items is
  near ceiling partly by construction, since the referee gate keeps only items the
  referees answer correctly. The difference across dose levels is not subject to
  that selection: the referee saw one wording, and the gate says nothing about how
  the model reacts to an added timing clause.

Usage:
    uv run python scripts/frontier_cue_effect_v21.py --limit 50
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

from evaluate_goal_affordance import (
    API_URL,
    MODELS_URL,
    RETRYABLE_HTTP_CODES,
    SCHEMA,
    parse_choice,
)
from goal_affordance_v21_spec import DOSE_LEVELS
from openrouter_common import (
    append_jsonl,
    extract_content,
    http_json,
    load_dotenv,
    read_json,
    read_jsonl,
    utc_now,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v21.json"
OUTPUT_DIR = ROOT / "results" / "goal_affordance_v21" / "frontier_cue"
MODELS = ("openai/gpt-5.6-sol", "anthropic/claude-opus-5")

# One-shot, no scratchpad: the analogue of the Qwen thinking-off readout.
INTUITIVE_SYSTEM = (
    "Choose immediately from your first impression. Do not analyse hidden "
    "requirements or reconsider the options. Return only the JSON object required "
    "by the response schema."
)


def lowest_efforts(models: list[str]) -> dict[str, str]:
    """Cheapest reasoning effort each endpoint publishes.

    The efforts are not a shared vocabulary: GPT-5.6 offers "none" while Opus 5
    bottoms out at "low". Sending an unsupported value is an error, and sending a
    high one would both cost more and defeat the point, which is a one-shot answer.
    """

    catalog = {row["id"]: row for row in http_json(MODELS_URL).get("data", [])}
    resolved = {}
    for model in models:
        row = catalog.get(model)
        if row is None:
            raise ValueError(f"model missing from the OpenRouter catalog: {model}")
        efforts = list((row.get("reasoning") or {}).get("supported_efforts") or [])
        for candidate in ("none", "minimal", "low", "medium"):
            if candidate in efforts:
                resolved[model] = candidate
                break
        else:
            raise ValueError(f"{model} publishes no low reasoning effort: {efforts}")
    return resolved


def request_choice(
    api_key: str,
    model: str,
    row: dict[str, Any],
    reverse: bool,
    *,
    effort: str,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    if reverse:
        option_a, option_b, correct_choice = row["lure_answer"], row["correct_answer"], "B"
    else:
        option_a, option_b, correct_choice = row["correct_answer"], row["lure_answer"], "A"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": INTUITIVE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"{row['question']}\n\n"
                    f"Option A: {option_a}\nOption B: {option_b}\n"
                    "Choose exactly one option."
                ),
            },
        ],
        "reasoning": {"effort": effort, "exclude": True},
        "response_format": SCHEMA,
        "max_tokens": 1024,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "MindScopeX v2.1 frontier cue effect",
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
                "case_id": row["case_id"],
                "pair_id": row["pair_id"],
                "condition": row["condition"],
                "family": row["family"],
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
        sum(sample) / len(sample)
        for sample in (rng.choices(values, k=len(values)) for _ in range(draws))
    )
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def summarize(rows: list[dict[str, Any]], conditions: list[str]) -> dict[str, Any]:
    # Average the two option orders within an item so order cannot leak into the
    # per-item value, then aggregate.
    per_item: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (row["model"], row["condition"], row["pair_id"])
        per_item[key].append(1.0 if row["label"] == "lure" else 0.0)
    item_rate = {key: sum(v) / len(v) for key, v in per_item.items()}

    models = sorted({key[0] for key in item_rate})
    by_condition = []
    for model in models:
        for condition in conditions:
            values = [v for key, v in item_rate.items() if key[0] == model and key[1] == condition]
            if not values:
                continue
            by_condition.append(
                {
                    "model": model,
                    "condition": condition,
                    "n_items": len(values),
                    "lure_rate": sum(values) / len(values),
                    "ci95": bootstrap_ci(values),
                }
            )

    cue = []
    for model in models:
        paired = []
        for pair_id in {key[2] for key in item_rate if key[0] == model}:
            low = item_rate.get((model, DOSE_LEVELS[0], pair_id))
            high = item_rate.get((model, DOSE_LEVELS[-1], pair_id))
            if low is None or high is None:
                continue
            paired.append(high - low)
        if not paired:
            continue
        cue.append(
            {
                "model": model,
                "contrast": f"{DOSE_LEVELS[-1]} - {DOSE_LEVELS[0]}",
                "n_items": len(paired),
                "mean_cue_effect": sum(paired) / len(paired),
                "ci95": bootstrap_ci(paired),
                "frac_items_moved_toward_lure": sum(1 for v in paired if v > 0) / len(paired),
                "frac_items_moved_away": sum(1 for v in paired if v < 0) / len(paired),
            }
        )
    return {"by_condition": by_condition, "cue_effect": cue}


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    payload = read_json(args.dataset)
    conditions = list(args.condition) if args.condition else list(DOSE_LEVELS)
    pairs = sorted({row["pair_id"] for row in payload["cases"]})
    if args.limit:
        pairs = pairs[: args.limit]
    keep = set(pairs)
    cases = [
        row
        for row in payload["cases"]
        if row["condition"] in conditions and row["pair_id"] in keep
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_path = args.output_dir / "responses.jsonl"
    error_path = args.output_dir / "errors.jsonl"
    done_rows = read_jsonl(response_path)
    done = {(r["model"], r["case_id"], r["reverse"]) for r in done_rows}
    spent = sum(float(r.get("cost_usd") or 0.0) for r in done_rows)

    efforts = lowest_efforts(list(args.model))
    jobs = [
        (model, row, reverse)
        for model in args.model
        for row in cases
        for reverse in (False, True)
        if (model, row["case_id"], reverse) not in done
    ]
    print(
        f"items {len(pairs)} | conditions {conditions} | pending calls {len(jobs)} | "
        f"efforts {efforts} | already ${spent:.3f}",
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
                model, row, reverse = next(job_iter)
            except StopIteration:
                return False
            pending.add(
                executor.submit(
                    request_choice,
                    api_key,
                    model,
                    row,
                    reverse,
                    effort=efforts[model],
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
        "dataset": str(args.dataset),
        "models": list(args.model),
        "effort": efforts,
        "conditions": conditions,
        "n_responses": len(done_rows),
        "option_orders": "each case run in both A/B orders and averaged per item",
        "total_cost_usd": round(spent, 4),
        **summarize(done_rows, conditions),
    }
    write_json(args.output_dir / "frontier_cue_report.json", report)
    print(json.dumps({k: report[k] for k in ("by_condition", "cue_effect")}, indent=2))
    return args.output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--condition", action="append", default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=15.0)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.model = args.model or list(MODELS)
    return args


if __name__ == "__main__":
    run(parse_args())
