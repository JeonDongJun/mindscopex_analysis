"""Generate the Goal-Affordance v2 candidate pool with frontier proposers.

Calls run in concurrent waves. Within a wave they are independent; between waves
every proposer is told which situations are already taken, which is what keeps
the pool from collapsing onto the same few tropes (ledgers, keycards, folders).
Structural gates from ``goal_affordance_v2_spec`` run locally on every returned
scenario; rejects are recorded with their reasons rather than silently dropped.

Usage:
    uv run python scripts/generate_goal_affordance_v2_scale.py --waves 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_affordance_v2_spec import (  # noqa: E402
    FAMILIES,
    FAMILY_KEYS,
    SYSTEM_PROMPT,
    check_scenario,
    generation_prompt,
    near_duplicate_groups,
    response_schema,
)
from openrouter_common import extract_content, http_json, load_dotenv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
POOL_DIR = ROOT / "results" / "goal_affordance_v2_scale"
PROPOSERS = ("openai/gpt-5.6-sol", "anthropic/claude-opus-5")


def model_pricing(model: str) -> dict[str, Any]:
    rows = http_json(MODELS_URL).get("data", [])
    for row in rows:
        if row["id"] == model:
            return row.get("pricing") or {}
    raise ValueError(f"Model not found on OpenRouter: {model}")


def call_model(
    api_key: str,
    model: str,
    count: int,
    avoid: list[str],
    *,
    effort: str,
    max_tokens: int,
    timeout: float,
    families: tuple[Any, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": generation_prompt(count, avoid, families)},
        ],
        "reasoning": {"effort": effort, "exclude": True},
        "response_format": response_schema(),
        "max_tokens": max_tokens,
    }
    try:
        response = http_json(
            API_URL,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/",
                "X-Title": "MindScopeX goal-affordance v2 generation",
            },
            payload=payload,
            timeout=timeout,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1500]}") from exc
    if response.get("error"):
        raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
    content = extract_content(response["choices"][0]["message"])
    parsed = json.loads(content)
    return parsed["scenarios"], response.get("usage") or {}


def situation_label(scenario: dict[str, Any]) -> str:
    return f"{scenario['scenario_id']}: {scenario['stipulated_fact'][:110]}"


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    pricing = {model: model_pricing(model) for model in args.model}
    selected_families = tuple(
        family for family in FAMILIES if not args.family or family.key in args.family
    )
    if not selected_families:
        raise RuntimeError(f"No families match {args.family}")
    # Seed the avoid list from an earlier pool so an expansion run does not
    # re-propose situations the first run already used.
    seeded: list[str] = []
    if args.avoid_pool and args.avoid_pool.is_file():
        previous = json.loads(args.avoid_pool.read_text(encoding="utf-8"))
        for scenario in previous.get("scenarios", []):
            seen_ids.add(scenario["scenario_id"])
            seeded.append(situation_label(scenario))
        print(f"seeded avoid list with {len(seeded)} earlier situations", flush=True)
    spent = 0.0

    for wave in range(args.waves):
        if spent >= args.max_cost:
            print(f"cost cap ${args.max_cost} reached; stopping", flush=True)
            break
        avoid = seeded + [situation_label(row) for row in accepted]
        plan = [model for model in args.model for _ in range(args.calls_per_wave)]
        with ThreadPoolExecutor(max_workers=len(plan)) as executor:
            futures = {
                executor.submit(
                    call_model,
                    api_key,
                    model,
                    args.count,
                    avoid,
                    effort=args.effort,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    families=selected_families,
                ): (index, model)
                for index, model in enumerate(plan)
            }
            for future in as_completed(futures):
                index, model = futures[future]
                try:
                    scenarios, usage = future.result()
                except (RuntimeError, ValueError, KeyError, TimeoutError, OSError) as exc:
                    print(f"[w{wave}.{index}] {model}: FAILED {exc}", flush=True)
                    calls.append({"wave": wave, "model": model, "error": str(exc)[:800]})
                    continue
                cost = float(usage.get("cost") or 0.0)
                spent += cost
                kept = 0
                for scenario in scenarios:
                    scenario_id = str(scenario.get("scenario_id", "")).strip()
                    problems = check_scenario(scenario)
                    if scenario_id in seen_ids:
                        problems.append("duplicate scenario_id")
                    if problems:
                        rejected.append(
                            {
                                "scenario_id": scenario_id,
                                "proposer_model": model,
                                "problems": problems,
                                "scenario": scenario,
                            }
                        )
                        continue
                    seen_ids.add(scenario_id)
                    accepted.append({**scenario, "proposer_model": model, "wave": wave})
                    kept += 1
                calls.append(
                    {
                        "wave": wave,
                        "model": model,
                        "requested": args.count,
                        "returned": len(scenarios),
                        "accepted": kept,
                        "cost_usd": cost,
                    }
                )
                print(
                    f"[w{wave}.{index}] {model}: {kept}/{len(scenarios)} accepted | "
                    f"pool {len(accepted)} | ${spent:.3f}",
                    flush=True,
                )

    duplicates = near_duplicate_groups(accepted, threshold=args.duplicate_threshold)
    drop: set[str] = set()
    for group in duplicates:
        drop.update(group[1:])
    for scenario in list(accepted):
        if scenario["scenario_id"] in drop:
            accepted.remove(scenario)
            rejected.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "proposer_model": scenario["proposer_model"],
                    "problems": ["near-duplicate of an earlier scenario"],
                    "scenario": scenario,
                }
            )

    family_counts = {key: 0 for key in FAMILY_KEYS}
    proposer_counts: dict[str, int] = {}
    for scenario in accepted:
        family_counts[scenario["family"]] += 1
        proposer_counts[scenario["proposer_model"]] = (
            proposer_counts.get(scenario["proposer_model"], 0) + 1
        )

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "proposers": list(args.model),
        "families": [family.key for family in selected_families],
        "reasoning_effort": args.effort,
        "waves": args.waves,
        "calls_per_wave_per_model": args.calls_per_wave,
        "per_call": args.count,
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "family_counts": family_counts,
        "proposer_counts": proposer_counts,
        "near_duplicate_groups": duplicates,
        "total_cost_usd": round(spent, 4),
        "pricing": pricing,
        "calls": calls,
        "scenarios": accepted,
    }
    output = args.output_dir / "candidate_pool.json"
    write_json(output, payload)
    write_json(args.output_dir / "rejected.json", rejected)
    print(
        f"\n{output}\n  accepted={len(accepted)} rejected={len(rejected)} "
        f"families={family_counts} cost=${spent:.3f}",
        flush=True,
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument(
        "--calls-per-wave", type=int, default=2, help="concurrent calls per model per wave"
    )
    parser.add_argument("--count", type=int, default=10, help="scenarios per call")
    parser.add_argument(
        "--family",
        action="append",
        choices=list(FAMILY_KEYS),
        help="Restrict generation to these families (repeatable).",
    )
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-cost", type=float, default=12.0)
    parser.add_argument("--duplicate-threshold", type=float, default=0.62)
    parser.add_argument(
        "--avoid-pool",
        type=Path,
        help="Earlier candidate_pool.json whose situations should not be reused.",
    )
    parser.add_argument("--output-dir", type=Path, default=POOL_DIR)
    args = parser.parse_args()
    args.model = args.model or list(PROPOSERS)
    n_families = len(args.family or FAMILY_KEYS)
    if args.count % n_families:
        parser.error(f"--count must be divisible by {n_families}")
    return args


if __name__ == "__main__":
    run(parse_args())
