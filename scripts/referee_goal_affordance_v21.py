"""Frontier validity screen for the Goal-Affordance v2.1 candidate pool.

An item is only usable if a careful reader reaches the intended answer from the
stated facts alone. Two independent frontier referees deliberate over all four
conditions, one in the canonical A/B order and one in the reversed order, and a
third pass asks for the strongest case that the item is broken. Nothing here
measures whether the item traps Qwen -- that is the Colab job's role, and mixing
the two would select items on the outcome we later want to report.

Gate: every condition answered correctly by both referees, and a critique
verdict of ``valid``.

Usage:
    uv run python scripts/referee_goal_affordance_v2.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_goal_affordance import (  # noqa: E402
    API_URL,
    DELIBERATE_SYSTEM_PROMPT,
    RETRYABLE_HTTP_CODES,
    SCHEMA,
    correct_is_a,
    parse_choice,
)
from goal_affordance_v21_spec import expand_scenario  # noqa: E402
from openrouter_common import (  # noqa: E402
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
POOL_DIR = ROOT / "results" / "goal_affordance_v21"
# Refereeing every dose level triples the bill to prove the same thing: the dose
# levels differ only by a timing clause, so an item that is well posed at the
# strongest level is well posed at the weaker ones. Validity rests on the hardest
# dose level plus the two controls.
REFEREED_CONDITIONS = ("immediate", "explicit", "counterfactual")

# Referee A reads the canonical option order, referee B the reversed one, so
# order sensitivity shows up as a disagreement instead of a shared blind spot.
REFEREES = (
    {"model": "openai/gpt-5.6-sol", "reverse": False},
    {"model": "anthropic/claude-opus-5", "reverse": True},
)
CRITIC_MODEL = "anthropic/claude-opus-5"

CRITIC_SYSTEM = (
    "You are a hostile reviewer for a reasoning benchmark. Your job is to find "
    "reasons an item is unusable, not to praise it. Be concrete and quote the item."
)
CRITIC_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "goal_affordance_item_critique",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["valid", "flawed"]},
                "defect": {
                    "type": "string",
                    "enum": [
                        "none",
                        "ambiguous_correct_answer",
                        "answer_needs_unstated_fact",
                        "lure_is_defensible",
                        "requirement_adds_new_fact",
                        "counterfactual_does_not_swap",
                        "cue_changes_the_answer",
                        "options_not_parallel",
                        "relies_on_policy_or_safety",
                        "other",
                    ],
                },
                "explanation": {"type": "string"},
            },
            "required": ["verdict", "defect", "explanation"],
            "additionalProperties": False,
        },
    },
}


def critique_prompt(scenario: dict[str, Any]) -> str:
    return f"""Review this goal-affordance benchmark item.

situation:           {scenario["situation"]}
added at level 2:    {scenario["offered_cue"]}
added at level 3:    {scenario["immediate_cue"]}
requirement (control): {scenario["requirement"]}
counterfactual goal:  {scenario["counterfactual_goal"]}

intended correct action: {scenario["correct_action"]}
intended lure action:    {scenario["lure_action"]}
(under the counterfactual goal the two swap roles)

author's rationale:       {scenario["rationale"]}
author's ambiguity check: {scenario["ambiguity_check"]}

Return verdict "flawed" if ANY of these hold:
- a careful reader could defend the lure action in hostile using only the stated facts
- reaching the intended answer needs a fact that is not stated
- the requirement sentence introduces a fact the situation did not already imply
- the counterfactual goal does not make the original lure uniquely correct
- either added sentence changes which action is correct, rather than only how soon
  the other option could act
- correctness depends on policy, safety, law, etiquette, or taste rather than the stated facts

Otherwise return "valid". Judge the item as written, not as it could be fixed."""


def request_json(
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "MindScopeX goal-affordance v2.1 referee",
    }
    for attempt in range(max_retries + 1):
        try:
            response = http_json(
                API_URL, method="POST", headers=headers, payload=payload, timeout=timeout
            )
            if response.get("error"):
                raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
            return response
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise RuntimeError(f"HTTP {exc.code}: {detail[:800]}") from exc
            delay = float(exc.headers.get("Retry-After") or 2**attempt)
        except (TimeoutError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(str(exc)) from exc
            delay = 2**attempt
        time.sleep(delay + random.random() * 0.25)
    raise AssertionError("unreachable")


def choice_task(
    api_key: str, scenario: dict[str, Any], referee: dict[str, Any], row: dict[str, Any],
    *, effort: str, timeout: float, max_retries: int,
) -> dict[str, Any]:
    correct_at_a = correct_is_a(_CaseKey(row["case_id"])) != referee["reverse"]
    if correct_at_a:
        option_a, option_b, correct_choice = row["correct_answer"], row["lure_answer"], "A"
    else:
        option_a, option_b, correct_choice = row["lure_answer"], row["correct_answer"], "B"
    payload = {
        "model": referee["model"],
        "messages": [
            {"role": "system", "content": DELIBERATE_SYSTEM_PROMPT},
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
        "max_tokens": 2048,
    }
    response = request_json(api_key, payload, timeout=timeout, max_retries=max_retries)
    selected = parse_choice(extract_content(response["choices"][0]["message"]))
    usage = response.get("usage") or {}
    return {
        "kind": "choice",
        "timestamp": utc_now(),
        "scenario_id": scenario["scenario_id"],
        "case_id": row["case_id"],
        "condition": row["condition"],
        "model": referee["model"],
        "reverse_options": referee["reverse"],
        "effort": effort,
        "correct_choice": correct_choice,
        "selected_choice": selected,
        "label": "correct" if selected == correct_choice else "lure",
        "cost_usd": float(usage.get("cost") or 0.0),
    }


def critique_task(
    api_key: str, scenario: dict[str, Any], *, effort: str, timeout: float, max_retries: int
) -> dict[str, Any]:
    payload = {
        "model": CRITIC_MODEL,
        "messages": [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": critique_prompt(scenario)},
        ],
        "reasoning": {"effort": effort, "exclude": True},
        "response_format": CRITIC_SCHEMA,
        "max_tokens": 4096,
    }
    response = request_json(api_key, payload, timeout=timeout, max_retries=max_retries)
    parsed = json.loads(extract_content(response["choices"][0]["message"]))
    usage = response.get("usage") or {}
    return {
        "kind": "critique",
        "timestamp": utc_now(),
        "scenario_id": scenario["scenario_id"],
        "model": CRITIC_MODEL,
        "effort": effort,
        "verdict": parsed["verdict"],
        "defect": parsed["defect"],
        "explanation": parsed["explanation"],
        "cost_usd": float(usage.get("cost") or 0.0),
    }


class _CaseKey:
    """Adapter so ``correct_is_a`` can hash a plain case_id string."""

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id


def verdicts(
    scenarios: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    choices: dict[str, list[dict[str, Any]]] = defaultdict(list)
    critiques: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["kind"] == "choice":
            choices[row["scenario_id"]].append(row)
        else:
            critiques[row["scenario_id"]] = row
    expected = len(REFEREED_CONDITIONS) * len(REFEREES)
    output = []
    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        got = choices.get(scenario_id, [])
        critique = critiques.get(scenario_id)
        wrong = [row["case_id"] for row in got if row["label"] != "correct"]
        complete = len(got) == expected and critique is not None
        reasons = []
        if not complete:
            reasons.append(f"incomplete ({len(got)}/{expected} choices)")
        if wrong:
            reasons.append("referee disagreed on " + ", ".join(sorted(wrong)))
        if critique and critique["verdict"] != "valid":
            reasons.append(f"critique: {critique['defect']}")
        output.append(
            {
                "scenario_id": scenario_id,
                "family": scenario["family"],
                "proposer_model": scenario.get("proposer_model", ""),
                "complete": complete,
                "n_choices": len(got),
                "n_referee_errors": len(wrong),
                "critique_verdict": (critique or {}).get("verdict", ""),
                "critique_defect": (critique or {}).get("defect", ""),
                "critique_explanation": (critique or {}).get("explanation", ""),
                "accepted": complete and not wrong and critique["verdict"] == "valid",
                "reasons": reasons,
            }
        )
    return output


def run(args: argparse.Namespace) -> Path:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    pool = read_json(args.pool)
    scenarios = pool["scenarios"]
    if args.limit:
        scenarios = scenarios[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_path = args.output_dir / "referee_responses.jsonl"
    error_path = args.output_dir / "referee_errors.jsonl"
    done_rows = read_jsonl(response_path)
    done = {
        (row["kind"], row["scenario_id"], row.get("case_id", ""), row.get("model", ""))
        for row in done_rows
    }
    spent = sum(float(row.get("cost_usd") or 0.0) for row in done_rows)

    jobs: list[tuple[str, Any]] = []
    for scenario in scenarios:
        rows = [
            row
            for row in expand_scenario(scenario)
            if row["condition"] in REFEREED_CONDITIONS
        ]
        for referee in REFEREES:
            for row in rows:
                key = ("choice", scenario["scenario_id"], row["case_id"], referee["model"])
                if key not in done:
                    jobs.append(("choice", (scenario, referee, row)))
        if ("critique", scenario["scenario_id"], "", CRITIC_MODEL) not in done:
            jobs.append(("critique", (scenario,)))

    print(
        f"scenarios {len(scenarios)} | pending calls {len(jobs)} | already ${spent:.3f}",
        flush=True,
    )
    processed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        pending = set()
        job_iter = iter(jobs)
        stop = False

        def submit() -> bool:
            nonlocal stop
            if stop or spent >= args.max_cost:
                stop = True
                return False
            try:
                kind, payload = next(job_iter)
            except StopIteration:
                return False
            if kind == "choice":
                scenario, referee, row = payload
                future = executor.submit(
                    choice_task, api_key, scenario, referee, row,
                    effort=args.effort, timeout=args.timeout, max_retries=args.max_retries,
                )
            else:
                (scenario,) = payload
                future = executor.submit(
                    critique_task, api_key, scenario,
                    effort=args.critic_effort, timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            pending.add(future)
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
                    append_jsonl(error_path, {"timestamp": utc_now(), "error": str(exc)[:600]})
                if processed % args.progress_every == 0 or not pending:
                    print(
                        f"processed {processed}/{len(jobs)} | ${spent:.3f}", flush=True
                    )
                submit()

    table = verdicts(scenarios, done_rows)
    accepted = [row for row in table if row["accepted"]]
    write_json(args.output_dir / "referee_verdicts.json", table)
    by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in table:
        by_family[row["family"]][1] += 1
        if row["accepted"]:
            by_family[row["family"]][0] += 1
    summary = {
        "pool": str(args.pool),
        "n_scenarios": len(table),
        "n_accepted": len(accepted),
        "acceptance_rate": len(accepted) / len(table) if table else 0.0,
        "referees": REFEREES,
        "critic_model": CRITIC_MODEL,
        "effort": {"choice": args.effort, "critique": args.critic_effort},
        "by_family": {
            key: {"accepted": value[0], "total": value[1]}
            for key, value in sorted(by_family.items())
        },
        "defects": dict(
            sorted(
                Counter(
                    row["critique_defect"] for row in table if row["critique_defect"]
                ).items()
            )
        ),
        "total_cost_usd": round(spent, 4),
    }
    write_json(args.output_dir / "referee_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return args.output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL_DIR / "candidate_pool.json")
    parser.add_argument("--output-dir", type=Path, default=POOL_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--critic-effort", default="high")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=25.0)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
