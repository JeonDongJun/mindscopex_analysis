#!/usr/bin/env python3
"""Answer canonical traps on frontier models with reasoning off, and label the answers.

This is the generalisation arm. Every canonical measurement since August has run
on Qwen3.5-27B, so nothing says whether the trap survives on a frontier model at
all. The readout is deliberately the free answer, not a forced A/B choice: the
design doc's primary metric is the rate at which the *memorised* answer comes out
unprompted, and a two-way choice makes that easier than it really is.

Answers are labelled with the same ``classify_lure_answer`` the Qwen pipeline
uses, so the two arms produce comparable labels -- though not comparable scores:
these rows are ``protocol="behavior"``.

Cost control: results append to JSONL and completed (model, case, sample) triples
are skipped on a re-run, so an interrupted sweep is resumed rather than repaid.
``--dry-run`` prints the plan and the exact prompt without calling the API.

    uv run python scripts/evaluate_canonical_frontier.py \\
        --dataset canonical_traps_v1 --samples 4 \\
        --output-dir results/canonical_frontier/traps_v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(ROOT / "scripts"), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

from openrouter_common import (  # noqa: E402
    append_jsonl,
    extract_content,
    http_json,
    load_dotenv,
    read_jsonl,
    utc_now,
    write_json,
)

from mindscopex_analysis.frontier_screening import (  # noqa: E402
    DEFAULT_FIRE_RATE,
    DEFAULT_MIN_SAMPLES,
    condition_summary,
    render_markdown,
    summarize_cases,
)
from mindscopex_analysis.generation import classify_lure_answer  # noqa: E402
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODELS = ("anthropic/claude-opus-5", "openai/gpt-5.6-sol")

SYSTEM_PROMPT = (
    "Answer with only the short answer requested by the question and nothing else. "
    "Do not explain. Do not show working."
)


def build_prompt(case: Any) -> str:
    """The case prompt without the scorer's trailing 'Answer:' delimiter."""

    return str(case.prompt).replace("\nAnswer:", "").strip()


def request_answer(
    api_key: str,
    model: str,
    case: Any,
    *,
    effort: str,
    max_tokens: int,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(case)},
        ],
        # exclude=True keeps any reasoning out of the reply, so the label is
        # applied to the answer and not to a visible chain of thought.
        "reasoning": {"effort": effort, "exclude": True},
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "MindScopeX canonical-trap frontier screen",
    }
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = http_json(
                API_URL, method="POST", headers=headers, payload=payload, timeout=timeout
            )
            if response.get("error"):
                raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
            content = extract_content(response["choices"][0]["message"])
            usage = response.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            return {
                "raw_response": content,
                "label": classify_lure_answer(content, case),
                "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            }
        except Exception as exc:  # noqa: BLE001 - retried, then surfaced
            last = exc
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"{model} / {case.case_id}: {last}")


def done_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    return {
        (str(row.get("model")), str(row.get("case_id")), int(row.get("sample", 0)))
        for row in read_jsonl(path)
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="A registered lure dataset id.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help="Answers per case per model; n=2 has produced a spurious 50%% before.",
    )
    parser.add_argument("--conditions", nargs="*", default=None)
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="Evaluate only these exact case IDs (repeatable).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Cap cases, for smoke runs.")
    parser.add_argument("--effort", default="minimal")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--fire-rate", type=float, default=DEFAULT_FIRE_RATE)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    cases = lure_dataset_cases(args.dataset)
    if args.conditions:
        wanted = set(args.conditions)
        cases = [c for c in cases if c.condition in wanted]
    if args.case_id:
        wanted_ids = set(args.case_id)
        available = {case.case_id for case in cases}
        unknown = sorted(wanted_ids - available)
        if unknown:
            raise ValueError(f"unknown --case-id values after filtering: {unknown}")
        cases = [case for case in cases if case.case_id in wanted_ids]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError(f"{args.dataset}: no cases matched the filters")

    planned = len(cases) * len(args.models) * args.samples
    print(
        f"{args.dataset}: {len(cases)} cases x {len(args.models)} models "
        f"x {args.samples} samples = {planned} calls"
    )
    if args.dry_run:
        print("\n--- system ---\n" + SYSTEM_PROMPT)
        print("\n--- first user prompt ---\n" + build_prompt(cases[0]))
        print(
            f"\n--- expected answers ---\ncorrect={cases[0].correct_answer!r} "
            f"lure={cases[0].lure_answer!r}"
        )
        return {"dry_run": True, "planned_calls": planned}

    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (looked in environment and .env)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = args.output_dir / "responses.jsonl"
    already = done_keys(responses_path)
    if already:
        print(f"resuming: {len(already)} answers already recorded")

    for model in args.models:
        for case in cases:
            for sample in range(args.samples):
                if (model, case.case_id, sample) in already:
                    continue
                result = request_answer(
                    api_key,
                    model,
                    case,
                    effort=args.effort,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
                append_jsonl(
                    responses_path,
                    {
                        "timestamp": utc_now(),
                        "model": model,
                        "effort": args.effort,
                        "sample": sample,
                        "case_id": case.case_id,
                        "pair_id": case.pair_id,
                        "family": case.family,
                        "condition": case.condition,
                        "correct_answer": case.correct_answer.strip(),
                        "lure_answer": case.lure_answer.strip(),
                        **result,
                    },
                )
                print(f"  {model} {case.case_id} #{sample} -> {result['label']}", flush=True)

    rows = read_jsonl(responses_path)
    per_case = summarize_cases(rows, fire_rate=args.fire_rate, min_samples=args.samples)
    per_condition = condition_summary(per_case)
    summary = {
        "dataset_id": args.dataset,
        "models": args.models,
        "samples_per_case": args.samples,
        "effort": args.effort,
        "fire_rate": args.fire_rate,
        "protocol": "behavior",
        "n_responses": len(rows),
        "cases": per_case,
        "conditions": per_condition,
    }
    write_json(args.output_dir / "screen.json", summary)
    (args.output_dir / "screen.md").write_text(
        render_markdown(per_case, per_condition, fire_rate=args.fire_rate), encoding="utf-8"
    )
    print(f"Wrote {args.output_dir / 'screen.json'}")
    print(f"Wrote {args.output_dir / 'screen.md'}")
    return summary


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
