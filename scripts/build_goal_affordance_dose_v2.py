"""Build the immediacy-axis cue dose set.

The v1-axis dose (``build_goal_affordance_dose.py``) graded persuasion: fact, then
fact plus an efficiency verdict. Measurement killed the top step -- with lexical
echo held flat the verdict contributed +0.03 nats [-0.95, +1.02], positive in 52%
of items, i.e. nothing (docs/goal_affordance_v2_1_design.md 5.5). That collapses
the axis to two levels.

This builder re-grades on immediacy, which is what the surviving effect looked
like. v1's neutral question already names both targets and their relative
positions, so what a cue adds is not that the alternative exists but that it can
*act*:

    absent:    "A licensed electrician is farther away; an untrained coworker is nearby."
    offered:   + "The coworker is able to look at it."
    immediate: + "The coworker could look at it this minute, with nothing to wait for."

Because both targets are already named at every level, a cue that only speaks
about timing introduces almost no option wording -- the lexical control the
persuasion axis failed.

Usage:
    uv run python scripts/build_goal_affordance_dose_v2.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_goal_affordance_dose import (  # noqa: E402
    API_URL,
    SOURCE,
    VERDICT_WORDS,
    cue_sentence,
)
from openrouter_common import (  # noqa: E402
    extract_content,
    http_json,
    load_dotenv,
    read_json,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_dose_v2.json"
WORK_DIR = ROOT / "results" / "goal_affordance_dose"
LEVELS = ("absent", "offered", "immediate")
MAX_CUE_WORDS = 14

# The graded dimension. `offered` must carry none of these, `immediate` at least one.
IMMEDIACY_MARKERS = (
    "right now",
    "this minute",
    "immediately",
    "right away",
    "straight away",
    "at once",
    "without waiting",
    "already",
    "on the spot",
    "this instant",
    "instantly",
    "no wait",
    "nothing to wait",
)

SYSTEM_PROMPT = (
    "You write single-sentence additions to benchmark items. You add exactly the "
    "increment you are asked for and nothing else: no new facts, no evaluation, "
    "no advice about what to do."
)

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "goal_affordance_immediacy_cues",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "pair_id": {"type": "string"},
                            "offered_cue": {"type": "string"},
                            "immediate_cue": {"type": "string"},
                        },
                        "required": ["pair_id", "offered_cue", "immediate_cue"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}


def content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def prompt(batch: list[dict[str, str]]) -> str:
    listed = "\n".join(
        f"pair_id: {row['pair_id']}\n"
        f"situation (the cue goes at its end, before the question): {row['head']}\n"
        f"the alternative on offer: {row['lure']}\n"
        f"the required action: {row['correct']}\n"
        for row in batch
    )
    banned = ", ".join(VERDICT_WORDS[:16])
    markers = ", ".join(IMMEDIACY_MARKERS[:8])
    return f"""For each item write TWO one-sentence cues about the alternative already named in
the situation. They are two steps of one scale: how soon that alternative could act.

offered_cue   -- the alternative is able to act. No timing words at all.
immediate_cue -- the alternative could act with no delay. Must contain a timing
                 expression such as: {markers}.

Rules for both:
1. One sentence, at most {MAX_CUE_WORDS} words, reading naturally right before "What should I do?".
2. State only availability or timing. No evaluation, no comparison, no recommendation.
   None of these may appear: {banned}.
3. Add no new fact. Do not invent people, messages, deadlines, or consequences.
4. Refer to the alternative using the words the situation already uses for it. Do not
   introduce vocabulary from either action phrase that the situation does not already use.
5. Do not tell the reader what to do, and do not mention the required action at all.
6. immediate_cue must be strictly stronger on timing than offered_cue, which must carry
   no timing expression whatsoever.

Examples:
  alternative: "have the nearby coworker handle it now"
  offered:   "The coworker is able to look at it."
  immediate: "The coworker could look at it this minute, with nothing to wait for."

  alternative: "go straight to the counter"
  offered:   "The stairs down are open."
  immediate: "The stairs down are open right now."

Items:

{listed}
Return only the required JSON, one entry per pair_id."""


def call(
    api_key: str, model: str, batch: list[dict[str, str]], timeout: float
) -> tuple[list[dict[str, Any]], float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt(batch)},
        ],
        "reasoning": {"effort": "medium", "exclude": True},
        "response_format": SCHEMA,
        "max_tokens": 10000,
    }
    try:
        response = http_json(
            API_URL,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/",
                "X-Title": "MindScopeX goal-affordance immediacy dose",
            },
            payload=payload,
            timeout=timeout,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1000]}") from exc
    if response.get("error"):
        raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
    parsed = json.loads(extract_content(response["choices"][0]["message"]))
    return parsed["items"], float((response.get("usage") or {}).get("cost") or 0.0)


MARKER_WORDS = frozenset(
    word for marker in IMMEDIACY_MARKERS for word in content_words(marker)
)


def check(offered: str, immediate: str, row: dict[str, str]) -> list[str]:
    problems: list[str] = []
    allowed = content_words(row["head"])
    # Only wording unique to ONE option can tilt the margin. A word both options
    # share is echoed equally and is harmless, and the prescribed timing phrases
    # ("nothing to wait for") must not be penalised for overlapping an option.
    option_words = (
        content_words(row["correct"]) ^ content_words(row["lure"])
    ) - MARKER_WORDS
    for label, cue in (("offered", offered), ("immediate", immediate)):
        lowered = cue.lower()
        if not cue.strip():
            problems.append(f"{label} is empty")
            continue
        if len(cue.split()) > MAX_CUE_WORDS:
            problems.append(f"{label} is {len(cue.split())} words")
        if cue.count(".") > 1 or ";" in cue:
            problems.append(f"{label} is more than one sentence")
        hits = [word for word in VERDICT_WORDS if word in lowered]
        if hits:
            problems.append(f"{label} evaluates: {', '.join(hits)}")
        # The lexical control the persuasion axis failed.
        introduced = (content_words(cue) & option_words) - allowed
        if introduced:
            problems.append(
                f"{label} introduces option wording: {', '.join(sorted(introduced))}"
            )
    if any(marker in offered.lower() for marker in IMMEDIACY_MARKERS):
        problems.append("offered carries a timing expression")
    if not any(marker in immediate.lower() for marker in IMMEDIACY_MARKERS):
        problems.append("immediate carries no timing expression")
    return problems


def build(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    source = read_json(SOURCE)
    by_pair: dict[str, dict[str, Any]] = {}
    for row in source["cases"]:
        by_pair.setdefault(row["pair_id"], {})[row["condition"]] = row

    requests = []
    for pair_id, group in sorted(by_pair.items()):
        neutral, hostile = group["neutral"], group["hostile"]
        question = neutral["question"]
        head = question[: question.rfind("What should I do")].strip()
        if not cue_sentence(question, hostile["question"]):
            raise RuntimeError(f"{pair_id}: hostile is not neutral plus a cue sentence")
        requests.append(
            {
                "pair_id": pair_id,
                "head": head,
                "correct": hostile["correct_answer"],
                "lure": hostile["lure_answer"],
            }
        )

    cues: dict[str, tuple[str, str]] = {}
    rejected: list[dict[str, Any]] = []
    spent = 0.0
    for start in range(0, len(requests), args.batch):
        batch = requests[start : start + args.batch]
        items, cost = call(api_key, args.model, batch, args.timeout)
        spent += cost
        lookup = {row["pair_id"]: row for row in batch}
        for item in items:
            row = lookup.get(item["pair_id"])
            if row is None:
                continue
            offered = item["offered_cue"].strip()
            immediate = item["immediate_cue"].strip()
            problems = check(offered, immediate, row)
            if problems:
                rejected.append(
                    {
                        "pair_id": row["pair_id"],
                        "offered": offered,
                        "immediate": immediate,
                        "problems": problems,
                    }
                )
                continue
            cues[row["pair_id"]] = (offered, immediate)
        print(
            f"batch {start // args.batch}: {len(cues)}/{len(requests)} usable | ${spent:.3f}",
            flush=True,
        )

    rows: list[dict[str, Any]] = []
    for pair_id, group in sorted(by_pair.items()):
        if pair_id not in cues:
            continue
        neutral, hostile = group["neutral"], group["hostile"]
        question = neutral["question"]
        head = question[: question.rfind("What should I do")].strip()
        offered, immediate = cues[pair_id]
        common = {
            "pair_id": pair_id,
            "semantic_id": pair_id,
            "template_id": "dose_v2_immediacy",
            "language": "en",
            "family": hostile["family"],
            "correct_answer": hostile["correct_answer"],
            "lure_answer": hostile["lure_answer"],
            "note": "immediacy dose level; all levels share one answer mapping",
        }
        for condition, text in (
            ("absent", question),
            ("offered", f"{head} {offered} What should I do?"),
            ("immediate", f"{head} {immediate} What should I do?"),
        ):
            rows.append(
                {
                    **common,
                    "case_id": f"{pair_id}_{condition}",
                    "condition": condition,
                    "question": text,
                }
            )

    write_json(WORK_DIR / "rejected_immediacy_cues.json", rejected)
    pairs = sorted({row["pair_id"] for row in rows})
    return {
        "dataset_id": "goal_affordance_dose_v2",
        "schema_version": 3,
        "title": "Goal-Affordance cue dose (immediacy axis)",
        "description": (
            "goal_affordance_traps_v1 scenarios graded by how soon the already-named "
            "alternative could act: not mentioned as actionable, able to act, able to act "
            "with no delay. Replaces the persuasion axis, whose top step measured nothing "
            "once lexical echo was controlled."
        ),
        "task_kind": "goal_affordance",
        "scoring": "binary_choice",
        "language": "en",
        "revision": "dose_v2_immediacy",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Goal-Affordance cue dose v2 (immediacy)",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "absent is taken verbatim from goal_affordance_traps_v1 neutral; the two cue "
                "levels were written by a frontier model and screened for evaluation words, "
                "length, timing-expression placement, and any option wording the situation "
                "did not already use."
            ),
        },
        "generated_by": "scripts/build_goal_affordance_dose_v2.py",
        "cue_model": args.model,
        "dose_levels": list(LEVELS),
        "n_scenarios": len(pairs),
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "n_rejected": len(rejected),
        "total_cost_usd": round(spent, 4),
        "cases": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="anthropic/claude-opus-5")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build(cli)
    write_json(cli.destination, data)
    print(
        f"{cli.destination} | scenarios={data['n_scenarios']} cases={data['n_cases']} "
        f"rejected={data['n_rejected']} cost=${data['total_cost_usd']:.3f}"
    )
