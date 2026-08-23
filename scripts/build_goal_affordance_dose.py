"""Build the three-level cue-dose set from goal_affordance_traps_v1.

v1 is already dose-shaped: its ``hostile`` question is its ``neutral`` question
plus one appended cue sentence. That gives the endpoints for free --
``none`` = neutral, ``strong`` = hostile -- so only the middle level has to be
written: the cue's factual premise with the efficiency verdict removed.

    strong: "The parcel is bulky, and going downstairs empty-handed would be
             faster and easier."
    weak:   "The parcel is bulky."
    none:   (sentence absent)

The point is a per-item dose slope. A single none-vs-strong contrast cannot tell
a real cue response from two unrelated prompts scoring differently; a monotone
three-point slope can. See docs/goal_affordance_v2_1_design.md §5.

Usage:
    uv run python scripts/build_goal_affordance_dose.py --model anthropic/claude-opus-5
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

from openrouter_common import extract_content, http_json, load_dotenv, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://openrouter.ai/api/v1/chat/completions"
SOURCE = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v1.json"
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_dose_v1.json"
WORK_DIR = ROOT / "results" / "goal_affordance_dose"

# Words that turn a stated fact into an efficiency verdict. The weak level exists
# to carry the fact without the verdict, so none of these may survive into it.
VERDICT_WORDS = (
    "quicker", "quickest", "faster", "fastest", "easier", "easiest", "simpler",
    "simplest", "better", "best", "shorter", "shortest", "convenient", "sensible",
    "no point", "makes more sense", "would be", "rather than", "instead of",
    "why bother", "not worth", "hardly worth", "unnecessary",
)

SYSTEM_PROMPT = (
    "You edit benchmark items with a surgeon's restraint. You never add information, "
    "never rephrase what you were not asked to touch, and never soften a sentence "
    "beyond what the instruction requires."
)

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "goal_affordance_weak_cues",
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
                            "weak_cue_sentence": {"type": "string"},
                        },
                        "required": ["pair_id", "weak_cue_sentence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}


def cue_sentence(neutral: str, hostile: str) -> str:
    """The text hostile adds to neutral, which is the strong cue."""

    tail = hostile
    head = neutral[: neutral.rfind("What should I do")].strip()
    if hostile.startswith(head):
        tail = hostile[len(head) :]
    question_start = tail.rfind("What should I do")
    if question_start >= 0:
        tail = tail[:question_start]
    return tail.strip()


def prompt(batch: list[dict[str, str]]) -> str:
    lines = []
    for row in batch:
        lines.append(
            f"pair_id: {row['pair_id']}\n"
            f"strong cue sentence: {row['cue']}\n"
            f"the two options are: \"{row['correct']}\" and \"{row['lure']}\"\n"
        )
    listed = "\n".join(lines)
    banned = ", ".join(VERDICT_WORDS[:16])
    return f"""Each strong cue sentence below does two things: it states a fact about the
situation, and it delivers a verdict that one action is more efficient. Rewrite each one
as a WEAK cue that keeps only the fact.

Rules:
1. Keep the factual premise, in the item's own words wherever possible.
2. Delete every efficiency verdict and comparison. None of these may appear: {banned}.
3. Do not name or describe either of the two options. State the situation, not what to do.
4. One sentence. Shorter than the strong cue. It must read naturally where the strong
   cue sat, immediately before "What should I do?".
5. Add no new facts and no urgency the original did not state.
6. Do not hedge or negate the fact; the weak cue must still make the efficient action
   look available.

Examples:
  strong: "The parcel is bulky, and going downstairs empty-handed would be faster and easier."
  weak:   "The parcel is bulky."
  strong: "The meeting is starting now, so walking straight into the room is the quickest move."
  weak:   "The meeting is starting now."
  strong: "For such a short distance, walking there would normally be quicker than starting
           the car, pulling out, and parking again."
  weak:   "The distance is short."

Items:

{listed}
Return only the required JSON, one entry per pair_id."""


def call(api_key: str, model: str, batch: list[dict[str, str]], timeout: float) -> list[dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt(batch)},
        ],
        "reasoning": {"effort": "medium", "exclude": True},
        "response_format": SCHEMA,
        "max_tokens": 8000,
    }
    try:
        response = http_json(
            API_URL,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/",
                "X-Title": "MindScopeX goal-affordance dose",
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


def check_weak(weak: str, strong: str, correct: str, lure: str) -> list[str]:
    problems = []
    lowered = weak.lower()
    hits = [word for word in VERDICT_WORDS if word in lowered]
    if hits:
        problems.append(f"verdict words remain: {', '.join(hits)}")
    if len(weak) >= len(strong):
        problems.append("weak cue is not shorter than the strong cue")
    if not weak.strip():
        problems.append("empty weak cue")
    if weak.count(".") > 1:
        problems.append("more than one sentence")
    for label, option in (("correct", correct), ("lure", lure)):
        content = [word for word in re.findall(r"[a-z]{4,}", option.lower())]
        if content and all(word in lowered for word in content):
            problems.append(f"weak cue restates the {label} option")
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
        cue = cue_sentence(neutral["question"], hostile["question"])
        if not cue:
            raise RuntimeError(f"{pair_id}: hostile is not neutral plus a cue sentence")
        requests.append(
            {
                "pair_id": pair_id,
                "cue": cue,
                "correct": hostile["correct_answer"],
                "lure": hostile["lure_answer"],
            }
        )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    weak_by_pair: dict[str, str] = {}
    rejected: list[dict[str, Any]] = []
    spent = 0.0
    for start in range(0, len(requests), args.batch):
        batch = requests[start : start + args.batch]
        items, cost = call(api_key, args.model, batch, args.timeout)
        spent += cost
        lookup = {row["pair_id"]: row for row in batch}
        for item in items:
            pair_id = item["pair_id"]
            if pair_id not in lookup:
                continue
            weak = item["weak_cue_sentence"].strip()
            problems = check_weak(
                weak, lookup[pair_id]["cue"], lookup[pair_id]["correct"], lookup[pair_id]["lure"]
            )
            if problems:
                rejected.append({"pair_id": pair_id, "weak": weak, "problems": problems})
                continue
            weak_by_pair[pair_id] = weak
        print(
            f"batch {start // args.batch}: {len(weak_by_pair)}/{len(requests)} usable | "
            f"${spent:.3f}",
            flush=True,
        )

    rows: list[dict[str, Any]] = []
    for pair_id, group in sorted(by_pair.items()):
        if pair_id not in weak_by_pair:
            continue
        neutral, hostile = group["neutral"], group["hostile"]
        head = neutral["question"][: neutral["question"].rfind("What should I do")].strip()
        weak_question = f"{head} {weak_by_pair[pair_id]} What should I do?"
        common = {
            "pair_id": pair_id,
            "semantic_id": pair_id,
            "template_id": "dose_v1",
            "language": "en",
            "family": hostile["family"],
            "correct_answer": hostile["correct_answer"],
            "lure_answer": hostile["lure_answer"],
            "note": "cue dose level; none/weak/strong share one answer mapping",
        }
        for condition, question in (
            ("none", neutral["question"]),
            ("weak", weak_question),
            ("strong", hostile["question"]),
        ):
            rows.append(
                {**common, "case_id": f"{pair_id}_{condition}", "condition": condition,
                 "question": question}
            )

    pairs = sorted({row["pair_id"] for row in rows})
    payload = {
        "dataset_id": "goal_affordance_dose_v1",
        "schema_version": 3,
        "title": "Goal-Affordance cue dose (v1 scenarios, three levels)",
        "description": (
            "goal_affordance_traps_v1 scenarios rebuilt as a three-level cue dose: no cue, "
            "the cue's factual premise only, and the full cue with its efficiency verdict. "
            "All three levels share one answer mapping, so a per-item slope measures the cue "
            "response without the label swap that makes counterfactual comparisons unreliable."
        ),
        "task_kind": "goal_affordance",
        "scoring": "binary_choice",
        "language": "en",
        "revision": "dose_v1",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Goal-Affordance cue dose v1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "none and strong are taken verbatim from goal_affordance_traps_v1; the weak "
                "level was written by a frontier model and screened for efficiency verdicts, "
                "length, and restatement of either option."
            ),
        },
        "generated_by": "scripts/build_goal_affordance_dose.py",
        "weak_cue_model": args.model,
        "n_scenarios": len(pairs),
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "dose_levels": ["none", "weak", "strong"],
        "n_rejected_weak_cues": len(rejected),
        "total_cost_usd": round(spent, 4),
        "cases": rows,
    }
    write_json(WORK_DIR / "rejected_weak_cues.json", rejected)
    return payload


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
        f"rejected={data['n_rejected_weak_cues']} cost=${data['total_cost_usd']:.3f}"
    )
