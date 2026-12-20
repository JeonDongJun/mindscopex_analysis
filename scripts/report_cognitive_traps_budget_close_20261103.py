"""Offline integrity checks and selected-case results for the new closure policy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

POLICY_ID = "native_thinking_budget_close_then_separate_final_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def regrade(text: str, gold: str, lure: str, truncated: bool) -> tuple[str, str | None]:
    """Independent strict final parser. Initial state is native ON/open thinking."""
    thinking, start, visible = True, 0, []
    malformed = False
    for match in re.finditer(r"</?think>", text, re.IGNORECASE):
        if not thinking:
            visible.append(text[start:match.start()])
        opening = not match.group().startswith("</")
        if opening == thinking:
            malformed = True
            break
        thinking, start = opening, match.end()
    if not thinking:
        visible.append(text[start:])
    match = None if thinking or malformed else re.fullmatch(
        r"\s*(?:(?:[Aa]nswer|정답)\s*:\s*)?([A-D])\s*", "".join(visible)
    )
    answer = match.group(1) if match else None
    if truncated:
        return "truncated", answer
    return ("format_error" if answer is None else "correct" if answer == gold else
            "lure" if answer == lure else "other"), answer


def verify(row: dict) -> None:
    if row["generation_policy"] != POLICY_ID or row["enable_thinking"] is not True:
        raise ValueError("Unexpected policy/mode")
    if row["status"] == "error":
        if row["outcome"] != "error":
            raise ValueError("Execution failure outcome mismatch")
        return
    reasoning, injected, final = (row[k] for k in
        ("reasoning_generated_ids", "injected_ids", "final_generated_ids"))
    if row["continuation_ids"] != reasoning + injected + final:
        raise ValueError("Continuation/provenance mismatch")
    if row["model_generated_ids"] != reasoning + final:
        raise ValueError("Manually injected IDs counted as generated")
    if ids_hash(row["continuation_ids"]) != row["continuation_ids_sha256"]:
        raise ValueError("Continuation digest mismatch")
    for count, tokens in (("reasoning_generated_tokens", reasoning),
                          ("final_generated_tokens", final),
                          ("injected_tokens", injected),
                          ("model_generated_tokens", reasoning + final)):
        if row[count] != len(tokens):
            raise ValueError("Token count mismatch")
    if not reasoning or len(reasoning) > row["reasoning_budget"]:
        raise ValueError("Reasoning budget violation")
    if len(final) > row["final_budget"]:
        raise ValueError("Final budget violation")
    forced = row["close_origin"] == "budget_forced"
    if forced != row["forced_close"] or forced != bool(injected):
        raise ValueError("Closure origin/injection mismatch")
    if forced and (len(reasoning) != row["reasoning_budget"] or not final):
        raise ValueError("Forced close without exhausted reasoning budget and final phase")
    if row["close_origin"] == "natural" and reasoning[-len(row["close_marker_ids"]):] != row[
        "close_marker_ids"
    ]:
        raise ValueError("Natural close not last in reasoning phase")
    if final:
        prefix = row["prompt"]["input_ids"] + reasoning + injected
        if ids_hash(prefix) != row["phase2_prompt_ids_sha256"]:
            raise ValueError("Phase-2 prefix was changed")
    cursor, joined = len(row["prompt"]["input_ids"]), []
    for segment in row["continuation_segments"]:
        if segment["start"] != cursor:
            raise ValueError("Segment offset mismatch")
        cursor += len(segment["ids"])
        if segment["end_exclusive"] != cursor:
            raise ValueError("Segment end mismatch")
        if (segment["phase"] == "forced_close") != (segment["source"] == "injected"):
            raise ValueError("Injected phase/source mismatch")
        joined.extend(segment["ids"])
    if joined != row["continuation_ids"]:
        raise ValueError("Segment IDs do not reconstruct continuation")
    ended = (final or reasoning)[-1] in row["generation_stop_ids"]
    truncated = bool(final and len(final) == row["final_budget"] and not ended)
    if row["eos_terminated"] != ended or row["final_budget_exhausted"] != truncated:
        raise ValueError("Final termination mismatch")
    grade = regrade(row["score_text"], row["correct_answer"], row["lure_answer"], truncated)
    if grade != (row["outcome"], row["answer"]):
        raise ValueError("Independent final-only score mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=8)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for path in args.input for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [(r["case_id"], r["reasoning_budget"], r["final_budget"]) for r in rows]
    if len(rows) != args.expected_rows or len(set(keys)) != len(rows):
        raise ValueError("Missing or duplicate planned responses")
    for row in rows:
        verify(row)
    groups = []
    for budget in sorted({r["reasoning_budget"] for r in rows}):
        selected = [r for r in rows if r["reasoning_budget"] == budget]
        groups.append({
            "reasoning_budget": budget, "n": len(selected),
            "outcomes": dict(Counter(r["outcome"] for r in selected)),
            "close_origin": dict(Counter(r.get("close_origin", "error") for r in selected)),
            "model_generated_tokens": sum(r.get("model_generated_tokens", 0) for r in selected),
            "injected_tokens": sum(r.get("injected_tokens", 0) for r in selected),
        })
    summary = {"status": "verified", "generation_policy": POLICY_ID,
               "n_responses": len(rows), "n_worlds": len({r["scenario_id"] for r in rows}),
               "input_sha256": {str(p): sha(p) for p in args.input}, "budgets": groups,
               "scope": "Selected development smoke, not full192 or population accuracy."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ["case_id", "scenario_id", "condition", "reasoning_budget", "final_budget",
              "close_origin", "outcome", "answer", "correct_answer", "lure_answer",
              "reasoning_generated_tokens", "final_generated_tokens", "injected_tokens",
              "elapsed_seconds"]
    with (args.output / "cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Reasoning budget closure smoke", "",
             "Four selected English cases from two development worlds, at two budgets. "
             "These results do not estimate full-dataset accuracy.", "",
             "| Reasoning / final budget | Responses | Close origins | Final outcomes |",
             "| --- | ---: | --- | --- |"]
    for group in groups:
        lines.append(f"| {group['reasoning_budget']} / 64 | {group['n']} | "
                     f"{group['close_origin']} | {group['outcomes']} |")
    lines += ["", "Injected `\\n</think>\\n\\n` tokens have separate provenance. "
              "Only the visible final after closure is scored; final-budget exhaustion "
              "remains truncation. The original natural-termination results are unchanged.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
