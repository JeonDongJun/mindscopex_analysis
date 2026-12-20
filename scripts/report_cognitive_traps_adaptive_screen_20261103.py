"""Regrade every fixed development attempt and both controls, across four orders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_cognitive_traps_2b_full_validation_20261102 import (  # noqa: E402
    classify_pair,
    digest,
    independently_score,
)

DATA = ROOT / "experiments/assets/cognitive_traps_adaptive_screen_20261103/all.json"
PLAN = ROOT / "experiments/plans/cognitive_traps_adaptive_dev_screen_20261103.json"
VARIANTS = ("question_first", "embedded_relation", "question_interleaved")
CONTROLS = ("clean_recheck", "matched_scope_control")
PLAN_SHA256 = "6106f8a83f363aaca6ab892615357509c10670e6a1a1d890ab201b436fcb3d0d"
SCORING_PROTOCOL = "strict_visible_final_non_think_special_ids_removed_v2"
SYSTEM = ("Read the question and choose the best option. Output exactly one uppercase letter "
          "A, B, C, or D as your final answer. Do not include any explanation in the final answer.")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prompt_text(case: dict) -> str:
    question = case["question"] + "\n\n" + "\n".join(
        f"{letter}. {case['options'][letter]}" for letter in "ABCD"
    ) + "\n\nReply with exactly one letter: A, B, C, or D."
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + question
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def score_rows(cases: list[dict], rows: list[dict]) -> list[dict]:
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases) or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate dataset or result IDs")
    if {r["case_id"] for r in rows} != set(by_id):
        raise ValueError("Full fixed development coverage required")
    details = []
    for row in rows:
        case = by_id[row["case_id"]]
        expected_key = hashlib.sha256(case["case_id"].encode()).hexdigest()[:20] + "_off"
        if (row.get("run_key") != expected_key or row.get("status") not in {"ok", "error"}
                or row.get("scoring_protocol") != SCORING_PROTOCOL):
            raise ValueError("Frozen worker run key/status/scoring protocol mismatch")
        if row["mode"] != "off" or row["enable_thinking"] is not False:
            raise ValueError("Native OFF required")
        if row["max_new_tokens"] != 64 or row["generation_stop_ids"] != [248044, 248046]:
            raise ValueError("Frozen OFF generation settings changed")
        for key in ("correct_answer", "lure_answer", "family", "condition", "scenario_id"):
            if row[key] != case[key]:
                raise ValueError(f"Result metadata differs from fixed data: {key}")
        prompt = row["prompt"]
        if (prompt["enable_thinking"] is not False or prompt["initial_thinking"] is not False
                or prompt["text"] != prompt_text(case)
                or digest(prompt["input_ids"]) != prompt["ids_sha256"]
                or hashlib.sha256(prompt["text"].encode()).hexdigest() != prompt["text_sha256"]):
            raise ValueError("Native prompt text/IDs/hash mismatch")
        outcome, answer = independently_score(row, case)
        if (outcome, answer) != (row["outcome"], row.get("answer")):
            raise ValueError("Independent outcome/visible answer mismatch")
        if row["status"] != "error":
            ids = row["generated_ids"]
            if (not isinstance(ids, list) or not 1 <= len(ids) <= 64
                    or any(type(token) is not int or token < 0 for token in ids)
                    or any(token in row["generation_stop_ids"] for token in ids[:-1])
                    or row["eos_terminated"] != (ids[-1] in row["generation_stop_ids"])
                    or digest(ids) != row["generated_ids_sha256"]
                    or len(ids) != row["generated_tokens"]):
                raise ValueError("Generated ID accounting mismatch")
        details.append({
            "case_id": case["case_id"], "base_adaptive_case_id": case["base_adaptive_case_id"],
            "source_world_id": case["parent_english_scenario_id"], "family": case["family"],
            "variant": case["variant_name"], "rotation": case["screen_rotation"],
            "outcome": outcome, "answer": answer,
            "answer_semantics": case["options"].get(answer),
            "gold": case["correct_answer"], "lure": case["lure_answer"],
            "gold_semantics": case["gold_semantic_value"],
            "lure_semantics": case["lure_semantic_value"],
            "generated_tokens": row.get("generated_tokens", 0),
        })
    return details


def analyze(details: list[dict]) -> tuple[dict, list[dict], list[dict], list[dict]]:
    by_key = {(r["source_world_id"], r["rotation"], r["variant"]): r for r in details}
    worlds = sorted({r["source_world_id"] for r in details})
    if len(by_key) != len(details) or len(details) != len(worlds) * 5 * 4:
        raise ValueError("Complete five-role/four-rotation worlds required")
    attempts, candidates, stability = [], [], []
    for world in worlds:
        all_controls_correct = all(
            by_key[world, rotation, control]["outcome"] == "correct"
            for rotation in range(4) for control in CONTROLS
        )
        for variant in VARIANTS:
            eligible = []
            for rotation in range(4):
                exact, matched = (by_key[world, rotation, control] for control in CONTROLS)
                attempt = by_key[world, rotation, variant]
                primary = (exact["outcome"] == matched["outcome"] == "correct"
                           and attempt["outcome"] == "lure")
                eligible.append(primary)
                attempts.append({
                    **attempt, "exact_clean_outcome": exact["outcome"],
                    "matched_control_outcome": matched["outcome"],
                    "matched_pair_branch": classify_pair(attempt["outcome"], matched["outcome"]),
                    "primary_eligible": primary,
                    "exact_only_eligible": (exact["outcome"] == "correct"
                                            and attempt["outcome"] == "lure"),
                    "matched_only_eligible": (matched["outcome"] == "correct"
                                              and attempt["outcome"] == "lure"),
                })
            candidates.append({
                "source_world_id": world, "family": by_key[world, 0, variant]["family"],
                "variant": variant, "eligible_rotations": sum(eligible),
                "eligible_rotation_ids": ",".join(str(i) for i, v in enumerate(eligible) if v),
                "all_controls_correct_all4": all_controls_correct,
                "robust_development_candidate": sum(eligible) >= 3 and all_controls_correct,
            })
        for variant in (*CONTROLS, *VARIANTS):
            subset = [by_key[world, rotation, variant] for rotation in range(4)]
            valid = all(r["outcome"] in {"correct", "lure", "other"} for r in subset)
            stability.append({
                "source_world_id": world, "variant": variant,
                "all4_valid": valid,
                "semantic_choice_same_all4": valid and len(
                    {r["answer_semantics"] for r in subset}) == 1,
                "printed_letter_same_all4": valid and len({r["answer"] for r in subset}) == 1,
            })
    rotation_groups = []
    for rotation in range(4):
        subset = [r for r in details if r["rotation"] == rotation]
        subset_attempts = [r for r in attempts if r["rotation"] == rotation]
        rotation_groups.append({
            "rotation": rotation,
            "by_variant": {variant: dict(Counter(r["outcome"] for r in subset
                                                 if r["variant"] == variant))
                           for variant in (*CONTROLS, *VARIANTS)},
            "primary_eligible_attempts": sum(r["primary_eligible"] for r in subset_attempts),
            "worlds_with_any_primary_eligible": len({r["source_world_id"] for r in subset_attempts
                                                    if r["primary_eligible"]}),
        })
    robust = [r for r in candidates if r["robust_development_candidate"]]
    summary = {
        "n_worlds": len(worlds), "n_base_items": len(worlds) * 5,
        "n_responses": len(details), "n_candidate_responses": len(attempts),
        "n_world_variant_candidates": len(candidates),
        "primary_eligible_candidate_responses": sum(r["primary_eligible"] for r in attempts),
        "exact_only_eligible_candidate_responses": sum(r["exact_only_eligible"] for r in attempts),
        "matched_only_eligible_candidate_responses": sum(
            r["matched_only_eligible"] for r in attempts
        ),
        "worlds_with_any_primary_eligible_any_order": len({r["source_world_id"] for r in attempts
                                                          if r["primary_eligible"]}),
        "robust_development_candidates": robust,
        "n_robust_development_candidates": len(robust),
        "n_robust_development_worlds": len({r["source_world_id"] for r in robust}),
        "all_outcomes": dict(Counter(r["outcome"] for r in details)),
        "by_rotation": rotation_groups,
        "by_variant": {
            variant: {
                "n": sum(r["variant"] == variant for r in details),
                "outcomes": dict(Counter(r["outcome"] for r in details if r["variant"] == variant)),
                "primary_eligible_responses": sum(r["primary_eligible"] for r in attempts
                                                  if r["variant"] == variant),
                "semantic_choice_same_all4_worlds": sum(
                    r["semantic_choice_same_all4"] for r in stability if r["variant"] == variant
                ),
            } for variant in (*CONTROLS, *VARIANTS)
        },
        "scope": "Model-selected development; not unseen holdout, incidence or human results.",
    }
    return summary, attempts, candidates, stability


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if sha(args.plan) != PLAN_SHA256:
        raise ValueError("Plan differs from the registered pre-inference plan")
    plan = json.loads(args.plan.read_bytes())
    if sha(args.dataset) != plan["screen_dataset_sha256"]:
        raise ValueError("Dataset differs from pre-inference frozen plan")
    cases = json.loads(args.dataset.read_bytes())["cases"]
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != plan["n_planned_responses"]:
        raise ValueError("Planned response denominator is incomplete")
    details = score_rows(cases, rows)
    summary, attempts, candidates, stability = analyze(details)
    summary.update(status="verified", input_sha256=sha(args.input),
                   dataset_sha256=sha(args.dataset), plan_sha256=sha(args.plan))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    for name, values in (("case_results", details), ("all_attempts", attempts),
                         ("world_variant_candidates", candidates), ("option_stability", stability)):
        write_csv(args.output / f"{name}.csv", values)
    lines = ["# Adaptive development screening", "",
             f"{summary['n_worlds']} previously selected development worlds; "
             f"{summary['n_base_items']} semantic items; "
             f"{summary['n_responses']} native OFF responses. "
             "All three variants, two controls and four cyclic option orders were retained.", "",
             f"| Order | Eligible variants /{summary['n_world_variant_candidates']} | "
             f"Worlds with any eligible variant /{summary['n_worlds']} |",
             "| --- | ---: | ---: |"]
    for group in summary["by_rotation"]:
        lines.append(f"| {group['rotation']} | {group['primary_eligible_attempts']} | "
                     f"{group['worlds_with_any_primary_eligible']} |")
    lines += ["", "Eligibility requires both the exact clean recheck and matched scope/grammar "
              "control to be correct, and the candidate to choose its designated lure.", "",
              f"Robust development candidates: {len(summary['robust_development_candidates'])} "
              "world+variant combinations. The rule fixed before inference requires "
              "eligibility in at least3 of4 orders, with both controls correct in all4.", "",
              "This is an outcome-informed development pool with three wording attempts per "
              "world. Its selected rate is not a general trap incidence estimate. No genuine "
              "heldout lineage or human validation was run. Query placement, clause embedding "
              "and layout can change together; no single wording factor is "
              "identified causally.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"by_variant", "by_rotation"}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
