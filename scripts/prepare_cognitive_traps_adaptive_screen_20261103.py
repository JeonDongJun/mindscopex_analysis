"""Freeze four cyclic option orders for every item before adaptive screening."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/assets/cognitive_traps_adaptive_dev_20261103/all.json"
DEST = ROOT / "experiments/assets/cognitive_traps_adaptive_screen_20261103"
PLAN = ROOT / "experiments/plans/cognitive_traps_adaptive_dev_screen_20261103.json"
LABELS = "ABCD"
VARIANTS = {"clean_recheck", "matched_scope_control", "question_first",
            "embedded_relation", "question_interleaved"}
EXCLUDED_WORLDS = {"ct1102_work_rate_01__en", "ct1102_work_rate_02__en"}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def rotations(cases: list[dict]) -> list[dict]:
    result = []
    for case in cases:
        for shift in range(4):
            row = copy.deepcopy(case)
            mapping = {old: LABELS[(i - shift) % 4] for i, old in enumerate(LABELS)}
            row["base_adaptive_case_id"] = case["case_id"]
            row["base_adaptive_scenario_id"] = case["scenario_id"]
            row["screen_rotation"] = shift
            for key in ("case_id", "scenario_id", "pair_id"):
                row[key] = case[key] + f"__screen_rot{shift}"
            row["options"] = {new: case["options"][LABELS[(i + shift) % 4]]
                              for i, new in enumerate(LABELS)}
            for key in ("correct_answer", "lure_answer", "shortcut_answer"):
                row[key] = mapping[case[key]]
                if row["options"][row[key]] != case["options"][case[key]]:
                    raise ValueError("Option mapping changed meaning")
            row["option_label_map"] = mapping
            row["option_rotation_map"] = mapping
            if row["question"] != case["question"] or row["oracle"] != case["oracle"]:
                raise ValueError("Rotation changed question or factual oracle")
            result.append(row)
    if len({r["case_id"] for r in result}) != len(result):
        raise ValueError("Duplicate screen IDs")
    if Counter(r["correct_answer"] for r in result) != dict.fromkeys(LABELS, len(cases)):
        raise ValueError("Four rotations must balance answer positions")
    return result


def write_new(path: Path, raw: bytes) -> None:
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Refusing to overwrite frozen input: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args(argv)
    source_raw = args.source.read_bytes()
    cases = json.loads(source_raw)["cases"]
    groups = defaultdict(set)
    for case in cases:
        groups[case["scenario_id"]].add(case["variant_name"])
    if len(cases) != 130 or len(groups) != 26 or any(v != VARIANTS for v in groups.values()):
        raise ValueError("Registered 26 worlds with 2 controls +3 variants required")
    excluded = [c for c in cases if c["parent_english_scenario_id"] in EXCLUDED_WORLDS]
    strict = [c for c in cases if c["parent_english_scenario_id"] not in EXCLUDED_WORLDS]
    if (len(excluded) != 10 or len(strict) != 120
            or {c["parent_english_scenario_id"] for c in excluded} != EXCLUDED_WORLDS):
        raise ValueError("The two pre-inference semantic exclusions must have10 preserved rows")
    if (any(c["strict_screen_eligible"] is not False for c in excluded)
            or any(c["strict_screen_eligible"] is not True for c in strict)):
        raise ValueError("Pre-inference source semantic flags disagree with screen selection")
    screen_cases = rotations(strict)
    dataset = {
        "dataset_id": "cognitive_traps_adaptive_screen_20261103",
        "language": "en", "split_role": "adaptive_development",
        "source_pool_sha256": sha(source_raw), "n_cases": len(screen_cases),
        "n_source_pool_items": len(cases), "n_source_pool_worlds": len(groups),
        "n_base_items": len(strict), "n_worlds": 24, "n_cyclic_rotations": 4,
        "pre_inference_exclusions": {
            "source_world_ids": sorted(EXCLUDED_WORLDS), "n_base_items": 10,
            "reason": "Work-rate source lacks an explicit full-utilization premise; "
                      "intended gold is conditional rather than uniquely entailed.",
            "preserved_in_source_pool": True, "model_variant_outputs_seen": False,
        },
        "scope": "480 repeated responses from24 strict-gold development worlds; "
                 "four cyclic orders are not all24 permutations or independent worlds.",
        "cases": screen_cases,
    }
    data_raw = encoded(dataset)
    write_new(args.output / "all.json", data_raw)
    plan = {
        "plan_id": "cognitive_traps_adaptive_dev_screen_20261103",
        "status": "FIXED_BEFORE_VARIANT_INFERENCE",
        "model_id": "Qwen/Qwen3.5-2B",
        "model_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "model_receipt_sha256": "ffd02a43ab970885667152033d669dfc455153cf6bb4ef0658129cf8f7cb08bd",
        "worker_sha256": "7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e",
        "generation_policy": "native enable_thinking=False; greedy; final64; FP16; SDPA; seed42",
        "screen_dataset_sha256": sha(data_raw), "source_pool_sha256": sha(source_raw),
        "n_source_pool_worlds": 26, "n_source_pool_items": 130,
        "n_worlds": 24, "n_base_items": 120, "n_planned_responses": 480,
        "pre_inference_exclusions": dataset["pre_inference_exclusions"],
        "selection": "All3 prospective structural variants for24 strict-gold source-clean-correct "
                     "worlds, plus exact clean and matched framing controls; "
                     "no new outcome filtering.",
        "primary_variant_eligibility": "Same rotation: exact clean recheck correct AND "
                                       "matched scope/grammar control correct AND "
                                       "variant designated lure.",
        "secondary_contrast": "Matched scope control correct AND variant lure, with exact recheck "
                              "outcome retained; other mistakes are not designated-lure successes.",
        "rotation_robust_candidate": "A specific world+variant qualifies in at least3 of4 "
                                     "rotations, and both controls are correct in all4. "
                                     "This development threshold is operational, "
                                     "not a universal law.",
        "units": "72 world+variant candidates,24 shared base worlds,288 candidate responses; "
                 "192 control responses are not candidate trials.",
        "failure_policy": "Retain every attempt/error/format failure/truncation in the planned "
                          "denominator. Do not overwrite frozen inputs with observed outcomes.",
        "holdout": "No unseen holdout is in this selected development pool. Freeze subsequent "
                   "model/SAE feature/token/intervention choices before testing a fresh lineage.",
        "scope": "Exploratory development screening; neither incidence estimate nor human data.",
    }
    write_new(PLAN, encoded(plan))
    print(json.dumps({"n_worlds": 24, "n_base_items": 120, "n_responses": 480,
                      "dataset_sha256": sha(data_raw)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
