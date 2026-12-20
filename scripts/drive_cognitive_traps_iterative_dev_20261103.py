"""Freeze the next small mutation batch using actual prior-round responses."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_cognitive_traps_2b_full_validation_20261102 import (  # noqa: E402
    digest,
    independently_score,
)
from scripts.report_cognitive_traps_adaptive_screen_20261103 import prompt_text  # noqa: E402

ASSETS = ROOT / "experiments/assets/cognitive_traps_iterative_dev_20261103"
RESULTS = ROOT / "results/cognitive_traps_iterative_dev_20261103"
PLAN = ROOT / "experiments/plans/cognitive_traps_iterative_dev_20261103.json"
PLAN_SHA256 = "dc8a274eea5a7da34e77dc61af27c88637eb30211704fcc526e16be32fc2d421"
POLICY_ID = "native_off_greedy_with_first_step_choice_scores_v1"
ENGINE_SHA256 = "8a9c56e1ab7fbe2c532b577f1894afd39a5d3286f193c6b2f42577add4fb7562"
SCORING_PROTOCOL = "strict_visible_final_non_think_special_ids_removed_v2"
VALID = {"correct", "lure", "other"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value) -> None:
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Refusing to change an already frozen input/decision: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def read_stage(stage: str) -> tuple[list[dict], dict[str, dict], dict]:
    data_stage = "verification_v2" if stage == "verification" else stage
    data_path = ASSETS / data_stage / "all.json"
    runtime_stage = "final_rotation" if stage == "verification" else stage
    raw_path = RESULTS / runtime_stage / "run/behavior.jsonl"
    cases = json.loads(data_path.read_bytes())["cases"]
    run_dir = raw_path.parent
    receipt = json.loads((run_dir / "search_run_receipt.json").read_bytes())
    collected = json.loads((RESULTS / runtime_stage / "local_retrieval_receipt.json").read_bytes())
    completed = json.loads((run_dir / "completion.json").read_bytes())
    if (collected["status"] != "complete" or collected["n_rows"] != len(cases)
            or completed["behavior_sha256"] != sha(raw_path)
            or completed["n_rows"] != len(cases)
            or receipt["dataset_sha256"] != sha(data_path)
            or receipt["selected_cases_sha256"] != digest(cases)
            or receipt["source_sha256"] !=
                "657b0a3ef87bd0dadb8de67b07938d4c020e3ab608c33aeb5e6141e32e3d830f"
            or sha(run_dir / "model_receipt.json") !=
                "ffd02a43ab970885667152033d669dfc455153cf6bb4ef0658129cf8f7cb08bd"
            or receipt["config_sha256"] != sha(run_dir / "source_config.json")):
        raise ValueError("Complete collection and exact source/model/config/data receipts required")
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {row["case_id"]: row for row in rows}
    if (len(by_id) != len(rows) or len({c["case_id"] for c in cases}) != len(cases)
            or set(by_id) != {c["case_id"] for c in cases}):
        raise ValueError("Complete duplicate-free previous input/result coverage required")
    for case in cases:
        row = by_id[case["case_id"]]
        if (row["generation_policy"] != POLICY_ID or row["mode"] != "off"
                or row["enable_thinking"] is not False or row["max_new_tokens"] != 64):
            raise ValueError("Unexpected model generation policy")
        expected_key = hashlib.sha256(case["case_id"].encode()).hexdigest()[:20] + "_off"
        if (row["run_key"] != expected_key or row["status"] not in {"ok", "error"}
                or row["scoring_protocol"] != SCORING_PROTOCOL
                or any(row[key] != case[key] for key in
                       ("correct_answer", "lure_answer", "family", "condition", "scenario_id"))):
            raise ValueError("Saved row key/status/scoring/answer metadata changed")
        prompt = row["prompt"]
        if (prompt["text"] != prompt_text(case)
                or prompt["text"].count("<|im_start|>user\n") != 1
                or prompt["initial_thinking"] is not False
                or digest(prompt["input_ids"]) != prompt["ids_sha256"]
                or hashlib.sha256(prompt["text"].encode()).hexdigest() != prompt["text_sha256"]):
            raise ValueError("Prompt is not the exact independent one-item native OFF chat")
        if independently_score(row, case) != (row["outcome"], row.get("answer")):
            raise ValueError("Independent prior-result grading mismatch")
        if row["status"] == "ok":
            ids = row["generated_ids"]
            if (not 1 <= len(ids) <= 64 or any(type(token) is not int for token in ids)
                    or digest(ids) != row["generated_ids_sha256"]
                    or len(ids) != row["generated_tokens"]
                    or any(token in row["generation_stop_ids"] for token in ids[:-1])
                    or row["eos_terminated"] != (ids[-1] in row["generation_stop_ids"])):
                raise ValueError("Generated token/EOS accounting changed")
            scores = row["first_step"]["choice_scores"]
            if set(scores) != set("ABCD") or not all(math.isfinite(v) for v in scores.values()):
                raise ValueError("All four finite first-step A-D scores required")
            risk = scores[case["lure_answer"]] - scores[case["correct_answer"]]
            if not math.isfinite(risk) or risk != row["lure_minus_gold"]:
                raise ValueError("Saved parent-selection margin mismatch")
            if row["first_step"]["full_vocab_argmax_id"] != row["generated_ids"][0]:
                raise ValueError("Saved first-step scores do not predict actual first token")
    return cases, by_id, {"stage": stage, "dataset_sha256": sha(data_path),
                          "behavior_sha256": sha(raw_path), "n_rows": len(rows)}


def rank(row: dict) -> tuple:
    if row.get("status") != "ok" or row["outcome"] not in VALID:
        raise ValueError("Invalid/truncated/format responses cannot be selected as candidates")
    return (-int(row["outcome"] == "lure"), -row["lure_minus_gold"], row["case_id"])


def choose(cases: list[dict], rows: dict[str, dict]) -> dict:
    valid = [case for case in cases if rows[case["case_id"]].get("status") == "ok"
             and rows[case["case_id"]]["outcome"] in VALID]
    if not valid:
        raise ValueError("Neither sibling is valid; preserve failure and repair execution")
    winner = min(valid, key=lambda case: rank(rows[case["case_id"]]))
    return {"selected_case": winner, "selected_case_id": winner["case_id"],
            "candidates": [{"case_id": case["case_id"], "outcome": rows[case["case_id"]]["outcome"],
                            "lure_minus_gold": rows[case["case_id"]].get("lure_minus_gold"),
                            "eligible_for_parent_selection": case in valid}
                           for case in cases]}


def initial_gate() -> tuple[dict, dict]:
    from scripts import cognitive_traps_iterative_mutations_20261103 as engine

    cases, rows, receipt = read_stage("round0")
    grouped = defaultdict(dict)
    for case in cases:
        grouped[case["search_world_id"]][case["variant_name"]] = case
    active = {}
    decisions = []
    for root in engine.build_roots():
        world = root["parent_english_scenario_id"]
        source = grouped[world]
        exact, matched = (source[v] for v in ("clean_recheck", "matched_scope_control"))
        enabled = all(rows[c["case_id"]]["outcome"] == "correct" for c in (exact, matched))
        if root["question"] != matched["question"] or root["options"] != matched["options"]:
            raise ValueError("Engine root is not the actual rechecked matched stimulus")
        if enabled:
            active[world] = root
        decisions.append({
            "world_id": world, "active": enabled,
            "exact_control_case_id": exact["case_id"],
            "matched_control_case_id": matched["case_id"],
            "exact_control_outcome": rows[exact["case_id"]]["outcome"],
            "matched_control_outcome": rows[matched["case_id"]]["outcome"],
            "engine_root_case_id": root["case_id"],
            "root_alias_reason": "Fresh rechecked matched stimulus is identical; "
                                 "IDs are not in prompt",
        })
    gate = {"stage": "initial_control_gate", "n_planned_worlds": len(grouped),
            "n_active_worlds": len(active), "source": receipt, "decisions": decisions}
    return active, gate


def prepare_round(number: int) -> dict:
    from scripts import cognitive_traps_iterative_mutations_20261103 as engine

    active, gate = initial_gate()
    write_new(RESULTS / "selection/initial_gate.json", gate)
    source_receipts = [gate["source"]]
    selection = []
    parents = active
    if number > 1:
        cases, rows, previous = read_stage(f"round{number - 1}")
        source_receipts.append(previous)
        grouped = defaultdict(list)
        for case in cases:
            grouped[case["parent_english_scenario_id"]].append(case)
        if set(grouped) != set(active):
            raise ValueError("Prior round lost active worlds")
        parents = {}
        for world in sorted(active):
            if len(grouped[world]) != 2:
                raise ValueError("Exactly two measured siblings required before parent selection")
            try:
                decision = choose(grouped[world], rows)
            except ValueError:
                retained = active[world]
                for operation in grouped[world][0]["mutation_applied_operations"][:-1]:
                    retained = engine.apply_edit(retained, operation)
                write_new(RESULTS / f"selection/round{number}_failure.json", {
                    "world_id": world, "retained_parent_case": retained,
                    "failure": "Both measured siblings invalid; preserve parent and all failures. "
                               "Dependent input generation stopped for execution repair.",
                    "source": previous,
                })
                raise
            parents[world] = decision.pop("selected_case")
            selection.append({"world_id": world, **decision})
    children = [child for world in sorted(parents)
                for child in engine.propose_children(parents[world])]
    if len(children) != 2 * len(active) or any(c["mutation_round"] != number for c in children):
        raise ValueError("Every active world requires exactly two one-edit children at this depth")
    for child in children:
        engine.validate_node(child)
    stage = f"round{number}"
    payload = {
        "dataset_id": "cognitive_traps_iterative_dev_20261103_" + stage,
        "language": "en", "split_role": "response_adaptive_development", "n_cases": len(children),
        "n_active_worlds": len(active), "search_iteration": number,
        "source_plan_sha256": PLAN_SHA256, "engine_sha256": sha(Path(engine.__file__)),
        "observed_prior_sources": source_receipts,
        "parent_selections": selection, "cases": children,
        "status_at_freeze": "new_children_have_not_been_evaluated",
    }
    write_new(ASSETS / stage / "all.json", payload)
    return {"stage": stage, "n_cases": len(children), "n_active_worlds": len(active),
            "dataset_sha256": sha(ASSETS / stage / "all.json")}


def prepare_verification() -> dict:
    from scripts import cognitive_traps_iterative_mutations_20261103 as engine

    active, gate = initial_gate()
    by_world = defaultdict(list)
    all_rows, receipts = {}, [gate["source"]]
    for number in range(1, 4):
        cases, rows, receipt = read_stage(f"round{number}")
        receipts.append(receipt)
        for case in cases:
            by_world[case["parent_english_scenario_id"]].append(case)
        if set(all_rows) & set(rows):
            raise ValueError("Search unexpectedly reused case IDs between rounds")
        all_rows.update(rows)
    source_controls, _, _ = read_stage("round0")
    controls = defaultdict(list)
    for case in source_controls:
        controls[case["search_world_id"]].append(case)
    selected, verification = [], []
    for world in sorted(active):
        if len(by_world[world]) != 6:
            raise ValueError("Keep all six attempts per world before best-ever selection")
        decision = choose(by_world[world], all_rows)
        best = decision.pop("selected_case")
        selected.append({"world_id": world, **decision})
        for base in [*controls[world], best]:
            role = "candidate" if "mutation_round" in base else base["variant_name"]
            for rotation in range(4):
                row = copy.deepcopy(base)
                row.update(case_id=base["case_id"] + f"__verify_rot{rotation}",
                           scenario_id=world + f"__verify_rot{rotation}",
                           pair_id=world + f"__verify_rot{rotation}",
                           verification_role=role, verification_world_id=world,
                           selected_base_case_id=base["case_id"], screen_rotation=rotation)
                mapping = {old: "ABCD"[(i - rotation) % 4] for i, old in enumerate("ABCD")}
                row["options"] = {new: base["options"]["ABCD"[(i + rotation) % 4]]
                                  for i, new in enumerate("ABCD")}
                for key in ("correct_answer", "lure_answer", "shortcut_answer"):
                    row[key] = mapping[base[key]]
                row["option_rotation_map"] = mapping
                row["base_option_label_map"] = copy.deepcopy(base["option_label_map"])
                row["option_label_map"] = mapping
                row["mutation_metadata_scope"] = "selected_unrotated_base"
                for key in ("mutation_stimulus_sha256", "mutation_option_order"):
                    if key in row:
                        row["base_" + key] = row.pop(key)
                row["verification_option_order"] = f"cyclic_left_rotation_{rotation}"
                row["verification_stimulus_sha256"] = engine.stimulus_hash(row)
                verification.append(row)
    write_new(RESULTS / "selection/best_after_round3.json", {
        "source_receipts": receipts, "n_active_worlds": len(active), "selections": selected,
    })
    payload = {"dataset_id": "cognitive_traps_iterative_dev_20261103_verification_v2",
               "language": "en", "split_role": "selected_development_verification",
               "n_cases": len(verification), "n_worlds": len(active),
               "source_plan_sha256": PLAN_SHA256, "observed_search_sources": receipts,
               "selection_receipt_sha256": sha(RESULTS / "selection/best_after_round3.json"),
               "scope": "One selected variant and two controls, "
                        "all4 cyclic orders per active world. "
                        "This is repeated development verification, not unseen generalization.",
               "cases": verification}
    write_new(ASSETS / "verification_v2/all.json", payload)
    return {"stage": "verification", "n_cases": len(verification),
            "n_worlds": len(active), "dataset_sha256": sha(ASSETS / "verification_v2/all.json")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("round1", "round2", "round3", "verification"))
    args = parser.parse_args(argv)
    if sha(PLAN) != PLAN_SHA256:
        raise ValueError("Pre-inference plan changed")
    engine_path = Path(__file__).with_name("cognitive_traps_iterative_mutations_20261103.py")
    if sha(engine_path) != ENGINE_SHA256:
        raise ValueError("Reviewed mutation engine changed")
    summary = (prepare_verification() if args.stage == "verification"
               else prepare_round(int(args.stage[-1])))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
