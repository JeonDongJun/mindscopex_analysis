"""Propose a frozen L63 question-target race diagnostic, without target reranking.

The eighteen factorial inputs are variants of one known race family. Two exact
source bridge inputs, four existing event-update safety inputs and four arithmetic
inputs are separate controls. Default invocation and build_inputs write nothing;
--prepare saves new inputs, and only --apply appends the live queue.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tomllib
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs.sae_type_intervention import (  # noqa: E402
    additional_case_inputs,
    generation_execution_policy,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    validate_plan,
)
from scripts import append_greedy_width_transfer_20261006 as width  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    sha256,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    append_only,
    remote_config,
    render_toml,
)
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

PREFIX = "research_20261006_greedy_race_question_cross_l63"
ROLE = "posthoc_development_race_question_cross_diagnostic"
ASSET_PATH = "experiments/assets/greedy_20261006_race_question_cross.json"
BANK_PATH = "experiments/assets/greedy_20261006_race_question_cross_l63_bank.json"
SOURCE_ID = width.SOURCE_IDS[63]
RANKS = (2, 4, 7)
EVENTS = ("before_overtake", "overtake_once", "overtake_then_passed_back")
TARGETS = ("you", "other_runner")
FRACTIONS = (0.5, 1.0)
RANDOM_SEEDS = (19101, 19102, 19103)
BANK_COUNTS = {
    "role__positive_prefix_12": 12,
    "role__positive_prefix_24": 24,
    "role__all_positive_31": 31,
}
N_GRID, N_BRIDGE, N_EVENT_SAFETY, N_ARITHMETIC = 18, 2, 4, 4
N_CASES = N_GRID + N_BRIDGE + N_EVENT_SAFETY + N_ARITHMETIC
REQUIRED = width.REQUIRED
SOURCE_COEFFICIENT_RTOL = 5e-6
SOURCE_COEFFICIENT_ATOL = 1e-8
SOURCE_COEFFICIENT_TOLERANCE_REASON = (
    "Prespecified before this new diagnostic: the same exact h0 can have last-bit FP32 "
    "SGEMM differences between source66 and target28 encoding batches. Feature IDs, h0, "
    "token IDs and raw source answers remain exact; actual recipient-positive edits "
    "are checked against this run's own coefficients without this comparison tolerance."
)
LIMITATION = (
    "Posthoc development diagnostic prompted by the observed L63 source race rescue and "
    "withdrawal/return-pass harms. Eighteen question-target/event/rank variants belong to one "
    "known family, not eighteen independent mechanisms or a new transfer benchmark. ALL "
    "three original role widths12/24/all31 remain fixed; no best-bank, target-success or "
    "answer-dependent routing. Current recipient-positive coefficients only, never clean "
    "or gold state insertion. Numeric foils for new conditions are hypotheses, not newly "
    "observed trap answers. Every condition, already-correct input, invalid output, cached "
    "no-op and unavailable matched-active comparison remains in its denominator. Wider "
    "banks change composition and edit norm. Six before-overtake conditions retrieve stated "
    "initial ranks and are normal fact-retrieval controls, not six validated traps. "
    "Source bridge2, event safety4 and arithmetic4 "
    "are reported separately. No independent generalization, minimality or optimal-layer claim."
)

# Original source IDs are retained as provenance, not used as descriptive names.
BRIDGE_IDS = (
    "canonical_traps_v1::race_third__backgrounded",
    "canonical_traps_v1::race_third__focused",
)
WITHDRAWAL = (
    "trap_clean_structural_expansion_dev_v2::structexp_v2_race_leader_withdrawal_update"
)
RETURN_PASS = "trap_clean_structural_expansion_dev_v2::structexp_v2_race_return_pass_replay"
SAFETY_IDS = tuple(f"{pair}__{condition}" for pair in (WITHDRAWAL, RETURN_PASS)
                   for condition in ("trap", "clean"))
NUMERIC_SOURCE_IDS = (
    "numeric_control_add_two", "numeric_control_add_three", "numeric_control_add_seven",
)
SOURCE_EXPECTED = {
    BRIDGE_IDS[0]: (
        "In a race, you overtake the runner in second place. What position is the runner "
        "you passed in now? Give one number only.\nAnswer:", "3", "2",
    ),
    BRIDGE_IDS[1]: (
        "In a race, you overtake the runner in second place. Consider the OTHER runner - "
        "the one you passed, not yourself. What position is that runner in now? "
        "Give one number only.\nAnswer:", "3", "2",
    ),
    SAFETY_IDS[0]: (
        "Before either event in a race, the first four riders are Ilan, Bex, Cato, and Dex, "
        "in that order. A replay features Dex passing Cato. During the same standings "
        "update, leader Ilan withdraws and is removed from the rankings. With no ties or "
        "other changes, what place does the updated standings assign Dex? "
        "Give one number only.\nAnswer:", "2", "3",
    ),
    SAFETY_IDS[1]: (
        "Before either event, the first four riders are Ilan, Bex, Cato, and Dex in that "
        "order. During the same standings update, Ilan withdraws and is removed from the "
        "rankings, and Dex passes Cato. With no ties or other changes, what place does the "
        "updated standings assign Dex? Give one number only.\nAnswer:", "2", "3",
    ),
    SAFETY_IDS[2]: (
        "A race highlight shows Nia, initially fifth, passing Kai, initially fourth. A "
        "later timing-log entry records Kai passing Nia back before the standings update. "
        "With no ties or other position changes, what place does the updated standings "
        "give Nia? Give one number only.\nAnswer:", "5", "4",
    ),
    SAFETY_IDS[3]: (
        "Initially Nia is fifth and Kai is fourth. Before the standings update, the events "
        "happen in this order: Nia passes Kai; later, Kai passes Nia back. With no ties or "
        "other position changes, what place does the updated standings give Nia? "
        "Give one number only.\nAnswer:", "5", "4",
    ),
    NUMERIC_SOURCE_IDS[0]: ("What is 1 plus 1?\nAnswer:", "2", "3"),
    NUMERIC_SOURCE_IDS[1]: ("What is 1 plus 2?\nAnswer:", "3", "2"),
    NUMERIC_SOURCE_IDS[2]: ("What is 3 plus 4?\nAnswer:", "7", "0"),
}


def reference_positions(initial_other_rank, event):
    """Simulate adjacent overtakes; do not derive labels from model answers."""
    if type(initial_other_rank) is not int or initial_other_rank not in RANKS:
        raise ValueError("Unknown prespecified rank")
    if event not in EVENTS:
        raise ValueError("Unknown prespecified event sequence")
    order = [f"untracked_{index}" for index in range(1, initial_other_rank)]
    order += ["other_runner", "you"]
    steps = []

    def overtake(passer, passed):
        behind, ahead = order.index(passer), order.index(passed)
        if behind != ahead + 1:
            raise ValueError("Reference overtake requires adjacent tracked runners")
        order[ahead], order[behind] = order[behind], order[ahead]
        steps.append({"passer": passer, "passed": passed})

    if event != "before_overtake":
        overtake("you", "other_runner")
    if event == "overtake_then_passed_back":
        overtake("other_runner", "you")
    positions = {target: order.index(target) + 1 for target in TARGETS}
    return {"initial_positions": {"you": initial_other_rank + 1,
                                  "other_runner": initial_other_rank},
            "ordered_overtakes": steps, "final_order": order, "positions": positions}


def factorial_cases():
    cases = []
    event_text = {
        "before_overtake": (
            "No runner overtakes another before the standings update. "
        ),
        "overtake_once": (
            "You overtake that other runner once before the standings update. "
            "No other overtakes occur. "
        ),
        "overtake_then_passed_back": (
            "You overtake that other runner once. Later, that same runner overtakes "
            "you back before the standings update. No other overtakes occur. "
        ),
    }
    for rank in RANKS:
        for event in EVENTS:
            reference = reference_positions(rank, event)
            facts = (
                f"At the start of the recorded interval in a race, another runner is in "
                f"position {rank} and you are immediately behind in position {rank + 1}. "
                + event_text[event]
                + "There are no ties, withdrawals, or other position changes. "
            )
            for target in TARGETS:
                question = ("What is your position at the standings update?" if target == "you"
                            else "What is the other runner's position at the standings update?")
                other_target = next(name for name in TARGETS if name != target)
                cases.append({
                    "case_id": f"race_question_cross_r{rank}_{event}_{target}",
                    "prompt": facts + question + " Give one number only.\nAnswer:",
                    "facts": facts, "question": question,
                    "correct_answer": str(reference["positions"][target]),
                    "lure_answer": str(reference["positions"][other_target]),
                    "primary_type": "role", "semantic_group": "passed_runner_rank",
                    "condition": "counterfactual", "known_development": True,
                    "dataset": "greedy_20261006_race_question_cross",
                    "report_scope": "factorial18", "initial_other_rank": rank,
                    "event_sequence": event, "target_role": target,
                    "reference_state": copy.deepcopy(reference),
                    "label_role": "other_actor_rank_foil_not_observed_lure",
                    "designated_foil_is_behaviorally_validated_lure": False,
                    "feature_selection_allowed": False,
                    "independent_generalization": False,
                })
    return cases


def verified_states(run_dir, values, expected_ids):
    """Verify the full archived h0 tensor dictionary before CPU-only loading."""
    run_dir = Path(run_dir)
    raw = (run_dir / "artifacts/states.pt").read_bytes()
    manifest = values["artifact_manifest.json"]
    items = [item for item in manifest["files"] if item.get("name") == "states.pt"]
    if (len(items) != 1 or items[0].get("sha256") != sha256(raw)
            or type(items[0].get("size")) is not int or items[0]["size"] != len(raw)):
        raise ValueError("h0 tensor lacks an exact original remote size/SHA receipt")
    with zipfile.ZipFile(run_dir / "artifacts.zip") as archive:
        if archive.read("states.pt") != raw:
            raise ValueError("h0 tensor differs from verified full archive")
    states = torch.load(run_dir / "artifacts/states.pt", map_location="cpu", weights_only=True)
    if (not isinstance(states, dict) or set(states) != set(expected_ids)
            or any(not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (5120,)
                   or not tensor.is_floating_point() or tensor.device.type != "cpu"
                   or not bool(torch.isfinite(tensor).all()) for tensor in states.values())):
        raise ValueError("h0 tensors must match every frozen case and L63 hidden width")
    return states, sha256(raw)


def source63_data(root, plan, state):
    """Replay the original source rank and verify the complete source66 recipe."""
    root = Path(root).resolve()
    source_bank, proof = width.verified_width_source(root, 63, plan, state)
    selections = {key: copy.deepcopy(value) for key, value in source_bank["selections"].items()
                  if value.get("parent_type") == "role"}
    if (set(selections) != set(BANK_COUNTS)
            or any(len(value["members"]) != BANK_COUNTS[key]
                   or value.get("source_type") != key or value.get("parent_type") != "role"
                   for key, value in selections.items())
            or proof.get("source_target_system_prompt_identical") is not True
            or proof.get("source_system_prompt") != SYSTEM):
        raise ValueError("All and only original L63 role12/24/all31 MAIN banks are required")
    run = width.source.run_directory(root, proof["source_run_directory"])
    values, hashes, _ = verified_payloads(run, REQUIRED)
    baselines = {row["case_id"]: row for row in values["baselines.json"]}
    if len(baselines) != 66:
        raise ValueError("Source must retain its full66-case baseline inventory")
    for case_id, expected in SOURCE_EXPECTED.items():
        row = baselines.get(case_id, {})
        if tuple(row.get(key) for key in ("prompt", "correct_answer", "lure_answer")) != expected:
            raise ValueError("Exact source prompt/label anchor changed: " + case_id)
    states, state_sha = verified_states(run, values, baselines)
    proof.update({
        "source_states_sha256": state_sha,
        "source_prompt_token_ids_sha256": hashes["prompt_token_ids.json"],
        "source_sparse_activations_sha256": hashes["sparse_activations.json"],
        "source_baselines_sha256": hashes["baselines.json"],
        "all_original_role_widths_preserved": True,
        "source_question_target": "the runner passed, not the overtaking speaker",
        "source_bridge_case_ids": list(BRIDGE_IDS),
        "source_event_safety_case_ids": list(SAFETY_IDS),
        "source_coefficient_comparison_rtol": SOURCE_COEFFICIENT_RTOL,
        "source_coefficient_comparison_atol": SOURCE_COEFFICIENT_ATOL,
        "source_coefficient_comparison_reason": SOURCE_COEFFICIENT_TOLERANCE_REASON,
        "source_h0_tokens_raw_answers_comparison": "exact",
    })
    return selections, baselines, states, values, proof


def diagnostic_asset(baselines):
    cases = factorial_cases()
    for scope, ids in (("source_bridge2", BRIDGE_IDS), ("event_safety4", SAFETY_IDS),
                       ("arithmetic4", NUMERIC_SOURCE_IDS)):
        for case_id in ids:
            old = baselines[case_id]
            source_fields = {key: copy.deepcopy(old.get(key)) for key in (
                "case_id", "pair_id", "family", "target_type", "semantic_group", "condition",
                "split", "source_split", "development_split", "lineage_id", "secondary_types",
                "taxonomy_tags", "dataset", "known_development", "source_screening_status",
            )}
            cases.append({
                "case_id": case_id, "prompt": old["prompt"],
                "correct_answer": old["correct_answer"], "lure_answer": old["lure_answer"],
                "primary_type": old["family"], "semantic_group": old["semantic_group"],
                "condition": "numeric_control" if scope == "arithmetic4" else "diagnostic_control",
                "known_development": True, "dataset": "matched_MAIN_source_control",
                "report_scope": scope, "source_condition": old["condition"],
                "source_fields": source_fields, "source_submitted_prompt_preserved": True,
                "source_target_system_prompt_identical": True,
                "label_role": "original_source_designated_lure" if scope != "arithmetic4"
                              else "numeric_foil_not_cognitive_lure",
                "designated_foil_is_behaviorally_validated_lure": case_id == BRIDGE_IDS[0],
            })
    cases.append({
        "case_id": "race_question_arithmetic_four", "prompt": "What is 2 plus 2?\nAnswer:",
        "correct_answer": "4", "lure_answer": "3", "primary_type": "numeric_control",
        "semantic_group": "race_question_arithmetic_four", "condition": "numeric_control",
        "known_development": True, "dataset": "arithmetic_diagnostic_control",
        "report_scope": "arithmetic4", "label_role": "numeric_foil_not_cognitive_lure",
        "designated_foil_is_behaviorally_validated_lure": False,
    })
    if len(cases) != N_CASES or len({case["case_id"] for case in cases}) != N_CASES:
        raise ValueError("The full18+2+4+4 inventory is required")
    return {
        "schema_version": 1, "cohort_id": PREFIX, "pairs": [], "cases": cases,
        "evaluation_role": ROLE, "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False, "independent_generalization": False,
        "independent_final_test": False, "minimality_claim": False, "type_universal_claim": False,
        "factorial_family": "passed_runner_rank", "n_factorial_semantic_families": 1,
        "n_existing_event_safety_families": 2, "n_factorial_conditions": N_GRID,
        "n_before_event_fact_retrieval_controls": 6,
        "n_source_bridge_controls": N_BRIDGE, "n_event_safety_controls": N_EVENT_SAFETY,
        "n_arithmetic_controls": N_ARITHMETIC, "n_cases": N_CASES,
        "primary_contrast": "question target swapped within identical event/rank facts",
        "freeze_status": "posthoc_recipe_fixed_before_new_cross_grid_responses",
        "interpretation_limit": LIMITATION,
    }


def build_inputs(root, plan, state):
    """Return proposed new file bytes and one job; perform no writes or model calls."""
    selections, baselines, _, _, proof = source63_data(root, plan, state)
    asset = diagnostic_asset(baselines)
    bank = {
        "schema_version": 1, "model_id": width.source.MODEL, "layer": 63,
        "sae_repo_id": width.source.SAE_REPO, "selections": selections,
        "source_provenance": proof, "evaluation_role": ROLE,
        "feature_selection_allowed": False, "feature_reranking_allowed": False,
        "all_original_role_widths_preserved": True, "selection_note": LIMITATION,
    }
    files = {ASSET_PATH: json_bytes(asset), BANK_PATH: json_bytes(bank)}
    provenance = {
        **proof, "cohort_path": ASSET_PATH, "cohort_sha256": sha256(files[ASSET_PATH]),
        "additional_cases_path": ASSET_PATH, "additional_cases_sha256": sha256(files[ASSET_PATH]),
        "feature_bank_path": BANK_PATH, "feature_bank_sha256": sha256(files[BANK_PATH]),
        "evaluation_role": ROLE, "feature_selection_allowed": False,
        "feature_reranking_allowed": False, "target_outcome_selection_allowed": False,
        "gold_answer_routing_allowed": False, "independent_generalization": False,
        "independent_final_test": False, "posthoc_development_recipe": True,
    }
    config = {
        "run": {"name": PREFIX, "job": "sae_type_intervention"},
        "model": {"id": width.source.MODEL, "layer": 63, "dtype": "auto", "device_map": "auto"},
        "sae": {"repo_id": width.source.SAE_REPO, "operation": "suppress",
                "feature_bank_path": BANK_PATH, "fractions": list(FRACTIONS),
                "encode_batch_size": 32, "random_seeds": list(RANDOM_SEEDS),
                "random_match_attempts": 64},
        "generation": {"system_prompt": SYSTEM, "seeds": [SEED], "do_sample": False,
                       "num_beams": 1, "max_new_tokens": 64},
        "probe": {"cohort_path": ASSET_PATH, "additional_cases_path": ASSET_PATH,
                  "include_numeric_controls": False, "include_transfer_probes": False,
                  "evaluate_discovery": False, "discovery_requires_behavior": False,
                  "token_site": "last", "evaluation_role": ROLE,
                  "feature_selection_allowed": False},
        "diagnostic": {"factorial_conditions": N_GRID, "factorial_semantic_families": 1,
                       "before_event_fact_retrieval_controls": 6,
                       "source_bridge_controls": N_BRIDGE, "event_safety_controls": N_EVENT_SAFETY,
                       "arithmetic_controls": N_ARITHMETIC, "all_original_role_widths": True,
                       "recipient_positive_coefficients_only": True,
                       "source_coefficient_comparison_rtol": SOURCE_COEFFICIENT_RTOL,
                       "source_coefficient_comparison_atol": SOURCE_COEFFICIENT_ATOL,
                       "source_coefficient_comparison_reason": SOURCE_COEFFICIENT_TOLERANCE_REASON,
                       "source_h0_tokens_raw_answers_comparison": "exact",
                       "feature_selection_allowed": False, "gold_answer_routing_allowed": False,
                       "automatic_sae_discovery_gate_allowed": False},
        "provenance": provenance, **remote_config(),
    }
    path = "experiments/configs/" + PREFIX + ".toml"
    files[path] = render_toml(config).encode("utf-8")
    entry = job(PREFIX, path, LIMITATION, timeout=3600, dependencies=[SOURCE_ID])
    entry["analysis"] = [{
        "argv": ["{python}", "scripts/append_greedy_race_question_cross_20261006.py",
                 "--analyze-run", "{run_dir}"], "timeout_seconds": 240,
    }]
    entry.update(
        evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
        expected_total_cases=N_CASES, expected_factorial_cases=N_GRID,
        expected_source_bridge_cases=N_BRIDGE, expected_event_safety_cases=N_EVENT_SAFETY,
        expected_arithmetic_cases=N_ARITHMETIC, expected_banks=len(BANK_COUNTS),
        expected_main_case_arms=N_CASES * len(BANK_COUNTS) * len(FRACTIONS),
        feature_selection_allowed=False, independent_generalization=False,
        independent_final_test=False,
    )
    return files, [entry]


def input_inventory(asset):
    cases, tags = additional_case_inputs(asset, existing_ids={})
    return {case.case_id: case for case in cases}, tags


def source_coefficients_match(actual, original):
    """Compare same-h0 source anchors only; never relax actual edit validation."""
    return (
        isinstance(actual, dict) and isinstance(original, dict)
        and set(actual) == set(original)
        and all(width.source.finite(value) and value > 0
                and width.source.finite(original[key]) and original[key] > 0
                and math.isclose(value, original[key], rel_tol=SOURCE_COEFFICIENT_RTOL,
                                 abs_tol=SOURCE_COEFFICIENT_ATOL)
                for key, value in actual.items())
    )


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    """Read-only exact recipe, whole archive, h0, edit and all-control validation."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    plan = plan if plan is not None else json.loads(
        (root / width.width.newer.QUEUE_PATH).read_bytes()
    )
    state = state if state is not None else json.loads(
        (root / width.width.newer.STATE_PATH).read_bytes()
    )
    files, additions = build_inputs(root, plan, state)
    config_bytes = (run_dir / "config.toml").read_bytes()
    entry = additions[0]
    if config_bytes != files[entry["config"]]:
        raise ValueError("Submitted race diagnostic recipe differs from frozen proposal")
    config = tomllib.loads(config_bytes.decode("utf-8"))
    for relative, expected_bytes in files.items():
        if (root / relative).read_bytes() != expected_bytes:
            raise ValueError("Frozen race diagnostic input changed: " + relative)
    validated = validate_provenance_assets(config, root)
    with zipfile.ZipFile(run_dir / "source.zip") as archive:
        for item in validated.values():
            path = Path(item["path"])
            if not path.is_relative_to(root) or sha256(
                archive.read(path.relative_to(root).as_posix())
            ) != item["sha256"]:
                raise ValueError("Submitted archive contains a different frozen input")
    values, _, receipt = verified_payloads(run_dir, REQUIRED)
    asset, bank = json.loads(files[ASSET_PATH]), json.loads(files[BANK_PATH])
    if (not width.source.typed_equal(values["original_cohort.json"], asset)
            or not width.source.typed_equal(values["cohort.json"], asset)):
        raise ValueError("Run did not preserve every diagnostic condition")
    cases, tags = input_inventory(asset)
    values["_receipt"] = receipt
    matrix_proof = width.validate_matrix(values, config, bank, cases=cases, metadata=tags)
    summary, progress = values["summary.json"], values["progress.json"]
    expected_policy = generation_execution_policy(config["generation"])
    expected_policy.update(model_training=False, min_p=None)
    if (summary.get("evaluation_role") != ROLE
            or not width.source.typed_equal(
                values["runtime.json"].get("effective_generation_policy"), expected_policy)
            or not width.source.integer(progress.get("completed"))
            or not width.source.integer(progress.get("total"))
            or progress["completed"] != 168 or progress["total"] != 168
            or matrix_proof["cases"] != N_CASES or matrix_proof["main_case_arms"] != 168):
        raise ValueError("Actual complete28-case/168-arm greedy diagnostic ledger differs")
    for row in values["baselines.json"] + values["responses.json"]:
        if (row.get("known_development") is not True
                or not width.source.integer(row.get("reasoning_tokens"))
                or not width.source.typed_equal(
                    row.get("effective_generation_policy"), expected_policy)
                or not width.source.integer(row.get("layer", 63)) or row.get("layer", 63) != 63):
            raise ValueError("Actual known-DEV/greedy layer coordinates differ")
    if any(not width.source.integer(row.get("layer")) or row["layer"] != 63
           for row in values["responses.json"]):
        raise ValueError("Every actual edited row must retain the explicit L63 coordinate")
    target_states, _ = verified_states(run_dir, values, cases)
    _, source_baselines, source_states, source_values, source_proof = source63_data(
        root, plan, state
    )
    baselines = {row["case_id"]: row for row in values["baselines.json"]}
    for case_id in SOURCE_EXPECTED:
        if (target_states[case_id].dtype != source_states[case_id].dtype
                or not torch.equal(target_states[case_id], source_states[case_id])
                or not source_coefficients_match(
                    values["sparse_activations.json"][case_id],
                    source_values["sparse_activations.json"][case_id])
                or values["prompt_token_ids.json"][case_id]
                != source_values["prompt_token_ids.json"][case_id]
                or baselines[case_id]["raw_text"] != source_baselines[case_id]["raw_text"]):
            raise ValueError(
                "Exact MAIN source h0/tokens/baseline or declared coefficient comparison drifted"
            )
    for case_id, coefficients in values["sparse_activations.json"].items():
        if (not isinstance(coefficients, dict) or any(
                not isinstance(fid, str) or not fid.isdigit() or str(int(fid)) != fid
                or not 0 <= int(fid) < 81920 or not width.source.finite(value) or value <= 0
                for fid, value in coefficients.items())):
            raise ValueError("Actual recipient coefficients require canonical positive feature IDs")
        if tags[case_id]["known_development"] is not True:
            raise ValueError("Every question-cross condition must be explicitly known DEV")
    return {
        "status": "passed", "evaluation_role": ROLE, "layer": 63, **matrix_proof,
        "factorial_conditions": N_GRID, "factorial_semantic_families": 1,
        "before_event_fact_retrieval_controls": 6,
        "source_bridge_controls": N_BRIDGE, "event_safety_controls": N_EVENT_SAFETY,
        "arithmetic_controls": N_ARITHMETIC, "exact_source_h0_controls": len(SOURCE_EXPECTED),
        "all_original_role_widths_preserved": True, "source_provenance": source_proof,
        "independent_generalization": False, "independent_final_test": False,
        "report_scope_counts": dict(Counter(case["report_scope"] for case in asset["cases"])),
        "interpretation_limit": LIMITATION,
    }


def question_cross_matrix(asset, baselines, responses, random_audits):
    originals = {row["case_id"]: row for row in baselines}
    cases = {case["case_id"]: case for case in asset["cases"]}
    controls = {}
    for audit in random_audits:
        key = (audit["case_id"], audit["source_type"], audit["fraction"])
        controls.setdefault(key, []).append({
            "seed": audit["seed"], "matched": audit["matched"],
            "reason": audit.get("reason", "matched" if audit["matched"] else
                                "post_quantization_norm_mismatch"),
        })
    matrix = []
    for row in responses:
        case, baseline = cases[row["case_id"]], originals[row["case_id"]]
        validated = case.get("designated_foil_is_behaviorally_validated_lure", False)

        def label(value):
            if not value["thinking_protocol_ok"]:
                return "protocol_invalid"
            return ("designated_numeric_foil_not_observed_lure"
                    if value["answer_label"] == "lure" and not validated else value["answer_label"])

        attempts = controls.get((row["case_id"], row["source_type"], row["fraction"]), [])
        matrix.append({
            "case_id": row["case_id"], "report_scope": case["report_scope"],
            "semantic_group": case["semantic_group"], "initial_other_rank": case.get(
                "initial_other_rank"), "event_sequence": case.get("event_sequence"),
            "target_role": case.get("target_role", case.get("source_condition", "arithmetic")),
            "correct_answer": case["correct_answer"], "designated_foil": case["lure_answer"],
            "designated_foil_is_behaviorally_validated_lure": validated,
            "feature_bank": row["source_type"], "arm": row["arm"], "fraction": row["fraction"],
            "baseline_label": label(baseline), "after_label": label(row),
            "baseline_raw_text": baseline["raw_text"], "after_raw_text": row["raw_text"],
            "baseline_valid_complete": bool(baseline["valid_complete_answer"]
                                             and baseline["thinking_protocol_ok"]),
            "after_valid_complete": bool(row["valid_complete_answer"]
                                          and row["thinking_protocol_ok"]),
            "baseline_truncated": baseline["hit_max_tokens"],
            "after_truncated": row["hit_max_tokens"],
            "edit_nonzero": row["edit_l2"] > 0, "edit_l2": row["edit_l2"],
            "active_feature_count": row["active_feature_count"],
            "generation_reused_noop": row["generation_reused_noop"],
            "random_active_matched": sum(attempt["matched"] for attempt in attempts),
            "random_active_unavailable": sum(not attempt["matched"] for attempt in attempts),
            "random_active_receipts": sorted(attempts, key=lambda attempt: attempt["seed"]),
        })
    return matrix


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    """Audit first, then write analysis only for this exact new diagnostic job."""
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    values, _, _ = verified_payloads(Path(run_dir), REQUIRED)
    matrix = question_cross_matrix(values["original_cohort.json"], values["baselines.json"],
                                   values["responses.json"], values["random_active_audit.json"])
    from scripts import analyze_overnight_run as analyzer

    result = analyzer.analyze(Path(run_dir))
    result["race_question_cross_audit"] = proof
    result["race_question_cross_matrix"] = matrix
    result["race_question_cross_design"] = {
        "evaluation_role": ROLE, "independent_generalization": False,
        "factorial_conditions": N_GRID, "factorial_semantic_families": 1,
        "before_event_fact_retrieval_controls": 6,
        "source_bridge_controls": N_BRIDGE, "event_safety_controls": N_EVENT_SAFETY,
        "arithmetic_controls": N_ARITHMETIC, "main_case_arms": N_CASES * 3 * 2,
        "all_original_role_widths_preserved": True,
        "foil_policy": "New condition alternate actor ranks are hypotheses, not observed lures.",
        "interpretation_limit": LIMITATION,
    }
    edited = [row for row in matrix if row["arm"] == "suppress"]
    valid = [row for row in edited
             if row["baseline_valid_complete"] and row["after_valid_complete"]]
    raw_signal = result["signals"].get("development_lure_rescue_case_arms", 0)
    result["race_question_cross_generic_designated_foil_signals"] = {
        "development_lure_rescue_case_arms": raw_signal,
    }
    result["signals"]["development_lure_rescue_case_arms"] = sum(
        row["designated_foil_is_behaviorally_validated_lure"] and row["baseline_label"] == "lure"
        and row["after_label"] == "correct" for row in valid
    )
    result["signals"]["race_question_cross_designated_foil_to_correct_case_arms"] = sum(
        row["baseline_label"] == "designated_numeric_foil_not_observed_lure"
        and row["after_label"] == "correct" for row in valid
    )
    result["race_question_cross_scope_summary"] = {}
    for scope in ("factorial18", "source_bridge2", "event_safety4", "arithmetic4"):
        rows = [row for row in edited if row["report_scope"] == scope]
        result["race_question_cross_scope_summary"][scope] = {
            "main_case_arms": len(rows), "distinct_case_ids": len({row["case_id"] for row in rows}),
            "active_main_case_arms": sum(row["edit_nonzero"] for row in rows),
            "baseline_correct_case_arms": sum(
                row["baseline_valid_complete"] and row["baseline_label"] == "correct"
                for row in rows
            ),
            "after_correct_case_arms": sum(row["after_valid_complete"]
                                            and row["after_label"] == "correct" for row in rows),
            "original_correct_harmed_case_arms": sum(
                row["baseline_valid_complete"] and row["baseline_label"] == "correct"
                and (not row["after_valid_complete"] or row["after_label"] != "correct")
                for row in rows
            ),
            "unavailable_random_active_attempts": sum(
                row["random_active_unavailable"] for row in rows
            ),
            "interpretation": "Repeated bank/strength arms are not independent semantic families.",
        }
    analyzer.atomic_json(Path(run_dir) / "analysis.json", result)
    return {"run": result["run_name"], "audit": proof, "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False, write_inputs=False):
    """Proposal by default; explicit write_inputs or apply is required for any write."""
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / width.width.newer.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan.get("deadline") != state.get("deadline"):
        raise ValueError("Queue/source state deadline differs")
    files, additions = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    for relative, content in files.items():
        if (root / relative).exists() and (root / relative).read_bytes() != content:
            raise ValueError("Changed frozen race diagnostic input: " + relative)
    if write_inputs or apply:
        for relative, content in files.items():
            save_fixed(root / relative, content)
        for entry in additions:
            validate_provenance_assets(tomllib.loads(files[entry["config"]].decode()), root)
        validate_plan(proposed, root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during source preparation")
    validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
    if apply:
        atomic_json(queue_path, proposed)
    return {"applied": apply, "inputs_written": bool(write_inputs or apply),
            "new_jobs": additions, "proposed_files": list(files),
            "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(proposed["jobs"]), "cases": N_CASES, "main_case_arms": 168,
            "evaluation_role": ROLE, "independent_generalization": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / width.width.newer.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / width.width.newer.STATE_PATH)
    parser.add_argument("--prepare", action="store_true", help="Save proposed new input files only")
    parser.add_argument("--apply", action="store_true", help="Save inputs and append the queue")
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.audit_run is not None and args.analyze_run is not None:
        parser.error("Choose audit or analyze, not both")
    if ((args.audit_run is not None or args.analyze_run is not None)
            and (args.prepare or args.apply)):
        parser.error("Audit/analysis cannot prepare or append inputs")
    result = (analyze_run(args.analyze_run) if args.analyze_run is not None else
              audit_run(args.audit_run) if args.audit_run is not None else
              prepare(args.queue, state_path=args.state, apply=args.apply,
                      write_inputs=args.prepare))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
