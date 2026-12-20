"""Reorder waiting work without changing experiments or interrupting live kernels."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)

PRIORITY_SUFFIXES = (
    "cat_norm_full24",
    "cat_norm_loo74064",
    "cat_norm_loo638",
    "cat_norm_loo24971",
    "cat_remaining_chunk01",
    "cat_remaining_chunk02",
    "discovered_l47_source_check",
    "discovered_l55_source_check",
    "l55_matched_main_anchor",
    "l55_top24_decompose",
    "cat_number_suppress",
    "cat_number_amplify",
    "l47_premise_decompose",
    "new_types_l55_discovery",
    "new_types_l47_discovery",
    "discovered_l55_fresh_transfer",
    "discovered_l47_fresh_transfer",
    "l55_type_matrix",
    "l47_type_matrix",
    "fresh_l55_transfer",
    "fresh_l47_transfer",
    "fresh_behavior_27b_4096",
    "fresh_behavior_9b_4096",
    "fresh_behavior_27b_8192_retry",
    "fresh_behavior_9b_8192_retry",
    "new_types_l31_discovery",
    "new_types_l39_discovery",
    "new_types_l63_discovery",
    "discovered_l31_reused_transfer",
    "discovered_l39_reused_transfer",
    "discovered_l63_reused_transfer",
    "candidate_width_l47",
    "candidate_width_l55",
    "candidate_width_l31",
    "candidate_width_l39",
    "candidate_width_l63",
    "l55_true_output_sensitivity",
    "l55_true_output_sensitivity_metadata_retry",
    "l55_true_output_sensitivity_path_diagnostic",
    "l55_true_output_sensitivity_cache_protocol_repair",
    "l55_precision_bridge",
    "l55_precision_bridge_transport_retry",
    "9b_loader_metadata_diagnostic",
    "l55_strength_precision_curve",
    "9b_counterfactual_type_screen",
    "9b_clean_clarification_screen",
    "9b_structural_numeric_screen_c01",
    "9b_structural_numeric_screen_c02",
    "9b_structural_numeric_screen_c03",
    "9b_structural_numeric_screen_v2_c01",
    "9b_structural_numeric_screen_v2_c02",
    "9b_structural_numeric_screen_v2_c03",
    "l55_cat_component_precision_c01",
    "l55_cat_component_precision_c02",
    "l55_cat_component_precision_c03",
    "l55_cat_component_precision_c01_transport_retry",
    "l55_cat_component_precision_c02_transport_retry",
    "l55_cat_component_precision_c03_transport_retry",
    "9b_structural_sae_l15_encode",
    "9b_structural_sae_l23_encode",
    "9b_structural_sae_l27_encode",
    "9b_cached_type_preflight_l15",
    "9b_cached_type_preflight_l23",
    "9b_cached_type_preflight_l27",
    "9b_cached_type_preflight_l31",
    "9b_cached_type_causal_l15",
    "9b_cached_type_causal_l23",
    "9b_cached_type_causal_l27",
    "9b_cached_type_causal_l31",
    "l55_fixed_direction_transfer_relation",
    "l55_fixed_direction_transfer_role",
    "l55_fixed_direction_transfer_premise",
    "l55_fixed_direction_transfer_familiar",
    "sae_9b_base_to_post_preflight",
    "9b_prompt_budget_cross",
    "cat_question_cross_suppress",
    "cat_question_cross_amplify",
    "cat_main_loo3",
    "cat_main_norm_reduction",
    "race_question_cross_l63",
    "width_reused_transfer_l47",
    "width_reused_transfer_l55",
    "width_reused_transfer_l31",
    "width_reused_transfer_l39",
    "width_reused_transfer_l63",
    "crt_format_equivalent_decimals_on",
    "crt_format_equivalent_decimals_off",
    "crt_format_relaxed_instruction_on",
    "crt_format_relaxed_instruction_off",
    "hagendorff_clean_gate_27b_4096",
    "hagendorff_clean_gate_9b_4096",
    "hagendorff_clean_gate_27b_8192_retry",
    "hagendorff_clean_gate_9b_8192_retry",
    "hagendorff_27b_c01_off64",
    "hagendorff_27b_c02_off64",
    "hagendorff_27b_c03_off64",
    "hagendorff_27b_c04_off64",
    "hagendorff_27b_c05_off64",
    "hagendorff_27b_c06_off64",
    "hagendorff_transfer_l47_c01",
    "hagendorff_transfer_l55_c01",
    "hagendorff_transfer_l47_c02",
    "hagendorff_transfer_l55_c02",
    "hagendorff_transfer_l47_c03",
    "hagendorff_transfer_l55_c03",
)
PREFIX = "research_20261006_greedy_"


def prioritize(plan: dict, state: dict) -> dict:
    """Keep started jobs first; promote causal work among jobs not yet started."""
    result = copy.deepcopy(plan)
    jobs = result["jobs"]
    original = {job["id"]: fingerprint(job) for job in jobs}
    if len(original) != len(jobs):
        raise ValueError("Duplicate job IDs")
    waiting = {"pending", "retry_wait"}
    started = []
    pending = []
    for job in jobs:
        prior = state.get("jobs", {}).get(job["id"])
        if prior and prior.get("fingerprint") not in {None, original[job["id"]]}:
            raise ValueError(f"Existing experiment changed: {job['id']}")
        (pending if not prior or prior.get("status") in waiting else started).append(job)
    ranks = {PREFIX + suffix: rank for rank, suffix in enumerate(PRIORITY_SUFFIXES)}
    pending.sort(key=lambda job: ranks.get(job["id"], len(ranks)))
    result["jobs"] = started + pending
    if {job["id"]: fingerprint(job) for job in result["jobs"]} != original:
        raise AssertionError("Reordering changed an experiment")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    path = ROOT / "experiments/queues/greedy_20261006.json"
    original_bytes = path.read_bytes()
    plan = json.loads(original_bytes)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state.get("deadline") != plan["deadline"]:
        raise ValueError("State and plan deadlines must match")
    result = validate_plan(prioritize(plan, state), ROOT)
    if path.read_bytes() != original_bytes:
        raise ValueError("Queue changed during preparation")
    if args.apply:
        atomic_json(path, result)
    pending = [job["id"] for job in result["jobs"]
               if state["jobs"].get(job["id"], {}).get("status", "pending")
               in {"pending", "retry_wait"}]
    print(json.dumps({"applied": args.apply, "job_definitions_unchanged": True,
                      "jobs": len(result["jobs"]), "next_waiting_jobs": pending[:15]}))


if __name__ == "__main__":
    main()
