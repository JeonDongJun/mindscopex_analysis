"""Prepare frozen-bank causal checks on the original two eligible DEV pairs."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    verified_payloads,
)
from scripts.append_greedy_discovered_transfer_20261006 import (  # noqa: E402
    SOURCE_IDS,
    STATE_PATH,
    VERIFIED_FILES,
    SourceUnavailable,
    sha256,
    verified_source,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    append_only,
    save_new_config,
)
from scripts.build_greedy_research_queue_20261006 import SEED, job  # noqa: E402

ROLE = "exploratory_development_source_causal_check"
PREFIX = "research_20261006_greedy_discovered"
PAIR_IDS = (
    "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1",
    "canonical_traps_v1::race_third",
)
EXPECTED_SUPPORT = {
    "premise": "already_dead_cat", "role": "passed_runner_rank",
}
NUMERIC_IDS = tuple("numeric_control_" + name for name in (
    "subtract_zero", "add_fifty", "add_two", "add_three", "add_seven", "multiply_twelve",
))


def source_inputs(root, layer, plan, state):
    """Validate the already manifested selection support, not new outcome rankings."""
    root = Path(root).resolve()
    provenance, config = verified_source(root, layer, plan, state)
    run = root / provenance["source_run_directory"]
    data, hashes, receipt = verified_payloads(
        run, (*VERIFIED_FILES, "behavior_inventory.json")
    )
    if receipt["archive_sha256"] != provenance["source_archive_sha256"]:
        raise ValueError("Source archive changed during source support verification")
    if config["probe"].get("evaluate_discovery") is not False:
        raise ValueError("This check fills the source discovery cases previously not intervened on")
    inventory = data["behavior_inventory.json"]
    cohort = data["original_cohort.json"]
    selections = data["selected_features.json"]
    if not isinstance(inventory, list):
        raise ValueError("Original behavior inventory must be a list")
    eligible = [row for row in inventory
                if row.get("split") == "discovery" and row.get("behavior_eligible") is True]
    if len(eligible) != 2 or {row.get("pair_id") for row in eligible} != set(PAIR_IDS):
        raise ValueError("Original eligible discovery support must be exactly frozen cat/race "
                         "pairs")
    by_pair = {pair["pair_id"]: pair for pair in cohort["pairs"]}
    if len(by_pair) != len(cohort["pairs"]):
        raise ValueError("Duplicate source cohort pair IDs")
    chosen = [by_pair[identifier] for identifier in PAIR_IDS]
    nonempty = {name for name, selection in selections.items() if selection["members"]}
    if nonempty != set(EXPECTED_SUPPORT):
        raise ValueError("Expected the two original nonempty premise/role banks")
    for pair in chosen:
        primary, group = pair["primary_type"], pair["semantic_group"]
        records = [row for row in eligible if row["pair_id"] == pair["pair_id"]]
        selected = selections[primary]
        if (
            pair["split"] != "discovery" or pair.get("known_development") is not True
            or EXPECTED_SUPPORT.get(primary) != group
            or records[0].get("primary_type") != primary
            or records[0].get("semantic_group") != group
            or records[0].get("trap_n") != 1 or records[0].get("trap_lure") != 1
            or records[0].get("clean_n") != 1 or records[0].get("clean_correct") != 1
            or selected.get("discovery_groups") != [group]
            or selected.get("n_discovery_groups") != 1
            or selected.get("n_discovery_pairs") != 1
            or selected.get("require_behavior") is not True
            or len(selected["members"]) != 6
        ):
            raise ValueError("Original pair/feature support differs from its frozen manifest")
        if pair["trap"]["correct_answer"] != pair["clean"]["correct_answer"]:
            raise ValueError("The original paired cases must retain their same correct answer")
    pair_case_ids = [pair[condition]["case_id"]
                     for pair in chosen for condition in ("trap", "clean")]
    target_ids = [*pair_case_ids, *NUMERIC_IDS]
    baseline_index = {row["case_id"]: row for row in data["baselines.json"]}
    if len(baseline_index) != len(data["baselines.json"]):
        raise ValueError("Duplicated original greedy baselines")
    for identifier in target_ids:
        row = baseline_index.get(identifier)
        if (row is None or row.get("seed") != SEED or row.get("enable_thinking") is not False
                or row.get("valid_complete_answer") is not True
                or row.get("model_id") != config["model"]["id"]):
            raise ValueError("Source target baseline missing, invalid, or from a different decode")
    for pair in chosen:
        for condition, label in (("trap", "lure"), ("clean", "correct")):
            case = pair[condition]
            row = baseline_index[case["case_id"]]
            if (row.get("prompt") != case["prompt"] or row.get("evaluation_label") != label
                    or row.get("correct_answer") != case["correct_answer"]
                    or row.get("lure_answer") != case["lure_answer"]):
                raise ValueError("Frozen cat/race source prompts/labels do not match baselines")
    if any(baseline_index[identifier].get("evaluation_label") != "correct"
           for identifier in NUMERIC_IDS):
        raise ValueError("Original arithmetic preservation baselines must all be correct")
    provenance.update(
        source_behavior_inventory_sha256=hashes["behavior_inventory.json"],
        same_source_system_prompt=True, same_source_cases_and_seed=True,
        discovery_cases_previously_intervened=False, source_target_prompt_transfer=False,
        original_eligible_pairs=2, original_eligible_semantic_groups=2,
    )
    return provenance, config, cohort, target_ids


def build_jobs(root, plan, state):
    root = Path(root).resolve()
    additions, skipped = [], []
    for layer in (47, 55):
        try:
            source, original, cohort, case_ids = source_inputs(root, layer, plan, state)
        except SourceUnavailable as exc:
            skipped.append({"source_job_id": SOURCE_IDS[layer], "reason": str(exc)})
            continue
        name = f"{PREFIX}_l{layer}_source_check"
        prefix = "experiments/assets/greedy_20261006_discovered_source_l" + str(layer)
        cohort_path, case_path = prefix + "_cohort.json", prefix + "_cases.json"
        selection = {
            "case_ids": case_ids, "pair_ids": list(PAIR_IDS), "evaluation_role": ROLE,
            "selection_basis": "Exactly the manifested original discovery support plus arithmetic.",
            "feature_selection_allowed": False, "independent_generalization": False,
        }
        save_fixed(root / cohort_path, json_bytes(cohort))
        save_fixed(root / case_path, json_bytes(selection))
        config = copy.deepcopy(original)
        config["run"] = {"name": name, "job": "sae_type_intervention"}
        # Preserve the exact legacy source system prompt and original single greedy seed.
        config["generation"] = copy.deepcopy(original["generation"])
        config["probe"] = {
            "cohort_path": cohort_path, "case_selection_path": case_path,
            "include_numeric_controls": True, "include_transfer_probes": False,
            "evaluate_discovery": True, "discovery_requires_behavior": False,
            "token_site": "last", "evaluation_role": ROLE,
        }
        for key in ("top_n_per_type", "min_group_support", "external_features_path",
                    "frozen_feature_ids", "frozen_feature_path"):
            config["sae"].pop(key, None)
        config["sae"].update(
            feature_bank_path=source["feature_bank_path"], fractions=[0.25, 0.5, 1.0],
            random_seeds=[19101, 19102, 19103], random_match_attempts=64, operation="suppress",
        )
        provenance = {
            **source, "evaluation_role": ROLE,
            "cohort_path": cohort_path, "cohort_sha256": sha256((root / cohort_path).read_bytes()),
            "case_selection_path": case_path,
            "case_selection_sha256": sha256((root / case_path).read_bytes()),
            "feature_selection_allowed": False, "feature_reranking_allowed": False,
            "fresh_outcomes_read_for_selection": False, "independent_generalization": False,
            "coefficient_rule": (
                "Remove only each recipient's own currently active positive SAE value."
            ),
            "cross_type_application": "Both original premise and role banks on both source pairs.",
            "interpretation_limit": (
                "Two known DEVELOPMENT source pairs, each supplying one semantic group for its "
                "bank. This fills the source-causal check omitted by evaluate_discovery=false; "
                "it is not transfer, an independent test, or confirmation of four-type features. "
                "Normal arithmetic and both clean counterparts are preservation controls."
            ),
        }
        config["provenance"] = provenance
        entry = job(
            name, save_new_config(root, name, config),
            "Frozen original two-type banks cross-applied to the exact eligible cat/race DEV "
            "source pairs and six arithmetic cases, preserving the discovery prompt/seed.",
            timeout=3600, dependencies=[SOURCE_IDS[layer]],
        )
        entry.update(
            evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
            expected_pair_cases=4, expected_arithmetic_cases=6, expected_total_cases=10,
            expected_main_case_arms=60, expected_nonempty_feature_sets=2,
            feature_selection_allowed=False, feature_reranking_allowed=False,
            independent_generalization=False,
        )
        additions.append(entry)
    return additions, skipped


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before = queue_path.read_bytes()
    plan = json.loads(before)
    if not state_path.is_file():
        return {"applied": False, "new_jobs": [], "added_job_ids": [],
                "skipped": [{"reason": "source_state_missing"}]}
    state_before = state_path.read_bytes()
    state = json.loads(state_before)
    if state.get("deadline") != plan["deadline"]:
        raise ValueError("Source state/queue deadlines disagree")
    additions, skipped = build_jobs(root, plan, state)
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != before or state_path.read_bytes() != state_before:
        raise ValueError("Queue/state changed during preparation; use a new snapshot")
    if apply and additions:
        atomic_json(queue_path, updated)
    return {
        "applied": bool(apply and additions), "new_jobs": additions, "skipped": skipped,
        "added_job_ids": [entry["id"] for entry in additions],
        "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(updated["jobs"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true", help="Explicitly append; no GPU calls")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, state_path=args.state, apply=args.apply),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
