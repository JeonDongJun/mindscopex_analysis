"""Fresh ON8192 evidence beside unchanged ON4096/OFF source rows and gates.

This is a separately selected discovery regime, not a repaired four-model
benchmark. Only original OFF states may enter a later SAE contrast.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import plan_targeted_feature_followups_recovered_20261007 as original  # noqa: E402
from scripts import prepare_targeted_reasoning_budget_followup_v2_20261007 as budget  # noqa: E402

SCRIPT_PATH = "scripts/plan_targeted_budget_composite_20261007.py"
PROTOCOL = "separate_ON8192_recovery_with_unchanged_original_OFF_state_DISC_contrast_v1"
GATES = {
    "lure": "A_designated_foil_budget_extended_recoverable",
    "other": "B_OTHER_budget_extended_recoverable",
}
PINNED_SUPPORT = {
    "scripts/plan_targeted_feature_followups_recovered_20261007.py":
        "e95ac9d865e3b34995e38e6aea624ee79d4f80b0f487fae77c05111ea83f418a",
    budget.SCRIPT_PATH: "373e277e03901205ec6c1ea4c37b492e88ab9154d118c9a3d1f697031ab0c480",
    budget.JOB_PATH: "cc0cea41c424aced189ee1d32a2cfa8f2e8073a9e557b2d47999ef82ec6b0669",
}
collect_source = original.collect_source
digest, encoded, typed_equal = original.digest, original.encoded, original.typed_equal
repository_run, write_report = original.repository_run, original.write_report
MODEL, LAYERS, BLOCK = original.MODEL, original.LAYERS, original.BLOCK
LIMIT = (
    "Outcome-conditioned ON8192 discovery follow-up, separate from original ON4096. "
    "Original rows, original behavior_gate=None, source workflow failure, and 4096 "
    "accuracy remain unchanged. Candidate fitting uses only original OFF trap/clean "
    "states; never ON8192 hidden states, heldout, counterfactuals, or steering outcomes. "
    "One family is exploratory, not a generic intuition feature. Actual OFF13 and "
    "gold10 share first token1: the existing first-token J endpoint is inapplicable."
)


def provenance(*, root=ROOT):
    root = Path(root)
    original.adapter_provenance(root=root)
    budget.verify_frozen_support(root)
    for path, expected in PINNED_SUPPORT.items():
        if digest((root / path).read_bytes()) != expected:
            raise ValueError("Frozen_composite_support_changed")
    return {
        "protocol": PROTOCOL,
        "source_code_sha256": {
            path: digest((root / path).read_bytes()) for path in (SCRIPT_PATH, *PINNED_SUPPORT)
        },
        "fresh_FULL_audits_required": True,
        "cached_sidecars_are_authority": False,
        "original_rows_gates_globals_modified": False,
        "GPU_calls": 0, "queue_writes": 0, "state_writes": 0,
    }


def _verified_bytes(run, filename, sha):
    raw = (run / filename).read_bytes()
    if digest(raw) != sha:
        raise ValueError("Fresh_FULL_artifact_changed_after_audit")
    return raw


def _followup_workflow(run, config, *, root=ROOT, plan=None, state=None):
    if (plan is None) != (state is None):
        raise ValueError("Queue_state_must_be_supplied_together")
    if state is None:
        return {"status": "not_supplied", "controller_success_inferred": False}
    entries = [entry for entry in plan["jobs"] if entry["id"] == config["run"]["name"]]
    if len(entries) != 1:
        raise ValueError("Unique_actual_followup_routing_required")
    entry, prior = entries[0], state["jobs"].get(entries[0]["id"], {})
    if (
        prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
        or budget.routing.resolve_run(prior.get("run_dir"), root=root) != run
        or (Path(root) / entry["config"]).read_bytes() != (run / "config.toml").read_bytes()
    ):
        raise ValueError("Actual_successful_followup_routing_required")
    return {"status": prior["status"], "fingerprint": prior["fingerprint"],
            "controller_success_inferred": False, "state_modified": False}


def read_budget(run_dir, *, root=ROOT, plan=None, state=None):
    """Always rerun the scientific FULL/source/native/head/all4096-prefix audit."""
    root = Path(root).resolve()
    run = repository_run(run_dir, root)
    proof = budget.audit_run(run, root=root, plan=plan, state=state)
    if (proof.get("status") != "verified_complete_recovered_typepilot_separate_ON8192_followup"
            or proof.get("FULL_all_member_hashes_verified") is not True):
        raise ValueError("Fresh_exact_budget_FULL_authority_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset = budget.load_inputs(config, root=root)
    if (config["model"]["id"] != MODEL
            or asset["source_dataset_sha256"] != original.recovery.ASSET_SHA):
        raise ValueError("Only_pinned_27B_exact_typepilot_budget_composite_supported")
    rows = json.loads(_verified_bytes(
        run, "artifacts/baselines.json", proof["file_sha256"]["baselines.json"]))
    _verified_bytes(run, "artifacts.zip", proof["archive_sha256"])
    return {
        "run_directory": run.relative_to(root).as_posix(),
        "config_sha256": digest((run / "config.toml").read_bytes()),
        "source_zip_sha256": digest((run / "source.zip").read_bytes()),
        "audit": proof, "asset": asset, "rows": rows,
        "workflow": _followup_workflow(run, config, root=root, plan=plan, state=state),
    }


def _source_data(report, *, root=ROOT):
    """Read only exact bytes bound to the just-computed original FULL proof."""
    cases, rows, ownership = {}, {}, {}
    for record in report["sources"]:
        if record["status"] != "verified_FULL_behavior_and_cached_states":
            continue
        if (record["asset_path"] != original.recovery.ASSET
                or record["dataset_sha256"] != original.recovery.ASSET_SHA):
            raise ValueError("Only_original_typepilot96v2_FULL_sources_supported")
        run = repository_run(record["run_directory"], Path(root).resolve())
        proof = record["fresh_source_auditor_proof"]["family_collision_recovery"]
        current_cases = json.loads(_verified_bytes(
            run, "artifacts/case_metadata.json",
            proof["FULL_all_member_sha256"]["case_metadata.json"]))
        current_rows = json.loads(_verified_bytes(
            run, "artifacts/baselines.json", proof["FULL_all_member_sha256"]["baselines.json"]))
        for case in current_cases:
            cid = case["case_id"]
            if cid in cases:
                raise ValueError("Duplicate_original_OFF_source_case")
            cases[cid], ownership[cid] = case, record
        for row in current_rows:
            key = row["case_id"], row["enable_thinking"]
            if key in rows:
                raise ValueError("Duplicate_original_source_mode")
            rows[key] = row
    return cases, rows, ownership


def _compose(report, packets, cases, rows, ownership):
    """Explicit extension, never replacement of original rows or pair gates."""
    original_report = copy.deepcopy(report)
    cohorts = copy.deepcopy(report["cohorts"])
    index = {pair["pair_id"]: (cohort, pair)
             for cohort in cohorts for pair in cohort["paired_gates"]}
    eligible, seen = [], set()
    all_followups = []
    for packet in packets:
        asset_cases = {case["case_id"]: case for case in packet["asset"]["cases"]}
        all_followups.append({
            "run_directory": packet["run_directory"],
            "archive_sha256": packet["audit"]["archive_sha256"],
            "config_sha256": packet["config_sha256"],
            "source_zip_sha256": packet["source_zip_sha256"],
            "workflow": packet["workflow"], "audit": packet["audit"],
        })
        for row in packet["rows"]:
            cid = row["case_id"]
            if cid in seen:
                raise ValueError("Repeated_followup_case_no_posthoc_choice")
            seen.add(cid)
            candidate = asset_cases[cid]
            if cid not in cases or candidate["pair_id"] not in index:
                raise ValueError("Budget_recipient_must_belong_to_original_FULL_cohort")
            case, source = cases[cid], ownership[cid]
            if any(not typed_equal(candidate.get(key), value) for key, value in case.items()):
                raise ValueError("Original_frozen_semantic_case_metadata_changed")
            cohort, pair = index[case["pair_id"]]
            source_evidence = candidate["source_evidence"]
            if (source_evidence["run_dir"] != source["run_directory"]
                    or source_evidence["archive_sha256"] != source["archive_sha256"]
                    or source_evidence["source_zip_sha256"] != source["source_zip_sha256"]
                    or source_evidence["config_sha256"] != source["source_config_sha256"]):
                raise ValueError("Budget_original_FULL_source_identity_changed")
            off, on = rows[cid, False], rows[cid, True]
            clean = rows[pair["clean_case_id"], False]
            if (not typed_equal(off, candidate["source_trap_OFF64"])
                    or not typed_equal(on, candidate["source_trap_ON4096"])
                    or not typed_equal(clean, candidate["source_clean_OFF64"])):
                raise ValueError("No_original_OFF_ON4096_row_substitution_allowed")
            if (case["split"] != "discovery" or case["condition"] != "trap"
                    or pair["behavior_gate"] is not None
                    or off["valid_complete_answer"] is not True
                    or off["answer_label"] not in GATES
                    or clean["valid_complete_answer"] is not True
                    or clean["answer_label"] != "correct"
                    or on["hit_max_tokens"] is not True
                    or on["answer_label"] != "truncated"):
                raise ValueError(
                    "Prospective_original_DISC_wrong_clean_correct_4k_truncation_required")
            if (not typed_equal(row["prefix_comparison"]["source_prefix_tokens"], 4096)
                    or not typed_equal(row["prefix_comparison"]["compared_tokens"], 4096)
                    or row["prefix_comparison"]["prefix_bit_exact"] is not True
                    or row["prefix_comparison"]["first_mismatch_index"] is not None
                    or not typed_equal(row["first_head_logits"], on["first_head_logits"])
                    or row["first_head_input_sha256"] != on["first_head_input_sha256"]):
                raise ValueError("Exact_original_ON_head_and_all4096_prefix_required")
            if row["followup_outcome"] != "recovered_correct":
                continue
            if (row["valid_complete_answer"] is not True
                    or row["answer_label"] != "correct"
                    or original.numeric_generated_output(row["answer"])
                    != original.numeric(case["correct_answer"])):
                raise ValueError("Actual_completed_whole_answer_recovery_required")
            ready = (cohort["all_cohort_cases_FULL_verified"] is True
                     and pair["whole_family_FULL_collected"] is True)
            item = {**copy.deepcopy(pair),
                "original_behavior_gate": None,
                "extended_behavior_gate": GATES[off["answer_label"]],
                "budget_composite_candidate": ready,
                "source_budget": 4096, "followup_budget": 8192,
                "original_rows_modified": False,
                "original_ON4096_retained_as_truncated": True,
                "fit_state_mode": "original_OFF_only",
                "budget_evidence": {
                    "run_directory": packet["run_directory"],
                    "archive_sha256": packet["audit"]["archive_sha256"],
                    "source_zip_sha256": packet["source_zip_sha256"],
                    "source_OFF_answer": off["answer"], "new_ON8192_answer": row["answer"],
                    "row": copy.deepcopy(row),
                },
                "first_token_J_endpoint_applicable":
                    off["generated_token_ids"][0] != clean["generated_token_ids"][0],
                "automatic_causal_execution_allowed": False,
            }
            eligible.append((cohort, item))
    for cohort in cohorts:
        pairs = [item for parent, item in eligible if parent is cohort]
        cohort["composite_pairs"] = pairs
        authority = {
            "protocol": PROTOCOL, "source_dataset_sha256": cohort["dataset_sha256"],
            "source_model_regime_key": cohort["model_regime"]["key"],
            "original_source_run_directories": cohort["source_runs"],
            "original_behavior_gates_unchanged": True,
            "original_rows_modified": False, "whole96_required_before_SAE_load": True,
            "all_cohort_cases_FULL_verified": cohort["all_cohort_cases_FULL_verified"],
            "budget_source_runs": all_followups, "composite_pairs": copy.deepcopy(pairs),
            "heldout_CF_or_steering_outcomes_used_for_selection": False,
            "fit_state_mode": "original_OFF_only", "combine_with_ON4096_accuracy_allowed": False,
        }
        authority["authority_sha256"] = digest(encoded(authority))
        cohort["budget_composite_authority"] = authority
    return {
        "schema_version": 1, "status": "separate_budget_composite_plan_only",
        "model_id": MODEL, "original_behavior_plan": original_report,
        "sources": copy.deepcopy(report["sources"]), "cohorts": cohorts,
        "budget_source_runs": all_followups,
        "eligible_composite_pairs": sum(p["budget_composite_candidate"] for _, p in eligible),
        "positive_recovered_pairs_waiting_whole96": sum(
            not p["budget_composite_candidate"] for _, p in eligible),
        "original_rows_gates_modified": False, "ON8192_hidden_states_used": False,
        "heldout_CF_used_for_selection": False, "feature_fit_performed": False,
        "common_four_model_metric_allowed": False,
        "GPU_calls": 0, "queue_writes": 0, "state_writes": 0,
        "interpretation_limit": LIMIT,
    }


def plan_runs(run_dirs, *, budget_run_dirs, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    own_proof = provenance(root=root)
    runs, followups = list(run_dirs), list(budget_run_dirs)
    if len(set(followups)) != len(followups) or not followups:
        raise ValueError("Unique_nonempty_actual_budget_FULL_sources_required")
    report = original.plan_runs(runs, root=root, plan=plan, state=state)
    packets = [read_budget(p, root=root, plan=plan, state=state) for p in followups]
    cases, rows, ownership = _source_data(report, root=root)
    result = _compose(report, packets, cases, rows, ownership)
    result["adapter_provenance"] = own_proof
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--budget-run", action="append", default=[])
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = plan_runs(args.run, budget_run_dirs=args.budget_run,
                       plan=json.loads(args.queue.read_bytes()) if args.queue else None,
                       state=json.loads(args.state.read_bytes()) if args.state else None)
    if args.output:
        write_report(args.output, report)
    print(encoded(report).decode(), end="")


if __name__ == "__main__":
    main()
