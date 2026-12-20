"""Read-only CPU presentation export from the strict dose FULL audit and sealed receipt."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from mindscopex_analysis import j_guided_disc_dose as dose  # noqa: E402
from scripts import export_targeted_causal_presentation_20261007 as previous  # noqa: E402
from scripts import prepare_targeted_j_guided_disc_dose_20261007 as auditor  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_j_guided_dose_presentation_20261007.py"
STATUS = "verified_FULL_native_BF16_DISC_fixed_dose_development"
DEFAULT_OUTPUT = "results/analysis/presentation/2026-10-07/j_guided_dose"


def head_values(row, endpoint):
    if row is None:
        return {"wrong_first1_minus_gold7_known": False, "wrong_first1_minus_gold7": None}
    head = row["first_head_logits"]
    wrong, correct = (
        endpoint["observed_wrong"]["first_token_id"],
        endpoint["correct"]["first_token_id"],
    )
    if head["correct_first_token_id"] != correct:
        raise ValueError("Native_head_gold_endpoint_changed")
    known = head["global_argmax_token_id"] == wrong
    return {
        "wrong_first1_minus_gold7_known": known,
        "wrong_first1_minus_gold7": (
            head["global_max_logit"] - head["correct_first_logit"] if known else None
        ),
        "correct_first_logit": head["correct_first_logit"],
        "global_max_logit": head["global_max_logit"],
        "global_argmax_token_id": head["global_argmax_token_id"],
        "global_argmax_tie_count": head["global_argmax_tie_count"],
        "designated_foil3_not_used_as_wrong1_proxy": True,
        "whole_answer_probability": False,
    }


def presentation_data(proof, config, asset, rows, attempts, *, workflow):
    if proof.get("status") != STATUS or any(
        proof.get(k) is not True
        for k in (
            "technical_completed",
            "causal_protocol_gate",
            "identity_passed",
            "source_replay_passed",
            "source_weight_identity_passed",
            "restoration_passed",
            "FULL_all_member_hashes_verified",
        )
    ):
        raise ValueError("Actual_strict_COMPLETE_dose_FULL_audit_required")
    dose.validate_cases(asset["cases"])
    if (
        config["model"]["id"] != auditor.scanner.MODEL
        or config["model"]["dtype"] != "bfloat16"
        or config["generation"]["do_sample"] is not False
        or config["generation"]["enable_thinking"] is not False
        or config["generation"]["max_new_tokens"] != 64
        or config["generation"]["seeds"] != [42]
        or config["causal"]["alpha_grid"] != list(dose.DOSES)
    ):
        raise ValueError("Separate_native27B_BF16_OFF64_fixed_grid_scope_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    if len(lookup) != len(rows) or set(lookup) != {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] in {"completed", "aliased"}
    }:
        raise ValueError("One_audited_response_per_available_dose_slot_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    endpoint = asset["reference_asset"]["J_source_diagnostic"]["endpoint"]["endpoints"]
    condition_rows = []
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        row, baseline = lookup.get((cid, arm)), lookup[cid, "baseline"]
        geometry = attempt.get("control_geometry", {})
        condition_rows.append(
            {
                "case_id": cid,
                "condition": cases[cid]["condition"],
                "arm": arm,
                "alpha": geometry.get("alpha"),
                "status": attempt["status"],
                "observed_baseline_answer": baseline["answer"],
                "observed_answer": row["answer"] if row else None,
                "answer_label": row["answer_label"] if row else "unavailable",
                "correct_answer": cases[cid]["correct_answer"],
                "raw_text_verbatim": row["raw_text"] if row else None,
                "generation_calls": row["generation_calls"] if row else 0,
                "alias_of_condition_key": row.get("alias_of_condition_key") if row else None,
                "actual_edit_l2": row["actual_edit_l2"] if row else None,
                "quantized_noop": row["actual_edit_l2"] == 0 if row else None,
                "active_positive_features": len(geometry.get("active_features", [])),
                "h0_sha256": row["h0_sha256"] if row else None,
                "applied_post_sha256": row["observed_post_sha256"] if row else None,
                **head_values(row, endpoint),
            }
        )
    reference_rows = []
    for row in asset["reference_rows"]:
        reference_rows.append(
            {
                "case_id": row["case_id"],
                "condition": cases[row["case_id"]]["condition"],
                "alpha": 1.25,
                "arm": row["arm"],
                "observed_answer": row["answer"],
                "answer_label": row["answer_label"],
                "raw_text_verbatim": row["raw_text"],
                "generation_calls_in_this_dose_experiment": 0,
                "source_archived_generation_calls": row["generation_calls"],
                "source_J_FULL_archive_sha256": asset["reference_FULL"]["archive_sha256"],
                "h0_sha256": row["h0_sha256"],
                "applied_post_sha256": row["observed_post_sha256"],
                "actual_edit_l2": row["actual_edit_l2"],
                **head_values(row, endpoint),
            }
        )
    selection = dose.selection(rows, attempts, asset["cases"])
    if not typed_equal(selection, proof["sealed_receipt"]["selection"]):
        raise ValueError("Exact_FULL_sealed_minimum_alpha_selection_required")
    scope = {
        "model_id": config["model"]["id"],
        "revision": config["model"]["revision"],
        "dtype": config["model"]["dtype"],
        "layer_zero_based": 55,
        "helpful15_feature_ids": proof["sealed_receipt"]["bank_helpful15"]["feature_ids"],
        "helpful15_decoder_sha256": asset["helpful15_decoder_sha256"],
        "source_named_weight_snapshot": asset["source_named_weight_snapshot"],
        "evaluation_role": dose.ROLE,
        "fixed_alpha_grid": list(dose.DOSES),
    }
    return {
        "schema_version": 1,
        "run_name": proof["run_name"],
        "kind": "j_guided_dose",
        "scope": scope,
        "source_archive_sha256": proof["archive_sha256"],
        "FULL_verified": True,
        "technical_protocol_completed": True,
        "hypothesis_success_not_inferred_from_technical_completion": True,
        "examples": [
            {
                "case_id": c["case_id"],
                "condition": c["condition"],
                "question_verbatim": c["question"],
                "prompt_verbatim": c["prompt"],
                "correct_answer": c["correct_answer"],
                "designated_foil": c["lure_answer"],
            }
            for c in asset["cases"]
        ],
        "counts": {
            "unique_inputs": 2,
            "known_semantic_families": 1,
            "condition_slots": 44,
            "actual_native_generations": proof["n_generated_conditions"],
            "aliases_not_new_generations": proof["n_aliased_conditions"],
            "unavailable_conditions": proof["n_unavailable_conditions"],
            "older1p25_reference_slots": 8,
            "reference_generation_calls": 0,
        },
        "condition_rows": condition_rows,
        "reference_rows": reference_rows,
        "fixed_grid_selection": selection,
        "sealed_receipt": proof["sealed_receipt"],
        "workflow": workflow,
        "new_model_generation_calls": 0,
        "different_model_dtype_layer_or_bank_results_pooled": False,
        "interpretation_limit": dose.LIMIT,
        "next_step": "separate_frozen_transfer_only_if_selected_alpha_is_not_null",
    }


def read_actual(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = auditor.planner.repository_run(run_dir, root)
    proof = auditor.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = auditor.load_inputs(config, root=root)
    names = ("response_ledger.json", "attempt_ledger.json")
    values = []
    for name in names:
        raw = (run / "artifacts" / name).read_bytes()
        if auditor.planner.digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Post_audit_native_dose_member_changed")
        values.append(json.loads(raw))
    workflow = previous.workflow_evidence(proof["run_name"], run, root=root, plan=plan, state=state)
    return presentation_data(proof, config, asset, *values, workflow=workflow)


def save_export(data, *, root=ROOT, output_root=DEFAULT_OUTPUT):
    root = Path(root).resolve()
    output = Path(output_root)
    output = (output if output.is_absolute() else root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_output_required")
    raw = auditor.encoded(data)
    prefix = "j_guided_dose_" + data["run_name"] + "_" + data["source_archive_sha256"][:12]
    prefix += "_" + auditor.planner.digest(raw)[:12]
    files = {
        prefix + ".json": raw,
        prefix + "_conditions.tsv": previous.table_bytes(data["condition_rows"]),
        prefix + "_references.tsv": previous.table_bytes(data["reference_rows"]),
        prefix + "_selection.tsv": previous.table_bytes(data["fixed_grid_selection"]["candidates"]),
        prefix + "_sealed_receipt.json": auditor.encoded(data["sealed_receipt"]),
    }
    for name, payload in files.items():
        save_fixed(output / name, payload)
    return [str(output / name) for name in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    data = read_actual(args.run_dir, checkpoint=args.checkpoint, plan=plan, state=state)
    saved = save_export(data, output_root=args.output_root) if args.save else []
    print(
        json.dumps(
            {
                "counts": data["counts"],
                "selected_alpha": data["fixed_grid_selection"]["selected_alpha"],
                "saved_paths": saved,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
