"""Read-only presentation tables after the native earlier-grid FULL auditor passes."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import export_targeted_causal_presentation_20261007 as previous  # noqa: E402
from scripts import prepare_targeted_earlier_residual_layer_grid_20261007 as auditor  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_earlier_layer_grid_20261007.py"
STATUS = "verified_FULL_native_earlier_paired_residual_grid"
DEFAULT_OUTPUT = "results/analysis/presentation/2026-10-07/earlier_layer_grid"


def presentation_data(proof, config, asset, rows, attempts, *, workflow, reference_rows):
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
        raise ValueError("Actual_complete_native_earlier_grid_FULL_required")
    if (
        config["model"]["id"] != auditor.science.base.MODEL
        or config["model"]["dtype"] != "bfloat16"
        or config["generation"]["do_sample"] is not False
        or config["generation"]["enable_thinking"] is not False
        or config["generation"]["max_new_tokens"] != 64
        or config["generation"]["seeds"] != [42]
        or asset["layers_zero_based"] != list(auditor.science.LAYERS)
        or proof["n_unique_inputs"] != 2
        or proof["n_site_views"] != 12
        or proof["n_planned_conditions"] != 62
    ):
        raise ValueError("Two_input_native_OFF64_prespecified_grid_scope_required")
    auditor.frozen.verify_pair(asset["cases"])
    lookup = {r["condition_key"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate_actual_generation_evidence_forbidden")
    cases = {c["case_id"]: c for c in asset["cases"]}
    table = []
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        row, baseline = lookup.get(cid + ":" + arm), lookup[cid + ":shared_baseline"]
        table.append(
            {
                "case_id": cid,
                "condition": cases[cid]["condition"],
                "layer_zero_based": attempt.get("layer_zero_based"),
                "arm": attempt.get("site_arm", arm),
                "status": attempt["status"],
                "correct_answer": cases[cid]["correct_answer"],
                "designated_foil": cases[cid]["lure_answer"],
                "observed_baseline_answer": baseline["answer"],
                "observed_answer": row["answer"] if row else None,
                "answer_label": row["answer_label"] if row else "unavailable",
                "raw_text_verbatim": row["raw_text"] if row else None,
                "actual_edit_l2": row.get("actual_edit_l2") if row else None,
                "physical_noop": (
                    row["actual_edit_l2"] == 0 if row and "actual_edit_l2" in row else None
                ),
                "actual_generation_calls": row["generation_calls"] if row else 0,
                "alias_of_condition_key": row.get("alias_of_condition_key") if row else None,
                "h0_sha256": row.get("h0_sha256") if row else None,
                "post_sha256": row.get("observed_post_sha256") if row else None,
                "native_first_head": row["first_head_logits"] if row else None,
                "whole_answer_probability": False,
            }
        )
    by_condition = {c["condition"]: c["case_id"] for c in asset["cases"]}
    layer_rows = []
    for layer in auditor.science.LAYERS:
        record = {"layer_zero_based": layer, "unique_inputs": 2}
        for condition, cid in by_condition.items():
            row = lookup.get(cid + ":" + auditor.science.arm_key(layer, "opposite_pair_state"))
            record.update(
                {
                    condition + "_donor_answer": row["answer"] if row else None,
                    condition + "_donor_label": row["answer_label"] if row else "unavailable",
                    condition + "_donor_edit_l2": row["actual_edit_l2"] if row else None,
                    condition + "_donor_noop": row["actual_edit_l2"] == 0 if row else None,
                    condition + "_RD3_answers": [
                        lookup[cid + ":" + auditor.science.arm_key(layer, f"RD_{seed}")]["answer"]
                        if cid + ":" + auditor.science.arm_key(layer, f"RD_{seed}") in lookup
                        else None
                        for seed in auditor.science.frozen.SEEDS
                    ],
                }
            )
        trap = lookup.get(
            by_condition["trap"] + ":" + auditor.science.arm_key(layer, "opposite_pair_state")
        )
        record["trap_non_noop_corrected"] = bool(
            trap and trap["actual_edit_l2"] > 0 and trap["answer_label"] == "correct"
        )
        layer_rows.append(record)
    return {
        "schema_version": 1,
        "kind": "earlier_paired_residual_layer_grid",
        "run_name": proof["run_name"],
        "source_archive_sha256": proof["archive_sha256"],
        "FULL_verified": True,
        "technical_protocol_completed": True,
        "hypothesis_success_not_inferred_from_technical_completion": True,
        "scope": {
            "model_id": config["model"]["id"],
            "revision": config["model"]["revision"],
            "dtype": "bfloat16",
            "evaluation_role": auditor.science.ROLE,
            "alpha": 1.0,
            "layers_zero_based": list(auditor.science.LAYERS),
            "source_named_weight_snapshot": asset["source_named_weight_snapshot"],
            "SAE_loaded": False,
            "token_position": "last_actual_native_prefill_token",
        },
        "counts": {
            "unique_inputs": 2,
            "known_semantic_families": 1,
            "new_site_views": 12,
            "new_condition_slots": 62,
            "actual_native_generations": proof["n_generated_conditions"],
            "aliases_not_new_generations": proof["n_aliased_conditions"],
            "unavailable_conditions": proof["n_unavailable_conditions"],
            "shared_baseline_generations": 2,
            "older_site_reference_planned_conditions": 36,
            "older_site_observed_reference_rows": len(reference_rows),
            "older_site_regeneration_calls": 0,
        },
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
        "layer_rows": layer_rows,
        "condition_rows": table,
        "reference_rows": reference_rows,
        "completed_reference_runs": asset["completed_reference_runs"],
        "workflow": workflow,
        "new_model_generation_calls": 0,
        "different_model_dtype_or_intervention_results_pooled": False,
        "normal_arithmetic_preservation_tested": False,
        "maximum_layer_influence_established": False,
        "independent_final_validation": False,
        "interpretation_limit": auditor.science.LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = auditor.planner.repository_run(run_dir, root)
    proof = auditor.audit_run(run, root=root, plan=plan, state=state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = auditor.load_inputs(config, root=root)
    values = []
    for name in ("response_ledger.json", "attempt_ledger.json"):
        raw = (run / "artifacts" / name).read_bytes()
        if auditor.planner.digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Post_audit_actual_grid_member_changed")
        values.append(json.loads(raw))
    references = []
    for record in asset["completed_reference_runs"]:
        reference = auditor.planner.repository_run(record["run_directory"], root)
        raw = (reference / "artifacts/response_ledger.json").read_bytes()
        if auditor.planner.digest(raw) != record["FULL_artifact_sha256"]["response_ledger.json"]:
            raise ValueError("Previously_audited_completed_reference_member_changed")
        for row in json.loads(raw):
            references.append(
                {
                    "layer_zero_based": record["layer_zero_based"],
                    "case_id": row["case_id"],
                    "arm": row["arm"],
                    "observed_answer": row["answer"],
                    "answer_label": row["answer_label"],
                    "raw_text_verbatim": row["raw_text"],
                    "actual_edit_l2": row["actual_edit_l2"],
                    "archive_sha256": record["archive_sha256"],
                    "generation_calls_in_this_grid": 0,
                    "is_prior_reference_not_new_independent_question": True,
                }
            )
    workflow = previous.workflow_evidence(proof["run_name"], run, root=root, plan=plan, state=state)
    result = presentation_data(
        proof, config, asset, *values, workflow=workflow, reference_rows=references
    )
    result["source_attestation"] = {
        "auditor_source_sha256": auditor.planner.digest((root / auditor.SCRIPT_PATH).read_bytes()),
        "exporter_source_sha256": auditor.planner.digest((root / SCRIPT_PATH).read_bytes()),
        "source_zip_sha256": auditor.planner.digest((run / "source.zip").read_bytes()),
        "config_sha256": auditor.planner.digest((run / "config.toml").read_bytes()),
        "actual_fresh_FULL_auditor_called": True,
    }
    return result


def save_export(data, *, root=ROOT, output_root=DEFAULT_OUTPUT):
    root = Path(root).resolve()
    output = Path(output_root)
    output = (output if output.is_absolute() else root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_output_required")
    raw = auditor.encoded(data)
    prefix = "earlier_grid_" + data["run_name"] + "_" + data["source_archive_sha256"][:12]
    prefix += "_" + auditor.planner.digest(raw)[:12]
    files = {
        prefix + ".json": raw,
        prefix + "_layers.tsv": previous.table_bytes(data["layer_rows"]),
        prefix + "_conditions.tsv": previous.table_bytes(data["condition_rows"]),
        prefix + "_prior_references.tsv": previous.table_bytes(data["reference_rows"]),
    }
    for name, payload in files.items():
        save_fixed(output / name, payload)
    return [str(output / name) for name in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = read_actual(
        args.run_dir,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    paths = save_export(data, output_root=args.output_dir) if args.save else []
    print(
        json.dumps(
            {
                "status": "verified_read_only_presentation_export",
                "files": paths,
                "counts": data["counts"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
