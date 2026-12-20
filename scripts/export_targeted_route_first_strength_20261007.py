"""Fresh own-FULL authority, separate actual42 and archived alpha1.25 refs12."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import export_targeted_conditional_sensitivity_20261007 as tables  # noqa: E402
from scripts import prepare_targeted_route_first_decode_strength_20261007 as authority  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_route_first_strength_20261007.py"
OUTPUT = "results/analysis/presentation/2026-10-07/route_first_decode_strength"
STATUS = "verified_FULL_fixed_K24_first_decode_contribution_strength_curve"


def condition_data(row, events, baseline, *, origin, alpha):
    edited = [e for e in events if e["control_geometry"]["applied"]]
    ids, eos = row["generated_token_ids"], row["eos_token_ids"]
    baseline_ids, baseline_eos = baseline["generated_token_ids"], baseline["eos_token_ids"]
    label = row.get("evaluation_label", row["answer_label"])
    return {
        "case_id": row["case_id"],
        "condition": row["condition"],
        "arm": row["arm"],
        "alpha": alpha,
        "nominal_decoder_contribution_subtraction_percent": None if alpha is None else 100 * alpha,
        "origin": origin,
        "evaluation_role_preserved": row["evaluation_role"],
        "actual_current_generation_calls": int(origin == "actual_current_generation"),
        "historical_source_actual_generation_calls": int(origin == "archived_alpha125_reference"),
        "gold": row["correct_answer"],
        "designated_foil": row["lure_answer"],
        "baseline_answer": baseline["answer"],
        "after_answer": row["answer"],
        "after_label": label,
        "after_raw_text": row["raw_text"],
        "valid_complete_answer": row["valid_complete_answer"],
        "hit_max_tokens": row["hit_max_tokens"],
        "whole_answer_correct": row["valid_complete_answer"] and label == "correct",
        "generated_token_ids": ids,
        "native_first_head": row["first_head_logits"],
        "first_head_input_sha256": row["first_head_input_sha256"],
        "native_forward_calls": len(events),
        "nonzero_edit_steps": row["nonzero_edit_steps"],
        "zero_edit_steps": row["zero_edit_steps"],
        "unmodified_steps": row["unmodified_steps"],
        "edited_step_ordinals": [e["step"] for e in edited],
        "edited_step_actual_l2s": [e["control_geometry"]["actual_l2"] for e in edited],
        "actual_edited_outputs_all_EOS": bool(edited)
        and all(ids[e["step"]] in eos for e in edited),
        "source_baseline_at_edited_positions_all_EOS": bool(edited)
        and all(
            e["step"] < len(baseline_ids) and baseline_ids[e["step"]] in baseline_eos
            for e in edited
        ),
        "native_head_observer_by_forward": [
            {
                "ordinal": e["step"],
                "input_token_ids": e["input_token_ids"],
                "h0_sha256": e["h0_sha256"],
                "post_sha256": e["post_sha256"],
                "head_input_sha256": e["head_input_sha256"],
                "raw_head_logits_sha256": e["raw_head_logits_sha256"],
            }
            for e in events
        ],
        "RD_norm_scope": "each_own_trajectory_hypothetical_K24_at_same_alpha",
        "first_token_value_or_gold_prefix_used_to_trigger": False,
    }


def presentation_data(proof, asset, rows, attempts, traces):
    if (
        proof.get("status") != STATUS
        or any(
            proof.get(k) is not True
            for k in (
                "causal_protocol_gate",
                "technical_completed",
                "FULL_all_member_hashes_verified",
                "native_first_generated_token_and_recipient_identity_verified",
                "zero_replay_alpha125_actual_physical_and_archived_native_head_proof",
            )
        )
        or proof.get("strength_selected") is not False
    ):
        raise ValueError("Actual_own_COMPLETE_FULL_and_native_reference_bridge_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    expected = authority.science.planned_attempts(asset["cases"])
    if (
        len(cases) != 3
        or set(baselines) != set(cases)
        or len(rows) != 42
        or len(attempts) != 42
        or not authority.typed_equal(attempts, [{**a, "status": "completed"} for a in expected])
        or [(r["case_id"], r["arm"]) for r in rows] != [(a["case_id"], a["arm"]) for a in expected]
        or any(r["evaluation_role"] != authority.science.ROLE for r in rows)
    ):
        raise ValueError("Actual42_ROLE_and_unique_condition_matrix_required")
    current = [
        condition_data(
            r,
            traces[r["condition_key"]],
            baselines[r["case_id"]],
            origin="actual_current_generation",
            alpha=authority.science.PHASE_ALPHA.get(r["temporal_phase"]),
        )
        for r in rows
    ]
    source = asset["source_run"]
    refs = source["alpha125_first_decode_reference_rows"]
    expected_reference_keys = {
        cid + ":first_decode_only:" + arm
        for cid in cases
        for arm in ("K24", *("RD_" + str(seed) for seed in authority.science.SEEDS))
    }
    if (
        len(refs) != 12
        or {r["condition_key"] for r in refs} != expected_reference_keys
        or source.get("alpha125_reference_new_generations") != 0
        or any(r["evaluation_role"] != authority.science.position.ROLE for r in refs)
    ):
        raise ValueError("Original_archived12_ROLE_and_zero_new_generations_required")
    archived = [
        condition_data(
            r,
            source["alpha125_first_decode_reference_events"][r["condition_key"]],
            baselines[r["case_id"]],
            origin="archived_alpha125_reference",
            alpha=1.25,
        )
        for r in refs
    ]
    curve = []
    for alpha in authority.science.GRID:
        selected = [r for r in current + archived if r["alpha"] == alpha]
        for cid, case in cases.items():
            own = [r for r in selected if r["case_id"] == cid]
            main = next(r for r in own if r["arm"].endswith(":K24"))
            random = [r for r in own if ":RD_" in r["arm"]]
            if len(own) != 4 or len(random) != 3:
                raise ValueError("Each_alpha_case_has_one_fixed_K24_and_RD3")
            curve.append(
                {
                    "alpha": alpha,
                    "decoder_contribution_subtraction_percent": 100 * alpha,
                    "case_id": cid,
                    "condition": case["condition"],
                    "gold": main["gold"],
                    "baseline_answer": main["baseline_answer"],
                    "K24_answer": main["after_answer"],
                    "K24_label": main["after_label"],
                    "K24_whole_answer_correct": main["whole_answer_correct"],
                    "K24_actual_nonzero_edit_steps": main["nonzero_edit_steps"],
                    "K24_edited_ordinals": main["edited_step_ordinals"],
                    "K24_actual_edit_l2s": main["edited_step_actual_l2s"],
                    "K24_source_baseline_edit_targets_EOS_only": main[
                        "source_baseline_at_edited_positions_all_EOS"
                    ],
                    "K24_actual_edited_outputs_all_EOS": main["actual_edited_outputs_all_EOS"],
                    "RD3_answers": [r["after_answer"] for r in random],
                    "RD3_whole_correct_count": sum(r["whole_answer_correct"] for r in random),
                    "RD3_available_denominator": 3,
                    "origin": main["origin"],
                    "actual_current_generation_calls_this_alpha_case": sum(
                        r["actual_current_generation_calls"] for r in own
                    ),
                    "archived_generation_references_this_alpha_case": sum(
                        r["historical_source_actual_generation_calls"] for r in own
                    ),
                    "independent_replication": False,
                }
            )
    return {
        "schema_version": 1,
        "run_name": asset["run_name"],
        "archive_sha256": proof["archive_sha256"],
        "FULL_verified": True,
        "technical_completed": True,
        "prespecified_alpha_grid": list(authority.science.GRID),
        "counts": {
            "unique_inputs": 3,
            "known_semantic_families": 1,
            "new_planned_condition_slots": 42,
            "actual_current_generations": 42,
            "current_exact_aliases": 0,
            "current_unavailable_conditions": 0,
            "archived_alpha125_condition_references": 12,
            "archived_alpha125_new_generations": 0,
            "current_invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
            "archived_invalid_or_truncated": sum(not r["valid_complete_answer"] for r in refs),
        },
        "actual_conditions": current,
        "archived_alpha125_references": archived,
        "dose_curve": curve,
        "examples": [
            {
                "case_id": c["case_id"],
                "condition": c["condition"],
                "question_verbatim": c["question"],
                "prompt_verbatim": c["prompt"],
                "gold": c["correct_answer"],
                "baseline_answer": baselines[c["case_id"]]["answer"],
            }
            for c in cases.values()
        ],
        "source_reference": {
            "run_directory": source["run_directory"],
            "archive_sha256": source["archive_sha256"],
            "scientific_proof_sha256": source["scientific_proof_sha256"],
            "source_zip_sha256": source["source_zip_sha256"],
            "artifact_file_sha256": source["artifact_file_sha256"],
        },
        "alpha1_means_decoder_contribution_subtraction_not_reencoded_feature_zero": True,
        "alpha125_means125percent_contribution_not125percent_thought_suppression": True,
        "CF_single_digit_baseline_first_decode_targets_EOS_only": True,
        "dose_selection_performed": False,
        "transfer_authority_granted": False,
        "independent_final_validation": False,
        "semantic_intuition_claimed": False,
        "different_model_or_dtype_results_pooled": False,
        "new_GPU_calls_during_export": 0,
        "interpretation_limit": authority.science.LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = authority.source_builder.planner.repository_run(run_dir, root)
    proof = authority.audit_run(run, root=root, plan=plan, state=state)
    values, _, _ = authority.frozen.verify_full_bundle(run, authority.REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = authority.load_inputs(config, root=root)
    result = presentation_data(
        proof,
        asset,
        values["response_ledger.json"],
        values["attempt_ledger.json"],
        values["trajectory_ledger.json"],
    )
    result.update(model_id=config["model"]["id"], dtype=config["model"]["dtype"])
    result["source_attestation"] = {
        "fresh_own_FULL_auditor_called": True,
        "auditor_source_sha256": authority.core.file_sha(root / authority.SCRIPT_PATH),
        "exporter_source_sha256": authority.core.file_sha(root / SCRIPT_PATH),
        "config_sha256": authority.core.file_sha(run / "config.toml"),
        "source_zip_sha256": authority.core.file_sha(run / "source.zip"),
        "artifact_file_sha256": proof["artifact_file_sha256"],
    }
    return result


def save(data, *, root=ROOT):
    raw = authority.encoded(data)
    prefix = data["run_name"] + "_" + data["archive_sha256"][:12] + "_" + authority.digest(raw)[:12]
    output = Path(root).resolve() / OUTPUT
    files = {
        prefix + ".json": raw,
        prefix + "_dose_curve.tsv": tables.previous.table_bytes(data["dose_curve"]),
        prefix + "_actual42.tsv": tables.previous.table_bytes(data["actual_conditions"]),
        prefix + "_archived125_refs12.tsv": tables.previous.table_bytes(
            data["archived_alpha125_references"]
        ),
        prefix + "_examples.tsv": tables.previous.table_bytes(data["examples"]),
    }
    for name, content in files.items():
        authority.frozen.save_fixed(output / name, content)
    return [str(output / name) for name in files]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = read_actual(
        args.run_dir,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    print(json.dumps({"files": save(result) if args.save else [], "counts": result["counts"]}))
