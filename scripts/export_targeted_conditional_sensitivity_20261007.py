"""Read-only native conditional FULL tables; not whole-answer steering results."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from scripts import export_targeted_causal_presentation_20261007 as previous  # noqa: E402
from scripts import prepare_targeted_conditional_sae_sensitivity_20261007 as auditor  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_conditional_sensitivity_20261007.py"
DEFAULT_OUTPUT = "results/analysis/presentation/2026-10-07/conditional_sensitivity"


def presentation_data(proof, config, asset, diagnostic, baseline, *, workflow, probe_heads=None):
    if (
        proof.get("status") != auditor.STATUS
        or any(
            proof.get(k) is not True
            for k in (
                "technical_completed",
                "diagnostic_protocol_gate",
                "finite_difference_available",
                "FULL_all_member_hashes_verified",
            )
        )
        or config["model"]["id"] != auditor.science.support.base.MODEL
        or config["model"]["dtype"] != "bfloat16"
        or config["generation"]["do_sample"] is not False
        or config["generation"]["enable_thinking"] is not False
        or config["generation"]["max_new_tokens"] != 64
        or config["generation"]["seeds"] != [42]
        or proof.get("unique_inputs") != 1
        or proof.get("layer_zero_based") != 55
        or proof.get("available_finite_probe_slots") != 96
    ):
        raise ValueError("Actual_complete_original_OFF_native_conditional_FULL_required")
    case, expected_ids = asset["cases"][0], asset["feature_bank"]["feature_ids"]
    if (
        case["case_id"] != auditor.science.CASE_ID
        or case["split"] != "discovery"
        or baseline["answer"] != "13"
        or case["correct_answer"] != "10"
        or proof["gradient_available"] is not diagnostic["gradient_available"]
        or len(expected_ids) != 24
    ):
        raise ValueError("One_DISC_route13_vs10_same_first_digit_scope_required")
    derivatives = diagnostic.get("feature_derivatives", [])
    if (
        proof["gradient_available"] is True
        and [row["feature_id"] for row in derivatives] != expected_ids
    ) or (proof["gradient_available"] is False and derivatives):
        raise ValueError("Unavailable_gradients_cannot_be_presented_as_zero_or_ranked")
    per_feature = {row["feature_id"]: row for row in derivatives}
    sparse = auditor.science.sparse_mapping(
        asset["reference_asset"]["source_fit_encodings"][case["case_id"]]
    )
    feature_rows = [
        {
            "feature_id": fid,
            "gradient_available": proof["gradient_available"],
            "source_positive_coefficient": max(0.0, sparse.get(fid, 0.0)),
            "decoder_direction_derivative": per_feature[fid]["decoder_direction_derivative"]
            if fid in per_feature
            else None,
            "predicted_single_positive_suppression": per_feature[fid][
                "predicted_single_positive_suppression"
            ]
            if fid in per_feature
            else None,
            "gradient_unavailable_is_not_zero": not proof["gradient_available"],
        }
        for fid in expected_ids
    ]
    finite_rows = []
    for row in diagnostic["finite_records"]:
        projection = per_feature.get(row["feature_id"])
        informative = not row["quantized_both_noop"]
        finite_rows.append(
            {
                **row,
                "gradient_available": proof["gradient_available"],
                "source_positive_coefficient": projection["source_positive_coefficient"]
                if projection
                else None,
                "decoder_direction_derivative": projection["decoder_direction_derivative"]
                if projection
                else None,
                "physically_nonzero_pair": informative,
                "nonzero_actual_gap_signal": informative
                and (row["plus_score_change"] != 0 or row["minus_score_change"] != 0),
                "minus_direction_reduced_wrong_second_vs_gold_second": informative
                and row["minus_score_change"] < 0,
                "whole_answer_rescue_observed": None,
                "is_exact_Jacobian_estimate": False,
            }
        )
    if len(finite_rows) != 48 or len(diagnostic["attempts"]) != 96:
        raise ValueError("All_fixed24_two_steps_two_signs_remain_in_denominator")
    probe_rows = diagnostic["attempts"]
    if probe_heads is not None:
        if len(probe_heads) != 96 or [r["name"] for r in probe_heads] != [
            r["name"] for r in probe_rows
        ]:
            raise ValueError("Every_actual_finite_slot_head_must_preserve_original_order")
        probe_rows = [{**r, **h} for r, h in zip(probe_rows, probe_heads, strict=True)]
    nonzero_sign_checks = []
    for row in finite_rows:
        if not proof["gradient_available"]:
            continue
        for sign in ("plus", "minus"):
            actual, predicted = (
                row[sign + "_actual_logit_gap_change"],
                row[sign + "_actual_delta_linear_prediction"],
            )
            if row[sign + "_actual_l2"] > 0 and actual != 0 and predicted != 0:
                nonzero_sign_checks.append(row[sign + "_sign_agrees"])
    return {
        "schema_version": 1,
        "kind": "native_cached_conditional_second_digit_local_sensitivity",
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
            "layer_zero_based": 55,
            "token_position": "last_actual_native_prefill_token",
            "fixed_feature_ids": expected_ids,
            "fixed_steps": asset["steps"],
            "historical_named_snapshot_available": False,
            "fresh_named_continuity_scope": "this_run_initial_to_final_not_historical",
        },
        "example": {
            "case_id": case["case_id"],
            "question_verbatim": case["question"],
            "prompt_verbatim": case["prompt"],
            "correct_answer": "10",
            "designated_foil": case["lure_answer"],
            "observed_OFF_answer": "13",
            "raw_OFF_text_verbatim": baseline["raw_text"],
            "original_OFF_generated_tokens": baseline["generated_token_ids"],
        },
        "endpoint": {
            "common_prefix_teacherforced": "1",
            "prefix_token_id": 16,
            "wrong_second_digit": "3",
            "wrong_second_token_id": 18,
            "gold_second_digit": "0",
            "gold_second_token_id": 15,
            "quantity": "logp(3|prompt,1)-logp(0|prompt,1) equals raw conditional logit18-logit15",
            "first_generated_digit_identical_for_wrong_and_gold": True,
            "whole13_vs10_probability": False,
            "native_cache_changed": False,
            "single_fullprefix_alternative_used": False,
        },
        "counts": {
            "unique_inputs": 1,
            "known_semantic_families": 1,
            "fixed_features": 24,
            "native_OFF_baseline_generations": 1,
            "finite_probe_slots": 96,
            "finite_pairs": 48,
            "aliased_slots_not_new_forwards": proof["aliased_finite_probe_slots"],
            "actual_native_forward_invocations": proof["native_forward_invocations"],
            "native_backward_attempts": proof["backward_attempts"],
            "gradient_available": proof["gradient_available"],
            "physically_nonzero_finite_pairs": sum(
                r["physically_nonzero_pair"] for r in finite_rows
            ),
            "pairs_with_nonzero_actual_gap_signal": sum(
                r["nonzero_actual_gap_signal"] for r in finite_rows
            ),
            "quantized_noop_pairs": sum(r["quantized_both_noop"] for r in finite_rows),
            "informative_nonzero_gradient_sign_checks": len(nonzero_sign_checks),
            "informative_gradient_sign_agreements": sum(nonzero_sign_checks),
            "positive_active_projected_helpful_if_suppressed": sum(
                r["source_positive_coefficient"] > 0 and r["decoder_direction_derivative"] > 0
                for r in derivatives
            )
            if derivatives
            else None,
            "positive_active_projected_reverse_if_suppressed": sum(
                r["source_positive_coefficient"] > 0 and r["decoder_direction_derivative"] < 0
                for r in derivatives
            )
            if derivatives
            else None,
            "probe_slots_first_argmax_still_teacherforced1": sum(
                r["first_argmax_matches_teacherforced1"] for r in probe_heads
            )
            if probe_heads is not None
            else None,
            "probe_slots_conditional_second_argmax_is_gold0": sum(
                r["second_argmax_is_gold0"] for r in probe_heads
            )
            if probe_heads is not None
            else None,
        },
        "gradient_status": diagnostic["gradient_status"],
        "gradient_failure": diagnostic.get("gradient_failure"),
        "feature_derivatives": derivatives,
        "feature_rows": feature_rows,
        "finite_rows": finite_rows,
        "probe_rows": probe_rows,
        "native_first_head_bridge": baseline["first_head_logits"],
        "workflow": workflow,
        "new_model_generation_calls": 0,
        "free_generation_steering_tested": False,
        "new_bank_selected": False,
        "different_model_dtype_or_protocol_results_pooled": False,
        "CF_heldout_used_for_feature_ranking": False,
        "independent_final_validation": False,
        "interpretation_limit": auditor.science.LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = auditor.budget.planner.repository_run(run_dir, root)
    proof = auditor.audit_run(run, root=root, plan=plan, state=state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = auditor.load_inputs(config, root=root)
    actual = []
    for name in ("diagnostic.json", "baselines.json"):
        raw = (run / "artifacts" / name).read_bytes()
        if auditor.digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Actual_conditional_member_changed_after_fresh_FULL_audit")
        actual.append(json.loads(raw))
    workflow = previous.workflow_evidence(proof["run_name"], run, root=root, plan=plan, state=state)
    binary = (run / "artifacts/probe_tensors.pt").read_bytes()
    if auditor.digest(binary) != proof["artifact_file_sha256"]["probe_tensors.pt"]:
        raise ValueError("Audited_actual_native_head_tensors_changed")
    probes = torch.load(io.BytesIO(binary), map_location="cpu", weights_only=True)
    headers = []
    for attempt in actual[0]["attempts"]:
        heads = probes[attempt["name"]]["heads"]
        first, second = int(heads[0]["logits"].argmax()), int(heads[1]["logits"].argmax())
        headers.append(
            {
                "name": attempt["name"],
                "first_native_argmax_token_id": first,
                "conditional_second_argmax_token_id": second,
                "first_argmax_matches_teacherforced1": first == 16,
                "second_argmax_is_gold0": second == 15,
                "second_argmax_is_observed_wrong3": second == 18,
                "actual_free_generation_answer_after_edit": None,
            }
        )
    result = presentation_data(
        proof, config, asset, actual[0], actual[1][0], workflow=workflow, probe_heads=headers
    )
    result["source_attestation"] = {
        "auditor_source_sha256": auditor.digest((root / auditor.SCRIPT_PATH).read_bytes()),
        "exporter_source_sha256": auditor.digest((root / SCRIPT_PATH).read_bytes()),
        "source_zip_sha256": auditor.digest((run / "source.zip").read_bytes()),
        "config_sha256": auditor.digest((run / "config.toml").read_bytes()),
        "actual_fresh_FULL_auditor_called": True,
    }
    return result


def save_export(data, *, root=ROOT, output_root=DEFAULT_OUTPUT):
    root = Path(root).resolve()
    output = Path(output_root)
    output = (output if output.is_absolute() else root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_output_only")
    raw = auditor.encoded(data)
    prefix = "conditional_" + data["run_name"] + "_" + data["source_archive_sha256"][:12]
    prefix += "_" + auditor.digest(raw)[:12]
    files = {
        prefix + ".json": raw,
        prefix + "_features.tsv": previous.table_bytes(data["feature_rows"]),
        prefix + "_finite_pairs.tsv": previous.table_bytes(data["finite_rows"]),
        prefix + "_probes.tsv": previous.table_bytes(data["probe_rows"]),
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
                "status": "verified_read_only_conditional_presentation_export",
                "files": paths,
                "counts": data["counts"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
