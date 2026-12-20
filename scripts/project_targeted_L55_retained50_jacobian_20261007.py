"""CPU-only exploratory projection of ALL retained DISC features; no new bank or GPU.

This widening is motivated by the previous DISC experiment, not independent
validation. Projection uses no dose, CF, heldout, or new intervention outcome.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_sae_local_jacobian as recipe  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as scanner  # noqa: E402
from scripts import prepare_targeted_j_guided_bank_causal_20261007 as source  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.export_targeted_causal_presentation_20261007 import table_bytes  # noqa: E402

SCRIPT_PATH = "scripts/project_targeted_L55_retained50_jacobian_20261007.py"
ROLE = "post_old_DISC_experiment_exploratory_ALL_retained50_local_derivative_projection"
DEFAULT_OUTPUT = "results/analysis/targeted_20261007/L55_retained50_local_projection"
LIMIT = (
    "All 50 actually retained signed coefficients are shown, including negative/zero "
    "and nonpositive contrasts. New candidates require trap z>0 and positive-part "
    "trap-minus-clean contrast>0. Original24 IDs/banks and old protocols are unchanged. "
    "Only the same DISC pair, its pre-existing gradients, and the exact official L55 "
    "checkpoint are used. FULL provenance auditing may inspect source inventory "
    "containing other cases, but no dose or CF/heldout outcome enters projection/ranking. "
    "First-token wrong1 "
    "(from observed OTHER10) minus gold7 is not whole-answer probability or foil3. "
    "g-dot-realized-BF16-single-removal is a local prediction at alpha1, not an actual "
    "finite forward or answer rescue. This post-experiment widening remains exploratory."
)


def projection_rows(asset, anchors, diagnostics, tensors, sae):
    cases = asset["cases"]
    if (
        len(cases) != 2
        or {c["condition"] for c in cases} != {"trap", "clean"}
        or any(c["split"] != "discovery" for c in cases)
        or {c["pair_id"] for c in cases} != {source.science.PAIR_ID}
        or sae.layer != 55
        or sae.top_k != 50
    ):
        raise ValueError("Only_exact_original_DISC_L55_pair_and_TopK50_required")
    by_condition = {c["condition"]: c["case_id"] for c in cases}
    measured = {r["case_id"]: r for r in diagnostics}
    encodings = {}
    old_ids = anchors["feature_ids"].tolist()
    k24 = recipe.causal.bank_arms(asset["banks"])["K24"]["feature_ids"]
    if len(k24) != 24 or set(old_ids) != set(k24) or len(old_ids) != 24:
        raise ValueError("Original24_union_namespace_required")
    if not torch.equal(anchors["decoder_bias"], sae.b_dec) or any(
        not torch.equal(anchors["decoder_vectors"][:, i], sae.W_dec[:, fid])
        for i, fid in enumerate(old_ids)
    ):
        raise ValueError("Bit_exact_original24_official_decoder_and_bias_required")
    for case in cases:
        cid = case["case_id"]
        diagnostic = measured[cid]
        if diagnostic["status"] != "local_diagnostic_available":
            raise ValueError("Both_actual_native_DISC_gradients_required")
        h0 = anchors["h0_by_case"][cid]
        actual = tensors[cid + ":gradient"]
        if (
            not torch.equal(actual["state"], h0)
            or not torch.equal(actual["actual"], h0)
            or tensor_digest(actual["gradient"]) != diagnostic["gradient"]["gradient_sha256"]
            or tensor_digest(h0) != asset["source_h0_sha256"][cid]
        ):
            raise ValueError("Exact_native_h0_and_raw_gradient_receipts_required")
        encoding = scanner.canonical_encode(h0, sae)
        if not typed_equal(encoding, asset["source_fit_encodings"][cid]):
            raise ValueError("Bit_exact_own_canonical_signedTopK50_encoding_required")
        if len(encoding["indices"]) != 50:
            raise ValueError("ALL50_retained_feature_inventory_required")
        encodings[cid] = encoding
        old = recipe.gradient_attribution(
            actual["gradient"],
            encoding,
            asset["banks"],
            anchors["decoder_vectors"],
            old_ids,
            h0,
        )
        if not typed_equal(old, diagnostic["attribution"]):
            raise ValueError("Bit_exact_original24_derivatives_signs_and_physical_banks_required")
    trap_cid, clean_cid = by_condition["trap"], by_condition["clean"]
    trap, clean = (scanner.sparse_mapping(encodings[cid]) for cid in (trap_cid, clean_cid))
    all_ids = sorted(trap)
    columns = sae.W_dec[:, all_ids].contiguous()
    attributes = {}
    for cid in (trap_cid, clean_cid):
        attribution = recipe.gradient_attribution(
            tensors[cid + ":gradient"]["gradient"],
            encodings[cid],
            asset["banks"],
            columns,
            all_ids,
            anchors["h0_by_case"][cid],
        )
        attributes[cid] = {r["feature_id"]: r for r in attribution["features"]}
        original = {r["feature_id"]: r for r in measured[cid]["attribution"]["features"]}
        if any(not typed_equal(attributes[cid][fid], original[fid]) for fid in old_ids):
            raise ValueError("ALL50_projection_must_reproduce_original24_features_bit_exact")
    directions = {fid: sae.W_dec[:, fid].contiguous() for fid in all_ids}
    rows = []
    for fid in all_ids:
        z_trap, z_clean = trap[fid], clean.get(fid, 0.0)
        contrast = max(z_trap, 0.0) - max(z_clean, 0.0)
        row = {
            "feature_id": fid,
            "layer_zero_based": 55,
            "retained_in_trap_TopK50": True,
            "retained_in_clean_TopK50": fid in clean,
            "trap_signed_z": z_trap,
            "clean_signed_z": z_clean,
            "signed_trap_minus_clean_z": z_trap - z_clean,
            "positive_part_trap_minus_clean_z": contrast,
            "positive_trap_z": z_trap > 0,
            "positive_contrast": contrast > 0,
            "candidate_eligible": z_trap > 0 and contrast > 0,
            "member_of_unchanged_original24": fid in old_ids,
            "decoder_column_sha256": tensor_digest(directions[fid]),
            "actual_finite_forward_calls": 0,
        }
        for name, cid, sparse in (("trap", trap_cid, trap), ("clean", clean_cid, clean)):
            h0, gradient = anchors["h0_by_case"][cid], tensors[cid + ":gradient"]["gradient"]
            unit, active = recipe.causal.canonical_unit(h0, sparse, directions, [fid])
            delta = unit.float() - h0.float()
            derivative = attributes[cid][fid]["decoder_direction_derivative"]
            row.update(
                {
                    name + "_g_dot_decoder": derivative,
                    name + "_own_positive_suppression_continuous_prediction": attributes[cid][fid][
                        "own_positive_suppression_continuous_prediction"
                    ],
                    name + "_single_suppression_alpha1_realized_prediction": float(
                        torch.dot(gradient.double(), delta.double())
                    ),
                    name + "_single_suppression_alpha1_actual_l2": float(delta.double().norm()),
                    name + "_single_suppression_alpha1_delta_sha256": tensor_digest(delta),
                    name + "_single_suppression_alpha1_quantized_noop": not bool(delta.any()),
                    name + "_positive_coefficient_actually_removed": bool(active),
                }
            )
        row["trap_derivative_helpful_sign"] = row["trap_g_dot_decoder"] > 0
        row["additional_eligible_omitted_by_original24"] = (
            row["candidate_eligible"] and not row["member_of_unchanged_original24"]
        )
        rows.append(row)
    return rows, encodings


def summarize(rows):
    if len(rows) != 50 or len({r["feature_id"] for r in rows}) != 50:
        raise ValueError("Exactly_ALL50_unique_retained_rows_required")
    eligible = [r for r in rows if r["candidate_eligible"]]
    omitted = [r for r in eligible if not r["member_of_unchanged_original24"]]
    helpful = [r for r in omitted if r["trap_g_dot_decoder"] > 0]
    return {
        "retained_signed_features": 50,
        "original24_features": 24,
        "eligible_positive_trap_and_contrast": len(eligible),
        "additional_eligible_omitted_by_original24": len(omitted),
        "omitted_derivative_helpful": len(helpful),
        "omitted_derivative_adverse": sum(r["trap_g_dot_decoder"] < 0 for r in omitted),
        "omitted_derivative_zero": sum(r["trap_g_dot_decoder"] == 0 for r in omitted),
        "omitted_realized_single_prediction_negative": sum(
            r["trap_single_suppression_alpha1_realized_prediction"] < 0 for r in omitted
        ),
        "omitted_realized_single_quantized_noop": sum(
            r["trap_single_suppression_alpha1_quantized_noop"] for r in omitted
        ),
        "descriptive_omitted_order_by_local_single_prediction_then_ID": [
            r["feature_id"]
            for r in sorted(
                omitted,
                key=lambda r: (
                    r["trap_single_suppression_alpha1_realized_prediction"],
                    r["feature_id"],
                ),
            )
        ],
        "new_bank_fitted_or_saved": False,
        "dose_outcomes_read": False,
        "CF_heldout_outcomes_used_for_projection_or_ranking": False,
        "source_FULL_inventory_auditing_may_include_other_cases": True,
        "GPU_calls": 0,
        "queue_writes": 0,
    }


def project(*, checkpoint, root=ROOT, run_dir=source.DEFAULT_JACOBIAN_RUN, plan=None, state=None):
    root = Path(root).resolve()
    receipt, asset, anchors, _, tensors = source.read_J_source(
        run_dir,
        root=root,
        plan=plan,
        state=state,
    )
    run = root / receipt["run_directory"]
    diagnostics = json.loads((run / "artifacts/diagnostics.json").read_bytes())
    sae, pin = scanner.load_local_pinned_sae(checkpoint)
    scan, bundles, scanner_receipt = source.source.read_scanner_bundle(
        asset["scanner_provenance"]["scanner_directory"],
        root=root,
    )
    if (
        not typed_equal(scanner_receipt, asset["scanner_provenance"])
        or not typed_equal(pin, scan["sae_checkpoint_receipt"])
        or bundles is None
        or asset["bundle_id"] not in bundles
    ):
        raise ValueError("Exact_original_official_L55_checkpoint_receipt_required")
    anchors = {**anchors, "decoder_bias": bundles[asset["bundle_id"]]["decoder_bias"]}
    rows, encodings = projection_rows(asset, anchors, diagnostics, tensors, sae)
    return {
        "schema_version": 1,
        "evaluation_role": ROLE,
        "source_FULL": receipt,
        "source_code_sha256": {
            p: scanner.file_sha(root / p)
            for p in (
                SCRIPT_PATH,
                "experiments/jobs/targeted_sae_local_jacobian.py",
                "src/mindscopex_analysis/native_local_jacobian.py",
                "src/mindscopex_analysis/targeted_type_feature_scanner.py",
                "experiments/jobs/targeted_type_bank_causal.py",
                "scripts/audit_targeted_sae_local_jacobian_20261007.py",
                "scripts/prepare_targeted_j_guided_bank_causal_20261007.py",
            )
        },
        "sae_checkpoint_receipt": pin,
        "source_named_weight_snapshot": asset["source_named_weight_snapshot"],
        "source_pair_id": source.science.PAIR_ID,
        "source_original24_bank": recipe.causal.bank_arms(asset["banks"])["K24"],
        "original24_bit_exact_reproduced": True,
        "source_encodings": encodings,
        "source_raw_gradients_sha256": {
            c["condition"]: tensor_digest(tensors[c["case_id"] + ":gradient"]["gradient"])
            for c in asset["cases"]
        },
        "rows": rows,
        "summary": summarize(rows),
        "interpretation_limit": LIMIT,
        "new_finite_forward_calls": 0,
        "independent_final_validation": False,
    }


def save_projection(data, *, root=ROOT, output_root=DEFAULT_OUTPUT):
    root = Path(root).resolve()
    output = Path(output_root)
    output = (output if output.is_absolute() else root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/targeted_20261007"):
        raise ValueError("Dedicated_targeted_analysis_output_required")
    raw = source.encoded(data)
    prefix = "L55_retained50_" + data["source_FULL"]["archive_sha256"][:12]
    prefix += "_" + source.planner.digest(raw)[:12]
    files = {prefix + ".json": raw, prefix + ".tsv": table_bytes(data["rows"])}
    for name, payload in files.items():
        save_fixed(output / name, payload)
    return [str(output / name) for name in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", default=source.DEFAULT_JACOBIAN_RUN)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    data = project(checkpoint=args.checkpoint, run_dir=args.run_dir, plan=plan, state=state)
    saved = save_projection(data, output_root=args.output_root) if args.save else []
    print(json.dumps({"summary": data["summary"], "saved_paths": saved}, ensure_ascii=False))


if __name__ == "__main__":
    main()
