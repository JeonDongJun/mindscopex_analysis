"""Frozen L55 bank transfer: selected strength/IDs never read transfer outcomes."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_causal as base  # noqa: E402
from experiments.jobs import targeted_type_bank_layer_causal as native_layer  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402

JOB = "targeted_fixed_bank_transfer"
PREFIX = "research_20261007_targeted_fixed_bank_transfer_"
ROLE = "sealed_DISC_only_L55_bank_strength_fixed_transfer_development"
FAMILY_PROTOCOL = "source_template_family_exact_scored_row_family_primary_type"
ARMS = ("baseline", "identity", "fixed_bank", *(f"RD_{s}" for s in base.SEEDS))
SEEDS = base.SEEDS
SCOPES = (
    "same_family_CF_known_development",
    "normal_math",
    "typepilot_whole_family_held_development",
)
LIMIT = (
    "The L55 bank and strength are sealed from DISC only before this transfer. "
    "No transfer/CF/heldout outcome chooses features, width or strength. A one-family "
    "source is family exploratory, never type-common or an optimal layer proof. "
    "Same-family CFs are known development; typepilot whole-family holdout is internal "
    "synthetic development, not an external final benchmark. Arithmetic is normal "
    "preservation, not improvement evidence. Every recipient uses its own positive "
    "canonical signed TopK50 coefficients; error, bias and negative coefficients stay. "
    "Physical BF16-unit delta is scaled by the sealed alpha; RD3 match actual norm "
    "not semantics/count. Baseline-correct inactive noops are not transfer success. "
    "Historical named-source and pinned-file recipient proofs are distinct; a fresh "
    "initial/final named snapshot proves this run's continuity only. Pinned shard "
    "bytes do not attest the native consumed files. All aliases/unavailable/invalid/"
    "truncated conditions remain in denominators."
)


def checked_layer(layer):
    if type(layer) is not int or layer != 55:
        raise ValueError("This_frozen_transfer_is_L55_only_not_best_layer")
    return layer


def checked_alpha(alpha):
    if type(alpha) is not float or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Finite_positive_sealed_float_alpha_required")
    return alpha


def generate_native(model, processor, case, *, layer, arm, replacement=None):
    checked_layer(layer)
    row, captured = native_layer.generate_native(
        model, processor, case, layer=layer, arm=arm, replacement=replacement
    )
    row["evaluation_role"] = ROLE
    return row, captured


def planned_attempts(cases):
    return [{"case_id": c["case_id"], "arm": a, "status": "not_run"} for c in cases for a in ARMS]


def make_posts(h0, encoding, bank, directions, random_directions, alpha):
    alpha = checked_alpha(alpha)
    unit, active = base.canonical_unit(
        h0, base.sparse_mapping(encoding), directions, bank["feature_ids"]
    )
    delta = (unit.float() - h0.float()).contiguous()
    posts = {"identity": h0.clone(), "fixed_bank": base.scaled_post(h0, delta, alpha)}
    target = base.physical_norm(posts["fixed_bank"].float() - h0.float())
    receipts = {
        "identity": {"available": True, "actual_l2": 0.0},
        "fixed_bank": {
            "available": True,
            "bank_id": bank["bank_id"],
            "nominal_feature_ids": bank["feature_ids"],
            "active_features": active,
            "alpha": alpha,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "alpha1_actual_l2": base.physical_norm(delta),
            "actual_l2": target,
            "own_recipient_encoding": True,
            "outcomes_read": False,
            "sealed_before_transfer": True,
        },
    }
    for seed in SEEDS:
        arm = f"RD_{seed}"
        direction = base.checked_vector(random_directions[seed], torch.float32)
        posts[arm], receipts[arm] = base.match_norm(
            h0, direction, target, max_scale=float(max(1.0, 2.0 * target))
        )
        receipts[arm].update(
            target_arm="fixed_bank",
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
        )
    return posts, receipts


def evaluate(rows, attempts, asset, **gates):
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    strata = []
    for scope in sorted({c["transfer_scope"] for c in asset["cases"]}):
        for kind in sorted(
            {c["primary_type"] for c in asset["cases"] if c["transfer_scope"] == scope}
        ):
            for condition in sorted(
                {
                    c["condition"]
                    for c in asset["cases"]
                    if c["transfer_scope"] == scope and c["primary_type"] == kind
                }
            ):
                cases = [
                    c
                    for c in asset["cases"]
                    if (c["transfer_scope"], c["primary_type"], c["condition"])
                    == (scope, kind, condition)
                ]
                for arm in ARMS[2:]:
                    paired = [
                        (lookup.get((c["case_id"], "baseline")), lookup.get((c["case_id"], arm)))
                        for c in cases
                    ]
                    available = [(b, a) for b, a in paired if b is not None and a is not None]
                    active = [(b, a) for b, a in available if a["actual_edit_l2"] > 0]
                    strata.append(
                        {
                            "transfer_scope": scope,
                            "primary_type": kind,
                            "condition": condition,
                            "arm": arm,
                            "same_primary_type_as_bank": kind == asset["bank_primary_type"],
                            "planned_cases": len(cases),
                            "available_cases": len(available),
                            "active_cases": len(active),
                            "baseline_wrong_active": sum(
                                b["answer_label"] in {"lure", "other"} for b, a in active
                            ),
                            "foil_to_correct_active": sum(
                                b["answer_label"] == "lure" and a["answer_label"] == "correct"
                                for b, a in active
                            ),
                            "OTHER_to_correct_active": sum(
                                b["answer_label"] == "other" and a["answer_label"] == "correct"
                                for b, a in active
                            ),
                            "baseline_correct": sum(
                                b["answer_label"] == "correct" for b, a in available
                            ),
                            "intervention_correct": sum(
                                a["answer_label"] == "correct" for b, a in available
                            ),
                            "correct_to_noncorrect": sum(
                                b["answer_label"] == "correct" and a["answer_label"] != "correct"
                                for b, a in available
                            ),
                            "invalid_or_truncated": sum(
                                a["answer_label"] in {"invalid", "truncated"} for b, a in available
                            ),
                        }
                    )
    technical = bool(
        gates["completed"]
        and len(attempts) == len(planned_attempts(asset["cases"]))
        and all(a["status"] in {"completed", "aliased", "unavailable"} for a in attempts)
    )
    passed = bool(
        technical and all(gates[k] for k in ("identity", "source", "weights", "restoration"))
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": passed,
        "identity_passed": bool(gates["identity"]),
        "source_replay_passed": bool(gates["source"]),
        "source_weight_identity_passed": bool(gates["weights"]),
        "restoration_passed": bool(gates["restoration"]),
        "n_unique_inputs": len(asset["cases"]),
        "n_planned_conditions": len(attempts),
        "n_generated_conditions": sum(r["generation_calls"] == 1 for r in rows),
        "n_aliased_conditions": sum(a["status"] == "aliased" for a in attempts),
        "n_response_conditions": len(rows),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "strata": strata,
        "layer_zero_based": 55,
        "sealed_alpha": asset["alpha"],
        "feature_selection_allowed": False,
        "transfer_outcomes_used_for_selection": False,
        "independent_final_validation": False,
        "maximum_layer_influence_established": False,
        "interpretation_limit": LIMIT,
    }


def emit_verified_done(destination, summary):
    if (
        summary.get("technical_completed") is not True
        or summary.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Completed_frozen_transfer_required_before_DONE")
    print(
        f"DONE fixed-bank native transfer L55: {summary['n_generated_conditions']}/"
        f"{summary['n_planned_conditions']} generated",
        flush=True,
    )
    return destination


def run(config_path, output_root):
    from huggingface_hub import hf_hub_download

    from scripts import prepare_targeted_fixed_bank_transfer_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    layer = checked_layer(asset["layer_zero_based"])
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_own_layer_causal_checkpoint_overwrite_forbidden")
    rows, attempts = [], planned_attempts(asset["cases"])
    pre, post, heads, encodings, posts, receipts = {}, {}, {}, {}, {}, {}
    runtime = {"evaluation_role": ROLE, "layer_zero_based": layer, "restoration": {"passed": False}}
    model, controller = None, None
    complete, identity, source, weights, failure = False, True, False, False, None
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
        ("provenance_validation.json", provenance),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def checkpoint(stage):
        values = {
            "response_ledger.json": rows,
            "attempt_ledger.json": attempts,
            "baselines.json": [r for r in rows if r["arm"] == "baseline"],
            "responses.json": [r for r in rows if r["arm"] != "baseline"],
            "runtime.json": runtime,
            "sparse_activations.json": encodings,
            "control_receipts.json": receipts,
            "summary.json": evaluate(
                rows,
                attempts,
                asset,
                completed=complete,
                identity=identity,
                source=source,
                weights=weights,
                restoration=runtime["restoration"]["passed"],
            ),
            "progress.json": {
                "stage": stage,
                "total": len(attempts),
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        }
        for name, value in values.items():
            atomic_json(destination / name, value)
        for name, value in (
            ("captured_states.pt", pre),
            ("applied_states.pt", post),
            ("head_inputs.pt", heads),
            ("frozen_posts.pt", posts),
        ):
            save_tensor(value, destination / name)

    def actual(case, arm, replacement=None):
        row, captured = generate_native(
            model,
            processor,
            case,
            layer=layer,
            arm=arm,
            replacement=replacement,
        )
        key = row["condition_key"]
        pre[key], post[key], heads[key] = captured["h0"], captured["actual"], captured["head_input"]
        return row, captured

    checkpoint("model_load")
    try:
        model, processor, proof = base.native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        hooks_initial, initial = base.hook_inventory(model), controller.snapshot()
        expected = asset["source_named_weight_snapshot"]
        if expected is not None and not typed_equal(initial, expected):
            raise ValueError("Source_whole_named_nonhead_and_BF16_head_identity_changed")
        builder.verify_model_continuity(proof, asset)
        weights = True
        runtime.update(
            metadata_family_protocol=FAMILY_PROTOCOL,
            bank_authority_kind=asset["bank_authority"]["kind"],
            fresh_named_weights_continuity_scope="this_run_initial_to_final_not_historical",
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            source_named_weight_snapshot_available=expected is not None,
            source_weight_identity_passed=True,
            encoder_algorithm=asset["encoder_algorithm"],
            encoder_protocol=asset["encoder_protocol"],
            historical_HF_metadata_not_fabricated=True,
            head_precision_cross_performed=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        pin = asset["sae_checkpoint_receipt"]
        sae_path = hf_hub_download(pin["repo_id"], pin["filename"], revision=pin["revision"])
        sae, sae_receipt = own.load_local_layer_sae(sae_path, layer, own.load_manifest())
        if not typed_equal(sae_receipt, pin):
            raise ValueError("Own_layer_pinned_SAE_checkpoint_receipt_changed")
        atomic_json(destination / "sae_checkpoint_receipt.json", sae_receipt)
        directions = {
            fid: anchors["decoder_vectors"][:, index].contiguous()
            for index, fid in enumerate(anchors["feature_ids"].tolist())
        }
        for fid, direction in directions.items():
            if not torch.equal(direction, sae.W_dec[:, fid]):
                raise ValueError("Own_layer_selected_decoder_column_changed")
        if not torch.equal(anchors["decoder_bias"], sae.b_dec):
            raise ValueError("Pinned_SAE_decoder_bias_changed")
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = actual(case, "baseline")
            base.verify_baseline(
                row,
                captured,
                asset["source_OFF_rows"][cid],
                anchors["h0_by_case"][cid],
                anchors["head_input_by_case"].get(cid),
            )
            encoding = own.canonical_layer_encode(captured["h0"], sae)
            if encoding["layer_zero_based"] != 55:
                raise ValueError("Only_own_L55_recipient_encoding_allowed")
            encodings[cid] = encoding
            posts[cid], receipts[cid] = make_posts(
                captured["h0"],
                encoding,
                asset["fixed_bank"],
                directions,
                anchors["RD_directions"],
                asset["alpha"],
            )
            rows.append(row)
            next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, "baseline"))["status"] = (
                "completed"
            )
            checkpoint("baseline_encode_before_interventions")
        source = True
        del sae
        clear_device_cache()
        lookup = {(row["case_id"], row["arm"]): row for row in rows}
        for attempt in attempts:
            if attempt["status"] != "not_run":
                continue
            cid, arm = attempt["case_id"], attempt["arm"]
            receipt = receipts[cid][arm]
            attempt["control_geometry"] = receipt
            if not receipt["available"]:
                attempt["status"] = "unavailable"
                checkpoint("interventions")
                continue
            case = next(c for c in asset["cases"] if c["case_id"] == cid)
            alias = (
                None
                if arm == "identity"
                else next(
                    (
                        r
                        for r in rows
                        if r["case_id"] == cid
                        and torch.equal(post[r["condition_key"]], posts[cid][arm])
                    ),
                    None,
                )
            )
            if alias is not None:
                key = cid + ":" + arm
                original = alias.get("alias_of_condition_key", alias["condition_key"])
                row = {
                    **alias,
                    "arm": arm,
                    "condition_key": key,
                    "generation_calls": 0,
                    "generation_reused_noop": True,
                    "alias_of_condition_key": original,
                    "alias_reason": "identical_actual_BF16_physical_state",
                    "control_geometry": receipt,
                }
                pre[key], post[key], heads[key] = (
                    pre[original].clone(),
                    post[original].clone(),
                    heads[original].clone(),
                )
                rows.append(row)
                lookup[cid, arm] = row
                attempt.update(status="aliased", alias_of_condition_key=original)
                checkpoint("interventions")
                continue
            row, captured = actual(case, arm, posts[cid][arm])
            if not torch.equal(captured["h0"], pre[cid + ":baseline"]):
                source = False
                raise ValueError("Own_layer_current_recipient_preedit_h0_changed")
            if arm == "identity":
                baseline = lookup[cid, "baseline"]
                for field in (
                    "raw_text",
                    "prompt_token_ids",
                    "generated_token_ids",
                    "first_head_logits",
                    "h0_sha256",
                    "observed_post_sha256",
                ):
                    if not typed_equal(row[field], baseline[field]):
                        identity = False
                        raise ValueError("Own_layer_physical_identity_native_output_changed")
                if not torch.equal(heads[cid + ":identity"], heads[cid + ":baseline"]):
                    identity = False
                    raise ValueError("Own_layer_identity_actual_head_input_changed")
            row["control_geometry"] = receipt
            rows.append(row)
            lookup[cid, arm] = row
            attempt["status"] = "completed"
            checkpoint("interventions")
        if base.hook_inventory(model) != hooks_initial or not typed_equal(
            controller.snapshot(), initial
        ):
            raise ValueError("Own_layer_final_hooks_or_named_weights_changed")
        complete = True
    except BaseException as error:
        failure = {
            "details": base.safe_failure_details(error),
            "source_traceback": base.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
            runtime["final_weight_snapshot"] = controller.snapshot()
        runtime.update(elapsed_seconds=time.perf_counter() - started, failure=failure)
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        asset,
        completed=complete,
        identity=identity,
        source=source,
        weights=weights,
        restoration=runtime["restoration"]["passed"],
    )
    return emit_verified_done(destination, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
