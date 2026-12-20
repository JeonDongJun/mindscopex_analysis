"""J-guided DISC L55 sign-bank causal comparison, fixed before new outcomes."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_causal as base  # noqa: E402
from experiments.jobs import targeted_type_bank_layer_causal as layer_native  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402

JOB = "targeted_j_guided_bank_causal"
PREFIX = "research_20261007_targeted_j_guided_bank_causal_"
ROLE = "derivative_sign_guided_DISC_L55_bank_paired_CF_native_BF16_development"
PAIR_ID = "structural_goal_object_transport_02"
ALPHA = base.ALPHA
SEEDS = base.SEEDS
LIMIT = (
    "A separately selected development bank: original activation-only K24 is unchanged. "
    "Sign selection uses ONLY the existing DISC trap gradient for observed wrong10 "
    "first token1 minus gold7; it does not measure whole-answer probability. One "
    "known DISC semantic family and two answer-changing CF inputs are not independent "
    "generalization. Fixed alpha1.25 and own-recipient positive canonical signed "
    "coefficients; no heldout/CF fitting or post-outcome strength search. Opposite9 "
    "and RD3 match the helpful15 realized BF16 norm, not semantics or active count. "
    "Unavailable, quantized noops and identical physical-state aliases stay visible. "
    "No learned-JLens reliability, semantic intuition, minimality or complete circuit claim."
)
HELPFUL = "J_helpful15"
OPPOSITE = "J_opposite9"
MATCHED = "J_opposite9_matched"
ARMS = ("baseline", "identity", HELPFUL, OPPOSITE, MATCHED, *(f"RD_{s}" for s in SEEDS))


def bank_arms(banks):
    if len(banks) != 2 or {b["arm"] for b in banks} != {HELPFUL, OPPOSITE}:
        raise ValueError("Exactly_prespecified_J_sign_banks_required")
    result = {bank["arm"]: bank for bank in banks}
    ids = [fid for bank in banks for fid in bank["feature_ids"]]
    if (
        len(result[HELPFUL]["feature_ids"]) != 15
        or len(result[OPPOSITE]["feature_ids"]) != 9
        or len(ids) != len(set(ids))
        or len(ids) != 24
    ):
        raise ValueError("Disjoint_frozen15_9_partition_of_original24_required")
    if any(type(fid) is not int or not 0 <= fid < 81920 for fid in ids):
        raise ValueError("Own_L55_feature_namespace_required")
    return result


def make_posts(h0, encoding, banks, directions, random_directions):
    """No generated outcomes: fixed canonical edits and bounded norm controls."""
    sparse, selected = base.sparse_mapping(encoding), bank_arms(banks)
    posts = {"identity": h0.clone()}
    receipts = {"identity": {"available": True, "actual_l2": 0.0, "outcomes_read": False}}
    unit_deltas = {}
    for arm in (HELPFUL, OPPOSITE):
        bank = selected[arm]
        unit, active = base.canonical_unit(h0, sparse, directions, bank["feature_ids"])
        delta = (unit.float() - h0.float()).contiguous()
        unit_deltas[arm] = delta
        post = base.scaled_post(h0, delta, ALPHA)
        posts[arm] = post
        receipts[arm] = {
            "available": True,
            "bank_id": bank["bank_id"],
            "nominal_feature_ids": bank["feature_ids"],
            "active_features": active,
            "alpha": ALPHA,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "alpha1_actual_l2": base.physical_norm(delta),
            "actual_l2": base.physical_norm(post.float() - h0.float()),
            "own_recipient_encoding": True,
            "outcomes_read": False,
            "selection_frozen_before_new_generation": True,
        }
    target = receipts[HELPFUL]["actual_l2"]
    opposite = unit_deltas[OPPOSITE]
    opposite_norm = base.physical_norm(opposite)
    posts[MATCHED], receipts[MATCHED] = base.match_norm(
        h0,
        opposite,
        target,
        max_scale=float(max(1.0, 2.0 * target / opposite_norm)) if opposite_norm else 1.0,
    )
    receipts[MATCHED].update(
        target_arm=HELPFUL,
        direction_arm=OPPOSITE,
        direction_sha256=tensor_digest(opposite),
        outcomes_read=False,
        matching_only_physical_norm=True,
    )
    for seed in SEEDS:
        direction = base.checked_vector(random_directions[seed], torch.float32)
        arm = f"RD_{seed}"
        posts[arm], receipts[arm] = base.match_norm(
            h0,
            direction,
            target,
            max_scale=float(max(1.0, 2.0 * target)),
        )
        receipts[arm].update(
            target_arm=HELPFUL,
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
        )
    return posts, receipts


def planned_attempts(cases, banks):
    bank_arms(banks)
    return [
        {"case_id": c["case_id"], "arm": arm, "status": "not_run"} for c in cases for arm in ARMS
    ]


def checked_layer(layer):
    if type(layer) is not int or layer != 55:
        raise ValueError("Frozen_J_selection_is_L55_only")
    return layer


def generate_native(model, processor, case, *, layer, arm, replacement=None):
    checked_layer(layer)
    row, captured = layer_native.generate_native(
        model,
        processor,
        case,
        layer=layer,
        arm=arm,
        replacement=replacement,
    )
    row["evaluation_role"] = ROLE
    return row, captured


def evaluate(rows, attempts, asset, *, completed, identity, source, weights, restoration):
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    strata = []
    for arm in ARMS[2:]:
        for condition in sorted({c["condition"] for c in asset["cases"]}):
            cases = [c for c in asset["cases"] if c["condition"] == condition]
            pairs = [
                (lookup.get((c["case_id"], "baseline")), lookup.get((c["case_id"], arm)))
                for c in cases
            ]
            available = [(b, a) for b, a in pairs if b is not None and a is not None]
            strata.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "planned_cases": len(cases),
                    "available_cases": len(available),
                    "baseline_correct": sum(b["answer_label"] == "correct" for b, _ in available),
                    "intervention_correct": sum(
                        a["answer_label"] == "correct" for _, a in available
                    ),
                    "foil_to_correct": sum(
                        b["answer_label"] == "lure" and a["answer_label"] == "correct"
                        for b, a in available
                    ),
                    "OTHER_to_correct": sum(
                        b["answer_label"] == "other" and a["answer_label"] == "correct"
                        for b, a in available
                    ),
                    "correct_to_noncorrect": sum(
                        b["answer_label"] == "correct" and a["answer_label"] != "correct"
                        for b, a in available
                    ),
                    "invalid_or_truncated": sum(
                        a["answer_label"] in {"invalid", "truncated"} for _, a in available
                    ),
                }
            )
    technical = bool(
        completed
        and len(attempts) == len(planned_attempts(asset["cases"], asset["banks"]))
        and all(a["status"] in {"completed", "unavailable", "aliased"} for a in attempts)
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": bool(technical and identity and source and weights and restoration),
        "identity_passed": bool(identity),
        "source_replay_passed": bool(source),
        "source_weight_identity_passed": bool(weights),
        "restoration_passed": bool(restoration),
        "n_unique_inputs": len(asset["cases"]),
        "n_planned_conditions": len(attempts),
        "n_generated_conditions": sum(r["generation_calls"] == 1 for r in rows),
        "n_aliased_conditions": sum(a["status"] == "aliased" for a in attempts),
        "n_response_conditions": len(rows),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "strata": strata,
        "layer_zero_based": 55,
        "intervention_pair_id": PAIR_ID,
        "feature_selection_allowed": False,
        "original_activation_banks_unchanged": True,
        "J_selection_role": asset["selection_role"],
        "normal_arithmetic_preservation_tested": False,
        "independent_final_validation": False,
        "interpretation_limit": LIMIT,
    }


def emit_verified_done(destination, summary):
    """The transport DONE marker is emitted only after every actual protocol gate."""
    if (
        summary.get("technical_completed") is not True
        or summary.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Completed_own_layer_protocol_required_before_DONE")
    print(
        f"DONE own-layer native causal L{summary['layer_zero_based']}: "
        f"{summary['n_generated_conditions']}/{summary['n_planned_conditions']} generated; "
        f"{summary['n_unavailable_conditions']} unavailable",
        flush=True,
    )
    return destination


def run(config_path, output_root):
    from huggingface_hub import hf_hub_download

    from scripts import prepare_targeted_j_guided_bank_causal_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    layer = checked_layer(asset["layer_zero_based"])
    if layer != 55:
        raise ValueError("Frozen_J_selection_is_L55_only")
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_own_layer_causal_checkpoint_overwrite_forbidden")
    rows, attempts = [], planned_attempts(asset["cases"], asset["banks"])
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
        builder.source.verify_source_model(proof, asset)
        weights = True
        runtime.update(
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
        sae, sae_receipt = base.load_local_pinned_sae(sae_path)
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
            builder.verify_J_baseline(row, captured, asset, anchors)
            encoding = base.canonical_encode(captured["h0"], sae)
            if cid in asset["source_fit_encodings"] and not typed_equal(
                encoding, asset["source_fit_encodings"][cid]
            ):
                raise ValueError("Own_layer_DISC_canonical_encoding_changed")
            encodings[cid] = encoding
            posts[cid], receipts[cid] = make_posts(
                captured["h0"],
                encoding,
                asset["banks"],
                directions,
                anchors["RD_directions"],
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
