"""Generic pinned-file DISC banks: native own-layer causal checks, no heldout fitting."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_causal as base  # noqa: E402
from experiments.jobs import targeted_type_bank_layer_causal as native_layer  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402

JOB = "targeted_type_bank_generic_causal_v2"
PREFIX = "research_20261007_targeted_type_bank_generic_causal_v2_"
ROLE = "generic_pinned_file_DISC_bank_native_BF16_causal_family_metadata_v2"
FAMILY_PROTOCOL = "source_template_family_exact_scored_row_family_primary_type"
ALPHA = base.ALPHA
SEEDS = base.SEEDS
LIMIT = (
    base.LIMIT + " Generic sources require the whole frozen 96-case cohort FULL. "
    "DISC-only banks are applied to whole trap/clean/one-CF units; CF and heldout "
    "never select or rerank features. Initial/final named-weight equality is this "
    "new run's continuity, not a retroactively invented historical snapshot. "
    "Actual physical aliases retain every condition denominator without duplicate "
    "greedy calls. Each layer uses its own namespace; rank is not layer influence. "
    "This DISC stage does not test whole-family heldout or normal arithmetic."
)


def checked_layer(layer):
    return native_layer.checked_layer(layer)


def generate_native(model, processor, case, *, layer, arm, replacement=None):
    row, captured = native_layer.generate_native(
        model,
        processor,
        case,
        layer=layer,
        arm=arm,
        replacement=replacement,
    )
    row["evaluation_role"] = ROLE
    return row, captured


def evaluate(rows, attempts, asset, **gates):
    normalized = [
        {**a, "status": "completed" if a["status"] == "aliased" else a["status"]} for a in attempts
    ]
    result = base.evaluate(rows, normalized, asset, **gates)
    result.update(
        evaluation_role=ROLE,
        layer_zero_based=checked_layer(asset["layer_zero_based"]),
        n_generated_conditions=sum(r["generation_calls"] == 1 for r in rows),
        n_aliased_conditions=sum(a["status"] == "aliased" for a in attempts),
        n_response_conditions=len(rows),
        DISC_pair_ids_tested=asset["tested_pair_ids"],
        independent_final_validation=False,
        normal_arithmetic_preservation_tested=False,
        historical_named_snapshot_claimed=False,
        interpretation_limit=LIMIT,
    )
    return result


def emit_verified_done(destination, summary):
    if (
        summary.get("technical_completed") is not True
        or summary.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Complete_generic_protocol_required_before_DONE")
    print(
        f"DONE generic own-layer native causal L{summary['layer_zero_based']}: "
        f"{summary['n_generated_conditions']}/{summary['n_planned_conditions']} generated; "
        f"{summary['n_unavailable_conditions']} unavailable",
        flush=True,
    )
    return destination


def run(config_path, output_root):
    from huggingface_hub import hf_hub_download

    from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    layer = checked_layer(asset["layer_zero_based"])
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_own_layer_causal_checkpoint_overwrite_forbidden")
    rows, attempts = [], base.planned_attempts(asset["cases"], asset["banks"])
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
        builder.base_builder.verify_source_model(proof, asset)
        weights = True
        runtime.update(
            metadata_family_protocol=FAMILY_PROTOCOL,
            source_model_regime_key=asset["source_model_regime"]["key"],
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
            if cid in asset["source_fit_encodings"] and not typed_equal(
                encoding, asset["source_fit_encodings"][cid]
            ):
                raise ValueError("Own_layer_DISC_canonical_encoding_changed")
            encodings[cid] = encoding
            posts[cid], receipts[cid] = base.make_posts(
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
