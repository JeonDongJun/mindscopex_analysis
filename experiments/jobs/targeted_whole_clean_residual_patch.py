"""One paired-context, native-BF16 final-prefill residual transfer; no SAE.

Alpha one is fixed prospectively. Only the last prompt token at one own layer is
replaced, not the whole clean computation or its cache/history.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_layer_causal as own  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402

base = own.base
JOB = "targeted_whole_clean_residual_patch"
PREFIX = "research_20261007_whole_clean_residual_patch_"
ROLE = "DISC_transport02_last_prompt_token_whole_residual_alpha1_diagnostic"
PAIR_ID = own.PAIR_ID
ALPHA = 1.0
SEEDS = base.SEEDS
ARMS = ("baseline", "identity", "opposite_pair_state", *(f"RD_{s}" for s in SEEDS))
LIMIT = (
    "One already-seen DISC transport02 trap/clean pair, not independent validation. "
    "Alpha1 only is prespecified; no dose search, SAE features, answer tokens, CF or "
    "heldout used to choose a direction. Trap receives the clean last-prompt-token "
    "residual and clean receives the trap residual at one own layer. Neither earlier "
    "tokens nor attention/recurrent cache history is transferred. Failure is NOT "
    "proof that SAE steering or latent trap features are impossible. Different "
    "recipient contexts mean edited head states need not equal the donor head. "
    "Three norm-matched random directions are controls, not three independent cases. "
    "Historical source case-head values were absent; a separately measured FULL "
    "native baseline bridge supplies head evidence without inventing old metadata. "
    "Layer comparisons are three sites on the same pair, not independent replications "
    "or a proof of the maximum-influence layer. Native BF16 OFF64, one actual greedy "
    "generation per available arm; unavailable controls remain unavailable. "
    "L63 is the final-block readout positive control: a rescue there can follow "
    "direct donor readout and does not identify an earlier feature or circuit."
)


def make_posts(h0, donor, directions, *, donor_case_id):
    """Alpha1 replacement is a direct BF16 copy, never a rounded subtraction sum."""
    base.checked_vector(h0, torch.bfloat16)
    base.checked_vector(donor, torch.bfloat16)
    posts = {"identity": h0.clone(), "opposite_pair_state": donor.clone()}
    target = base.physical_norm(donor.float() - h0.float())
    receipts = {
        "identity": {"available": True, "actual_l2": 0.0, "outcomes_read": False},
        "opposite_pair_state": {
            "available": True,
            "alpha": ALPHA,
            "donor_case_id": donor_case_id,
            "donor_state_sha256": tensor_digest(donor),
            "recipient_state_sha256": tensor_digest(h0),
            "actual_delta_sha256": tensor_digest(donor.float() - h0.float()),
            "actual_l2": target,
            "exact_donor_BF16_copy": True,
            "formula": "alpha1: post := exact donor BF16; delta := donor.float - own.float",
            "outcomes_read": False,
            "SAE_loaded": False,
        },
    }
    if set(directions) != set(SEEDS):
        raise ValueError("Three_fixed_random_directions_required")
    for seed in SEEDS:
        direction = base.checked_vector(directions[seed], torch.float32)
        arm = f"RD_{seed}"
        posts[arm], receipts[arm] = base.match_norm(
            h0,
            direction,
            target,
            max_scale=max(1.0, 2.0 * target),
        )
        receipts[arm].update(
            target_arm="opposite_pair_state",
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
            donor_case_id=donor_case_id,
        )
    return posts, receipts


def planned_attempts(cases):
    return [{"case_id": c["case_id"], "arm": a, "status": "not_run"} for c in cases for a in ARMS]


def generate_native(model, processor, case, *, layer, arm, replacement=None):
    if arm not in ARMS:
        raise ValueError("Prespecified_alpha1_patch_arm_required")
    row, captured = own.generate_native(
        model,
        processor,
        case,
        layer=layer,
        arm=arm,
        replacement=replacement,
    )
    row["evaluation_role"] = ROLE
    return row, captured


def verify_identity(row, captured, baseline, baseline_head):
    if any(
        not typed_equal(row[k], baseline[k])
        for k in (
            "raw_text",
            "generated_token_ids",
            "prompt_token_ids",
            "first_head_logits",
            "h0_sha256",
            "observed_post_sha256",
        )
    ) or not torch.equal(captured["head_input"], baseline_head):
        raise ValueError("Actual_alpha1_identity_output_or_head_changed")


def evaluate(rows, attempts, asset, *, completed, identity, source, weights, restoration):
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    strata = []
    for arm in ARMS[2:]:
        for case in asset["cases"]:
            before = lookup.get((case["case_id"], "baseline"))
            after = lookup.get((case["case_id"], arm))
            available = before is not None and after is not None
            strata.append(
                {
                    "arm": arm,
                    "condition": case["condition"],
                    "planned_cases": 1,
                    "available_cases": int(available),
                    "baseline_answer": before["answer"] if before else None,
                    "after_answer": after["answer"] if after else None,
                    "baseline_correct": int(before["answer_label"] == "correct")
                    if available
                    else None,
                    "intervention_correct": int(after["answer_label"] == "correct")
                    if available
                    else None,
                    "trap_corrected": (
                        case["condition"] == "trap"
                        and before["answer_label"] != "correct"
                        and after["answer_label"] == "correct"
                    )
                    if available
                    else None,
                    "clean_harmed": (
                        case["condition"] == "clean"
                        and before["answer_label"] == "correct"
                        and after["answer_label"] != "correct"
                    )
                    if available
                    else None,
                }
            )
    technical = bool(
        completed
        and len(attempts) == 12
        and all(a["status"] in {"completed", "unavailable"} for a in attempts)
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": bool(technical and identity and source and weights and restoration),
        "identity_passed": bool(identity),
        "source_replay_passed": bool(source),
        "source_weight_identity_passed": bool(weights),
        "restoration_passed": bool(restoration),
        "n_unique_inputs": 2,
        "n_planned_conditions": 12,
        "n_generated_conditions": len(rows),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "layer_zero_based": asset["layer_zero_based"],
        "layer_role": "final_block_readout_positive_control"
        if asset["layer_zero_based"] == 63
        else "upstream_paired_state_diagnostic",
        "alpha": ALPHA,
        "SAE_loaded": False,
        "feature_selection_allowed": False,
        "independent_final_validation": False,
        "maximum_layer_influence_established": False,
        "intervention_scope": "one_layer_final_prompt_token_only",
        "strata": strata,
        "interpretation_limit": LIMIT,
    }


def emit_verified_done(destination, summary):
    if summary["technical_completed"] is not True or summary["causal_protocol_gate"] is not True:
        raise ValueError("Complete_native_alpha1_protocol_required_before_DONE")
    print(
        f"DONE whole-clean residual L{summary['layer_zero_based']}: "
        f"{summary['n_generated_conditions']}/12 generated; "
        f"{summary['n_unavailable_conditions']} unavailable",
        flush=True,
    )
    return destination


def run(config_path, output_root):
    from scripts import prepare_targeted_whole_clean_residual_patch_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    layer = asset["layer_zero_based"]
    destination = Path(output_root) / asset["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_whole_residual_run_overwrite_forbidden")
    rows, attempts = [], planned_attempts(asset["cases"])
    pre, post, heads, posts, receipts = {}, {}, {}, {}, {}
    runtime = {
        "evaluation_role": ROLE,
        "layer_zero_based": layer,
        "SAE_loaded": False,
        "head_precision_cross_performed": False,
        "restoration": {"passed": False},
    }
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
        for name, value in {
            "response_ledger.json": rows,
            "attempt_ledger.json": attempts,
            "baselines.json": [r for r in rows if r["arm"] == "baseline"],
            "responses.json": [r for r in rows if r["arm"] != "baseline"],
            "runtime.json": runtime,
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
                "total": 12,
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        }.items():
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
            model, processor, case, layer=layer, arm=arm, replacement=replacement
        )
        key = row["condition_key"]
        pre[key], post[key], heads[key] = captured["h0"], captured["actual"], captured["head_input"]
        return row, captured

    checkpoint("model_load")
    try:
        model, processor, proof = base.native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        initial, hooks_initial = controller.snapshot(), base.hook_inventory(model)
        if not typed_equal(initial, asset["source_named_weight_snapshot"]):
            raise ValueError("Source_whole_named_weight_and_native_head_identity_changed")
        builder.old.verify_source_model(proof, asset)
        weights = True
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            source_weight_identity_passed=True,
            historical_HF_metadata_not_fabricated=True,
        )
        atomic_json(destination / "model_proof.json", proof)
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = actual(case, "baseline")
            base.verify_baseline(
                row, captured, asset["source_OFF_rows"][cid], anchors["h0_by_case"][cid]
            )
            builder.verify_measured_head(row, captured, asset, anchors)
            rows.append(row)
            next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, "baseline"))["status"] = (
                "completed"
            )
            checkpoint("baselines_before_any_patch")
        source = True
        for case in asset["cases"]:
            cid, donor = case["case_id"], asset["donor_case_ids"][case["case_id"]]
            posts[cid], receipts[cid] = make_posts(
                pre[cid + ":baseline"],
                pre[donor + ":baseline"],
                anchors["RD_directions"],
                donor_case_id=donor,
            )
        checkpoint("physical_posts_frozen_before_interventions")
        lookup = {(r["case_id"], r["arm"]): r for r in rows}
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
            row, captured = actual(case, arm, posts[cid][arm])
            if not torch.equal(captured["h0"], pre[cid + ":baseline"]):
                source = False
                raise ValueError("Current_recipient_own_h0_changed_before_patch")
            if arm == "identity":
                verify_identity(row, captured, lookup[cid, "baseline"], heads[cid + ":baseline"])
            row["control_geometry"] = receipt
            rows.append(row)
            lookup[cid, arm] = row
            attempt["status"] = "completed"
            checkpoint("interventions")
        if base.hook_inventory(model) != hooks_initial or not typed_equal(
            controller.snapshot(), initial
        ):
            raise ValueError("Final_hooks_or_whole_named_weights_changed")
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
    return emit_verified_done(
        destination,
        evaluate(
            rows,
            attempts,
            asset,
            completed=complete,
            identity=identity,
            source=source,
            weights=weights,
            restoration=runtime["restoration"]["passed"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
