"""Native-BF16, frozen DISC-only L55 bank causal check, no outcome-based tuning.

This is a new canonical encoder protocol, not replay of a cat-derived delta.
Every recipient is encoded from its OWN exact native last-prefill block output.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_multimodel_behavior_v2 as native  # noqa: E402
from experiments.jobs.greedy_cat_component_precision import (  # noqa: E402
    checked_vector,
    match_norm,
    physical_norm,
    scaled_post,
)
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    safe_failure_details,
    safe_source_traceback,
)
from experiments.jobs.sae_precision_bridge import (  # noqa: E402
    PrecisionController,
    observe_applied_prefill,
    tensor_digest,
)
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from mindscopex_analysis.targeted_type_feature_scanner import (  # noqa: E402
    ALGORITHM,
    MODEL,
    canonical_encode,
    load_local_pinned_sae,
    sparse_mapping,
)

JOB = "targeted_type_bank_causal"
PREFIX = "research_20261007_targeted_type_bank_causal_"
ALPHA = 1.25
SEEDS = (19101, 19102, 19103)
MAX_INPUTS = 8
ROLE = "prespecified_DISC_only_L55_positive_bank_native_BF16_causal_development"
LIMIT = (
    "Synthetic development causal test, not final independent validation. K8/K24 "
    "are recurrence-ranked DISC banks, not guaranteed minimal features or intuition. "
    ">=2 source lineages means a type-common candidate only, not shared semantic proof. "
    "One lineage remains family exploratory. A designated foil and OTHER stay separate. "
    "Every edit uses this recipient's OWN canonical signed TopK50, suppressing positive "
    "retained coefficients only; SAE reconstruction error and bias are not replaced. "
    "Fixed alpha1.25 scales the realized BF16 unit delta. RD3 match realized K24 norm, "
    "not semantics or active count, and are not independent cases. No head precision "
    "cross, sampled retries, heldout/CF reranking or post-outcome strength selection. "
    "Pinned shard bytes do not cryptographically attest which native files were consumed. "
    "Historical missing HF metadata/head logits are not fabricated. Invalid, truncated, "
    "unavailable and no-op outcomes remain visible. Whole-family heldout is internal "
    "development, not a published external benchmark."
)


def bank_arms(banks):
    """Identical short K8/K24 prefixes are one arm with explicit width aliases."""
    result = {}
    for bank in banks:
        widths = bank["requested_widths"]
        if not widths or set(widths) - {8, 24} or len(widths) != len(set(widths)):
            raise ValueError("Prespecified_K8_K24_width_aliases_required")
        name = "K24" if 24 in widths else "K8"
        if name in result:
            raise ValueError("Unique_canonical_bank_arm_required")
        result[name] = bank
    if "K24" not in result:
        raise ValueError("K24_target_bank_required_even_if_short")
    return result


def frozen_random_directions():
    """Freeze local CPU direction bytes before reading any causal outcomes."""
    result = {}
    for seed in SEEDS:
        generator = random.Random(seed)
        vector = torch.tensor([generator.gauss(0.0, 1.0) for _ in range(5120)], dtype=torch.float32)
        result[seed] = (vector / physical_norm(vector)).contiguous()
    return result


def canonical_unit(h0, sparse, directions, feature_ids):
    """Ascending-ID FP64 decoder sum -> BF16 unit, preserving actual SAE error."""
    checked_vector(h0, torch.bfloat16)
    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Unique_bank_feature_IDs_required")
    if any(not math.isfinite(float(value)) for value in sparse.values()):
        raise ValueError("Nonfinite_signed_SAE_coefficient")
    total = torch.zeros(5120, dtype=torch.float64)
    active = []
    for fid in sorted(feature_ids):
        if type(fid) is not int or fid < 0 or fid not in directions:
            raise ValueError("Available_integer_decoder_column_required")
        vector = checked_vector(directions[fid], torch.float32)
        coefficient = float(sparse.get(fid, 0.0))
        if coefficient > 0:
            total -= coefficient * vector.double()
            active.append({"feature_id": fid, "activation": coefficient, "removed": coefficient})
    return (h0.double() + total).bfloat16().contiguous(), active


def make_posts(h0, encoding, banks, directions, random_directions):
    """Outcome-free physical edits and bounded realized-norm RD3 controls."""
    sparse = sparse_mapping(encoding)
    arms = bank_arms(banks)
    posts = {"identity": h0.clone()}
    receipts = {"identity": {"available": True, "actual_l2": 0.0}}
    for arm, bank in arms.items():
        unit, active = canonical_unit(h0, sparse, directions, bank["feature_ids"])
        delta = (unit.float() - h0.float()).contiguous()
        post = scaled_post(h0, delta, ALPHA)
        posts[arm] = post
        receipts[arm] = {
            "available": True,
            "bank_id": bank["bank_id"],
            "requested_width_aliases": bank["requested_widths"],
            "nominal_feature_ids": bank["feature_ids"],
            "active_features": active,
            "alpha": ALPHA,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "alpha1_actual_l2": physical_norm(delta),
            "actual_l2": physical_norm(post.float() - h0.float()),
            "own_recipient_encoding": True,
            "outcomes_read": False,
        }
    target = receipts["K24"]["actual_l2"]
    for seed in SEEDS:
        direction = checked_vector(random_directions[seed], torch.float32)
        arm = f"RD_{seed}"
        posts[arm], receipts[arm] = match_norm(
            h0, direction, target, max_scale=float(max(1.0, 2.0 * target))
        )
        receipts[arm].update(
            target_arm="K24",
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
        )
    return posts, receipts


def planned_attempts(cases, banks):
    arms = ["baseline", "identity", *bank_arms(banks), *(f"RD_{s}" for s in SEEDS)]
    return [
        {"case_id": case["case_id"], "arm": arm, "status": "not_run"}
        for case in cases
        for arm in arms
    ]


def hook_inventory(model):
    """All pre/post-forward hook handles, not just the intervention module."""
    return {
        name: (tuple(module._forward_pre_hooks), tuple(module._forward_hooks))
        for name, module in model.named_modules()
    }


def verify_baseline(row, captured, expected, h0, head=None):
    if not torch.equal(captured["h0"], h0):
        raise ValueError("Native_source_L55_h0_changed_before_intervention")
    if expected is None:
        return "new_preregistered_arithmetic_baseline_no_historical_replay_claim"
    for field in ("prompt_token_ids", "generated_token_ids", "raw_text"):
        if not typed_equal(row.get(field), expected.get(field)):
            raise ValueError("Native_source_OFF_raw_prefix_or_token_identity_changed")
    if row.get("enable_thinking") is not False or row.get("generation_calls") != 1:
        raise ValueError("Single_actual_native_OFF_baseline_required")
    if expected.get("first_head_logits") is not None:
        if not typed_equal(row.get("first_head_logits"), expected["first_head_logits"]):
            raise ValueError("Available_source_first_head_logits_changed")
    if head is not None and not torch.equal(captured["head_input"], head):
        raise ValueError("Available_source_first_head_input_changed")
    return "exact_available_source_prefix_raw_tokens_h0_replayed"


def evaluate(rows, attempts, asset, *, completed, identity, source, weights, restoration):
    lookup = {(row["case_id"], row["arm"]): row for row in rows}
    strata = []
    for arm in [*bank_arms(asset["banks"]), *(f"RD_{s}" for s in SEEDS)]:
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
        "n_unique_inputs": len(asset["cases"]),
        "n_planned_conditions": len(attempts),
        "n_generated_conditions": len(rows),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "bank_scope": asset["bank_scope"],
        "primary_type": asset["primary_type"],
        "behavior_gate": asset["behavior_gate"],
        "stage": asset["stage"],
        "feature_selection_allowed": False,
        "strata": strata,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from huggingface_hub import hf_hub_download

    from scripts import prepare_targeted_type_bank_causal_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_causal_checkpoint_overwrite_forbidden")
    rows, attempts = [], planned_attempts(asset["cases"], asset["banks"])
    pre, post, head_inputs, encodings, posts, receipts = {}, {}, {}, {}, {}, {}
    runtime = {"evaluation_role": ROLE, "restoration": {"passed": False}}
    model, controller, complete, identity, source, weights, failure = (
        None,
        None,
        False,
        True,
        True,
        False,
        None,
    )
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
            ("head_inputs.pt", head_inputs),
            ("frozen_posts.pt", posts),
        ):
            save_tensor(value, destination / name)

    def generate(case, arm, replacement=None):
        before = hook_inventory(model)
        inputs, _, _ = native.native.strict_chat_inputs(processor, case["prompt"], False)
        length = len(inputs["input_ids"][0])
        with (
            prefill_state_hook(
                model,
                [55],
                prompt_length=length,
                replacements=None if replacement is None else {55: replacement},
            ) as trace,
            observe_applied_prefill(model, prompt_length=length) as observed,
        ):
            row, captured = native.generate_case(model, processor, case, False, MODEL)
        if hook_inventory(model) != before or trace.calls != {55: 1} or observed["calls"] != 1:
            raise ValueError("Native_generation_hook_restoration_or_prefill_count_changed")
        h0 = checked_vector(trace.vectors[55], torch.bfloat16)
        actual = checked_vector(observed["state"], torch.bfloat16)
        if not torch.equal(actual, h0 if replacement is None else replacement):
            raise ValueError("Actual_BF16_physical_replacement_changed")
        key = case["case_id"] + ":" + arm
        pre[key], post[key], head_inputs[key] = h0, actual, captured["head_input"]
        row.update(
            arm=arm,
            condition_key=key,
            h0_sha256=tensor_digest(h0),
            observed_post_sha256=tensor_digest(actual),
            actual_delta_sha256=tensor_digest(actual.float() - h0.float()),
            actual_edit_l2=physical_norm(actual.float() - h0.float()),
            applied_prefill_capture_count=observed["calls"],
            prefill_capture_count=trace.calls[55],
            evaluation_role=ROLE,
            generation_reused_noop=False,
        )
        return row, {"h0": h0, "head_input": captured["head_input"]}

    checkpoint("model_load")
    try:
        model, processor, proof = native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        hooks_initial = hook_inventory(model)
        initial = controller.snapshot()
        expected = asset["source_named_weight_snapshot"]
        if expected is not None and not typed_equal(initial, expected):
            raise ValueError("Source_whole_named_nonhead_and_actual_BF16_head_identity_changed")
        builder.verify_source_model(proof, asset)
        weights = True
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            source_named_weight_snapshot_available=expected is not None,
            source_weight_identity_passed=True,
            encoder_algorithm=ALGORITHM,
            historical_HF_metadata_not_fabricated=True,
            head_precision_cross_performed=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        sae_path = hf_hub_download(
            asset["sae_checkpoint_receipt"]["repo_id"],
            "layer55.sae.pt",
            revision=asset["sae_checkpoint_receipt"]["revision"],
        )
        sae, sae_receipt = load_local_pinned_sae(sae_path)
        atomic_json(destination / "sae_checkpoint_receipt.json", sae_receipt)
        directions = {
            fid: anchors["decoder_vectors"][:, index].contiguous()
            for index, fid in enumerate(anchors["feature_ids"].tolist())
        }
        for fid, direction in directions.items():
            if not torch.equal(direction, sae.W_dec[:, fid]):
                raise ValueError("Frozen_DISC_selected_decoder_column_changed")
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = generate(case, "baseline")
            expected_row = asset["source_OFF_rows"].get(cid)
            expected_h0 = anchors["h0_by_case"].get(cid, captured["h0"])
            verify_baseline(
                row, captured, expected_row, expected_h0, anchors["head_input_by_case"].get(cid)
            )
            rows.append(row)
            next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, "baseline"))["status"] = (
                "completed"
            )
            encoding = canonical_encode(captured["h0"], sae)
            if cid in asset["source_fit_encodings"] and not typed_equal(
                encoding, asset["source_fit_encodings"][cid]
            ):
                raise ValueError("Canonical_DISC_encoding_changed_bit_exact_gate")
            encodings[cid] = encoding
            posts[cid], receipts[cid] = make_posts(
                captured["h0"], encoding, asset["banks"], directions, anchors["RD_directions"]
            )
            checkpoint("baseline_encode_before_interventions")
        del sae
        clear_device_cache()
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
            row, captured = generate(case, arm, posts[cid][arm])
            if not torch.equal(captured["h0"], pre[cid + ":baseline"]):
                source = False
                raise ValueError("Current_recipient_preedit_h0_changed")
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
                        raise ValueError("Physical_identity_native_output_changed")
                if not torch.equal(head_inputs[cid + ":identity"], head_inputs[cid + ":baseline"]):
                    raise ValueError("Physical_identity_head_input_changed")
            row["control_geometry"] = receipt
            rows.append(row)
            lookup[cid, arm] = row
            attempt["status"] = "completed"
            checkpoint("interventions")
        if hook_inventory(model) != hooks_initial:
            raise ValueError("Final_native_hook_inventory_changed")
        if not typed_equal(controller.snapshot(), initial):
            raise ValueError("Final_whole_named_weight_snapshot_changed")
        complete = True
    except BaseException as error:
        failure = {
            "details": safe_failure_details(error),
            "source_traceback": safe_source_traceback(error),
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
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
