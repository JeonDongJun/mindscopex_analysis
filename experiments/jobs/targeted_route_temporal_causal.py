"""Frozen route-bank suppression at prefill/decode positions, native whole answers."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_generic_causal_budget_v3 as source  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.activation_patching import (  # noqa: E402
    _hidden_from_output,
    _replace_hidden,
)
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402

base = source.base
JOB = "targeted_route_temporal_causal"
PREFIX = "research_20261007_route_temporal_"
ROLE = "one_DISC_route_L55_fixed_K24_generation_position_diagnostic"
LAYER = 55
PHASES = ("decode_only", "prefill_and_decode")
SEEDS = source.SEEDS
ALPHA = 1.25
LIMIT = (
    "One known development route DISC pair and one safety counterfactual. Fixed "
    "L55 own K24 and alpha1.25; no feature, strength, layer or output-token selection. "
    "Decode-only means every actual decode forward after the first generated token, "
    "regardless of that token's value. The old prefill-only FULL is reference-only, "
    "zero new generations. Every step uses its OWN current canonical signed TopK50; "
    "only selected positive activations are suppressed, preserving bias and SAE error. "
    "RD3 target the hypothetical K24 physical norm at that RD trajectory's own "
    "current state, not the main trajectory's states or token sequence. No historical "
    "wholeanswer probability or omitted native consumed-file proof is fabricated. "
    "Whole answers, EOS-invalid and budget-truncated outputs stay in the denominator. "
    "An unavailable dynamic norm control fails closed instead of becoming a hidden noop."
)


class DynamicNormUnavailable(ValueError):
    """A control cannot claim matching after an unavailable dynamic step."""


def planned_attempts(cases):
    arms = (
        "baseline",
        "identity",
        *(p + ":" + a for p in PHASES for a in ("K24", *("RD_" + str(s) for s in SEEDS))),
    )
    return [
        {"case_id": c["case_id"], "arm": arm, "status": "not_run"} for c in cases for arm in arms
    ]


def step_post(h0, *, phase, arm, step, sae, bank, directions, random_directions):
    """No output tokens, answers, donor states or outcomes enter this rule."""
    base.checked_vector(h0, torch.bfloat16)
    if type(step) is not int or step < 0 or step >= 64:
        raise ValueError("Bounded_actual_forward_index_required")
    if phase not in ("baseline", "identity", *PHASES):
        raise ValueError("Prespecified_position_rule_required")
    edit = phase in PHASES and (phase == "prefill_and_decode" or step > 0)
    if not edit:
        return h0.clone(), {
            "available": True,
            "applied": False,
            "position_rule": phase,
            "step": step,
            "actual_l2": 0.0,
            "coefficient_encoding": None,
            "encoding_seconds": 0.0,
        }
    started = time.perf_counter()
    encoding = own.canonical_layer_encode(h0, sae)
    elapsed = time.perf_counter() - started
    sparse = base.sparse_mapping(encoding)
    unit, active = base.canonical_unit(h0, sparse, directions, bank["feature_ids"])
    delta = (unit.float() - h0.float()).contiguous()
    main = base.scaled_post(h0, delta, ALPHA)
    target = base.physical_norm(main.float() - h0.float())
    if arm == "K24":
        post, receipt = main, {"available": True}
    elif arm.startswith("RD_") and int(arm[3:]) in SEEDS:
        post, receipt = base.match_norm(
            h0, random_directions[int(arm[3:])], target, max_scale=float(max(1.0, 2.0 * target))
        )
    else:
        raise ValueError("Own_K24_or_prespecified_RD3_only")
    if receipt.get("available") is not True:
        receipt["unavailable_candidate_l2"] = (
            base.physical_norm(post.float() - h0.float()) if post is not None else None
        )
        post = None
    receipt = {
        **receipt,
        "applied": post is not None,
        "position_rule": phase,
        "step": step,
        "coefficient_encoding": encoding,
        "encoding_seconds": elapsed,
        "selected_positive_features": active,
        "hypothetical_own_K24_actual_l2": target,
        "alpha": ALPHA,
        "target_scope": "this_trajectory_current_state_not_main_trajectory",
        "actual_l2": base.physical_norm(post.float() - h0.float()) if post is not None else None,
    }
    return post, receipt


@contextmanager
def trajectory_hook(model, *, prompt_ids, phase, arm, sae, bank, directions, random_directions):
    """Observe native cached forwards; the position rule never reads token values."""
    events, tensors = [], []
    handles = []
    block = get_module(model, base.native.native.BLOCK.format(layer=LAYER))
    head = model.get_output_embeddings()

    def before(_model, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if not torch.is_tensor(ids) or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Actual_native_single_sequence_input_ids_required")
        step = len(events)
        if step >= 64 or (events and "head_input_sha256" not in events[-1]):
            raise ValueError("One_completed_native_forward_per_generated_token_required")
        actual = ids[0].detach().cpu().tolist()
        if (step == 0 and actual != prompt_ids) or (step > 0 and len(actual) != 1):
            raise ValueError("Native_full_prefill_then_cached_single_token_decode_required")
        events.append(
            {"step": step, "phase": "prefill" if step == 0 else "decode", "input_token_ids": actual}
        )
        tensors.append({})

    def patch(_block, _args, output):
        if not events or "h0_sha256" in events[-1]:
            raise ValueError("Exactly_one_own_L55_block_per_native_forward_required")
        hidden = _hidden_from_output(output)
        step = len(events) - 1
        length = len(prompt_ids) if step == 0 else 1
        if hidden.ndim != 3 or hidden.shape[:2] != (1, length):
            raise ValueError("Native_prefill_decode_hidden_shape_changed")
        h0 = base.checked_vector(hidden[0, -1].detach().cpu(), torch.bfloat16)
        post, receipt = step_post(
            h0,
            phase=phase,
            arm=arm,
            step=step,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=random_directions,
        )
        events[-1].update(h0_sha256=tensor_digest(h0), control_geometry=receipt)
        tensors[-1]["h0"] = h0
        if post is None or receipt.get("available") is not True:
            raise DynamicNormUnavailable("Dynamic_own_trajectory_norm_match_unavailable")
        tensors[-1]["post"] = post
        events[-1].update(
            post_sha256=tensor_digest(post),
            actual_delta_sha256=tensor_digest(post.float() - h0.float()),
        )
        return _replace_hidden(output, hidden.shape[1] - 1, post)

    def observed(_block, _args, output):
        actual = _hidden_from_output(output)[0, -1].detach().cpu()
        if not torch.equal(actual, tensors[-1]["post"]):
            raise ValueError("Actual_BF16_temporal_post_not_applied")
        events[-1]["applied_observation_sha256"] = tensor_digest(actual)

    def raw_head(_head, args, output):
        if not events or "head_input_sha256" in events[-1] or "post" not in tensors[-1]:
            raise ValueError("One_native_raw_head_after_own_block_required")
        vector = base.checked_vector(args[0][0, -1].detach().cpu(), torch.bfloat16)
        logits = output[0, -1].detach().cpu().contiguous()
        if logits.ndim != 1 or logits.dtype != torch.bfloat16 or not torch.isfinite(logits).all():
            raise ValueError("Native_BF16_finite_raw_head_logits_required")
        tensors[-1].update(head_input=vector, raw_head_logits=logits)
        events[-1].update(
            head_input_sha256=tensor_digest(vector), raw_head_logits_sha256=tensor_digest(logits)
        )

    try:
        handles.append(model.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(block.register_forward_hook(patch))
        handles.append(block.register_forward_hook(observed))
        handles.append(head.register_forward_hook(raw_head))
        yield events, tensors
    finally:
        for handle in handles:
            handle.remove()


def generate_temporal(
    model, processor, case, *, phase, arm, sae, bank, directions, random_directions
):
    before = base.hook_inventory(model)
    inputs, _, _ = base.native.native.strict_chat_inputs(processor, case["prompt"], False)
    prompt_ids = inputs["input_ids"][0].tolist()
    trace = ([], [])
    try:
        with trajectory_hook(
            model,
            prompt_ids=prompt_ids,
            phase=phase,
            arm=arm,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=random_directions,
        ) as trace:
            row, _ = base.native.generate_case(model, processor, case, False, base.MODEL)
    except BaseException as error:
        error.partial_events, error.partial_tensors = trace
        raise
    events, tensors = trace
    validate_trajectory_tokens(row, events)
    if base.hook_inventory(model) != before:
        raise ValueError("Temporal_hooks_not_restored")
    label = phase if phase in ("baseline", "identity") else phase + ":" + arm
    row.update(
        arm=label,
        condition_key=case["case_id"] + ":" + label,
        evaluation_role=ROLE,
        generation_calls=1,
        layer_zero_based=LAYER,
        trajectory_forward_calls=len(events),
        temporal_phase=phase,
        temporal_endpoint="native_whole_generated_answer_not_logit_direction",
        first_token_value_used_to_trigger=False,
        encoding_seconds=sum(e["control_geometry"]["encoding_seconds"] for e in events),
        nonzero_edit_steps=sum(e["control_geometry"]["actual_l2"] > 0 for e in events),
        zero_edit_steps=sum(
            e["control_geometry"]["applied"] and e["control_geometry"]["actual_l2"] == 0
            for e in events
        ),
        unmodified_steps=sum(not e["control_geometry"]["applied"] for e in events),
    )
    return row, events, tensors


def validate_trajectory_tokens(row, events):
    generated = row["generated_token_ids"]
    if not events or len(events) != len(generated) or len(events) > 64:
        raise ValueError("One_cached_native_forward_per_actual_generated_token_required")
    for index, event in enumerate(events):
        expected = row["prompt_token_ids"] if index == 0 else [generated[index - 1]]
        if (
            not typed_equal(event.get("step"), index)
            or event.get("phase") != ("prefill" if index == 0 else "decode")
            or not typed_equal(event.get("input_token_ids"), expected)
        ):
            raise ValueError("Actual_cache_token_chain_changed")


def evaluate(rows, attempts, *, complete, identity, source_parity, weights, restoration):
    valid = bool(
        complete
        and len(attempts) == 30
        and all(a["status"] == "completed" for a in attempts)
        and len(rows) == 30
    )
    strata = []
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    for arm in sorted({a["arm"] for a in attempts} - {"baseline", "identity"}):
        own = [r for r in rows if r["arm"] == arm]
        strata.append(
            {
                "arm": arm,
                "available_inputs": len(own),
                "active_trajectory_inputs": sum(r["nonzero_edit_steps"] > 0 for r in own),
                "physical_noop_trajectory_inputs": sum(r["nonzero_edit_steps"] == 0 for r in own),
                "OTHER_to_correct_active": sum(
                    r["condition"] == "trap"
                    and r["nonzero_edit_steps"] > 0
                    and baselines.get(r["case_id"], {}).get("answer_label") == "other"
                    and r["valid_complete_answer"]
                    and r["answer_label"] == "correct"
                    for r in own
                ),
                "foil_to_correct_active": sum(
                    r["condition"] == "trap"
                    and r["nonzero_edit_steps"] > 0
                    and baselines.get(r["case_id"], {}).get("answer_label") == "lure"
                    and r["valid_complete_answer"]
                    and r["answer_label"] == "correct"
                    for r in own
                ),
                "correct_to_noncorrect": sum(
                    baselines.get(r["case_id"], {}).get("answer_label") == "correct"
                    and not (r["valid_complete_answer"] and r["answer_label"] == "correct")
                    for r in own
                ),
                "trap_correct": sum(
                    r["condition"] == "trap"
                    and r["valid_complete_answer"]
                    and r["answer_label"] == "correct"
                    for r in own
                ),
                "clean_correct": sum(
                    r["condition"] == "clean"
                    and r["valid_complete_answer"]
                    and r["answer_label"] == "correct"
                    for r in own
                ),
                "CF_correct": sum(
                    r["condition"] == "counterfactual"
                    and r["valid_complete_answer"]
                    and r["answer_label"] == "correct"
                    for r in own
                ),
                "invalid_or_truncated": sum(r["valid_complete_answer"] is not True for r in own),
            }
        )
    return {
        "evaluation_role": ROLE,
        "technical_completed": valid,
        "causal_protocol_gate": bool(
            valid and identity and source_parity and weights and restoration
        ),
        "identity_passed": identity,
        "source_replay_passed": source_parity,
        "source_weight_identity_passed": weights,
        "restoration_passed": restoration,
        "n_unique_inputs": 3,
        "n_planned_conditions": 30,
        "n_started_generations": sum(a["status"] != "not_run" for a in attempts),
        "n_completed_generations": len(rows),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "n_aliased_conditions": 0,
        "source_prefill_reference_new_generations": 0,
        "forward_calls": sum(r["trajectory_forward_calls"] for r in rows),
        "encoding_seconds": sum(r["encoding_seconds"] for r in rows),
        "strata": strata,
        "interpretation_limit": LIMIT,
        "transfer_authority_granted": False,
        "independent_final_validation": False,
    }


def run(config_path, output_root):
    from scripts import prepare_targeted_route_temporal_causal_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / asset["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Temporal_existing_science_output_overwrite_forbidden")
    rows, attempts, ledgers, states = [], planned_attempts(asset["cases"]), {}, {}
    model = controller = None
    complete, identity, replay, weights = False, True, False, False
    runtime = {"evaluation_role": ROLE, "restoration": {"passed": False}, "failure": None}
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
        summary = evaluate(
            rows,
            attempts,
            complete=complete,
            identity=identity,
            source_parity=replay,
            weights=weights,
            restoration=runtime["restoration"]["passed"],
        )
        for name, value in (
            ("runtime.json", runtime),
            ("summary.json", summary),
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("trajectory_ledger.json", ledgers),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
            (
                "progress.json",
                {
                    "stage": stage,
                    "total": 30,
                    "completed": len(rows),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            ),
        ):
            atomic_json(destination / name, value)
        save_tensor(states, destination / "trajectory_states.pt")

    checkpoint("model_load")
    try:
        model, processor, proof = base.native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        initial, hooks = controller.snapshot(), base.hook_inventory(model)
        if not typed_equal(initial, asset["source_named_weight_snapshot"]):
            raise ValueError("Exact_actual_source_V3_current_named_weights_required")
        builder.source_builder.base_builder.verify_source_model(proof, asset["source_asset"])
        weights = True
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            head_precision_cross_performed=False,
            conditional_generation_target_or_J_used=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        pin = asset["sae_checkpoint_receipt"]
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(pin["repo_id"], pin["filename"], revision=pin["revision"])
        sae, receipt = own.load_local_layer_sae(path, LAYER, own.load_manifest(ROOT))
        if not typed_equal(receipt, pin):
            raise ValueError("Own_layer55_frozen_SAE_file_changed")
        atomic_json(destination / "sae_checkpoint_receipt.json", receipt)
        directions = {
            fid: anchors["decoder_vectors"][:, i].contiguous()
            for i, fid in enumerate(anchors["feature_ids"].tolist())
        }
        if any(not torch.equal(v, sae.W_dec[:, fid]) for fid, v in directions.items()):
            raise ValueError("Frozen_own_L55_decoder_columns_changed")
        for attempt in attempts:
            cid, label = attempt["case_id"], attempt["arm"]
            case = next(c for c in asset["cases"] if c["case_id"] == cid)
            phase, arm = (
                (label, "identity") if label in ("baseline", "identity") else label.split(":")
            )
            attempt["status"] = "started"
            checkpoint("generating")
            row, events, tensors = generate_temporal(
                model,
                processor,
                case,
                phase=phase,
                arm=arm,
                sae=sae,
                bank=asset["bank"],
                directions=directions,
                random_directions=anchors["RD_directions"],
            )
            key = row["condition_key"]
            if label == "baseline":
                builder.verify_baseline(row, events, tensors, asset, anchors)
                replay = True
            elif label == "identity":
                baseline = next(r for r in rows if r["case_id"] == cid and r["arm"] == "baseline")
                builder.verify_identity(
                    row,
                    events,
                    tensors,
                    baseline,
                    ledgers[baseline["condition_key"]],
                    states[baseline["condition_key"]],
                )
            else:
                if not torch.equal(tensors[0]["h0"], anchors["h0_by_case"][cid]):
                    raise ValueError("Every_actual_native_prefill_matches_source_V3_h0_required")
            rows.append(row)
            ledgers[key], states[key] = events, tensors
            attempt["status"] = "completed"
            checkpoint("generating")
        if base.hook_inventory(model) != hooks or not typed_equal(controller.snapshot(), initial):
            raise ValueError("Temporal_hooks_or_whole_named_weights_changed")
        complete = True
    except BaseException as error:
        for attempt in attempts:
            if attempt["status"] == "started":
                if isinstance(error, DynamicNormUnavailable):
                    attempt["status"] = "unavailable"
                if hasattr(error, "partial_events"):
                    key = attempt["case_id"] + ":" + attempt["arm"]
                    ledgers[key] = error.partial_events
                    states[key] = error.partial_tensors
        runtime["failure"] = {
            "details": base.safe_failure_details(error),
            "source_traceback": base.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
            runtime["final_weight_snapshot"] = controller.snapshot()
        runtime["elapsed_seconds"] = time.perf_counter() - started
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        complete=complete,
        identity=identity,
        source_parity=replay,
        weights=weights,
        restoration=runtime["restoration"]["passed"],
    )
    if not summary["causal_protocol_gate"]:
        raise ValueError("Whole_temporal_matrix_and_restoration_required_before_DONE")
    print(
        f"DONE route temporal: {len(rows)}/30 actual generations; "
        f"{summary['forward_calls']} native forwards",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
