"""One native cached divergent-digit diagnostic, with explicitly non-J finite fallback."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_generic_causal_budget_v3 as support  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import native_conditional_jacobian as core  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from mindscopex_analysis.targeted_type_feature_scanner import sparse_mapping  # noqa: E402

JOB = "targeted_conditional_sae_sensitivity"
PREFIX = "research_20261007_route_conditional_"
ROLE = "DISC_route_original_OFF_cached_second_digit_local_sensitivity_not_wholeanswer"
CASE_ID = "key_bound_shortest_route__p01__trap"
LIMIT = (
    "One previously seen DISC resource-constrained-route trap, original OFF13 versus gold10. "
    "Common first digit token16 is teacherforced; conditional token18 minus token15 raw logits "
    "equal their conditional log-probability margin, NOT whole13/10 answer probability. "
    "Native BF16 cache/kwargs/kernel remain unchanged; no full-prefix single-forward fallback. "
    "Frozen budget-composite K24 decoder directions and .03/.1 finite steps are fixed beforehand. "
    "Autograd cache/inplace failure is unavailable, not a fabricated gradient. "
    "Explicit directional "
    "finite differences are NOT Jacobian/J-Lens; BF16 noops and same-post aliases remain visible. "
    "No heldout/CF/outcome-based ranking, strength search, circuit, intuition feature "
    "or generalization "
    "claim. Historical all-named snapshot missing remains missing; new initial/final/restoration "
    "proof is this run's continuity only. Real free-generation steering is still untested here."
)


def evaluate(result, runtime, *, complete):
    valid = bool(
        complete
        and result.get("identity_passed") is True
        and result.get("source_replay_passed") is True
        and result.get("finite_difference_available") is True
        and len(result.get("attempts", [])) == 96
        and runtime.get("restoration", {}).get("passed") is True
        and runtime.get("failure") is None
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": bool(complete),
        "diagnostic_protocol_gate": valid,
        "unique_inputs": 1,
        "layer_zero_based": 55,
        "gradient_available": result.get("gradient_available", False),
        "gradient_status": result.get("gradient_status", "not_run"),
        "finite_difference_available": result.get("finite_difference_available", False),
        "finite_probe_slots": 96,
        "available_finite_probe_slots": len(result.get("attempts", [])),
        "native_baseline_generation_calls": result.get("baseline_generation_calls", 0),
        "native_forward_invocations": result.get("native_forward_invocations", 0),
        "backward_attempts": result.get("backward_attempts", 0),
        "gradient_forward_invocations": result.get("gradient_forward_invocations", 0),
        "aliased_finite_probe_slots": sum(
            a["status"] == "aliased" for a in result.get("attempts", [])
        ),
        "new_feature_banks_created": 0,
        "conditional_endpoint_not_whole_answer": True,
        "free_generation_steering_tested": False,
        "historical_named_snapshot_claimed": False,
        "independent_final_validation": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_targeted_conditional_sae_sensitivity_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / asset["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_conditional_output_overwrite_forbidden")
    result = {
        "baseline_generation_calls": 0,
        "native_forward_invocations": 0,
        "backward_attempts": 0,
        "gradient_forward_invocations": 0,
        "attempts": [],
        "finite_records": [],
        "gradient_available": False,
        "finite_difference_available": False,
        "identity_passed": False,
        "source_replay_passed": False,
    }
    runtime = {
        "restoration": {"passed": False},
        "failure": None,
        "historical_named_snapshot_claimed": False,
        "head_precision_cross_performed": False,
        "source_named_weight_snapshot_available": False,
        "fresh_named_weights_continuity_scope": "this_run_initial_to_final_not_historical",
        "source_model_regime_key": asset["reference_asset"]["source_model_regime"]["key"],
    }
    probes, baselines, model, controller, complete = {}, [], None, None, False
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
        runtime["elapsed_seconds"] = time.perf_counter() - started
        for name, value in (
            ("diagnostic.json", result),
            ("runtime.json", runtime),
            ("baselines.json", baselines),
            ("responses.json", []),
            ("summary.json", evaluate(result, runtime, complete=complete)),
            ("progress.json", {"stage": stage, "total": 96, "completed": len(result["attempts"])}),
        ):
            atomic_json(destination / name, value)
        save_tensor(probes, destination / "probe_tensors.pt")

    def count_forward():
        result["native_forward_invocations"] += 1

    def count_backward():
        result["backward_attempts"] += 1

    checkpoint("model_load")
    try:
        native = support.base.native
        model, processor, proof = native.load_model(
            config, asset["reference_asset"]["model_manifest"]
        )
        model.eval().requires_grad_(False)
        controller = PrecisionController(model)
        initial, hooks = controller.snapshot(), core.first.hook_inventory(model)
        builder.budget.base_builder.verify_source_model(proof, asset["reference_asset"])
        runtime.update(model_proof=proof, loaded_initial_weight_snapshot=initial)
        if torch.cuda.is_available():
            runtime["cuda_devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_properties(i).name,
                    "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                }
                for i in range(torch.cuda.device_count())
            ]
        atomic_json(destination / "model_proof.json", proof)
        case = asset["cases"][0]
        inputs, _, _ = native.native.strict_chat_inputs(processor, case["prompt"], False)
        with (
            core.capture_native_three_forwards(model) as bridge,
            core.capture_heads(controller.head, 3) as heads,
            prefill_state_hook(
                model,
                [55],
                prompt_length=inputs["input_ids"].shape[1],
                block_path_template=native.native.BLOCK,
            ) as trace,
        ):
            row, captured = native.generate_case(model, processor, case, False, support.base.MODEL)
        result["baseline_generation_calls"] = 1
        result["native_forward_invocations"] += bridge["calls"]
        builder.verify_baseline(row, captured, trace.vectors[55], asset, anchors)
        core.validate_tokenization(processor, row["generated_token_ids"])
        row["evaluation_role"] = ROLE
        baselines.append(row)
        result.update(
            source_replay_passed=True,
            forward_kwargs_receipts=bridge["receipts"],
            cache_classes=bridge["cache_classes"],
            endpoint={
                "prefix": [16],
                "wrong_second": 18,
                "correct_second": 15,
                "observed_EOS": 248046,
            },
        )
        reference = {
            "state": anchors["anchor"],
            "actual": anchors["anchor"],
            "heads": heads,
            "score": float(heads[1]["logits"][18].float() - heads[1]["logits"][15].float()),
            "teacherforced_common_prefix": [16],
            "unmodified_native_cache_graph": True,
            "forward_calls": 3,
        }
        probes["native_baseline_bridge"] = reference
        identity = core.replay(
            model,
            controller.head,
            bridge,
            anchor=anchors["anchor"],
            eos=True,
            on_forward=count_forward,
        )
        core.require_exact(identity, reference)
        result["identity_passed"] = True
        probes["identity_three_step"] = identity
        prefix_reference = {**identity, "heads": identity["heads"][:2], "forward_calls": 0}
        probes["identity_two_step_view"] = prefix_reference
        gradient = None
        gradient_start = result["native_forward_invocations"]
        try:
            differentiated = core.replay(
                model,
                controller.head,
                bridge,
                anchor=anchors["anchor"],
                gradient=True,
                on_forward=count_forward,
                on_backward=count_backward,
            )
            core.require_exact(differentiated, prefix_reference)
            gradient = differentiated["gradient"]
            probes["gradient"] = differentiated
            result.update(
                gradient_available=True,
                gradient_status="available_native_cached_two_step",
                gradient_sha256=tensor_digest(gradient),
                feature_derivatives=core.records(
                    gradient,
                    anchors["decoder_vectors"],
                    anchors["feature_ids"].tolist(),
                    sparse_mapping(asset["reference_asset"]["source_fit_encodings"][CASE_ID]),
                ),
            )
        except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as error:
            result.update(
                gradient_status="unavailable_native_cached_two_step_autograd",
                gradient_failure=support.base.safe_failure_details(error),
                gradient_source_traceback=support.base.safe_source_traceback(error),
            )
            clear_device_cache()
        finally:
            result["gradient_forward_invocations"] = (
                result["native_forward_invocations"] - gradient_start
            )
        if core.first.hook_inventory(model) != hooks or any(
            p.grad is not None for p in model.parameters()
        ):
            raise ValueError("Native_gradient_attempt_did_not_restore_hooks_or_parameter_grads")
        checkpoint("native_gradient_or_explicit_nonJ_finite_fallback")
        actual_posts = [("identity_two_step_view", anchors["anchor"])]
        for index, fid in enumerate(anchors["feature_ids"].tolist()):
            direction = anchors["decoder_vectors"][:, index]
            for step in core.STEPS:
                pair = {}
                for sign in (1, -1):
                    name = f"fid{fid}_s{step}_{'plus' if sign == 1 else 'minus'}"
                    delta = sign * step * direction
                    physical = (anchors["anchor"].float() + delta).bfloat16()
                    alias = next(
                        (key for key, old in actual_posts if torch.equal(old, physical)), None
                    )
                    if alias is not None:
                        # Probe tensors are immutable after capture. Sharing their
                        # storage preserves exact evidence without writing another
                        # copy of two full-vocabulary heads for a physical no-op.
                        value = {**probes[alias], "forward_calls": 0, "alias_of": alias}
                        status = "aliased"
                    else:
                        value = core.replay(
                            model,
                            controller.head,
                            bridge,
                            anchor=anchors["anchor"],
                            delta=delta,
                            on_forward=count_forward,
                        )
                        if not torch.equal(value["actual"], physical):
                            raise ValueError("Actual_physical_decoder_edit_changed")
                        actual_posts.append((name, physical))
                        status = "completed"
                    probes[name] = value
                    result["attempts"].append(
                        {
                            "name": name,
                            "feature_id": fid,
                            "step": step,
                            "sign": sign,
                            "status": status,
                            "actual_post_sha256": tensor_digest(physical),
                            "actual_edit_l2": float(
                                (physical.float() - anchors["anchor"].float()).double().norm()
                            ),
                            "alias_of": value.get("alias_of"),
                        }
                    )
                    pair[sign] = value
                result["finite_records"].append(
                    {
                        "feature_id": fid,
                        **core.finite_record(
                            anchors["anchor"],
                            direction,
                            step,
                            pair[1],
                            pair[-1],
                            reference["score"],
                            gradient,
                        ),
                    }
                )
            checkpoint("finite_probes")
        result["finite_difference_available"] = True
        if core.first.hook_inventory(model) != hooks or not typed_equal(
            controller.snapshot(), initial
        ):
            raise ValueError("Final_native_hooks_or_named_weights_changed")
        complete = True
    except BaseException as error:
        runtime["failure"] = {
            "details": support.base.safe_failure_details(error),
            "source_traceback": support.base.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime.update(
                restoration=controller.restoration, final_weight_snapshot=controller.snapshot()
            )
        if torch.cuda.is_available():
            runtime["cuda_peak_memory"] = [
                {
                    "index": i,
                    "allocated_bytes": torch.cuda.max_memory_allocated(i),
                    "reserved_bytes": torch.cuda.max_memory_reserved(i),
                }
                for i in range(torch.cuda.device_count())
            ]
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(result, runtime, complete=complete)
    if summary["diagnostic_protocol_gate"] is not True:
        raise ValueError("Native_conditional_protocol_required_before_DONE")
    print(
        f"DONE native conditional sensitivity: gradient={summary['gradient_available']}; "
        f"96 finite slots; {summary['aliased_finite_probe_slots']} aliases",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
