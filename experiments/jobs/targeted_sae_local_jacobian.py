"""Bounded native-BF16 SAE-direction local Jacobian diagnostic, not trained J-Lens.

Two cached DISC inputs at most. One explicit native OFF generation per input
provides actual first-forward kwargs/head evidence. All subsequent probes are
forward-only, with one residual leaf backward per input. No hidden generation,
head cast, cache fallback, feature fitting, ranking or outcome-based tuning.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_multimodel_behavior_v2 as native  # noqa: E402
from experiments.jobs import targeted_type_bank_causal as causal  # noqa: E402
from experiments.jobs.greedy_cat_component_precision import scaled_post  # noqa: E402
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    safe_failure_details,
    safe_source_traceback,
)
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import native_local_jacobian as local  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402
from mindscopex_analysis.targeted_type_feature_scanner import sparse_mapping  # noqa: E402

JOB = "targeted_sae_local_jacobian"
PREFIX = "research_20261007_targeted_sae_local_jacobian_"
ROLE = "prespecified_DISC_SAE_direction_native_BF16_continuous_extension_local_diagnostic"
MAX_CASES = 2
STEPS = (0.01, 0.03)
LAYER = 55
LIMIT = (
    "Native BF16 continuous-extension local sensitivity at one last-prefill residual. "
    "Observed OFF wrong output minus gold FIRST-token raw logits, not whole-answer "
    "probability or a designated-foil substitution. BF16 cast uses autograd's continuous "
    "extension; real small BF16 edits are separate quantized measurements. Historical "
    "source missing first-head metadata stays missing: the measured exact source-replay "
    "baseline is the new reference. Native h0, prompt/output tokens and named weights "
    "must match; identity and gradient head/logits must be bit exact, with no tolerance. "
    "Unavailable endpoints, gradients, mismatched replay and quantized noops remain "
    "visible. Frozen DISC banks never rerank from these gradients. No trained J-Lens "
    "evaluation, maximum-layer-influence claim, read-write circuit or causal proof."
)


def physical_directions(h0, encoding, banks, decoder_vectors, feature_ids):
    directions = {
        fid: decoder_vectors[:, index].contiguous() for index, fid in enumerate(feature_ids)
    }
    sparse = sparse_mapping(encoding)
    result = {}
    for name, bank in causal.bank_arms(banks).items():
        unit, active = causal.canonical_unit(h0, sparse, directions, bank["feature_ids"])
        post = scaled_post(h0, unit.float() - h0.float(), causal.ALPHA)
        result[name] = {
            "physical_delta": post.float() - h0.float(),
            "post": post,
            "bank_id": bank["bank_id"],
            "active_features": active,
            "alpha": causal.ALPHA,
            "feature_ids": bank["feature_ids"],
        }
    return result


def gradient_attribution(gradient, encoding, banks, decoder_vectors, feature_ids, h0):
    sparse = sparse_mapping(encoding)
    physical = physical_directions(h0, encoding, banks, decoder_vectors, feature_ids)
    return {
        "feature_ids_not_reranked": feature_ids,
        "features": [
            {
                "feature_id": fid,
                "decoder_direction_derivative": float(
                    torch.dot(gradient.double(), decoder_vectors[:, index].double())
                ),
                "own_signed_topk_coefficient": sparse.get(fid, 0.0),
                "own_positive_suppression_continuous_prediction": -max(0.0, sparse.get(fid, 0.0))
                * float(torch.dot(gradient.double(), decoder_vectors[:, index].double())),
            }
            for index, fid in enumerate(feature_ids)
        ],
        "physical_banks": {
            name: {
                "bank_id": value["bank_id"],
                "alpha": value["alpha"],
                "active_features": value["active_features"],
                "physical_delta_sha256": tensor_digest(value["physical_delta"]),
                "physical_delta_l2": float(value["physical_delta"].double().norm()),
                "local_gradient_dot_actual_full_delta": float(
                    torch.dot(gradient.double(), value["physical_delta"].double())
                ),
            }
            for name, value in physical.items()
        },
    }


def score_receipt(result):
    return {
        "score": result["score"],
        "wrong_logit": result.get("wrong_logit"),
        "correct_logit": result.get("correct_logit"),
        **{
            key + "_sha256": tensor_digest(result[key])
            for key in ("state", "actual", "head_input", "logits")
        },
        "gradient_sha256": None
        if result.get("gradient") is None
        else tensor_digest(result["gradient"]),
    }


def summarize(cases, *, complete, weights, restoration):
    available = [c for c in cases if c["status"] == "local_diagnostic_available"]
    return {
        "evaluation_role": ROLE,
        "technical_completed": complete,
        "n_inputs": len(cases),
        "n_available_diagnostics": len(available),
        "n_unavailable_diagnostics": len(cases) - len(available),
        "source_named_weight_identity": weights,
        "restoration_passed": restoration,
        "local_gradient_evidence_available": bool(available and weights and restoration),
        "n_native_baseline_generations": sum(c.get("baseline_generation_calls", 0) for c in cases),
        "n_probe_forward_calls": sum(c.get("probe_forward_calls", 0) for c in cases),
        "n_backward_calls": sum(c.get("backward_calls", 0) for c in cases),
        "feature_selection_performed": False,
        "trained_JLens_evaluated": False,
        "whole_answer_probability": False,
        "read_write_circuit_proven": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_targeted_sae_local_jacobian_20261007 as builder
    from scripts import prepare_targeted_type_bank_causal_20261007 as source_builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_local_Jacobian_output_overwrite_forbidden")
    rows, tensors, baseline_rows = [], {}, []
    model, controller, complete, weights = None, None, False, False
    runtime = {"evaluation_role": ROLE, "restoration": {"passed": False}}
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("provenance_validation.json", provenance),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def checkpoint(stage):
        for name, value in (
            ("diagnostics.json", rows),
            ("baselines.json", baseline_rows),
            ("runtime.json", runtime),
            (
                "summary.json",
                summarize(
                    rows,
                    complete=complete,
                    weights=weights,
                    restoration=runtime["restoration"]["passed"],
                ),
            ),
            (
                "progress.json",
                {"stage": stage, "completed": len(rows), "total": len(asset["cases"])},
            ),
        ):
            atomic_json(destination / name, value)
        save_tensor(tensors, destination / "probe_tensors.pt")

    checkpoint("model_load")
    try:
        model, processor, proof = native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        initial = controller.snapshot()
        if not typed_equal(initial, asset["source_named_weight_snapshot"]):
            raise ValueError("Source_all_named_weights_not_exact")
        source_builder.verify_source_model(proof, asset)
        weights = True
        hooks_initial = local.hook_inventory(model)
        runtime.update(
            model_proof=proof,
            initial_named_snapshot=initial,
            head_precision_changed=False,
            cache_disabled_fallback=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        for case in asset["cases"]:
            cid = case["case_id"]
            result = {
                "case_id": cid,
                "status": "not_run",
                "probe_forward_calls": 0,
                "backward_calls": 0,
                "baseline_generation_calls": 0,
                "historical_first_head_available": cid in anchors["head_input_by_case"],
            }
            rows.append(result)
            inputs, _, _ = native.native.strict_chat_inputs(processor, case["prompt"], False)
            with (
                local.capture_native_first_forward(model) as first_forward,
                local.capture_first_head(controller.head) as head,
                prefill_state_hook(
                    model, [LAYER], prompt_length=inputs["input_ids"].shape[1]
                ) as residual,
            ):
                baseline, captured = native.generate_case(
                    model,
                    processor,
                    case,
                    False,
                    asset["model_manifest"]["id"],
                )
            result["baseline_generation_calls"] = 1
            causal.verify_baseline(
                baseline,
                {"h0": residual.vectors[LAYER], "head_input": captured["head_input"]},
                asset["source_OFF_rows"][cid],
                anchors["h0_by_case"][cid],
                anchors["head_input_by_case"].get(cid),
            )
            if first_forward["kwargs"]["input_ids"][0].tolist() != baseline["prompt_token_ids"]:
                raise ValueError("Actual_native_first_forward_prompt_identity_changed")
            baseline_rows.append(baseline)
            result["native_forward_kwargs_receipt"] = first_forward["kwargs_receipt"]
            reference = {
                "state": residual.vectors[LAYER].clone(),
                "actual": residual.vectors[LAYER].clone(),
                "head_input": head["input"],
                "logits": head["logits"],
                "score": None,
            }
            tensors[cid + ":baseline"] = reference
            endpoint = local.endpoint_ids(
                processor,
                observed_wrong=asset["observed_wrong_answer"],
                correct=case["correct_answer"],
                designated_foil=case["lure_answer"],
            )
            result["endpoint"] = endpoint
            if not endpoint["status"].startswith("available_"):
                result["status"] = endpoint["status"]
                checkpoint("endpoint_unavailable")
                continue
            wrong, correct = (
                endpoint["endpoints"][key]["first_token_id"]
                for key in ("observed_wrong", "correct")
            )
            expected_first = wrong if case["condition"] == "trap" else correct
            if baseline["generated_token_ids"][0] != expected_first:
                result["status"] = "unavailable_actual_first_generated_token_not_numeric_endpoint"
                checkpoint("endpoint_unavailable")
                continue
            h0 = anchors["h0_by_case"][cid]
            reference["score"] = float(
                head["logits"][wrong].float() - head["logits"][correct].float()
            )

            def probe(name, *, gradient=False, delta=None):
                result["probe_forward_calls"] += 1

                def count_backward():
                    result["backward_calls"] += 1

                value = local.first_prefill_score(
                    model,
                    controller.head,
                    first_forward["kwargs"],
                    module_path=f"model.language_model.layers.{LAYER}",
                    anchor=h0,
                    wrong_id=wrong,
                    correct_id=correct,
                    gradient=gradient,
                    delta=delta,
                    on_backward=count_backward,
                )
                tensors[cid + ":" + name] = value
                return value

            try:
                identity = probe("identity")
                local.require_exact_reference(identity, reference)
                differentiated = probe("gradient", gradient=True)
                local.require_exact_reference(differentiated, reference)
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
                NotImplementedError,
            ) as error:
                result.update(
                    status="unavailable_exact_native_gradient_replay",
                    failure=safe_failure_details(error),
                    source_traceback=safe_source_traceback(error),
                    gradient_attribution_allowed=False,
                )
                checkpoint("gradient_unavailable")
                continue
            gradient = differentiated["gradient"]
            result.update(
                identity=score_receipt(identity),
                gradient=score_receipt(differentiated),
                attribution=gradient_attribution(
                    gradient,
                    asset["source_fit_encodings"][cid],
                    asset["banks"],
                    anchors["decoder_vectors"],
                    anchors["feature_ids"].tolist(),
                    h0,
                ),
                finite_edits=[],
            )
            physical = physical_directions(
                h0,
                asset["source_fit_encodings"][cid],
                asset["banks"],
                anchors["decoder_vectors"],
                anchors["feature_ids"].tolist(),
            )
            for arm, direction in physical.items():
                for step in STEPS:
                    plus = probe(f"{arm}_plus_{step}", delta=step * direction["physical_delta"])
                    minus = probe(f"{arm}_minus_{step}", delta=-step * direction["physical_delta"])
                    result["finite_edits"].append(
                        {
                            "arm": arm,
                            **local.finite_edit_record(
                                gradient,
                                h0,
                                direction["physical_delta"],
                                step,
                                plus,
                                minus,
                                reference["score"],
                            ),
                            "plus": score_receipt(plus),
                            "minus": score_receipt(minus),
                        }
                    )
            result.update(status="local_diagnostic_available", gradient_attribution_allowed=True)
            checkpoint("diagnostic")
        if local.hook_inventory(model) != hooks_initial or any(
            p.grad is not None or p.requires_grad for p in model.parameters()
        ):
            raise ValueError("Final_hook_or_parameter_gradient_restoration_failed")
        if not typed_equal(controller.snapshot(), initial):
            raise ValueError("All_named_weights_changed_during_local_diagnostic")
        complete = True
    finally:
        if controller is not None:
            controller.restore()
            runtime.update(
                restoration=controller.restoration, final_named_snapshot=controller.snapshot()
            )
        runtime["elapsed_seconds"] = time.perf_counter() - started
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        clear_device_cache()
    print(f"DONE targeted local Jacobian: {len(rows)} inputs, no trained J-Lens claim", flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
