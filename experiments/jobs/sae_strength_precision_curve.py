"""Prespecified physical-edit strength curve across head precision, four DEV inputs.

No SAE is loaded, no answer is used to select an amplitude, and no new independent
questions are introduced. All 100 actual generation conditions remain in the ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import torch  # noqa: E402

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_response_row,
    strict_numeric_output,
)
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    runtime_backend,
    safe_failure_details,
    safe_source_traceback,
)
from experiments.jobs.sae_precision_bridge import (  # noqa: E402
    CASE_IDS,
    CONDITIONS,
    MODEL,
    PHASES,
    POLICY,
    SYSTEM,
    PrecisionController,
    first_head_logits,
    observe_applied_prefill,
    tensor_digest,
)
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
)

NAME = "research_20261006_greedy_l55_strength_precision_curve"
ROLE = "development_fixed_physical_strength_precision_curve"
AMPLITUDES = (0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5)
SOURCE_ARMS = ("baseline", "identity", "fixed_alpha1")
EXPECTED = 100
LIMIT = (
    "Four already known DEV inputs: one cat family and an arithmetic control. "
    "Nine amplitudes fixed before this experiment; 100 generation conditions, not "
    "100 independent questions or repeated stochastic samples. No best-amplitude "
    "selection, SAE loading/re-encoding/refitting/reranking, new generalization, "
    "J-Lens, gradients, circuit proof or minimal causal feature-set claim. The edit "
    "scales the archived realized delta, not the unrounded SAE proposal. Head-only "
    "precision changes and restored outputs are within-model technical diagnostics. "
    "Weight SHA covers named parameters, not every possible dynamic model buffer. "
    "First-token raw head logits are not full-answer probabilities or processed logits. "
    "Wrong, invalid and truncated responses remain in all declared denominators."
)


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            typed_equal(value, second[key]) for key, value in first.items()
        )
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def amplitude_arm(alpha):
    if type(alpha) is not float or alpha not in AMPLITUDES:
        raise ValueError("Only the nine prespecified floating-point amplitudes are supported")
    return "fixed_alpha1" if alpha == 1.0 else f"fixed_alpha_{alpha:g}"


def planned_attempts():
    result = []
    for phase in PHASES:
        # Replicate the source's twelve conditions first, before extending the curve.
        batches = [(("baseline", 0.0), ("identity", 0.0), ("fixed_alpha1", 1.0))]
        if phase != "bf16_restored":
            batches.append(
                tuple((amplitude_arm(alpha), alpha) for alpha in AMPLITUDES if alpha != 1.0)
            )
        for batch in batches:
            for cid in CASE_IDS:
                for arm, alpha in batch:
                    result.append(
                        {
                            "phase": phase,
                            "case_id": cid,
                            "arm": arm,
                            "fraction": alpha,
                            "status": "not_run",
                        }
                    )
    return result


def physical_replacement(state, delta, alpha):
    if (
        type(alpha) is not float
        or alpha not in AMPLITUDES
        or not isinstance(state, torch.Tensor)
        or state.dtype != torch.bfloat16
        or state.shape != (5120,)
        or not isinstance(delta, torch.Tensor)
        or delta.dtype != torch.float32
        or delta.shape != state.shape
        or not bool(torch.isfinite(state).all())
        or not bool(torch.isfinite(delta).all())
    ):
        raise ValueError("A fixed BF16 h0, realized FP32 delta and declared amplitude are required")
    return (state.float() + alpha * delta).to(torch.bfloat16).contiguous()


def validate_inputs(config, asset, anchors):
    gen, model, recipe = config["generation"], config["model"], config["strength_precision"]
    if (
        config["run"] != {"name": NAME, "job": "sae_strength_precision_curve"}
        or model.get("id") != MODEL
        or type(model.get("layer")) is not int
        or model["layer"] != 55
        or model.get("dtype") != "bfloat16"
        or gen.get("system_prompt") != SYSTEM
        or gen.get("do_sample") is not False
        or type(gen.get("num_beams")) is not int
        or gen["num_beams"] != 1
        or not typed_equal(gen.get("seeds"), [42])
        or type(gen.get("max_new_tokens")) is not int
        or gen["max_new_tokens"] != 64
        or not typed_equal(recipe.get("amplitudes"), list(AMPLITUDES))
        or not typed_equal(recipe.get("phases"), list(PHASES))
        or recipe.get("head_only") is not True
        or recipe.get("SAE_reencoding") is not False
        or recipe.get("automatic_amplitude_selection") is not False
        or asset.get("evaluation_role") != ROLE
        or asset.get("source_system_prompt") != SYSTEM
        or asset.get("feature_selection_allowed") is not False
        or asset.get("independent_generalization") is not False
        or asset.get("automatic_amplitude_selection") is not False
        or not typed_equal(asset.get("amplitudes"), list(AMPLITUDES))
        or tuple(case["case_id"] for case in asset["cases"]) != CASE_IDS
        or set(anchors) != {"states", "deltas"}
        or set(anchors["states"]) != set(CASE_IDS)
        or set(anchors["deltas"]) != set(CASE_IDS)
    ):
        raise ValueError("Only the fixed four-case MAIN greedy 100-condition curve is supported")
    replacements = {}
    for case, condition in zip(asset["cases"], CONDITIONS, strict=True):
        cid, state, delta = (
            case["case_id"],
            anchors["states"][case["case_id"]],
            anchors["deltas"][case["case_id"]],
        )
        replacement = physical_replacement(state, delta, 1.0)
        if (
            case["condition"] != condition
            or not strict_numeric_output(case["correct_answer"])
            or not strict_numeric_output(case["lure_answer"])
            or not torch.equal(replacement.float() - state.float(), delta)
            or tensor_digest(state) != case["h0_sha256"]
            or tensor_digest(delta) != case["actual_delta_sha256"]
            or tensor_digest(replacement) != case["replacement_sha256"]
        ):
            raise ValueError("Frozen source input, realized delta or alpha1 replacement changed")
        replacements[cid] = {
            alpha: physical_replacement(state, delta, alpha) for alpha in AMPLITUDES
        }
    source_keys = {(r["case_id"], r["arm"]) for r in asset["source_bf16_replication"]}
    if (
        len(asset["source_bf16_replication"]) != 12
        or source_keys != {(cid, arm) for cid in CASE_IDS for arm in SOURCE_ARMS}
        or len(asset["source_weight_snapshots"]) != 3
        or [s.get("phase") for s in asset["source_weight_snapshots"]] != list(PHASES)
    ):
        raise ValueError("Twelve verified source conditions and three snapshots are required")
    return replacements


def summarize_curve(
    rows, asset, *, technical_completed, source_identity, source_weights, restoration
):
    lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
    complete = len(lookup) == len(rows) == EXPECTED
    expected_source = {(r["case_id"], r["arm"]): r for r in asset["source_bf16_replication"]}
    source_replication = all(
        ("bf16_initial", cid, arm) in lookup
        and all(
            typed_equal(lookup[("bf16_initial", cid, arm)][field], source[field])
            for field in ("raw_text", "first_token_logits")
        )
        for (cid, arm), source in expected_source.items()
    )
    restored = complete and all(
        all(
            typed_equal(lookup[(PHASES[0], cid, arm)][field], lookup[(PHASES[2], cid, arm)][field])
            for field in ("raw_text", "first_token_logits")
        )
        for cid in CASE_IDS
        for arm in SOURCE_ARMS
    )
    matched = complete and all(
        all(
            typed_equal(
                lookup[(PHASES[0], cid, amplitude_arm(alpha))][field],
                lookup[(PHASES[1], cid, amplitude_arm(alpha))][field],
            )
            for field in ("h0_sha256", "observed_post_sha256", "observed_actual_delta_sha256")
        )
        for cid in CASE_IDS
        for alpha in AMPLITUDES
    )
    applied = complete and all(r["applied_state_bit_exact"] for r in rows)
    valid = complete and all(r["valid_complete_answer"] for r in rows)
    gate = bool(
        technical_completed
        and complete
        and source_identity
        and source_weights
        and source_replication
        and restored
        and matched
        and applied
        and valid
        and restoration.get("passed") is True
    )
    return {
        "evaluation_role": ROLE,
        "n_cases": 4,
        "expected_free_generation_attempts": EXPECTED,
        "completed_free_generation_attempts": len(rows),
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_interventions": sum(r["arm"] != "baseline" for r in rows),
        "technical_completed": bool(technical_completed),
        "source_identity_passed": bool(source_identity and complete),
        "source_weight_identity_passed": bool(source_weights),
        "applied_state_identity_passed": bool(applied),
        "first_bf16_source_raw_and_first_logits_passed": bool(source_replication),
        "same_amplitude_physical_state_passed": bool(matched),
        "restored_weight_identity_passed": restoration.get("passed") is True,
        "restored_raw_and_first_logits_passed": bool(restored),
        "complete_valid_output_gate": bool(valid),
        "strength_precision_gate": gate,
        "status": "completed_protocol_matched_strength_precision_diagnostic"
        if gate
        else "completed_unvalidated_strength_precision_diagnostic"
        if technical_completed
        else "technical_failure_strength_precision_diagnostic",
        "correct": sum(r["evaluation_label"] == "correct" for r in rows),
        "lure": sum(r["evaluation_label"] == "lure" for r in rows),
        "other": sum(r["evaluation_label"] == "other" for r in rows),
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_complete_output": sum(not r["valid_complete_answer"] for r in rows),
        "amplitudes": list(AMPLITUDES),
        "automatic_amplitude_selection": False,
        "independent_generalization": False,
        "official_trained_jlens": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    receipt = validate_provenance_assets(config, ROOT)
    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    anchor_path = ROOT / config["strength_precision"]["anchor_path"]
    if (
        hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        != config["strength_precision"]["anchor_sha256"]
    ):
        raise ValueError("Frozen source anchor checksum changed before model loading")
    anchors = torch.load(anchor_path, weights_only=True, map_location="cpu")
    replacements = validate_inputs(config, asset, anchors)
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    rows, attempts, snapshots, captured, applied, tokens = [], planned_attempts(), [], {}, {}, {}
    runtime = {
        "status": "not_loaded",
        "evaluation_role": ROLE,
        "effective_generation_policy": POLICY,
        "restoration": {"passed": False},
        "source_weight_identity_passed": False,
    }
    started, controller, model, stage = time.perf_counter(), None, None, "model_load"
    technical_completed, source_identity, source_weights, failure = False, True, False, None

    def save():
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("phase_weight_snapshots.json", snapshots),
            ("prompt_token_ids.json", tokens),
            ("runtime.json", runtime),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
        ):
            atomic_json(destination / name, value)
        for name, value in (("captured_states.pt", captured), ("applied_states.pt", applied)):
            temporary = destination / (name + ".tmp")
            torch.save(value, temporary)
            temporary.replace(destination / name)
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "completed": len(rows),
                "total": EXPECTED,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    atomic_json(destination / "config_snapshot.json", config)
    atomic_json(destination / "original_cohort.json", asset)
    atomic_json(destination / "provenance_validation.json", receipt)
    atomic_json(
        destination / "frozen_anchor_receipt.json",
        {
            "path": config["strength_precision"]["anchor_path"],
            "sha256": config["strength_precision"]["anchor_sha256"],
            "no_SAE_encoding": True,
        },
    )
    save()
    try:
        model, tokenizer = load_qwen_text_generation_model(
            MODEL, device_map=config["model"].get("device_map", "auto"), dtype="bfloat16"
        )
        model.eval()
        model.requires_grad_(False)
        stage = "source_weight_identity_before_generation"
        controller = PrecisionController(model)
        source_original = {
            k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"
        }
        source_weights = typed_equal(controller.original, source_original)
        runtime["source_weight_identity_passed"] = source_weights
        runtime["loaded_initial_weight_snapshot"] = controller.original
        if not source_weights:
            raise ValueError("Loaded head/trunk parameter hashes differ from the completed source")
        backend = getattr(tokenizer, "tokenizer", tokenizer)
        first_ids = {}
        for case in asset["cases"]:
            encoded = [
                backend.encode(case[field], add_special_tokens=False)
                for field in ("correct_answer", "lure_answer")
            ]
            if any(not value or type(value[0]) is not int or value[0] < 0 for value in encoded):
                raise ValueError("Actual tokenizer requires valid answer first-token IDs")
            first_ids[case["case_id"]] = {
                "correct_first_token_id": encoded[0][0],
                "lure_first_token_id": encoded[1][0],
            }
        runtime.update(
            status="loaded",
            model_id=MODEL,
            layer_zero_based=55,
            model_training=model.training,
            backend=runtime_backend(model),
            source_output_head_weight_hash_recorded=True,
            head_path=controller.path,
            frozen_anchor_sha256=config["strength_precision"]["anchor_sha256"],
            answer_first_token_ids=first_ids,
        )
        for phase, source_snapshot in zip(PHASES, asset["source_weight_snapshots"], strict=True):
            stage = phase + "_weight_identity"
            snapshot = (
                controller.fp32()
                if phase == "fp32_head"
                else controller.restore()
                if phase == "bf16_restored"
                else controller.snapshot()
            )
            snapshots.append({"phase": phase, **snapshot})
            if not typed_equal(snapshots[-1], source_snapshot):
                source_weights = False
                runtime["source_weight_identity_passed"] = False
                raise ValueError("Head-only phase differs from the archived source weights")
            for attempt in (a for a in attempts if a["phase"] == phase):
                cid, arm, alpha = attempt["case_id"], attempt["arm"], attempt["fraction"]
                original = next(c for c in asset["cases"] if c["case_id"] == cid)
                case = LureCase(
                    case_id=cid,
                    family=original["condition"],
                    prompt=original["prompt"],
                    correct_answer=original["correct_answer"],
                    lure_answer=original["lure_answer"],
                )
                prepared = prepare_qwen_inputs(
                    tokenizer,
                    case.prompt,
                    system_prompt=SYSTEM,
                    enable_thinking=False,
                    use_chat_template=True,
                )
                actual_tokens = prepared["input_ids"][0].tolist()
                tokens[f"{phase}:{cid}"] = actual_tokens
                if actual_tokens != original["source_prompt_token_ids"]:
                    source_identity = False
                    raise ValueError("Exact source prompt-token identity failed")
                state = anchors["states"][cid]
                expected_post = replacements[cid][alpha] if alpha else state
                replacement = None if arm == "baseline" else {55: expected_post}
                first = [
                    first_ids[cid][key] for key in ("correct_first_token_id", "lure_first_token_id")
                ]
                stage = phase + "_" + arm
                with (
                    torch.inference_mode(),
                    prefill_state_hook(
                        model,
                        [55],
                        prompt_length=len(actual_tokens),
                        replacements=replacement,
                    ) as trace,
                    observe_applied_prefill(
                        model,
                        prompt_length=len(actual_tokens),
                    ) as observed,
                    first_head_logits(controller.head, *first) as logits,
                ):
                    row = numeric_response_row(
                        generate_qwen_text_response(
                            model,
                            tokenizer,
                            case,
                            model_id=MODEL,
                            enable_thinking=False,
                            system_prompt=SYSTEM,
                            max_new_tokens=64,
                            do_sample=False,
                            seed=42,
                            generation_kwargs={"num_beams": 1},
                        )
                    )
                pre, post = trace.vectors[55], observed["state"]
                key = f"{phase}:{cid}:{arm}"
                captured[key], applied[key] = pre, post
                exact = (
                    pre.dtype == torch.bfloat16
                    and pre.shape == (5120,)
                    and bool(torch.isfinite(pre).all())
                    and torch.equal(pre, state)
                )
                post_exact = (
                    post.dtype == torch.bfloat16
                    and post.shape == (5120,)
                    and bool(torch.isfinite(post).all())
                    and torch.equal(post, expected_post)
                )
                actual_delta = post.float() - pre.float()
                source_identity = source_identity and exact and post_exact
                valid = bool(
                    strict_numeric_output(row["raw_text"])
                    and not row["hit_max_tokens"]
                    and row["thinking_protocol_ok"]
                    and row["reasoning_tokens"] == 0
                )
                row.update(
                    phase=phase,
                    arm=arm,
                    fraction=alpha,
                    condition=original["condition"],
                    evaluation_role=ROLE,
                    known_development=True,
                    effective_generation_policy=POLICY,
                    valid_complete_answer=valid,
                    evaluation_label=row["answer_label"]
                    if valid
                    else "truncated"
                    if row["hit_max_tokens"]
                    else "invalid",
                    source_h0_bit_exact=exact,
                    h0_sha256=tensor_digest(pre),
                    source_h0_max_abs_difference=float((pre.float() - state.float()).abs().max()),
                    first_token_logits=dict(logits),
                    head_dtype=snapshot["head_dtype"],
                    source_actual_delta_sha256=original["actual_delta_sha256"],
                    requested_delta_l2=float((alpha * anchors["deltas"][cid]).norm()),
                    edit_l2=float(actual_delta.norm()),
                    actual_delta_sha256=tensor_digest(actual_delta),
                    replacement_sha256=tensor_digest(expected_post),
                    prefill_capture_count=trace.calls[55],
                    applied_prefill_capture_count=observed["calls"],
                    applied_state_bit_exact=post_exact,
                    observed_post_sha256=tensor_digest(post),
                    observed_actual_delta_sha256=tensor_digest(actual_delta),
                    observed_edit_l2=float(actual_delta.norm()),
                )
                rows.append(row)
                attempt["status"] = "completed"
                save()
                if not exact or not post_exact:
                    raise ValueError("Actual pre/post-hook physical source-state identity failed")
        technical_completed = True
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, LookupError) as error:
        failure = {
            "stage": stage,
            "exception_type": type(error).__name__,
            "safe_exception": safe_failure_details(error),
            "source_traceback": safe_source_traceback(error),
            "exception_message_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
        }
    finally:
        if controller is not None:
            try:
                controller.restore()
            except (RuntimeError, ValueError, TypeError) as error:
                technical_completed = False
                failure = {
                    "stage": "final_restoration",
                    "exception_type": type(error).__name__,
                    "safe_exception": safe_failure_details(error),
                    "source_traceback": safe_source_traceback(error),
                    "exception_message_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                }
            runtime["restoration"] = controller.restoration
        runtime["failure"] = failure
        runtime["source_weight_identity_passed"] = source_weights
        summary = summarize_curve(
            rows,
            asset,
            technical_completed=technical_completed,
            source_identity=source_identity,
            source_weights=source_weights,
            restoration=runtime["restoration"],
        )
        summary["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(destination / "summary.json", summary)
        stage = "complete" if technical_completed else "technical_failure"
        save()
        if model is not None:
            del model
        clear_device_cache()
    print(
        f"DONE strength precision curve: {summary['status']}; {len(rows)}/100 attempts", flush=True
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
