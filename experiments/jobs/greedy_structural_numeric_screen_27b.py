"""Same frozen 96 questions at 27B; source-parameter continuity, not SAE fit."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as science  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_precision_bridge import (  # noqa: E402
    MODEL,
    SYSTEM,
    PrecisionController,
    first_head_logits,
    observe_applied_prefill,
    tensor_digest,
)
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import generate_qwen_text_response  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import load_qwen_text_generation_model  # noqa: E402

JOB = "greedy_structural_numeric_screen_27b"
PREFIX = "research_20261006_greedy_27b_structural_numeric_screen"
BRIDGE_NAME = PREFIX + "_source_bridge"
ROLE = "posthoc_development_same_structural_questions_model_size_comparison"
BRIDGE_ROLE = "development_27b_named_parameter_and_native_prefix_continuity_bridge"
LAYERS = (47, 55, 63)
WIDTH = 5120
BLOCK = native.BLOCK
ASSET_PATH = science.ASSET_PATH
MAIN_SYSTEM = science.MAIN_SYSTEM
RUNTIME_SUFFIX = science.RUNTIME_SUFFIX
TEMPLATES = science.TEMPLATES
SPLIT_RECIPE = science.SPLIT_RECIPE
asset_bytes = science.asset_bytes
dataset = science.dataset
chunk_cases = science.chunk_cases
STARTUP_CONTRACT = science.STARTUP_CONTRACT
LIMITATION = (
    science.LIMITATION
    + " Same questions at another size are development model comparison, not independent test. "
    "All named head/trunk parameter hashes must match the earlier 27B checkpoint "
    "before generation; "
    "this is source checkpoint continuity, not proof from nullable HF commit metadata. "
    "No SAE is loaded and no candidate/feature selection is performed. "
    "Original L55 source continuity is checked separately from newly captured L47/L63 states. "
    "Model buffers/tokenizer bytes are not fully attested; original four native prefixes/raw/"
    "first-head logits and L55 h0 are checked exactly."
)


def state_ok(value):
    return (
        torch.is_tensor(value)
        and value.dtype == torch.bfloat16
        and tuple(value.shape) == (WIDTH,)
        and value.is_contiguous()
        and bool(torch.isfinite(value).all())
    )


@contextlib.contextmanager
def observe_generate(model, expected_ids, thinking):
    """Observe the existing generation function's actual input/output, no forward."""
    missing = object()
    instance_method = model.__dict__.get("generate", missing)
    original, captured = model.generate, {}

    def observed(*args, **kwargs):
        if captured:
            raise ValueError("Exactly_one_actual_generate_call_required")
        ids = kwargs.get("input_ids")
        expected = native.policy(thinking)
        if (
            not torch.is_tensor(ids)
            or ids.ndim != 2
            or ids.shape[0] != 1
            or ids[0].tolist() != expected_ids
            or kwargs.get("do_sample") is not False
            or type(kwargs.get("num_beams")) is not int
            or kwargs["num_beams"] != 1
            or type(kwargs.get("max_new_tokens")) is not int
            or kwargs["max_new_tokens"] != expected["max_new_tokens"]
            or kwargs.get("use_cache") is not True
        ):
            raise ValueError("Actual_native_generation_input_or_policy_changed")
        result = original(*args, **kwargs)
        if (
            not torch.is_tensor(result)
            or result.ndim != 2
            or result.shape[0] != 1
            or result.shape[1] <= len(expected_ids)
            or result[0, : len(expected_ids)].tolist() != expected_ids
        ):
            raise ValueError("Actual_generated_sequence_or_prefix_identity_mismatch")
        captured.update(
            prompt_token_ids=ids[0].tolist(),
            generated_token_ids=result[0, len(expected_ids) :].tolist(),
            calls=1,
        )
        return result

    model.generate = observed
    try:
        yield captured
        if captured.get("calls") != 1:
            raise ValueError("Exactly_one_actual_generate_call_required")
    finally:
        if instance_method is missing:
            delattr(model, "generate")
        else:
            model.generate = instance_method


def generate_case(model, processor, source, thinking, *, replacement=None):
    if type(thinking) is not bool or (thinking and replacement is not None):
        raise ValueError("Boolean_native_mode_and_OFF_identity_only_required")
    inputs, messages, multimodal = native.strict_chat_inputs(processor, source["prompt"], thinking)
    ids = inputs["input_ids"][0].tolist()
    eos = native.normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    trace_context = (
        contextlib.nullcontext(None)
        if thinking
        else prefill_state_hook(
            model,
            LAYERS,
            prompt_length=len(ids),
            block_path_template=BLOCK,
            replacements=None if replacement is None else {55: replacement},
        )
    )
    case = LureCase(
        source["case_id"],
        source["primary_type"],
        source["prompt"],
        source["correct_answer"],
        source["lure_answer"],
    )
    applied_context = (
        contextlib.nullcontext(None)
        if thinking
        else observe_applied_prefill(model, prompt_length=len(ids))
    )
    with (
        trace_context as trace,
        applied_context as applied,
        observe_generate(model, ids, thinking) as observed,
    ):
        response = generate_qwen_text_response(
            model,
            processor,
            case,
            model_id=MODEL,
            enable_thinking=thinking,
            system_prompt=MAIN_SYSTEM,
            max_new_tokens=native.policy(thinking)["max_new_tokens"],
            do_sample=False,
            seed=42,
            generation_kwargs={"num_beams": 1, "use_cache": True},
        )
    generated = observed["generated_token_ids"]
    if len(generated) > native.policy(thinking)["max_new_tokens"] or any(
        t in eos for t in generated[:-1]
    ):
        raise ValueError("Actual_token_budget_or_EOS_sequence_changed")
    ended = generated[-1] in eos
    legacy_truncated = response.hit_max_tokens
    actual_truncated = len(generated) >= native.policy(thinking)["max_new_tokens"] and not ended
    # Bookkeeping uses the actual model EOS policy; no model setting or token changes.
    response = dataclasses.replace(response, hit_max_tokens=actual_truncated)
    scored = json.loads(json.dumps(numeric_behavior_row(response)))
    decoded = processor.decode(generated, skip_special_tokens=False)
    synthetic = thinking and "<think>" not in decoded
    if response.raw_text != ("<think>\n" + decoded if synthetic else decoded):
        raise ValueError("Actual_decode_and_existing_generation_raw_mismatch")
    states = {} if thinking else trace.vectors
    if not thinking and (
        set(states) != set(LAYERS)
        or any(not state_ok(s) for s in states.values())
        or trace.calls != {layer: 1 for layer in LAYERS}
    ):
        raise ValueError("All_three_actual_OFF_BF16_prefill_states_required")
    if not thinking and (
        not state_ok(applied["state"])
        or applied["calls"] != 1
        or not torch.equal(applied["state"], states[55] if replacement is None else replacement)
    ):
        raise ValueError("Actual_L55_prefill_replacement_mismatch")
    observed_foil = scored["valid_complete_answer"] and scored["answer_label"] == "lure"
    return {
        **source,
        **scored,
        "target_type": source["primary_type"],
        "decoded_generated_text": decoded,
        "thinking_open_tag_synthesized_from_prompt": synthetic,
        "prompt_token_ids": ids,
        "generated_token_ids": generated,
        "eos_token_ids": eos,
        "ended_with_eos": ended,
        "chat_template_messages": messages,
        "multimodal_text_content": multimodal,
        "legacy_textual_thinking_fallback_used": False,
        "effective_generation_policy": native.policy(thinking),
        "hypothesized_foil_observed_this_run": observed_foil,
        "behavior_label": "hypothesized_foil" if observed_foil else scored["answer_label"],
        "captured_layers": [] if thinking else list(LAYERS),
        "prefill_calls": {} if thinking else trace.calls,
        "prefill_state_sha256": {}
        if thinking
        else {str(layer): native.tensor_sha256(state) for layer, state in states.items()},
        "generation_reused_noop": False,
        "max_retries": 0,
        "use_cache": True,
        "legacy_helper_truncated_flag": legacy_truncated,
        "truncation_policy": "actual_model_generation_config_EOS_no_token_changes",
        "applied_l55_sha256": None if thinking else tensor_digest(applied["state"]),
    }, states


def source_parameter_proof(model, expected):
    if MAIN_SYSTEM != SYSTEM or model.training is not False:
        raise ValueError("Original_MAIN_system_or_eval_mode_changed")
    model.requires_grad_(False)
    controller = PrecisionController(model)
    if not native.typed_equal(controller.original, expected):
        raise ValueError("All_named_BF16_head_and_trunk_parameters_differ_from_source")
    return controller, {
        "model_id": MODEL,
        "source_checkpoint_parameter_continuity_established": True,
        "named_parameter_snapshot": controller.original,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
        "raw_config_commit_hash": getattr(model.config, "_commit_hash", None),
        "HF_metadata_alone_used_as_weight_proof": False,
        "SAE_loaded": False,
    }


def behavior_summary(rows, cases, *, complete):
    summary = science.summary(rows, cases, complete=complete)
    summary.update(job=JOB, evaluation_role=ROLE, model_id=MODEL, interpretation_limit=LIMITATION)
    return summary


def bridge_matches(row, source, state, first_logits):
    return (
        row["raw_text"] == source["source_raw_text"]
        and row["prompt_token_ids"] == source["source_prompt_token_ids"]
        and state_ok(state)
        and tensor_digest(state) == source["source_h0_sha256"]
        and native.typed_equal(first_logits, source["source_first_token_logits"])
    )


def own_identity_matches(baseline, identity, before, after):
    """New-run native identity; old source generated IDs were not exported."""
    return all(
        native.typed_equal(baseline.get(key), identity.get(key))
        for key in (
            "prompt_token_ids",
            "generated_token_ids",
            "raw_text",
            "decoded_generated_text",
            "eos_token_ids",
            "ended_with_eos",
        )
    ) and all(torch.equal(before[layer], after[layer]) for layer in LAYERS)


def run(config_path, output_root):
    from scripts import append_greedy_structural_numeric_screen_27b_20261006 as builder

    config = load_toml(config_path)
    stage_name = config["probe"]["stage"]
    chunk = config["probe"]["chunk"]
    raw = (ROOT / ASSET_PATH).read_bytes()
    source_raw = (ROOT / builder.BRIDGE_ASSET_PATH).read_bytes()
    source = json.loads(source_raw)
    anchor_raw = (ROOT / builder.ANCHOR_PATH).read_bytes()
    anchors = torch.load(ROOT / builder.ANCHOR_PATH, map_location="cpu", weights_only=True)
    builder.validate_inputs(config, source, anchor_raw, root=ROOT)
    validated = validate_provenance_assets(config, ROOT)
    if raw != asset_bytes():
        raise ValueError("Frozen_same_96_question_asset_changed")
    bridge = stage_name == "source_bridge"
    cases = source["cases"] if bridge else chunk_cases(json.loads(raw), chunk)
    output = Path(output_root) / config["run"]["name"]
    output.mkdir(parents=True, exist_ok=True)
    startup = science.validate_startup_directory(output)
    rows, states, identities, token_ids = [], {}, {}, {}
    started, stage, complete, failure, proof = time.perf_counter(), "model_load", False, None, None
    for name, value in (
        ("config_snapshot.json", config),
        ("cohort.json", json.loads(raw)),
        ("case_metadata.json", cases),
        ("source_checkpoint.json", source),
        ("startup_validation.json", startup),
        ("provenance_validation.json", validated),
    ):
        write_json(output / name, value)
    (output / "source_anchors.pt").write_bytes(anchor_raw)

    def publish():
        summary = (
            builder.bridge_summary(rows, complete=complete, source_gate=complete)
            if bridge
            else behavior_summary(rows, cases, complete=complete)
        )
        if failure:
            summary.update(
                status="failed_structural_27b_screen",
                failure_stage=stage,
                failure_reason_code=failure,
            )
        write_json(output / "baselines.json", rows)
        write_json(output / "responses.json", [])
        write_json(output / "prompt_token_ids.json", token_ids)
        save_tensor(states, output / "off_prefill_states.pt")
        save_tensor(identities, output / "identity_states.pt")
        write_json(output / "summary.json", summary)
        write_json(
            output / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 8 if bridge else 64,
                "complete": complete,
                "failed": failure is not None,
                "n_baselines": len(rows),
                "n_responses": 0,
                "off_captured_cases": len(states),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        model, processor = load_qwen_text_generation_model(
            MODEL, device_map="auto", dtype="bfloat16"
        )
        model.eval()
        stage = "all_named_parameter_continuity"
        controller, proof = source_parameter_proof(model, source["expected_weight_snapshot"])
        write_json(output / "model_proof.json", proof)
        write_json(output / "runtime.json", builder.runtime_recipe(config, proof))
        if bridge:
            backend = getattr(processor, "tokenizer", processor)
            for case in cases:
                cid = case["case_id"]
                baseline_row = None
                first_ids = [
                    backend.encode(case[f], add_special_tokens=False)[0]
                    for f in ("correct_answer", "lure_answer")
                ]
                for arm in ("baseline", "identity"):
                    stage = "source_native_" + arm
                    with first_head_logits(controller.head, *first_ids) as logits:
                        row, capture = generate_case(
                            model,
                            processor,
                            case,
                            False,
                            replacement=None if arm == "baseline" else anchors["states"][cid],
                        )
                    matched = bridge_matches(row, case, capture[55], dict(logits))
                    row.update(
                        arm=arm,
                        source_continuity_matched=matched,
                        source_first_token_logits=dict(logits),
                        evaluation_role=BRIDGE_ROLE,
                    )
                    rows.append(row)
                    (states if arm == "baseline" else identities)[cid] = capture
                    token_ids[cid + "::" + arm] = row["prompt_token_ids"]
                    publish()
                    if not matched or (
                        arm == "identity"
                        and not own_identity_matches(baseline_row, row, states[cid], capture)
                    ):
                        raise ValueError("Original_source_prefix_h0_raw_or_first_logits_changed")
                    if arm == "baseline":
                        baseline_row = row
        else:
            for thinking in (False, True):
                stage = "ON_behavior" if thinking else "OFF_three_layer_capture"
                for case in cases:
                    row, capture = generate_case(model, processor, case, thinking)
                    rows.append(row)
                    token_ids[case["case_id"] + ("::ON" if thinking else "::OFF")] = row[
                        "prompt_token_ids"
                    ]
                    if not thinking:
                        states[case["case_id"]] = capture
                    publish()
        stage = "final_named_parameter_continuity"
        final_snapshot = controller.snapshot()
        if not native.typed_equal(final_snapshot, source["expected_weight_snapshot"]):
            raise ValueError("Named_parameters_changed_during_behavior")
        proof["final_named_parameter_snapshot"] = final_snapshot
        proof["named_parameters_unchanged_after_generation"] = True
        write_json(output / "model_proof.json", proof)
        write_json(output / "runtime.json", builder.runtime_recipe(config, proof))
        if len(rows) != (8 if bridge else 64) or len(states) != (4 if bridge else 32):
            raise ValueError("Whole_planned_27B_matrix_required")
        complete = True
        publish()
        print(
            "DONE structural 27B screen: " + ("source bridge 8/8" if bridge else "behavior 64/64"),
            flush=True,
        )
    except Exception as error:
        failure = "Structural_27B_failed_" + stage + "_" + type(error).__name__
        publish()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
