"""Frozen DEV prompt-surface x output-budget diagnostic, without SAE fitting.

All 48 conditions are generated, even duplicated arithmetic text. First-step
raw head logits and post-processor scores are captured inside ACTUAL generate;
neither argmax is substituted for the first actual generated token.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_domain_transfer_preflight import (  # noqa: E402
    BLOCK_PATH,
    LAYERS,
    MODEL,
    MODEL_CONFIG_SHA256,
    MODEL_REVISION,
    SYSTEM,
    load_pinned_model,
    sha256_file,
    tensor_sha256,
)
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    _input_device,
    classify_lure_answer,
    prepare_qwen_inputs,
    split_qwen_thinking,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402

NAME = "research_20261006_greedy_9b_prompt_budget_cross"
ROLE = "posthoc_development_prompt_surface_budget_cross_diagnostic"
INVENTORY_PATH = f"experiments/assets/{NAME}_inventory.json"
SUFFIX = " Give one number only."
ANSWER_MARKER = "\nAnswer:"
BUDGETS = (64, 4096)
LIMITATION = (
    "Posthoc diagnostic on two already-observed DEVELOPMENT semantic families and two "
    "arithmetic controls. Four prompt surfaces and two output caps are conditions, not "
    "independent questions. Price remains its original heldout DEVELOPMENT split. "
    "No SAE fitting, feature selection, optimal-prompt selection, causal-mechanism claim "
    "or independent generalization is authorized. Earlier behavior runs did not record "
    "a model revision; matching model IDs does not prove matching weight revisions."
)


def split_exact_source_prompt(prompt, *, has_numeric_instruction):
    """Remove ONLY the frozen terminal markers, never replace text in the body."""
    if not isinstance(prompt, str) or not prompt.endswith(ANSWER_MARKER):
        raise ValueError("Source_terminal_answer_marker_mismatch")
    body = prompt[: -len(ANSWER_MARKER)]
    if has_numeric_instruction:
        if not body.endswith(SUFFIX):
            raise ValueError("Source_terminal_numeric_instruction_mismatch")
        body = body[: -len(SUFFIX)]
    elif body.endswith(SUFFIX):
        raise ValueError("Arithmetic_source_must_remain_unmodified")
    return body


def prompt_surface(body, numeric_instruction, answer_marker):
    if type(numeric_instruction) is not bool or type(answer_marker) is not bool:
        raise ValueError("Prompt_factors_require_booleans")
    return body + (SUFFIX if numeric_instruction else "") + (ANSWER_MARKER if answer_marker else "")


def generation_policy(budget):
    if type(budget) is not int or budget not in BUDGETS:
        raise ValueError("Unexpected_output_budget")
    return {
        "mode": "greedy",
        "do_sample": False,
        "num_beams": 1,
        "generation_seeds": [42],
        "max_new_tokens": budget,
        "enable_thinking": False,
        "use_cache": True,
        "head_dtype": "torch.bfloat16",
        "sampling_parameters_applied": False,
    }


class FirstStepScoreCapture:
    """Identity processor appended AFTER built-in processors; only first scores are kept."""

    def __init__(self):
        self.scores = None
        self.input_ids = None
        self.calls = 0

    def __call__(self, input_ids, scores):
        self.calls += 1
        if self.scores is None:
            if scores.ndim != 2 or scores.shape[0] != 1:
                raise ValueError("First_generation_score_shape_mismatch")
            self.scores = scores[0].detach().cpu().clone()
            self.input_ids = input_ids[0].detach().cpu().tolist()
        return scores


@contextmanager
def actual_head_capture(model):
    captured = {"raw_head_logits": None, "head_calls": 0}

    def hook(_module, _args, output):
        captured["head_calls"] += 1
        if captured["raw_head_logits"] is None:
            if not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[0] != 1:
                raise ValueError("Actual_head_output_shape_mismatch")
            captured["raw_head_logits"] = output[0, -1].detach().cpu().clone()

    handle = model.get_output_embeddings().register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def normalized_eos(value):
    result = [] if value is None else [value] if type(value) is int else value
    if (
        not isinstance(result, list)
        or any(type(token) is not int or token < 0 for token in result)
        or len(result) != len(set(result))
    ):
        raise ValueError("Generation_EOS_metadata_mismatch")
    return result


def processor_tail_guard(model):
    """Check, never change, optional HF processors appended after custom processors."""
    config = model.generation_config
    if (
        not hasattr(config, "renormalize_logits")
        or config.renormalize_logits is not False
        or not hasattr(config, "watermarking_config")
        or config.watermarking_config is not None
    ):
        raise ValueError("Post_custom_generation_processor_not_proven_disabled")
    return {"renormalize_logits": False, "watermarking_enabled": False}


def generate_condition(
    model, tokenizer, condition, *, layers=LAYERS, block_path=BLOCK_PATH, expected_width=4096
):
    budget = condition["max_new_tokens"]
    policy = generation_policy(budget)
    tail_proof = processor_tail_guard(model)
    inputs = prepare_qwen_inputs(
        tokenizer,
        condition["prompt"],
        system_prompt=SYSTEM,
        enable_thinking=False,
        use_chat_template=True,
    )
    prompt_ids = inputs["input_ids"][0].tolist()
    inputs = {key: value.to(_input_device(model)) for key, value in inputs.items()}
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    eos_ids = normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    tokenizer_eos = normalized_eos(getattr(backend, "eos_token_id", None))
    processor = FirstStepScoreCapture()
    kwargs = {
        "max_new_tokens": budget,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "logits_processor": [processor],
    }
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with prefill_state_hook(
        model, layers, prompt_length=len(prompt_ids), block_path_template=block_path
    ) as trace:
        with actual_head_capture(model) as head, torch.inference_mode():
            output = model.generate(**inputs, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generated = output[0, len(prompt_ids) :].tolist()
    raw_head, scores = head["raw_head_logits"], processor.scores
    if (
        not generated
        or processor.input_ids != prompt_ids
        or raw_head is None
        or scores is None
        or raw_head.ndim != 1
        or scores.shape != raw_head.shape
        or raw_head.dtype != torch.bfloat16
        or not bool(torch.isfinite(raw_head).all())
        or bool(torch.isnan(scores).any())
        or bool(torch.isposinf(scores).any())
        or not bool(torch.isfinite(scores).any())
    ):
        raise ValueError("Actual_first_generation_capture_mismatch")
    for layer in layers:
        state = trace.vectors[layer]
        if (
            state.dtype != torch.bfloat16
            or tuple(state.shape) != (expected_width,)
            or not bool(torch.isfinite(state).all())
            or trace.calls[layer] != 1
        ):
            raise ValueError("Actual_prefill_state_capture_mismatch")
    ended = generated[-1] in eos_ids
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    thinking, answer = split_qwen_thinking(raw)
    case = LureCase(
        case_id=condition["case_id"],
        family=condition["primary_type"],
        prompt=condition["prompt"],
        correct_answer=condition["correct_answer"],
        lure_answer=condition["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=MODEL,
        case_id=case.case_id,
        family=case.family,
        enable_thinking=False,
        prompt=case.prompt,
        correct_answer=case.correct_answer,
        lure_answer=case.lure_answer,
        raw_text=raw,
        thinking=thinking,
        answer=answer,
        answer_label=classify_lure_answer(answer, case),
        input_tokens=len(prompt_ids),
        output_tokens=len(generated),
        elapsed_seconds=time.perf_counter() - started,
        seed=42,
        hit_max_tokens=len(generated) >= budget and not ended,
        reasoning_tokens=0,
    )
    capture = {
        "states": trace.vectors,
        "raw_head_logits": raw_head,
        "processed_generation_scores": scores,
    }
    return {
        **numeric_behavior_row(response),
        **condition,
        "target_type": condition["primary_type"],
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated,
        "eos_token_ids": eos_ids,
        "tokenizer_eos_token_ids": tokenizer_eos,
        "ended_with_eos": ended,
        "use_cache": True,
        "effective_generation_policy": policy,
        "post_custom_processor_tail_guard": tail_proof,
        "raw_head_argmax_token_id": int(raw_head.argmax()),
        "processed_scores_argmax_token_id": int(scores.argmax()),
        "actual_first_generated_token_id": generated[0],
        "raw_argmax_matches_actual_first": int(raw_head.argmax()) == generated[0],
        "processed_argmax_matches_actual_first": int(scores.argmax()) == generated[0],
        "raw_head_logits_sha256": tensor_sha256(raw_head),
        "processed_generation_scores_sha256": tensor_sha256(scores),
        "head_calls": head["head_calls"],
        "score_processor_calls": processor.calls,
        "prefill_calls": trace.calls,
        "generation_reused_noop": False,
    }, capture


def compare_budgets(rows, captures):
    by_variant = {}
    for row in rows:
        own = by_variant.setdefault(row["prompt_variant_id"], {})
        if row["max_new_tokens"] in own:
            raise ValueError("Duplicate_prompt_budget_condition")
        own[row["max_new_tokens"]] = row
    comparisons = []
    for variant, own in by_variant.items():
        if set(own) != set(BUDGETS):
            continue  # partial checkpoints do not invent a completed comparison
        short, long = (own[budget] for budget in BUDGETS)
        a, b = (captures[row["case_id"]] for row in (short, long))
        comparisons.append(
            {
                "prompt_variant_id": variant,
                "base_case_id": short["base_case_id"],
                "condition_ids": [short["case_id"], long["case_id"]],
                "prompt_token_ids_exact": short["prompt_token_ids"] == long["prompt_token_ids"],
                "four_layer_h0_exact": all(
                    torch.equal(a["states"][layer], b["states"][layer]) for layer in LAYERS
                ),
                "raw_head_logits_exact": torch.equal(a["raw_head_logits"], b["raw_head_logits"]),
                "processed_generation_scores_exact": torch.equal(
                    a["processed_generation_scores"], b["processed_generation_scores"]
                ),
                "actual_first_generated_token_equal": short["generated_token_ids"][0]
                == long["generated_token_ids"][0],
                "raw_output_equal": short["raw_text"] == long["raw_text"],
                "generated_token_ids_equal": short["generated_token_ids"]
                == long["generated_token_ids"],
                "scoring_label_equal": short["answer_label"] == long["answer_label"],
                "short_label": short["answer_label"],
                "long_label": long["answer_label"],
                "short_truncated": short["hit_max_tokens"],
                "long_truncated": long["hit_max_tokens"],
            }
        )
    return comparisons


def descriptive_summary(rows, comparisons, *, complete):
    return {
        "status": "completed_prompt_budget_diagnostic" if complete else "partial_diagnostic",
        "n_base_cases": 6,
        "n_prompt_variants": 24,
        "n_conditions": 48,
        "n_baselines": len(rows),
        "n_interventions": 0,
        "n_generated_responses": len(rows),
        "n_noop_reused": 0,
        "n_budget_comparisons": len(comparisons),
        "labels": dict(Counter(row["answer_label"] for row in rows)),
        "truncated": sum(row["hit_max_tokens"] for row in rows),
        "invalid": sum(
            not row["valid_complete_answer"] and not row["hit_max_tokens"] for row in rows
        ),
        "prefill_equivalence_passed": complete
        and len(comparisons) == 24
        and all(
            all(
                item[key]
                for key in (
                    "prompt_token_ids_exact",
                    "four_layer_h0_exact",
                    "raw_head_logits_exact",
                )
            )
            for item in comparisons
        ),
        "processed_score_equivalence_passed": complete
        and len(comparisons) == 24
        and all(item["processed_generation_scores_exact"] for item in comparisons),
        "causal_interpretation_allowed": False,
        "feature_selection_allowed": False,
        "optimal_prompt_claim": False,
        "independent_validation": False,
        "automatic_sae_discovery_gate_allowed": False,
        "interpretation_limit": LIMITATION,
    }


def validate_config(config):
    model, gen, probe = (config[key] for key in ("model", "generation", "probe"))
    if (
        config["run"] != {"name": NAME, "job": "greedy_prompt_budget_cross"}
        or model["id"] != MODEL
        or model["revision"] != MODEL_REVISION
        or model["dtype"] != "bfloat16"
        or model["attn_implementation"] != "sdpa"
        or model["block_path_template"] != BLOCK_PATH
        or gen["do_sample"] is not False
        or type(gen["num_beams"]) is not int
        or gen["num_beams"] != 1
        or gen["seeds"] != [42]
        or any(type(seed) is not int for seed in gen["seeds"])
        or gen["enable_thinking"] is not False
        or gen["use_cache"] is not True
        or gen["system_prompt"] != SYSTEM
        or gen["budgets"] != list(BUDGETS)
        or any(type(budget) is not int for budget in gen["budgets"])
        or probe["case_selection_path"] != INVENTORY_PATH
        or probe["evaluation_role"] != ROLE
        or config["diagnostic"]["feature_selection_allowed"] is not False
        or config["diagnostic"]["automatic_sae_discovery_gate_allowed"] is not False
        or "sae" in config
    ):
        raise ValueError("Frozen_prompt_budget_protocol_mismatch")


def run(config_path, output_root):
    config = load_toml(config_path)
    validate_config(config)
    assets = validate_provenance_assets(config, ROOT)
    inventory_raw = (ROOT / INVENTORY_PATH).read_bytes()
    if hashlib.sha256(inventory_raw).hexdigest() != config["provenance"]["case_selection_sha256"]:
        raise ValueError("Frozen_prompt_budget_inventory_SHA_mismatch")
    inventory = json.loads(inventory_raw)
    conditions = inventory["conditions"]
    if len(conditions) != 48 or len({row["case_id"] for row in conditions}) != 48:
        raise ValueError("Frozen_prompt_budget_inventory_count_mismatch")
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    # The bootstrap creates job.log before invoking this job. Reject prior
    # scientific checkpoints, not that currently-owned transport log.
    if any(
        (destination / name).exists()
        for name in (
            "progress.json",
            "baselines.json",
            "responses.json",
            "config_snapshot.json",
            "inventory.json",
            "actual_prefill_captures.pt",
            "summary.json",
        )
    ):
        raise ValueError("Existing_prompt_budget_run_overwrite_forbidden")
    rows, captures = [], {}
    stage, model, tokenizer = "initialization", None, None
    started = time.perf_counter()

    def publish(*, complete=False, failed=False):
        comparisons = compare_budgets(rows, captures)
        summary = descriptive_summary(rows, comparisons, complete=complete)
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "budget_comparisons.json", comparisons)
        write_json(destination / "summary.json", summary)
        write_json(
            destination / "progress.json",
            {
                "complete": complete,
                "failed": failed,
                "stage": stage,
                "completed": len(rows),
                "total": 48,
                "n_baselines": len(rows),
                "n_responses": 0,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        save_tensor(captures, destination / "actual_prefill_captures.pt")
        print(f"[{stage}] {len(rows)}/48 generated", flush=True)

    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "inventory.json", inventory)
    write_json(destination / "provenance_validation.json", assets)
    publish()
    try:
        stage = "model_load"
        model, tokenizer, proof = load_pinned_model(config)
        tail_proof = processor_tail_guard(model)
        import transformers

        write_json(
            destination / "runtime.json",
            {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "model_id": MODEL,
                "model_revision": MODEL_REVISION,
                "model_provenance": proof,
                "model_config_sha256": MODEL_CONFIG_SHA256,
                "layers_zero_based": list(LAYERS),
                "block_path_template": BLOCK_PATH,
                "generation_seeds": [42],
                "budgets": list(BUDGETS),
                "enable_thinking": False,
                "use_cache": True,
                "head_dtype": "torch.bfloat16",
                "state_dtype": "torch.bfloat16",
                "job_source_sha256": sha256_file(__file__),
                "actual_prefill_inside_generate": True,
                "raw_head_logits_before_builtin_processors": True,
                "processed_scores_after_builtin_processors_before_greedy_selection": True,
                "post_custom_processor_tail_guard": tail_proof,
                "actual_first_token_from_generated_ids": True,
                "additional_standalone_forward": False,
                "source_revision_known": False,
                "causal_interpretation_allowed": False,
                "feature_selection_allowed": False,
                "optimal_prompt_claim": False,
            },
        )
        for condition in conditions:
            stage = "actual_generation_and_capture"
            row, capture = generate_condition(model, tokenizer, condition)
            rows.append(row)
            captures[row["case_id"]] = capture
            publish()
        stage = "complete"
        publish(complete=True)
        print("DONE prompt-budget cross: 48 generated responses", flush=True)
        return destination
    except Exception as exc:
        publish(failed=True)
        # Type only: never emit arbitrary library/network exception messages.
        raise RuntimeError(
            "Prompt_budget_cross_failed_" + stage + "_" + type(exc).__name__
        ) from None
    finally:
        del model, tokenizer
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/runs")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
