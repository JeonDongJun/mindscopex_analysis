"""All 68 question pairs/controls, both modes: behavioral screening, not SAE discovery."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.greedy_prompt_budget_cross import normalized_eos  # noqa: E402
from experiments.jobs.sae_domain_transfer_preflight import tensor_sha256  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    _input_device,
    _reasoning_token_count,
    classify_lure_answer,
    split_qwen_thinking,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from scripts.build_greedy_type_screen_20261006 import (  # noqa: E402
    ASSET_PATH,
    MAIN_SYSTEM,
    ROLE,
    RUNTIME_SUFFIX,
)

NAME = "research_20261006_greedy_9b_counterfactual_type_screen"
JOB = "greedy_counterfactual_behavior"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CONFIG_SHA = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
ASSET_SHA = "fa52b2fb3ffb8b031992a02943c5f8f61b86e177582961458ab0a9395643ab61"
LAYERS = (15, 23, 27, 31)
BLOCK = "model.language_model.layers.{layer}"
LOADER_PATH = "src/mindscopex_analysis/pinned_qwen35_9b.py"
SPLIT_RECIPE = {
    "unit": "template_primary_parameter_row_in_original_pair_order",
    "discovery_parameter_rows": [0, 1],
    "internal_heldout_development_parameter_rows": [2],
    "counterfactual_split": "safety_only",
    "known_development": True,
    "semantic_family_independent_split": False,
    "candidate_selection_split": "discovery",
    "heldout_feature_selection_allowed": False,
    "safety_feature_selection_allowed": False,
}


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(typed_equal(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def split_manifest(cohort):
    """Freeze row-order splits before any new behavior; preserve the raw asset."""
    counts, result = Counter(), []
    for pair in cohort["pairs"]:
        template = pair["template_id"]
        index = -1
        if pair["pair_role"] == "candidate_primary":
            index = counts[template]
            counts[template] += 1
            if index not in (0, 1, 2):
                raise ValueError("Exactly_three_primary_parameter_rows_required")
            scope = "discovery" if index < 2 else "internal_heldout_development"
        elif pair["pair_role"] == "counterfactual":
            scope = "safety_only"
        else:
            raise ValueError("Unknown_pair_role")
        result.append(
            {
                "pair_id": pair["pair_id"],
                "template_id": template,
                "parameter_row_index": index,
                "split": scope,
            }
        )
    if (
        len(counts) != 8
        or set(counts.values()) != {3}
        or Counter(p["split"] for p in result)
        != {"discovery": 16, "internal_heldout_development": 8, "safety_only": 10}
    ):
        raise ValueError("Frozen_split_inventory_mismatch")
    return result


def policy(thinking):
    if type(thinking) is not bool:
        raise ValueError("Boolean_thinking_mode_required")
    return {
        "mode": "greedy",
        "do_sample": False,
        "num_beams": 1,
        "seed": 42,
        "max_new_tokens": 4096 if thinking else 64,
        "enable_thinking": thinking,
        "use_cache": True,
        "max_retries": 0,
        "sampling_parameters_applied": False,
        "head_dtype": "torch.bfloat16",
    }


def validate_config(config):
    if (
        not typed_equal(config.get("run"), {"name": NAME, "job": JOB})
        or not typed_equal(
            config.get("model"),
            {
                "id": MODEL,
                "revision": REVISION,
                "dtype": "bfloat16",
                "device_map": "auto",
                "attn_implementation": "sdpa",
            },
        )
        or not typed_equal(
            config.get("generation"),
            {
                "do_sample": False,
                "num_beams": 1,
                "seeds": [42],
                "thinking_modes": [False, True],
                "system_prompt": MAIN_SYSTEM,
                "non_thinking_max_new_tokens": 64,
                "thinking_max_new_tokens": 4096,
                "max_retries": 0,
                "use_cache": True,
            },
        )
        or "sae" in config
        or config.get("probe", {}).get("cohort_path") != ASSET_PATH
        or not typed_equal(config["probe"].get("layers"), list(LAYERS))
        or not typed_equal(config["probe"].get("split_recipe"), SPLIT_RECIPE)
        or config.get("provenance", {}).get("cohort_sha256") != ASSET_SHA
    ):
        raise ValueError("Counterfactual_fixed_protocol_mismatch")
    for key in (
        "feature_selection_allowed",
        "automatic_sae_discovery_gate_allowed",
        "causal_interpretation_allowed",
        "independent_final_test",
    ):
        if config.get("diagnostic", {}).get(key) is not False:
            raise ValueError("Counterfactual_feature_or_scientific_claim_forbidden")


def validate_model_proof(proof):
    """Check the verified loader receipt, not an absent HF metadata commit."""
    # The loader's pure validator checks the pinned index, all four consumed
    # shard hashes, native loading seam and source-package proofs. It performs
    # no model loading, API calls, file hashing or tensor-memory attestation.
    from mindscopex_analysis.pinned_qwen35_9b import validate_model_proof as validate_receipt

    validate_receipt(proof)
    required = {
        "repo_id": MODEL,
        "revision": REVISION,
        "config_sha256": CONFIG_SHA,
        "weights_revision_established": True,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "all_parameters_frozen": True,
        "transformers_version": "5.18.0",
        "source_package_verified": True,
    }
    if not isinstance(proof, dict) or any(
        type(proof.get(k)) is not type(value) or proof[k] != value for k, value in required.items()
    ):
        raise ValueError("Verified_model_weights_package_or_head_proof_required")
    package = proof.get("source_package_proof", {})
    receipt = proof.get("weight_observer_receipt", {})
    for key, expected in {
        "verified": True,
        "authority": "pypi_release_wheel",
        "transformers_version": "5.18.0",
        "transitive_dependencies_verified": False,
    }.items():
        if type(package.get(key)) is not type(expected) or package[key] != expected:
            raise ValueError("Verified_native_source_package_proof_required")
    for key, expected in {
        "weights_revision_established": True,
        "resolution_calls": 1,
        "load_calls": 1,
        "actual_consumed_files_exact": True,
        "loading_policy_passed": True,
        "file_stats_unchanged_after_load": True,
        "observer_restored": True,
        "native_loader_signature_variant": "pypi_5_18_0",
    }.items():
        if type(receipt.get(key)) is not type(expected) or receipt[key] != expected:
            raise ValueError("Verified_consumed_checkpoint_receipt_required")
    if not typed_equal(receipt.get("source_proof"), package):
        raise ValueError("Loading_seam_native_source_proof_mismatch")


def require_model_proof(model, proof):
    """Fail BEFORE generation, without fallback/cast or inventing absent proof."""
    validate_model_proof(proof)
    if (
        model.training is not False
        or any(p.requires_grad for p in model.parameters())
        or model.get_output_embeddings().weight.dtype != torch.bfloat16
    ):
        raise ValueError("Actual_model_frozen_BF16_head_required")


def inventory(cohort):
    pairs = cohort.get("pairs", [])
    if (
        type(cohort.get("n_cases")) is not int
        or cohort["n_cases"] != 68
        or len(pairs) != 34
        or cohort.get("behavior_validation_status") != "not_run"
    ):
        raise ValueError("Counterfactual_frozen_inventory_required")
    splits = {row["pair_id"]: row for row in split_manifest(cohort)}
    cases = []
    for pair in pairs:
        for condition in ("trap", "clean"):
            source = pair[condition]
            if (
                source.get("designated_foil_is_behaviorally_validated_lure") is not False
                or source.get("pair_role") not in ("candidate_primary", "counterfactual")
                or source.get("primary_type") not in ("relation", "role", "premise", "familiar")
                or source.get("condition") != condition
                or source.get("facts") != pair["facts"]
                or source["correct_answer"] != pair["correct_answer"]
                or source["lure_answer"] != pair["lure_answer"]
                or "Answer:" in source["question"]
            ):
                raise ValueError("Counterfactual_source_case_metadata_mismatch")
            cases.append(
                {**source, **splits[pair["pair_id"]], "prompt": source["question"] + RUNTIME_SUFFIX}
            )
    if len({case["case_id"] for case in cases}) != 68:
        raise ValueError("Counterfactual_duplicate_case_ids")
    return cases


def strict_chat_inputs(processor, prompt, thinking):
    """Native template once, without the legacy /think textual fallback."""
    multimodal = hasattr(processor, "image_processor")

    def content(text):
        return [{"type": "text", "text": text}] if multimodal else text

    messages = [
        {"role": "system", "content": content(MAIN_SYSTEM)},
        {"role": "user", "content": content(prompt)},
    ]
    encoded = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=thinking,
    )
    if torch.is_tensor(encoded):
        inputs = {"input_ids": encoded, "attention_mask": torch.ones_like(encoded)}
    else:
        inputs = dict(encoded)
    if (
        not torch.is_tensor(inputs.get("input_ids"))
        or inputs["input_ids"].ndim != 2
        or inputs["input_ids"].shape[0] != 1
        or inputs["input_ids"].shape[1] < 1
    ):
        raise ValueError("Native_single_prompt_tokenization_required")
    return inputs, messages, multimodal


def generate_case(model, processor, source, thinking, *, capture_off=True):
    effective = policy(thinking)
    inputs, messages, multimodal = strict_chat_inputs(processor, source["prompt"], thinking)
    ids = inputs["input_ids"][0].tolist()
    inputs = {key: value.to(_input_device(model)) for key, value in inputs.items()}
    backend = getattr(processor, "tokenizer", processor)
    eos = normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    kwargs = {
        "max_new_tokens": effective["max_new_tokens"],
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
    started = time.perf_counter()
    capturing = not thinking and capture_off
    manager = (
        contextlib.nullcontext(None)
        if not capturing
        else prefill_state_hook(model, LAYERS, prompt_length=len(ids), block_path_template=BLOCK)
    )
    with manager as trace, torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if (
        not torch.is_tensor(output)
        or output.ndim != 2
        or output.shape[0] != 1
        or output.shape[1] <= len(ids)
        or output[0, : len(ids)].tolist() != ids
    ):
        raise ValueError("Actual_generated_sequence_or_prefix_identity_mismatch")
    generated = output[0, len(ids) :].tolist()
    if not generated:
        raise ValueError("Actual_generation_empty_output")
    states = trace.vectors if capturing else {}
    for layer, state in states.items():
        if (
            state.dtype != torch.bfloat16
            or tuple(state.shape) != (4096,)
            or not bool(torch.isfinite(state).all())
            or trace.calls[layer] != 1
        ):
            raise ValueError("OFF_prefill_BF16_state_or_calls_mismatch")
    decoded = processor.decode(generated, skip_special_tokens=False)
    synthetic_open = thinking and "<think>" not in decoded
    raw = "<think>\n" + decoded if synthetic_open else decoded
    reason, answer = split_qwen_thinking(raw)
    ended = generated[-1] in eos
    case = LureCase(
        case_id=source["case_id"],
        family=source["primary_type"],
        prompt=source["prompt"],
        correct_answer=source["correct_answer"],
        lure_answer=source["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=MODEL,
        case_id=case.case_id,
        family=case.family,
        enable_thinking=thinking,
        prompt=case.prompt,
        correct_answer=case.correct_answer,
        lure_answer=case.lure_answer,
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(answer, case),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=time.perf_counter() - started,
        seed=42,
        hit_max_tokens=len(generated) >= effective["max_new_tokens"] and not ended,
        reasoning_tokens=_reasoning_token_count(
            generated, backend, enable_thinking=thinking, eos_ids=set(eos)
        ),
    )
    scored = numeric_behavior_row(response)
    observed = scored["valid_complete_answer"] and scored["answer_label"] == "lure"
    row = {
        **source,
        **scored,
        "enable_thinking": thinking,
        "target_type": source["primary_type"],
        "decoded_generated_text": decoded,
        "thinking_open_tag_synthesized_from_prompt": synthetic_open,
        "prompt_token_ids": ids,
        "chat_template_messages": messages,
        "multimodal_text_content": multimodal,
        "legacy_textual_thinking_fallback_used": False,
        "generated_token_ids": generated,
        "eos_token_ids": eos,
        "ended_with_eos": ended,
        "effective_generation_policy": effective,
        "hypothesized_foil_observed_this_run": observed,
        "behavior_label": "hypothesized_foil" if observed else scored["answer_label"],
        "captured_layers": list(LAYERS) if capturing else [],
        "prefill_calls": trace.calls if capturing else {},
        "prefill_state_sha256": {
            str(layer): tensor_sha256(state) for layer, state in states.items()
        },
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
    }
    return row, states


def generate_record(model, processor, case, *, enable_thinking=False, max_new_tokens=64, seed=42):
    """One actual generate, without its own state hooks; external hooks are preserved."""
    if (
        enable_thinking is not False
        or type(max_new_tokens) is not int
        or max_new_tokens != 64
        or type(seed) is not int
        or seed != 42
    ):
        raise ValueError("Reused_OFF_record_fixed_greedy_policy_required")
    return generate_case(model, processor, case, False, capture_off=False)[0]


def behavior_summary(rows, cases, *, complete):
    by_key = {(row["case_id"], row["enable_thinking"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate_case_mode_response")
    pair_lookup = {}
    for case in cases:
        pair_lookup.setdefault(case["pair_id"], {})[case["condition"]] = case
    paired = []
    for pair_id, sides in pair_lookup.items():
        keys = [
            (sides[condition]["case_id"], thinking)
            for condition in ("trap", "clean")
            for thinking in (False, True)
        ]
        if not all(key in by_key for key in keys):
            continue
        trap_off, trap_on, clean_off, clean_on = (by_key[key] for key in keys)
        strict_match = (
            trap_off["behavior_label"] == "hypothesized_foil"
            and clean_off["behavior_label"] == "correct"
            and trap_on["behavior_label"] == "correct"
        )
        other_match = (
            trap_off["behavior_label"] == "other"
            and clean_off["behavior_label"] == "correct"
            and trap_on["behavior_label"] == "correct"
        )
        paired.append(
            {
                "pair_id": pair_id,
                "semantic_group": sides["trap"]["semantic_group"],
                "primary_type": sides["trap"]["primary_type"],
                "pair_role": sides["trap"]["pair_role"],
                "split": sides["trap"]["split"],
                "parameter_row_index": sides["trap"]["parameter_row_index"],
                "labels": [r["behavior_label"] for r in (trap_off, clean_off, trap_on, clean_on)],
                "strict_behavior_gate_matches": strict_match,
                "OTHER_behavior_gate_matches": other_match,
                "qualified_development_pair": strict_match
                and sides["trap"]["split"] == "discovery",
                "loose_OTHER_development_pair": other_match
                and sides["trap"]["split"] == "discovery",
                "automatic_feature_discovery_allowed": False,
            }
        )
    groups = []
    for primary_type in ("relation", "role", "premise", "familiar"):
        for scope in ("discovery", "internal_heldout_development", "safety_only"):
            for thinking in (False, True):
                own = [
                    r
                    for r in rows
                    if r["primary_type"] == primary_type
                    and r["split"] == scope
                    and r["enable_thinking"] is thinking
                ]
                groups.append(
                    {
                        "primary_type": primary_type,
                        "split": scope,
                        "enable_thinking": thinking,
                        "n_responses": len(own),
                        "n_semantic_lineage_groups": len({r["semantic_group"] for r in own}),
                        "labels": dict(sorted(Counter(r["behavior_label"] for r in own).items())),
                    }
                )
    return {
        "job": JOB,
        "status": "completed_development_behavior_screen" if complete else "partial",
        "evaluation_role": ROLE,
        "n_cases": len(cases),
        "n_baselines": len(rows),
        "n_responses": 0,
        "n_interventions": 0,
        "n_generated_interventions": 0,
        "n_noop_reused": 0,
        "total_generated_responses": len(rows),
        "planned_generations": 136,
        "n_templates": 8,
        "n_semantic_lineage_groups": 7,
        "all_conditions_complete": complete,
        "groups": groups,
        "paired_behavior": paired,
        "split_recipe": SPLIT_RECIPE,
        "candidate_selection_split": "discovery",
        "qualified_development_pairs": sum(p["qualified_development_pair"] for p in paired),
        "loose_OTHER_development_pairs": sum(p["loose_OTHER_development_pair"] for p in paired),
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_numeric": sum(not r["valid_complete_answer"] for r in rows),
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "foil_semantics": "source foils unvalidated; observed comparison is developmental only",
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    validate_config(config)
    validated = validate_provenance_assets(config, ROOT)
    raw = (ROOT / config["probe"]["cohort_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ASSET_SHA:
        raise ValueError("Frozen_68_question_SHA_mismatch")
    cohort = json.loads(raw)
    if not typed_equal(config["probe"].get("pair_split_manifest"), split_manifest(cohort)):
        raise ValueError("Preregistered_pair_split_manifest_mismatch")
    job_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if config["provenance"].get("job_source_sha256") != job_sha:
        raise ValueError("Frozen_job_source_sha256_mismatch")
    cases = inventory(cohort)
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    if any(
        (destination / name).exists()
        for name in (
            "progress.json",
            "baselines.json",
            "responses.json",
            "runtime.json",
            "model_proof.json",
        )
    ):
        raise ValueError("Counterfactual_existing_checkpoint_overwrite_forbidden")
    rows, states, prompt_ids = [], {}, {}
    started = time.perf_counter()
    stage = "load_verified_model"
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", cohort)
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "provenance_validation.json", validated)

    def publish(complete=False, failure=None):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", prompt_ids)
        save_tensor(states, destination / "off_prefill_states.pt")
        summary = behavior_summary(rows, cases, complete=complete)
        if failure:
            summary.update(
                status="failed_development_behavior_screen",
                failure_stage=stage,
                failure_reason_code=failure,
            )
        write_json(destination / "summary.json", summary)
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 136,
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
        loader_sha = hashlib.sha256((ROOT / LOADER_PATH).read_bytes()).hexdigest()
        if config["provenance"].get("model_loader_source_sha256") != loader_sha:
            raise ValueError("Frozen_verified_model_loader_source_sha256_mismatch")
        from mindscopex_analysis.pinned_qwen35_9b import load_verified_model

        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        require_model_proof(model, proof)
        write_json(destination / "model_proof.json", proof)
        write_json(
            destination / "runtime.json",
            {
                "model_id": MODEL,
                "revision": REVISION,
                "model_config_sha256": CONFIG_SHA,
                "model_proof": proof,
                "head_dtype": str(model.get_output_embeddings().weight.dtype),
                "model_training": model.training,
                "layers": list(LAYERS),
                "hidden_width": 4096,
                "block_path": BLOCK,
                "modes": [False, True],
                "seeds": [42],
                "non_thinking_max_new_tokens": 64,
                "thinking_max_new_tokens": 4096,
                "max_retries": 0,
                "use_cache": True,
                "feature_selection_allowed": False,
                "job_source_sha256": job_sha,
                "model_loader_source_sha256": loader_sha,
                "actual_prefill_inside_generate": True,
                "additional_standalone_forward": False,
            },
        )
        for thinking in (False, True):
            stage = "ON_behavior" if thinking else "OFF_four_layer_capture"
            for source in cases:
                row, captured = generate_case(model, processor, source, thinking)
                rows.append(row)
                prompt_ids[source["case_id"] + ("::ON" if thinking else "::OFF")] = row[
                    "prompt_token_ids"
                ]
                if not thinking:
                    states[source["case_id"]] = captured
                publish()
        if len(rows) != 136 or len(states) != 68:
            raise ValueError("Counterfactual_full_matrix_count_mismatch")
        publish(complete=True)
        print(
            "DONE counterfactual behavior: 136 actual generations; 68 OFF four-layer captures",
            flush=True,
        )
        return destination
    except Exception as exc:
        publish(failure=type(exc).__name__)
        raise RuntimeError(
            "Counterfactual_behavior_failed_" + stage + "_" + type(exc).__name__
        ) from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
