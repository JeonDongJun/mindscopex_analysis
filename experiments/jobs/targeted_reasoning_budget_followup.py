"""A separate ON8192 condition for qualified ON4096 truncations, never a rerating."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as startup  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as common  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_precision_bridge import first_head_logits, tensor_digest  # noqa: E402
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

JOB = "targeted_reasoning_budget_followup"
SOURCE_BUDGET = 4096
FOLLOWUP_BUDGET = 8192
MAX_CASES = 8
LIMIT = (
    "Outcome-conditioned candidate follow-up, not a common all-model evaluation. "
    "ON4096 raw results remain unchanged; ON8192 is a separate condition. "
    "Only discovery trap OFF=foil/OTHER, clean OFF=correct, trap ON4096=truncated "
    "is eligible. Original native messages/input IDs/EOS and all first4096 generated "
    "IDs must match exactly. A mismatch is non-comparable, never a recovery. "
    "No SAE, intervention, hidden repeated attempts or inference from reasoning text. "
    "Models may have different selected subsets; do not add these to full96 accuracy."
)


def policy():
    return {
        **native.policy(True),
        "max_new_tokens": FOLLOWUP_BUDGET,
        "separate_condition": "ON8192_after_ON4096_truncation",
    }


def validate_config(config, cohort):
    expected = {
        "do_sample": False,
        "num_beams": 1,
        "seed": 42,
        "enable_thinking": True,
        "max_new_tokens": 8192,
        "system_prompt": native.MAIN_SYSTEM,
        "use_cache": True,
        "max_retries": 0,
    }
    if (
        config["run"]["job"] != JOB
        or config["model"]["id"] != cohort["model_manifest"]["id"]
        or config["model"]["revision"] != cohort["source_model_revision"]
        or config["model"]["dtype"] != "bfloat16"
        or config["model"].get("device_map") != "auto"
        or config["model"].get("attn_implementation") != "sdpa"
        or not native.typed_equal(config["generation"], expected)
        or config["probe"].get("source_budget") != 4096
        or config["probe"].get("followup_budget") != 8192
    ):
        raise ValueError("Separate_pinned_ON8192_only_config_required")
    return True


def validate_asset(asset):
    cases = asset.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("One_to_eight_qualified_source_cases_required")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Unique_source_case_ids_required")
    if asset.get("source_model_revision") != asset.get("model_manifest", {}).get("revision"):
        raise ValueError("Immutable_source_model_revision_required")
    for case in cases:
        off, clean, on = (
            case[k] for k in ("source_trap_OFF64", "source_clean_OFF64", "source_trap_ON4096")
        )
        if (
            case.get("split") != "discovery"
            or case.get("condition") != "trap"
            or case.get("primary_type") == "numeric_control"
            or off.get("valid_complete_answer") is not True
            or off.get("answer_label") not in ("lure", "other")
            or clean.get("valid_complete_answer") is not True
            or clean.get("answer_label") != "correct"
            or on.get("hit_max_tokens") is not True
            or on.get("answer_label") != "truncated"
            or on.get("enable_thinking") is not True
            or on.get("generation_reused_noop") is not False
            or len(on.get("generated_token_ids", [])) != SOURCE_BUDGET
            or on.get("prompt") != case["prompt"]
            or any(t in on["eos_token_ids"] for t in on["generated_token_ids"])
            or not native.typed_equal(on.get("effective_generation_policy"), native.policy(True))
        ):
            raise ValueError("Original_qualified_discovery_truncation_required")
        if (
            off.get("case_id") != case["case_id"]
            or on.get("case_id") != case["case_id"]
            or off.get("enable_thinking") is not False
            or clean.get("enable_thinking") is not False
            or clean.get("pair_id") != case["pair_id"]
            or off.get("correct_answer") != clean.get("correct_answer")
        ):
            raise ValueError("Original_same_answer_pair_identity_required")
        for row in (off, clean, on):
            if row.get("model_id") != asset["model_manifest"]["id"]:
                raise ValueError("Original_source_rows_model_identity_required")
    return cases


def prefix_comparison(generated, original):
    expected = original["generated_token_ids"]
    if len(expected) != SOURCE_BUDGET:
        raise ValueError("Exactly4096_original_actual_token_ids_required")
    prefix = generated[:SOURCE_BUDGET]
    mismatch = next(
        (i for i, (a, b) in enumerate(zip(prefix, expected, strict=False)) if a != b), None
    )
    match = len(prefix) == SOURCE_BUDGET and prefix == expected
    return {
        "source_prefix_tokens": SOURCE_BUDGET,
        "compared_tokens": len(prefix),
        "first_mismatch_index": mismatch,
        "prefix_bit_exact": match,
        "original_prefix_sha256": common.digest(json.dumps(expected).encode()),
        "new_prefix_sha256": common.digest(json.dumps(prefix).encode()),
    }


def followup_outcome(row):
    if row["prefix_comparison"]["prefix_bit_exact"] is not True:
        return "prefix_mismatch_not_comparable"
    if row["hit_max_tokens"]:
        return "still_truncated"
    if not row["valid_complete_answer"]:
        return "invalid_protocol_or_format"
    return "recovered_correct" if row["answer_label"] == "correct" else "completed_wrong"


def generate_case(model, processor, case, model_id):
    source = case["source_trap_ON4096"]
    inputs, messages, multimodal = native.strict_chat_inputs(processor, case["prompt"], True)
    ids = inputs["input_ids"][0].tolist()
    eos = native.normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    if (
        ids != source["prompt_token_ids"]
        or messages != source["chat_template_messages"]
        or multimodal is not source["multimodal_text_content"]
        or eos != source["eos_token_ids"]
    ):
        raise ValueError("Original_native_prefix_messages_EOS_changed_before_generate")
    inputs = {k: v.to(_input_device(model)) for k, v in inputs.items()}
    backend = getattr(processor, "tokenizer", processor)
    kwargs = {
        "max_new_tokens": FOLLOWUP_BUDGET,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    head = model.get_output_embeddings()
    a = backend.encode(case["correct_answer"], add_special_tokens=False)[0]
    b = backend.encode(case["lure_answer"], add_special_tokens=False)[0]
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with (
        common.first_head_input(head) as prefill,
        first_head_logits(head, a, b) as logits,
        torch.inference_mode(),
    ):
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
        raise ValueError("Actual_followup_native_generated_sequence_required")
    generated = output[0, len(ids) :].tolist()
    if len(generated) > FOLLOWUP_BUDGET or any(t in eos for t in generated[:-1]):
        raise ValueError("Actual_followup_budget_or_EOS_sequence_changed")
    decoded = processor.decode(generated, skip_special_tokens=False)
    synthetic = "<think>" not in decoded
    raw = "<think>\n" + decoded if synthetic else decoded
    reason, answer = split_qwen_thinking(raw)
    ended = generated[-1] in eos
    lure_case = LureCase(
        case["case_id"],
        case["primary_type"],
        case["prompt"],
        case["correct_answer"],
        case["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=model_id,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=True,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(answer, lure_case),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=time.perf_counter() - started,
        seed=42,
        hit_max_tokens=len(generated) >= FOLLOWUP_BUDGET and not ended,
        reasoning_tokens=_reasoning_token_count(
            generated, backend, enable_thinking=True, eos_ids=set(eos)
        ),
    )
    score = numeric_behavior_row(response)
    vector = prefill["vector"]
    if (
        source.get("first_head_input_sha256") is not None
        and tensor_digest(vector) != source["first_head_input_sha256"]
    ):
        raise ValueError("Original_actual_first_head_prefill_changed")
    row = {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "primary_type": case["primary_type"],
        "semantic_group": case["semantic_group"],
        "split": case["split"],
        "condition": "trap",
        **score,
        "source_condition": "ON4096_truncated",
        "followup_condition": "ON8192",
        "source_output_tokens": len(source["generated_token_ids"]),
        "source_archive_sha256": case["source_evidence"]["archive_sha256"],
        "source_OFF_label": case["source_trap_OFF64"]["answer_label"],
        "source_OFF_answer": case["source_trap_OFF64"]["answer"],
        "decoded_generated_text": decoded,
        "prompt_token_ids": ids,
        "generated_token_ids": generated,
        "eos_token_ids": eos,
        "ended_with_eos": ended,
        "chat_template_messages": messages,
        "multimodal_text_content": multimodal,
        "thinking_open_tag_synthesized_from_prompt": synthetic,
        "legacy_textual_thinking_fallback_used": False,
        "effective_generation_policy": policy(),
        "generation_calls": 1,
        "max_retries": 0,
        "first_head_logits": logits,
        "first_head_input_sha256": tensor_digest(vector),
        "prefix_comparison": prefix_comparison(generated, source),
    }
    row["followup_outcome"] = followup_outcome(row)
    return row, vector


def summary(rows, cases, complete=False):
    return {
        "job": JOB,
        "n_cases": len(cases),
        "n_baselines": len(rows),
        "n_responses": 0,
        "all_conditions_complete": complete,
        "source_budget": SOURCE_BUDGET,
        "followup_budget": FOLLOWUP_BUDGET,
        "outcomes": dict(Counter(r["followup_outcome"] for r in rows)),
        "prefix_bit_exact_cases": sum(r["prefix_comparison"]["prefix_bit_exact"] for r in rows),
        "generation_seconds": sum(r["elapsed_seconds"] for r in rows),
        "source_results_modified": False,
        "combine_with_full96_accuracy_allowed": False,
        "interpretation_limit": LIMIT,
    }


def load_same_model(config, cohort):
    expected_tf = cohort["source_transformers_version"]
    if importlib.metadata.version("transformers") != expected_tf:
        raise ValueError("Original_source_Transformers_version_required")
    expected_torch = cohort.get("source_torch_version")
    if expected_torch is not None and torch.__version__ != expected_torch:
        raise ValueError("Original_source_Torch_version_required")
    if cohort["source_loading_protocol"] == "legacy_9B_verified_native_5_18":
        from mindscopex_analysis.pinned_qwen35_9b import load_verified_model

        model, processor, proof = load_verified_model(config)
        native.require_model_proof(model, proof)
    elif cohort["source_loading_protocol"] == "targeted_common_immutable_snapshot":
        model, processor, proof = common.load_model(config, cohort["model_manifest"])
    else:
        raise ValueError("Unattested_source_loading_protocol_deferred")
    return model, processor, proof


def run(config_path, output_root):
    config = load_toml(config_path)
    validated = validate_provenance_assets(config, ROOT)
    asset_raw = (ROOT / config["probe"]["cohort_path"]).read_bytes()
    cohort = json.loads(asset_raw)
    cases = validate_asset(cohort)
    validate_config(config, cohort)
    for label in ("job_source", "builder_source", "common_helper_source"):
        if (
            common.digest((ROOT / config["provenance"][label + "_path"]).read_bytes())
            != config["provenance"][label + "_sha256"]
        ):
            raise ValueError("Frozen_followup_scientific_source_changed")
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    write_json(
        destination / "startup_validation.json", startup.validate_startup_directory(destination)
    )
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", cohort)
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "provenance_validation.json", validated)
    rows, states, prompts = [], {}, {}
    started, stage = time.perf_counter(), "same_source_model_load"

    def publish(complete=False, failed=False):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", prompts)
        save_tensor(states, destination / "prefill_states.pt")
        write_json(destination / "summary.json", summary(rows, cases, complete))
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": len(cases),
                "complete": complete,
                "failed": failed,
                "n_baselines": len(rows),
                "n_responses": 0,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        model, processor, proof = load_same_model(config, cohort)
        write_json(destination / "model_proof.json", proof)
        write_json(
            destination / "runtime.json",
            {
                "source_model_id": config["model"]["id"],
                "source_model_revision": config["model"]["revision"],
                "source_transformers_version": cohort["source_transformers_version"],
                "source_torch_version": cohort.get("source_torch_version"),
                "policy": policy(),
                "source_results_modified": False,
                "same_message_and_prefix_check_before_generation": True,
                "full4096_generated_prefix_comparison_required": True,
            },
        )
        stage = "separate_ON8192_followup"
        for case in cases:
            row, state = generate_case(model, processor, case, config["model"]["id"])
            rows.append(row)
            states[case["case_id"]], prompts[case["case_id"]] = state, row["prompt_token_ids"]
            publish()
        publish(complete=True)
        print(
            f"DONE targeted reasoning budget followup: {len(rows)} separate ON8192 generations",
            flush=True,
        )
    except Exception:
        publish(failed=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
