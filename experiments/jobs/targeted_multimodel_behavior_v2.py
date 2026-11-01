"""V2 additionally admits numeric controls; original common behavior stays frozen."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import re
import sys
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as startup  # noqa: E402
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
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402

JOB = "targeted_multimodel_behavior_v2"
MODELS = {
    "2B": "Qwen/Qwen3.5-2B",
    "9B": "Qwen/Qwen3.5-9B",
    "27B": "Qwen/Qwen3.5-27B",
    "35B-A3B": "Qwen/Qwen3.5-35B-A3B",
}
SYSTEM = native.MAIN_SYSTEM
SUFFIX = native.RUNTIME_SUFFIX
CHUNK_SIZE = 32
LIMIT = (
    "Synthetic development behavior, not a published benchmark or causal feature proof. "
    "Same input bytes across model sizes, not same weights. Each input/mode is generated "
    "once; invalid and truncated outputs remain in the denominator. No SAE, steering, "
    "quantization, FP32-head intervention, hidden retries or textual thinking fallback. "
    "First-head logits concern the first generated token, not whole-answer probability. "
    "Pinned snapshot files are byte verified; exact native consumed-file identity and "
    "transitive package/tokenizer runtime code are not cryptographically attested."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def cases_from_asset(asset):
    """Keep every frozen row and add the runtime suffix exactly once."""
    rows = asset.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Nonempty_cases_asset_required")
    result = []
    for case in rows:
        if not isinstance(case, dict):
            raise ValueError("Case_mapping_required")
        for key in (
            "case_id",
            "pair_id",
            "template_id",
            "semantic_group",
            "primary_type",
            "condition",
            "split",
            "question",
            "correct_answer",
            "lure_answer",
        ):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError("Required_case_string_" + key)
        if case["primary_type"] not in (
            "relation",
            "premise",
            "role",
            "familiar",
            "numeric_control",
        ):
            raise ValueError("Known_primary_type_required")
        for key in ("correct_answer", "lure_answer"):
            try:
                valid = Decimal(case[key]).is_finite()
            except InvalidOperation:
                valid = False
            if not valid or not re.fullmatch(r"-?\d+(?:\.\d+)?", case[key]):
                raise ValueError("Finite_native_decimal_label_required")
        suffix = case.get("case_runtime_suffix", SUFFIX)
        if suffix != SUFFIX and not (
            case["primary_type"] == "numeric_control" and suffix == "\nAnswer:"
        ):
            raise ValueError("Only_numeric_control_original_short_suffix_override_allowed")
        question, prompt = case["question"], case.get("prompt", case["question"])
        if suffix in question or prompt not in (question, question + suffix):
            raise ValueError("Question_and_single_runtime_suffix_required")
        result.append({**case, "prompt": question + suffix})
    if len({r["case_id"] for r in result}) != len(result):
        raise ValueError("Unique_case_ids_required")
    if "n_cases" in asset and asset["n_cases"] != len(result):
        raise ValueError("Declared_whole_case_inventory_mismatch")
    return result


def chunk_cases(asset, chunk):
    cases = cases_from_asset(asset)
    if type(chunk) is not int or not 1 <= chunk <= math.ceil(len(cases) / CHUNK_SIZE):
        raise ValueError("Valid_one_based_chunk_required")
    return cases[(chunk - 1) * CHUNK_SIZE : chunk * CHUNK_SIZE]


def config_contract(config, asset):
    model, gen, probe = (config[k] for k in ("model", "generation", "probe"))
    if (
        config["run"]["job"] != JOB
        or model.get("id") not in MODELS.values()
        or model.get("dtype") != "bfloat16"
        or model.get("device_map") != "auto"
        or model.get("attn_implementation") != "sdpa"
        or not re.fullmatch(r"[0-9a-f]{40}", model.get("revision", ""))
    ):
        raise ValueError("Pinned_Qwen35_native_BF16_model_required")
    expected = {
        "do_sample": False,
        "num_beams": 1,
        "seeds": [42],
        "thinking_modes": [False, True],
        "system_prompt": SYSTEM,
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
    }
    if not native.typed_equal(gen, expected):
        raise ValueError("Exact_shared_OFF64_ON4096_greedy_policy_required")
    cases = chunk_cases(asset, probe["chunk"])
    if (
        probe.get("global_case_count") != len(cases_from_asset(asset))
        or probe.get("chunk_case_count") != len(cases)
        or probe.get("runtime_suffix") != SUFFIX
    ):
        raise ValueError("Exact_full_dataset_and_chunk_inventory_required")
    layers = [47, 55, 63] if model["id"] == MODELS["27B"] else []
    if probe.get("capture_residual_layers") != layers:
        raise ValueError("Model_specific_residual_sites_required")
    return cases


@contextlib.contextmanager
def first_head_input(head):
    captured = {}

    def hook(_module, args):
        if captured:
            return
        value = args[0] if args else None
        if (
            not torch.is_tensor(value)
            or value.ndim != 3
            or value.shape[0] != 1
            or value.dtype != torch.bfloat16
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError("Actual_first_native_BF16_head_input_required")
        captured.update(vector=value[0, -1].detach().cpu().clone().contiguous(), calls=1)

    handle = head.register_forward_pre_hook(hook)
    try:
        yield captured
        if captured.get("calls") != 1:
            raise ValueError("Single_actual_first_head_input_capture_required")
    finally:
        handle.remove()


def generate_case(model, processor, source, thinking, model_id, layers=()):
    effective = native.policy(thinking)
    inputs, messages, multimodal = native.strict_chat_inputs(processor, source["prompt"], thinking)
    ids = inputs["input_ids"][0].tolist()
    inputs = {key: value.to(_input_device(model)) for key, value in inputs.items()}
    backend = getattr(processor, "tokenizer", processor)
    eos = native.normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    kwargs = {
        "max_new_tokens": effective["max_new_tokens"],
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    head = model.get_output_embeddings()
    correct = backend.encode(source["correct_answer"], add_special_tokens=False)[0]
    foil = backend.encode(source["lure_answer"], add_special_tokens=False)[0]
    trace_context = (
        prefill_state_hook(model, layers, prompt_length=len(ids), block_path_template=native.BLOCK)
        if layers and not thinking
        else contextlib.nullcontext(None)
    )
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with (
        trace_context as trace,
        first_head_input(head) as prefill,
        first_head_logits(head, correct, foil) as logits,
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
        raise ValueError("Actual_generated_sequence_and_native_prefix_required")
    generated = output[0, len(ids) :].tolist()
    if len(generated) > effective["max_new_tokens"] or any(t in eos for t in generated[:-1]):
        raise ValueError("Actual_budget_or_EOS_sequence_changed")
    decoded = processor.decode(generated, skip_special_tokens=False)
    synthetic = thinking and "<think>" not in decoded
    raw = "<think>\n" + decoded if synthetic else decoded
    reason, answer = split_qwen_thinking(raw)
    ended = generated[-1] in eos
    case = LureCase(
        source["case_id"],
        source["primary_type"],
        source["prompt"],
        source["correct_answer"],
        source["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=model_id,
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
    residuals = {} if trace is None else trace.vectors
    if (
        layers
        and not thinking
        and (set(residuals) != set(layers) or trace.calls != {layer: 1 for layer in layers})
    ):
        raise ValueError("One_actual_OFF_prefill_per_model_specific_layer_required")
    row = {
        **source,
        **scored,
        "target_type": source["primary_type"],
        "decoded_generated_text": decoded,
        "prompt_token_ids": ids,
        "generated_token_ids": generated,
        "eos_token_ids": eos,
        "ended_with_eos": ended,
        "chat_template_messages": messages,
        "multimodal_text_content": multimodal,
        "thinking_open_tag_synthesized_from_prompt": synthetic,
        "legacy_textual_thinking_fallback_used": False,
        "effective_generation_policy": effective,
        "behavior_label": "hypothesized_foil" if observed else scored["answer_label"],
        "hypothesized_foil_observed_this_run": observed,
        "first_head_logits": logits,
        "first_head_input_sha256": tensor_digest(prefill["vector"]),
        "first_head_input_capture_count": 1,
        "generation_calls": 1,
        "captured_residual_layers": list(layers) if not thinking else [],
        "residual_sha256": {str(k): tensor_digest(v) for k, v in residuals.items()},
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
    }
    return row, {"head_input": prefill["vector"], "residuals": residuals}


def behavior_summary(rows, cases, complete=False):
    groups = []
    for thinking in (False, True):
        mode_rows = [r for r in rows if r["enable_thinking"] is thinking]
        groups.append(
            {
                "enable_thinking": thinking,
                "n": len(mode_rows),
                "labels": dict(Counter(r["behavior_label"] for r in mode_rows)),
                "generation_seconds": sum(r["elapsed_seconds"] for r in mode_rows),
            }
        )
    by_key = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    eligible, loose = [], []
    pairs = {}
    for case in cases:
        if case["condition"] in ("trap", "clean"):
            pairs.setdefault(case["pair_id"], {})[case["condition"]] = case
    for pid, pair in pairs.items():
        if set(pair) != {"trap", "clean"}:
            continue
        trap, clean = pair["trap"], pair["clean"]
        off, on, control = (
            by_key.get((trap["case_id"], False)),
            by_key.get((trap["case_id"], True)),
            by_key.get((clean["case_id"], False)),
        )
        if not all((off, on, control)) or not all(
            r["valid_complete_answer"] for r in (off, on, control)
        ):
            continue
        if control["answer_label"] != "correct" or on["answer_label"] != "correct":
            continue
        if off["answer_label"] == "lure":
            eligible.append(pid)
        elif off["answer_label"] == "other":
            loose.append(pid)
    return {
        "job": JOB,
        "n_cases": len(cases),
        "n_baselines": len(rows),
        "n_responses": 0,
        "all_conditions_complete": complete,
        "groups": groups,
        "qualified_pair_ids": eligible,
        "loose_OTHER_pair_ids": loose,
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_numeric": sum(
            not r["valid_complete_answer"] and not r["hit_max_tokens"] for r in rows
        ),
        "interpretation_limit": LIMIT,
    }


def load_model(config, manifest):
    """One immutable revision for config, processor and checkpoint; no fallback."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

    requested = config["model"]
    model_id, revision = requested["id"], requested["revision"]
    if manifest["id"] != model_id or manifest["revision"] != revision:
        raise ValueError("Frozen_model_manifest_identity_mismatch")
    common = {"revision": revision, "trust_remote_code": True}
    config_path = hf_hub_download(model_id, "config.json", revision=revision)
    if file_digest(config_path) != manifest["config_sha256"]:
        raise ValueError("Pinned_config_file_SHA_mismatch")
    model_config = AutoConfig.from_pretrained(model_id, **common)
    processor = AutoProcessor.from_pretrained(model_id, **common)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        config=model_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        **common,
    )
    model.eval()
    model.requires_grad_(False)
    if model.get_output_embeddings().weight.dtype != torch.bfloat16:
        raise ValueError("Actual_native_BF16_output_head_required")
    if (
        model.config.model_type != manifest["model_type"]
        or model.get_output_embeddings().weight.shape[-1] != manifest["hidden_size"]
    ):
        raise ValueError("Pinned_model_type_or_hidden_width_mismatch")
    actual_commit = getattr(model.config, "_commit_hash", None)
    if actual_commit is not None and actual_commit != revision:
        raise ValueError("Actual_model_commit_conflicts_with_requested_revision")
    verified = []
    for shard in manifest["shards"]:
        path = hf_hub_download(model_id, shard["path"], revision=revision, local_files_only=True)
        if Path(path).stat().st_size != shard["size"] or file_digest(path) != shard["sha256"]:
            raise ValueError("Pinned_snapshot_safetensors_SHA_mismatch")
        verified.append(shard)
    devices = Counter(str(p.device) for p in model.parameters())
    gpu = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpu.append(
                {"index": index, "name": props.name, "total_memory_bytes": props.total_memory}
            )
    tokenizer = getattr(processor, "tokenizer", processor)
    template = getattr(processor, "chat_template", None)
    proof = {
        "model_id": model_id,
        "requested_revision": revision,
        "actual_config_commit_metadata": getattr(model.config, "_commit_hash", None),
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": verified,
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
        "model_type": model.config.model_type,
        "model_class": type(model).__name__,
        "processor_class": type(processor).__name__,
        "processor_requested_revision": revision,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "tokenizer_eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "chat_template_sha256": digest(json.dumps(template, sort_keys=True).encode())
        if isinstance(template, (str, dict))
        else None,
        "model_eval": True,
        "parameters_frozen": True,
        "quantization_applied": False,
        "parameter_devices": dict(devices),
        "CPU_or_disk_offload": any(key in devices for key in ("cpu", "meta")),
        "gpu": gpu,
        "hf_device_map": {str(k): str(v) for k, v in getattr(model, "hf_device_map", {}).items()},
        "transformers_version": importlib.metadata.version("transformers"),
        "torch_version": torch.__version__,
        "SAE_loaded": False,
        "limitation": LIMIT,
    }
    return model, processor, proof


def run(config_path, output_root):
    config = load_toml(config_path)
    validated = validate_provenance_assets(config, ROOT)
    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    cases = config_contract(config, asset)
    manifest_raw = (ROOT / config["provenance"]["model_manifest_path"]).read_bytes()
    if digest(manifest_raw) != config["provenance"]["model_manifest_sha256"]:
        raise ValueError("Frozen_model_manifest_SHA_mismatch")
    manifest = json.loads(manifest_raw)["models"][config["model"]["id"]]
    for label in ("job_source", "builder_source"):
        if (
            digest((ROOT / config["provenance"][label + "_path"]).read_bytes())
            != config["provenance"][label + "_sha256"]
        ):
            raise ValueError("Frozen_execution_source_SHA_mismatch")
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    receipt = startup.validate_startup_directory(destination)
    write_json(destination / "startup_validation.json", receipt)
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", asset)
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "model_manifest.json", manifest)
    write_json(destination / "provenance_validation.json", validated)
    rows, states, prompts = [], {}, {}
    started, stage = time.perf_counter(), "model_load"

    def publish(complete=False, failed=False):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", prompts)
        save_tensor(states, destination / "prefill_states.pt")
        write_json(destination / "summary.json", behavior_summary(rows, cases, complete))
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 2 * len(cases),
                "complete": complete,
                "failed": failed,
                "n_baselines": len(rows),
                "n_responses": 0,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        model, processor, proof = load_model(config, manifest)
        write_json(destination / "model_proof.json", proof)
        write_json(
            destination / "runtime.json",
            {
                "model_id": config["model"]["id"],
                "model_revision": config["model"]["revision"],
                "dataset_sha256": config["provenance"]["cohort_sha256"],
                "source_generation_helper": "native strict_chat_inputs + one model.generate",
                "system_prompt": SYSTEM,
                "runtime_suffix": SUFFIX,
                "case_runtime_suffixes": {
                    c["case_id"]: c.get("case_runtime_suffix", SUFFIX) for c in cases
                },
                "generation": config["generation"],
                "model_proof": proof,
                "generation_retries": 0,
                "feature_selection_performed": False,
            },
        )
        for thinking in (False, True):
            stage = "ON_behavior" if thinking else "OFF_behavior"
            for case in cases:
                row, captured = generate_case(
                    model,
                    processor,
                    case,
                    thinking,
                    config["model"]["id"],
                    config["probe"]["capture_residual_layers"],
                )
                key = case["case_id"] + ("::ON" if thinking else "::OFF")
                rows.append(row)
                states[key], prompts[key] = captured, row["prompt_token_ids"]
                publish()
        if len(rows) != 2 * len(cases):
            raise ValueError("Complete_once_per_mode_generation_matrix_required")
        publish(complete=True)
        print(f"DONE targeted multimodel behavior: {len(rows)} actual generations", flush=True)
    except Exception:
        publish(failed=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.config, arguments.output_root)
