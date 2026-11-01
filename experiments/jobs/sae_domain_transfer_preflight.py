"""Descriptive Base-SAE -> post-model reconstruction preflight, not ablation.

All cases are retained. Identity must reproduce raw output, output tokens and
the original BF16 prefill state exactly. Reconstruction replaces the whole state
with the signed TopK decoder sum PLUS decoder bias; it does not retain the SAE
reconstruction error and is not evidence for a trap feature. No feature ranking,
automatic reuse threshold, scientific SAE-trust pass, or causal signal exists.
"""

from __future__ import annotations

import argparse
import gc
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

from experiments.jobs.free_generation_sae_falsification import numeric_controls  # noqa: E402
from experiments.jobs.sae_type_intervention import (  # noqa: E402
    cohort_cases,
    intervention_response_row,
    save_tensor,
    write_json,
)
from experiments.runners.config import load_toml, run_name, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    _input_device,
    classify_lure_answer,
    prepare_qwen_inputs,
    split_qwen_thinking,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.qwen_scope import QwenScopeSAE, encode_qwen_scope_topk  # noqa: E402

NAME = "research_20261006_greedy_sae_9b_base_to_post_preflight"
COHORT_PATH = "experiments/assets/research_20261006_common_dev_cohort.json"
COHORT_SHA256 = "303a1bbb275448d83779fb68faf8e6ae8f13c9fda5b030446a9f57c9b0a86f46"
MODEL = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_CONFIG_SHA256 = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50"
SAE_REVISION = "7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8"
SAE_CONFIG_SHA256 = "df3e69935ee4b9b0c496e27ff9f27571b1bbcb7657575d58c217f2915d786bf3"
SAE_FILE_BYTES = 2147764603
SAE_FILE_SHA256 = {
    15: "cfcf588026d0a6f705c0698c0fff35cd60aab2ab8e30068a053a0d3f30870cf4",
    23: "e76df701b50e897b64d022be1223948b62baf7893ecdccc71e298303c4e8c2b4",
    27: "1704cc58e8457d01bcc8017dc0ada9e54705199e045905fa5604410cd1646fa1",
    31: "c0a76e3b4be583344525acbef6306784b26ecd085d73cc3349d86f7e0a3650a4",
}
TRAINING_MODEL = "Qwen/Qwen3.5-9B-Base"
LAYERS = (15, 23, 27, 31)
BLOCK_PATH = "model.language_model.layers.{layer}"
ROLE = "development_base_to_post_sae_domain_transfer_preflight"
SYSTEM = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation in the final answer."
)
LIMITATION = (
    "Base-trained SAE applied to a different, post-trained checkpoint: exploratory DEVELOPMENT "
    "domain-transfer preflight only. Complete whole-state reconstruction (including decoder bias) "
    "is a reconstruction-quality diagnostic, not a feature ablation or useful-steering result. "
    "Technical completion does not validate SAE semantics, causal mechanisms or universal "
    "features. No numerical quality acceptance threshold, candidate ranking or automatic "
    "discovery/reuse is authorized. The existing 27B feature IDs and banks are never used."
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor):
    """Hash the exact storage bytes, including BF16 without a float conversion."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def validate_sae(sae, *, d_model=4096, d_sae=65536, top_k=50):
    shapes = {
        "W_enc": (d_sae, d_model), "W_dec": (d_model, d_sae),
        "b_enc": (d_sae,), "b_dec": (d_model,),
    }
    if sae.top_k != top_k or not 0 < top_k <= d_sae:
        raise ValueError("SAE_topk_mismatch")
    for name, shape in shapes.items():
        value = getattr(sae, name)
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or not value.is_floating_point() or value.device.type != "cpu"
                or value.dtype != torch.float32 or not bool(torch.isfinite(value).all())):
            raise ValueError("SAE_tensor_shape_dtype_or_finite_mismatch_" + name)


def reconstruct_signed_topk(states, sae):
    """Sparse decoder sum with signed retained values and the decoder bias.

    Decode each row using only K columns, avoiding a dense dictionary-sized
    scatter or a second copy of the full decoder. No ReLU is added.
    """
    if (states.ndim != 2 or states.shape[1] != sae.d_model
            or not bool(torch.isfinite(states).all())):
        raise ValueError("residual_shape_or_finite_mismatch")
    with torch.inference_mode():
        values, indices = encode_qwen_scope_topk(states, sae)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite_TopK_activation")
        reconstructions = []
        for row_values, row_ids in zip(values, indices, strict=True):
            reconstruction = sae.W_dec.index_select(1, row_ids) @ row_values + sae.b_dec
            if not bool(torch.isfinite(reconstruction).all()):
                raise ValueError("nonfinite_reconstruction")
            reconstructions.append(reconstruction)
        return torch.stack(reconstructions), values, indices


def reconstruction_metrics(original, reconstructed):
    """Per-vector error and centered variance; zero denominators are None."""
    if (original.shape != reconstructed.shape or original.ndim != 1
            or not bool(torch.isfinite(original).all())
            or not bool(torch.isfinite(reconstructed).all())):
        raise ValueError("invalid_reconstruction_metric_vectors")
    x, y = original.double().cpu(), reconstructed.double().cpu()
    error = x - y
    original_norm, rec_norm = float(x.norm()), float(y.norm())
    denominator = float(((x - x.mean()) ** 2).sum())
    error_centered = float(((error - error.mean()) ** 2).sum())
    error_squared = float((error ** 2).sum())
    return {
        "original_l2": original_norm,
        "reconstruction_l2": rec_norm,
        "error_l2": float(error.norm()),
        "relative_l2_error": float(error.norm()) / original_norm if original_norm else None,
        "cosine_similarity": float((x @ y) / (x.norm() * y.norm()))
        if original_norm and rec_norm else None,
        "r_squared": 1 - error_squared / denominator if denominator else None,
        "explained_variance": 1 - error_centered / denominator if denominator else None,
        "zero_original_norm": original_norm == 0,
        "zero_original_centered_variance": denominator == 0,
        "metric_definition": "coordinates_of_one_residual_vector_not_across_dataset",
    }


def activation_metrics(values):
    if values.ndim != 1 or not bool(torch.isfinite(values).all()):
        raise ValueError("nonfinite_or_nonvector_activation")
    vector = values.double()
    return {
        "retained_topk_count": int(vector.numel()),
        "positive_retained_count": int((vector > 0).sum()),
        "negative_retained_count": int((vector < 0).sum()),
        "zero_retained_count": int((vector == 0).sum()),
        "retained_min": float(vector.min()), "retained_max": float(vector.max()),
        "retained_mean": float(vector.mean()), "retained_std_population": float(vector.std(False)),
        "retained_mean_abs": float(vector.abs().mean()),
        "all_retained_finite": True, "relu_applied": False,
    }


def fixed_generation_policy():
    return {"mode": "greedy", "do_sample": False, "num_beams": 1,
            "generation_seeds": [42], "max_new_tokens": 64, "enable_thinking": False,
            "use_cache": True, "head_dtype": "torch.bfloat16",
            "sampling_parameters_applied": False}


def safe_failure_reason(exc):
    """Only locally defined reason codes; never print library/network exception text."""
    allowed = {
        "SAE_topk_mismatch", "residual_shape_or_finite_mismatch", "nonfinite_TopK_activation",
        "nonfinite_reconstruction", "Pinned_HF_config_SHA_mismatch",
        "Post_model_topology_mismatch", "Post_model_head_dtype_or_revision_mismatch",
        "Post_model_SDPA_backend_mismatch", "Base_SAE_topology_or_training_target_mismatch",
        "Pinned_SAE_checkpoint_LFS_SHA_or_size_mismatch", "SAE_checkpoint_required_tensors_missing",
        "Baseline_prompt_tokens_not_exact", "Baseline_state_dtype_shape_or_finite_mismatch",
        "BF16_reconstruction_nonfinite", "Identity_exact_copy_mismatch",
        "Reconstruction_prompt_tokens_not_exact", "Reconstruction_original_prefill_state_not_exact",
        "Preflight_full_matrix_count_mismatch",
    }
    allowed.update("SAE_tensor_shape_dtype_or_finite_mismatch_" + field
                   for field in ("W_enc", "W_dec", "b_enc", "b_dec"))
    return str(exc) if type(exc) is ValueError and str(exc) in allowed else type(exc).__name__


def exact_identity(original_row, row, original_state, actual_state, expected_prompt_ids):
    return {
        "raw_output_exact": row["raw_text"] == original_row["raw_text"],
        "generated_token_ids_exact": row["generated_token_ids"]
        == original_row["generated_token_ids"],
        "prompt_token_ids_exact": row["prompt_token_ids"] == expected_prompt_ids,
        "original_prefill_state_exact": original_state.dtype == actual_state.dtype
        and original_state.shape == actual_state.shape
        and torch.equal(original_state, actual_state),
    }


def descriptive_summary(baselines, rows, metric_rows, *, complete, identity_checks):
    """No score gains/causal signals: describe output changes over ALL cases."""
    by_case = {row["case_id"]: row for row in baselines}
    layers = {}
    for layer in LAYERS:
        own = [row for row in rows if row["layer"] == layer]
        identity = [row for row in own if row["arm"] == "identity"]
        reconstruction = [row for row in own if row["arm"] == "reconstruction_only"]
        metrics = [row for row in metric_rows if row["layer"] == layer]
        layers[str(layer)] = {
            "identity_rows": len(identity), "reconstruction_rows": len(reconstruction),
            "reconstruction_output_changed": sum(
                row["raw_text"] != by_case[row["case_id"]]["raw_text"] for row in reconstruction),
            "reconstruction_output_token_ids_changed": sum(
                row["generated_token_ids"] != by_case[row["case_id"]]["generated_token_ids"]
                for row in reconstruction),
            "reconstruction_labels": dict(Counter(row["answer_label"] for row in reconstruction)),
            "reconstruction_invalid": sum(not row["valid_complete_answer"]
                                          and not row["hit_max_tokens"] for row in reconstruction),
            "reconstruction_truncated": sum(row["hit_max_tokens"] for row in reconstruction),
            "metric_case_count": len(metrics),
            "metrics": {},
            "by_type": {},
        }
        for kind in sorted({row.get("target_type", "unknown") for row in reconstruction}):
            type_rows = [row for row in reconstruction if row.get("target_type", "unknown") == kind]
            layers[str(layer)]["by_type"][kind] = {
                "all_case_denominator": len(type_rows),
                "semantic_groups": len({row.get("semantic_group") for row in type_rows}),
                "descriptive_output_changed": sum(
                    row["raw_text"] != by_case[row["case_id"]]["raw_text"] for row in type_rows),
                "before_labels": dict(Counter(
                    by_case[row["case_id"]]["answer_label"] for row in type_rows)),
                "after_labels": dict(Counter(row["answer_label"] for row in type_rows)),
            }
        for field in ("relative_l2_error", "cosine_similarity", "r_squared",
                      "explained_variance", "positive_retained_count", "negative_retained_count"):
            values = [row[field] for row in metrics if row[field] is not None]
            layers[str(layer)]["metrics"][field] = {
                "defined_n": len(values), "undefined_n": len(metrics) - len(values),
                "mean": sum(values) / len(values) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None,
            }
    identity_passed = bool(identity_checks) and all(
        all(check[key] for key in (
            "raw_output_exact", "generated_token_ids_exact", "prompt_token_ids_exact",
            "original_prefill_state_exact")) for check in identity_checks)
    matrix_complete = (
        len(baselines) == 66 and len(by_case) == 66 and len(rows) == 528
        and len(metric_rows) == 264 and len(identity_checks) == 264
        and {(row["case_id"], row["layer"], row["arm"]) for row in rows}
        == {(case_id, layer, arm) for case_id in by_case for layer in LAYERS
            for arm in ("identity", "reconstruction_only")}
        and {(row["case_id"], row["layer"]) for row in metric_rows}
        == {(case_id, layer) for case_id in by_case for layer in LAYERS}
        and {(row["case_id"], row["layer"]) for row in identity_checks}
        == {(case_id, layer) for case_id in by_case for layer in LAYERS})
    return {
        "job": "sae_domain_transfer_preflight", "evaluation_role": ROLE,
        "status": "completed_descriptive_preflight"
        if complete and matrix_complete else "partial_not_validated",
        "n_cases": len(baselines), "n_baselines": len(baselines), "n_responses": len(rows),
        "n_identity": sum(row["arm"] == "identity" for row in rows),
        "n_interventions": len(rows), "n_generated_interventions": len(rows), "n_noop_reused": 0,
        "n_reconstruction": sum(row["arm"] == "reconstruction_only" for row in rows),
        "n_metrics": len(metric_rows), "total_generated_responses": len(baselines) + len(rows),
        "planned_cases": 66, "planned_generations": 594,
        "baseline_labels": dict(Counter(row["answer_label"] for row in baselines)),
        "baseline_invalid": sum(not row["valid_complete_answer"] and not row["hit_max_tokens"]
                                for row in baselines),
        "baseline_truncated": sum(row["hit_max_tokens"] for row in baselines),
        "identity_checks": len(identity_checks), "identity_exact": identity_passed,
        "identity_mismatches": sum(not all(check[key] for key in (
            "raw_output_exact", "generated_token_ids_exact", "prompt_token_ids_exact",
            "original_prefill_state_exact")) for check in identity_checks),
        "all_expected_case_layer_arms_present": matrix_complete,
        "preflight_passed_technical": bool(complete and matrix_complete and identity_passed),
        "scientific_sae_trust_established": False, "causal_interpretation_allowed": False,
        "feature_selection_allowed": False, "automatic_reuse_allowed": False,
        "numerical_quality_acceptance_threshold": None,
        "independent_validation": False, "reconstruction_is_feature_ablation": False,
        "layers": layers, "interpretation_limit": LIMITATION,
    }


def validate_config(config):
    model, sae, gen, probe = (config[name] for name in ("model", "sae", "generation", "probe"))
    if (run_name(config) != NAME or config["run"]["job"] != "sae_domain_transfer_preflight"
            or model["id"] != MODEL or model["revision"] != MODEL_REVISION
            or model["dtype"] != "bfloat16" or model["block_path_template"] != BLOCK_PATH
            or model["attn_implementation"] != "sdpa"
            or sae["repo_id"] != SAE_REPO or sae["revision"] != SAE_REVISION
            or sae["training_model_id"] != TRAINING_MODEL
            or sae["layers"] != list(LAYERS) or sae["d_model"] != 4096
            or any(type(layer) is not int for layer in sae["layers"])
            or any(type(sae[field]) is not int for field in ("d_model", "d_sae", "top_k"))
            or sae["d_sae"] != 65536 or sae["top_k"] != 50
            or sae["dtype"] != "float32" or sae["device"] != "cpu"
            or gen["do_sample"] is not False or type(gen["num_beams"]) is not int
            or gen["num_beams"] != 1 or gen["seeds"] != [42]
            or any(type(seed) is not int for seed in gen["seeds"])
            or type(gen["max_new_tokens"]) is not int
            or gen["max_new_tokens"] != 64 or gen["system_prompt"] != SYSTEM
            or gen["enable_thinking"] is not False or gen["use_cache"] is not True
            or probe["include_numeric_controls"] is not True or probe["token_site"] != "last"
            or probe["cohort_path"] != COHORT_PATH
            or config["provenance"]["cohort_path"] != COHORT_PATH
            or config["provenance"]["cohort_sha256"] != COHORT_SHA256
            or probe["evaluation_role"] != ROLE
            or config["diagnostic"]["feature_selection_allowed"] is not False
            or config["diagnostic"]["causal_interpretation_allowed"] is not False
            or config["diagnostic"]["automatic_reuse_allowed"] is not False):
        raise ValueError("Preflight_fixed_protocol_mismatch")
    if any(key in sae for key in ("feature_bank_path", "feature_ids", "top_n_per_type")):
        raise ValueError("Preflight_feature_selection_or_bank_forbidden")


def pinned_config(repo, revision, expected_sha):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=repo, filename="config.json", revision=revision))
    if sha256_file(path) != expected_sha:
        raise ValueError("Pinned_HF_config_SHA_mismatch")
    return json.loads(path.read_bytes()), {"repo_id": repo, "revision": revision,
                                        "config_sha256": expected_sha}


def load_pinned_model(config):
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

    raw, proof = pinned_config(MODEL, MODEL_REVISION, MODEL_CONFIG_SHA256)
    text = raw.get("text_config", {})
    if (raw.get("model_type") != "qwen3_5" or text.get("hidden_size") != 4096
            or text.get("num_hidden_layers") != 32 or text.get("use_cache") is not True
            or [text["layer_types"][layer] for layer in LAYERS] != ["full_attention"] * 4):
        raise ValueError("Post_model_topology_mismatch")
    hf_config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION, trust_remote_code=True)
    tokenizer = AutoProcessor.from_pretrained(
        MODEL, revision=MODEL_REVISION, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, config=hf_config, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map=config["model"].get("device_map", "auto"),
        trust_remote_code=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if (model.get_output_embeddings().weight.dtype != torch.bfloat16
            or getattr(model.config, "_commit_hash", None) != MODEL_REVISION):
        raise ValueError("Post_model_head_dtype_or_revision_mismatch")
    actual_attention = getattr(model.config.text_config, "_attn_implementation", None)
    if actual_attention != "sdpa":
        raise ValueError("Post_model_SDPA_backend_mismatch")
    proof.update(model_class=type(model).__name__, head_dtype="torch.bfloat16",
                 model_training=bool(model.training), forced_fp32_output_head=False,
                 attn_implementation_requested="sdpa",
                 attn_implementation_actual=actual_attention)
    return model, tokenizer, proof


def load_pinned_sae(layer):
    """Only ONE full layer dictionary lives in RAM; do not call for all layers."""
    from huggingface_hub import hf_hub_download

    raw, proof = pinned_config(SAE_REPO, SAE_REVISION, SAE_CONFIG_SHA256)
    if (raw.get("base_model") != TRAINING_MODEL or raw.get("d_model") != 4096
            or raw.get("d_sae") != 65536 or raw.get("k") != 50
            or raw.get("num_layers") != 32 or raw.get("hook_point") != "resid_post"
            or layer not in LAYERS or layer not in raw.get("layers", [])):
        raise ValueError("Base_SAE_topology_or_training_target_mismatch")
    filename = f"layer{layer}.sae.pt"
    path = Path(hf_hub_download(repo_id=SAE_REPO, filename=filename, revision=SAE_REVISION))
    file_digest = sha256_file(path)
    if path.stat().st_size != SAE_FILE_BYTES or file_digest != SAE_FILE_SHA256[layer]:
        raise ValueError("Pinned_SAE_checkpoint_LFS_SHA_or_size_mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or set(("W_enc", "W_dec", "b_enc", "b_dec")) - set(state):
        raise ValueError("SAE_checkpoint_required_tensors_missing")
    tensors = {name: state.pop(name) for name in ("W_enc", "W_dec", "b_enc", "b_dec")}
    del state
    sae = QwenScopeSAE(repo_id=SAE_REPO, layer=layer, top_k=50, **tensors)
    del tensors
    validate_sae(sae)
    proof.update(layer=layer, filename=filename, file_sha256=file_digest,
                 file_size_bytes=path.stat().st_size,
                 tensor_sha256={name: tensor_sha256(getattr(sae, name))
                                for name in ("W_enc", "W_dec", "b_enc", "b_dec")},
                 hook_point="resid_post", d_model=4096, d_sae=65536, top_k=50,
                 dtype="torch.float32", device="cpu", training_model_id=TRAINING_MODEL)
    proof["training_model_revision_known"] = False
    return sae, proof


def generate_record(model, tokenizer, case, *, seed=42):
    """Keep actual generated IDs; strict numeric scoring alone cannot audit identity."""
    inputs = prepare_qwen_inputs(tokenizer, case.prompt, system_prompt=SYSTEM,
                                 enable_thinking=False, use_chat_template=True)
    prompt_ids = inputs["input_ids"][0].tolist()
    inputs = {key: value.to(_input_device(model)) for key, value in inputs.items()}
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    kwargs = {"max_new_tokens": 64, "do_sample": False, "num_beams": 1, "use_cache": True}
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    generated = output[0, len(prompt_ids):].tolist()
    eos = backend.eos_token_id
    eos_ids = [] if eos is None else [eos] if type(eos) is int else list(eos)
    ended_with_eos = bool(generated and generated[-1] in eos_ids)
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    thinking, answer = split_qwen_thinking(raw)
    response = QwenTextResponse(
        model_id=MODEL, case_id=case.case_id, family=case.family, enable_thinking=False,
        prompt=case.prompt, correct_answer=case.correct_answer, lure_answer=case.lure_answer,
        raw_text=raw, thinking=thinking, answer=answer,
        answer_label=classify_lure_answer(answer, case),
        input_tokens=len(prompt_ids), output_tokens=len(generated), elapsed_seconds=seconds,
        seed=seed, hit_max_tokens=len(generated) >= 64 and not ended_with_eos, reasoning_tokens=0,
    )
    return {
        **intervention_response_row(response), "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated, "eos_token_ids": eos_ids,
        "ended_with_eos": ended_with_eos, "use_cache": True,
        "effective_generation_policy": fixed_generation_policy(),
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    validate_config(config)
    assets = validate_provenance_assets(config, ROOT)
    cohort_path = Path(config["probe"]["cohort_path"])
    cohort = json.loads(
        (cohort_path if cohort_path.is_absolute() else ROOT / cohort_path).read_bytes())
    cases, metadata = cohort_cases(cohort)
    for case in numeric_controls():
        cases.append(case)
        metadata[case.case_id] = {"condition": "numeric_control", "split": "control",
                                  "semantic_group": case.case_id, "target_type": "numeric_control"}
    for case_metadata in metadata.values():
        case_metadata.update(evaluation_role=ROLE, causal_interpretation_allowed=False,
                             feature_selection_allowed=False, known_development=True)
    if len(cases) != 66 or len({case.case_id for case in cases}) != 66:
        raise ValueError("Preflight_requires_frozen_common_60_plus_arithmetic6")
    inventory_path = Path(config["probe"]["case_selection_path"])
    inventory = json.loads((ROOT / inventory_path).read_bytes())
    if inventory.get("case_ids") != [case.case_id for case in cases]:
        raise ValueError("Preflight_inventory_case_ids_mismatch")
    expected_cases = {case.case_id: case for case in cases}
    for row in inventory["cases"]:
        case = expected_cases.get(row.get("case_id"))
        if not case or any(row[field] != getattr(case, field) for field in (
            "prompt", "correct_answer", "lure_answer")):
            raise ValueError("Preflight_inventory_prompt_or_labels_mismatch")
    if len(inventory["cases"]) != 66:
        raise ValueError("Preflight_inventory_case_count_mismatch")
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "progress.json").exists():
        raise ValueError("Preflight_existing_run_overwrite_forbidden")
    started = time.perf_counter()
    baselines, rows, metrics, identity_checks, sae_proofs = [], [], [], [], []
    states, replacements, rec_float, sparse = {}, {}, {}, {}
    model = tokenizer = sae = None
    stage = "initialization"

    def publish(*, complete=False, failure_reason=None):
        summary = descriptive_summary(baselines, rows, metrics, complete=complete,
                                      identity_checks=identity_checks)
        if failure_reason:
            summary.update(status="failed_technical_preflight", failure_stage=stage,
                           failure_reason_code=failure_reason, preflight_passed_technical=False)
        write_json(destination / "baselines.json", baselines)
        write_json(destination / "responses.json", rows)
        write_json(destination / "reconstruction_metrics.json", metrics)
        write_json(destination / "identity_audit.json", {"checks": identity_checks,
                   "all_cases_all_layers": complete, "n": len(identity_checks),
                   "mismatches": sum(not all(check[k] for k in (
                       "raw_output_exact", "generated_token_ids_exact", "prompt_token_ids_exact",
                       "original_prefill_state_exact")) for check in identity_checks)})
        write_json(destination / "sae_provenance.json", sae_proofs)
        write_json(destination / "summary.json", summary)
        write_json(destination / "progress.json", {
            "stage": "complete" if complete else stage,
            "completed": len(baselines) + len(rows), "total": 594, "complete": complete,
            "n_baselines": len(baselines), "n_responses": len(rows),
            "elapsed_seconds": time.perf_counter() - started,
            "failed": failure_reason is not None,
        })
        print(f"[{stage}] {len(baselines) + len(rows)}/594 generated; "
              f"{len(identity_checks)}/264 identity", flush=True)

    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", cohort)
    write_json(destination / "case_metadata.json", metadata)
    write_json(destination / "provenance_validation.json", assets)
    publish()
    try:
        stage = "model_load"
        model, tokenizer, model_proof = load_pinned_model(config)
        import transformers

        write_json(destination / "runtime.json", {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "model_id": MODEL, "model_revision": MODEL_REVISION,
            "model_provenance": model_proof, "sae_repo_id": SAE_REPO,
            "sae_revision": SAE_REVISION, "layers_zero_based": list(LAYERS),
            "block_path_template": BLOCK_PATH, "token_site": "last",
            "generation_seeds": [42], "use_cache": True, "head_dtype": "torch.bfloat16",
            "state_dtype": "torch.bfloat16", "sae_dtype": "torch.float32",
            "sae_peak_full_dictionaries_in_memory": 1,
            "job_source_sha256": sha256_file(__file__),
            "generation_max_new_tokens": 64,
            "generation_eos_token_id": getattr(model.generation_config, "eos_token_id", None),
            "tokenizer_eos_token_id": getattr(
                getattr(tokenizer, "tokenizer", tokenizer), "eos_token_id", None),
            "generation_pad_token_id": getattr(model.generation_config, "pad_token_id", None),
            "reconstruction_error_retained": False, "decoder_bias_included": True,
            "relu_applied": False, "causal_interpretation_allowed": False,
        })
        stage = "baseline_capture_all_four_layers"
        for case in cases:
            inputs = prepare_qwen_inputs(tokenizer, case.prompt, system_prompt=SYSTEM,
                                         enable_thinking=False, use_chat_template=True)
            length = inputs["input_ids"].shape[-1]
            with prefill_state_hook(model, LAYERS, prompt_length=length,
                                    block_path_template=BLOCK_PATH) as trace:
                baseline = generate_record(model, tokenizer, case)
            if baseline["prompt_token_ids"] != inputs["input_ids"][0].tolist():
                raise ValueError("Baseline_prompt_tokens_not_exact")
            for layer, state in trace.vectors.items():
                if (state.dtype != torch.bfloat16 or tuple(state.shape) != (4096,)
                        or not bool(torch.isfinite(state).all()) or trace.calls[layer] != 1):
                    raise ValueError("Baseline_state_dtype_shape_or_finite_mismatch")
                states.setdefault(layer, {})[case.case_id] = state
            baselines.append({**baseline, **metadata[case.case_id], "arm": "baseline"})
            save_tensor(states, destination / "states.pt")
            publish()
        baseline_by_case = {row["case_id"]: row for row in baselines}
        write_json(destination / "prompt_token_ids.json", {
            row["case_id"]: row["prompt_token_ids"] for row in baselines})
        for layer in LAYERS:
            stage = f"L{layer}_sae_load_and_reconstruction"
            sae, proof = load_pinned_sae(layer)
            sae_proofs.append(proof)
            ordered_states = torch.stack([states[layer][case.case_id] for case in cases])
            reconstructed, values, indices = reconstruct_signed_topk(ordered_states, sae)
            for index, case in enumerate(cases):
                original = states[layer][case.case_id]
                replacement = reconstructed[index].to(torch.bfloat16)
                if not bool(torch.isfinite(replacement).all()):
                    raise ValueError("BF16_reconstruction_nonfinite")
                rec_float.setdefault(layer, {})[case.case_id] = reconstructed[index].clone()
                replacements.setdefault(layer, {})[case.case_id] = replacement.clone()
                sparse.setdefault(str(layer), {})[case.case_id] = {
                    "indices": indices[index].tolist(), "values": values[index].tolist()}
                metrics.append({
                    "case_id": case.case_id, "layer": layer, **metadata[case.case_id],
                    **reconstruction_metrics(original, reconstructed[index]),
                    **activation_metrics(values[index]),
                    "realized_bf16": reconstruction_metrics(original, replacement),
                    "original_state_sha256": tensor_sha256(original),
                    "requested_fp32_reconstruction_sha256": tensor_sha256(reconstructed[index]),
                    "realized_bf16_replacement_sha256": tensor_sha256(replacement),
                    "decoder_bias_included": True, "sae_error_retained": False,
                })
            # No full encoder/decoder remains during generation or the next load.
            del sae, ordered_states, reconstructed, values, indices
            sae = None
            gc.collect()
            save_tensor(rec_float, destination / "reconstruction_states_fp32.pt")
            save_tensor(replacements, destination / "replacement_states_bf16.pt")
            write_json(destination / "retained_topk_activations.json", sparse)
            publish()
            for arm in ("identity", "reconstruction_only"):
                stage = f"L{layer}_{arm}"
                for case in cases:
                    original = states[layer][case.case_id]
                    replacement = (original if arm == "identity"
                                   else replacements[layer][case.case_id])
                    baseline = baseline_by_case[case.case_id]
                    with prefill_state_hook(
                        model, [layer], prompt_length=baseline["input_tokens"],
                        replacements={layer: replacement}, block_path_template=BLOCK_PATH,
                    ) as trace:
                        row = generate_record(model, tokenizer, case)
                    row.update(metadata[case.case_id], arm=arm, layer=layer,
                               baseline_raw_text=baseline["raw_text"],
                               baseline_label=baseline["answer_label"],
                               prefill_patch_count=trace.calls[layer],
                               replacement_state_sha256=tensor_sha256(replacement),
                               actual_prefill_state_sha256=tensor_sha256(trace.vectors[layer]),
                               generation_reused_noop=False,
                               edit_l2=float((replacement.float() - original.float()).norm()))
                    rows.append(row)
                    if arm == "identity":
                        check = {"case_id": case.case_id, "layer": layer,
                                 **exact_identity(baseline, row, original, trace.vectors[layer],
                                                  baseline["prompt_token_ids"])}
                        identity_checks.append(check)
                        if not all(check[key] for key in (
                            "raw_output_exact", "generated_token_ids_exact",
                            "prompt_token_ids_exact",
                            "original_prefill_state_exact")):
                            raise ValueError("Identity_exact_copy_mismatch")
                    elif row["prompt_token_ids"] != baseline["prompt_token_ids"]:
                        raise ValueError("Reconstruction_prompt_tokens_not_exact")
                    elif (trace.vectors[layer].dtype != original.dtype
                          or not torch.equal(trace.vectors[layer], original)):
                        raise ValueError("Reconstruction_original_prefill_state_not_exact")
                    publish()
        if (len(baselines) != 66 or len(rows) != 528 or len(metrics) != 264
                or len(identity_checks) != 264):
            raise ValueError("Preflight_full_matrix_count_mismatch")
        publish(complete=True)
        print("DONE SAE domain-transfer preflight: 594 generated responses", flush=True)
        return destination
    except Exception as exc:
        reason = safe_failure_reason(exc)
        publish(failure_reason=reason)
        raise RuntimeError("SAE_domain_transfer_preflight_failed_" + stage + "_" + reason) from None
    finally:
        del model, tokenizer, sae
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/runs")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
