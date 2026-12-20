"""Cached 9B OFF states: one-layer identity/whole signed-SAE quality diagnosis.

All 68 frozen cases remain in the denominator. The 68 source baselines are
reused, never regenerated or counted as independent repeats across layers.
False state/output fidelity is recorded through the full matrix, not silently
promoted to feature trust. No features are ranked, suppressed or selected.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as behavior  # noqa: E402
from experiments.jobs import sae_domain_transfer_preflight as original  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.activation_patching import _hidden_from_output  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.generation import prepare_qwen_inputs  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.pinned_qwen35_9b import (  # noqa: E402
    load_verified_model,
    validate_model_proof,
)

JOB = "sae_cached_type_preflight"
PREFIX = "research_20261006_greedy_9b_cached_type_preflight_l"
SOURCE_JOB = behavior.NAME
LAYERS = original.LAYERS
ROLE = "development_cached_base_to_post_sae_quality_preflight"
ARMS = ("identity", "reconstruction_only")
N_CASES = 68
LIMITATION = (
    "Descriptive DEVELOPMENT Base-to-Post SAE quality diagnosis only. The same 68 cached "
    "OFF source baselines are shared across four layer jobs, not four independent datasets. "
    "Whole signed TopK reconstruction includes decoder bias, discards reconstruction error, "
    "and is NOT isolated-feature ablation or useful steering. No quality acceptance threshold, "
    "automatic feature reuse, causal/semantic SAE trust or independent generalization claim. "
    "All four prespecified layers and all cases are reported, including false fidelity."
)
METRIC_RTOL = 1e-10
METRIC_ATOL = 1e-12
DECODER_RECOMPUTE_RTOL = 1e-5
DECODER_RECOMPUTE_ATOL = 1e-6
DECODER_ORIENTATION = "hidden_by_latent_columns"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def name_for_layer(layer):
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Unsupported_cached_preflight_layer")
    return PREFIX + str(layer)


def same_tensor(first, second):
    return (
        torch.is_tensor(first)
        and torch.is_tensor(second)
        and first.dtype == second.dtype
        and first.shape == second.shape
        and torch.equal(first, second)
    )


def state_ok(state, *, width=4096, dtype=torch.bfloat16):
    return (
        torch.is_tensor(state)
        and state.device.type == "cpu"
        and state.dtype == dtype
        and tuple(state.shape) == (width,)
        and bool(torch.isfinite(state).all())
    )


def retained_ties(indices, values):
    """Describe actual retained values only; outside-K boundary ties are unknown."""
    groups = {}
    for feature, value in zip(indices, values, strict=True):
        groups.setdefault(value, []).append(feature)
    minimum = min(values)
    return {
        "zero_retained_count": sum(value == 0 for value in values),
        "retained_equal_value_tie_groups": [
            {"value": value, "feature_ids": own} for value, own in groups.items() if len(own) > 1
        ],
        "minimum_retained_value": minimum,
        "minimum_retained_feature_ids": groups[minimum],
        "outside_topk_ties_examined": False,
        "encoder_recomputed_for_export": False,
    }


def export_dictionary(sae, sparse):
    """No second encode and no full dictionary copy/output: union columns + norms."""
    ids = torch.tensor(
        sorted({feature for own in sparse.values() for feature in own["indices"]}),
        dtype=torch.long,
    )
    decoder = sae.W_dec
    if (
        decoder.device.type != "cpu"
        or decoder.dtype != torch.float32
        or tuple(decoder.shape) != (sae.d_model, sae.d_sae)
        or len(ids) > len(sparse) * sae.top_k
        or len(ids) == 0
        or int(ids[0]) < 0
        or int(ids[-1]) >= sae.d_sae
    ):
        raise ValueError("Sparse_decoder_export_orientation_or_union_mismatch")
    result = {
        "feature_ids": ids,
        "decoder_vectors": decoder.index_select(1, ids).clone(),
        "decoder_norms": decoder.norm(dim=0),
    }
    if any(not bool(torch.isfinite(value).all()) for value in result.values()):
        raise ValueError("Sparse_decoder_export_nonfinite")
    return result


def export_receipt(bank, sae_proof, *, n_cases, d_model, d_sae):
    return {
        "schema_version": 1,
        "source_sae_repo_id": sae_proof["repo_id"],
        "source_sae_revision": sae_proof["revision"],
        "source_sae_checkpoint_sha256": sae_proof["file_sha256"],
        "source_decoder_tensor_sha256": sae_proof["tensor_sha256"]["W_dec"],
        "layer": sae_proof["layer"],
        "orientation": DECODER_ORIENTATION,
        "d_model": d_model,
        "d_sae": d_sae,
        "n_exported_cases": n_cases,
        "n_union_feature_ids": len(bank["feature_ids"]),
        "tensor_sha256": {key: original.tensor_sha256(value) for key, value in bank.items()},
        "all_decoder_column_norms_exported": True,
        "unselected_decoder_vectors_exported": False,
        "encoder_recomputed_for_export": False,
        "heldout_and_counterfactual_export_is_selection_permission": False,
        "feature_selection_allowed": False,
        "selection_scope_if_separately_authorized": "discovery_16_pairs_only",
        "outside_topk_ties_examined": False,
        "union_norm_recompute_rtol": DECODER_RECOMPUTE_RTOL,
        "union_norm_recompute_atol": DECODER_RECOMPUTE_ATOL,
    }


def validate_inputs(config, asset, states):
    layer = config.get("sae", {}).get("layer")
    name = name_for_layer(layer)
    if (
        not behavior.typed_equal(config.get("run"), {"name": name, "job": JOB})
        or not behavior.typed_equal(
            config.get("generation"),
            {
                "do_sample": False,
                "num_beams": 1,
                "seeds": [42],
                "max_new_tokens": 64,
                "system_prompt": behavior.MAIN_SYSTEM,
                "enable_thinking": False,
                "use_cache": True,
            },
        )
        or not behavior.typed_equal(
            config.get("sae"),
            {
                "repo_id": original.SAE_REPO,
                "revision": original.SAE_REVISION,
                "training_model_id": original.TRAINING_MODEL,
                "layer": layer,
                "d_model": 4096,
                "d_sae": 65536,
                "top_k": 50,
                "dtype": "float32",
                "device": "cpu",
            },
        )
        or config.get("probe", {}).get("evaluation_role") != ROLE
        or config["probe"].get("token_site") != "last"
        or asset.get("evaluation_role") != ROLE
        or asset.get("source_job_id") != SOURCE_JOB
        or asset.get("source_system_prompt") != behavior.MAIN_SYSTEM
        or not behavior.typed_equal(asset.get("layers"), list(LAYERS))
    ):
        raise ValueError("Cached_preflight_fixed_protocol_mismatch")
    for key in (
        "feature_selection_allowed",
        "automatic_reuse_allowed",
        "causal_interpretation_allowed",
        "independent_validation",
    ):
        if config.get("diagnostic", {}).get(key) is not False or asset.get(key) is not False:
            raise ValueError("Cached_preflight_scientific_or_feature_claim_forbidden")
    validate_model_proof(asset["source_model_proof"])
    cases = asset.get("cases")
    baselines = asset.get("cached_baselines")
    if (
        not isinstance(cases, list)
        or len(cases) != N_CASES
        or not isinstance(baselines, list)
        or len(baselines) != N_CASES
        or len({case["case_id"] for case in cases}) != N_CASES
        or [case["case_id"] for case in cases] != [row["case_id"] for row in baselines]
        or not isinstance(states, dict)
        or set(states) != {case["case_id"] for case in cases}
    ):
        raise ValueError("Cached_preflight_all_68_case_inventory_required")
    for case, baseline in zip(cases, baselines, strict=True):
        cid = case["case_id"]
        if (
            baseline.get("enable_thinking") is not False
            or not behavior.typed_equal(
                baseline.get("effective_generation_policy"), behavior.policy(False)
            )
            or any(
                not behavior.typed_equal(baseline.get(key), value) for key, value in case.items()
            )
            or not isinstance(states[cid], dict)
            or set(states[cid]) != set(LAYERS)
            or any(type(key) is not int for key in states[cid])
        ):
            raise ValueError("Cached_OFF_source_case_or_protocol_mismatch")
        for source_layer in LAYERS:
            state = states[cid][source_layer]
            if not state_ok(state) or baseline["prefill_state_sha256"].get(
                str(source_layer)
            ) != original.tensor_sha256(state):
                raise ValueError("Cached_OFF_source_state_or_hash_mismatch")
    return layer


@contextlib.contextmanager
def observe_applied(model, layer, *, prompt_length):
    """Runs after the edit hook: record the actual returned tensor, unchanged."""
    result = {"calls": 0}
    block = get_module(model, original.BLOCK_PATH.format(layer=layer))

    def hook(_module, _inputs, output):
        if result["calls"]:
            return
        hidden = _hidden_from_output(output)
        if hidden.ndim != 3 or hidden.shape[:2] != (1, prompt_length):
            raise ValueError("Actual_applied_prefill_shape_mismatch")
        result["state"] = hidden[0, -1].detach().cpu().clone()
        result["calls"] = 1

    handle = block.register_forward_hook(hook)
    try:
        yield result
        if result["calls"] != 1:
            raise ValueError("Actual_applied_prefill_capture_missing")
    finally:
        handle.remove()


def comparisons(baseline, row, source_h0, actual_h0, actual_post, replacement):
    return {
        "raw_output_exact": row["raw_text"] == baseline["raw_text"],
        "generated_token_ids_exact": row["generated_token_ids"] == baseline["generated_token_ids"],
        "prompt_token_ids_exact": row["prompt_token_ids"] == baseline["prompt_token_ids"],
        "source_prefill_state_exact": same_tensor(source_h0, actual_h0),
        "actual_injected_state_exact": same_tensor(actual_post, replacement),
    }


def summarize(asset, rows, metrics, checks, *, layer, complete):
    lookup = {row["case_id"]: row for row in asset["cached_baselines"]}
    keys = {(row["case_id"], row["arm"]) for row in rows}
    matrix = (
        len(rows) == len(keys) == N_CASES * 2
        and keys == {(cid, arm) for cid in lookup for arm in ARMS}
        and len(metrics) == N_CASES
        and {row["case_id"] for row in metrics} == set(lookup)
        and len(checks) == len(rows)
    )
    fidelity = matrix and all(
        row["source_prefill_state_exact"]
        and row["actual_injected_state_exact"]
        and row["prompt_token_ids_exact"]
        and (
            row["arm"] != "identity" or row["raw_output_exact"] and row["generated_token_ids_exact"]
        )
        for row in checks
    )
    groups = []
    for arm in ARMS:
        for kind in ("relation", "role", "premise", "familiar"):
            for condition in ("trap", "clean"):
                own = [
                    r
                    for r in rows
                    if r["arm"] == arm and r["primary_type"] == kind and r["condition"] == condition
                ]
                groups.append(
                    {
                        "arm": arm,
                        "primary_type": kind,
                        "condition": condition,
                        "n": len(own),
                        "labels": dict(Counter(r["answer_label"] for r in own)),
                        "before_labels": dict(
                            Counter(lookup[r["case_id"]]["answer_label"] for r in own)
                        ),
                        "raw_changed": sum(
                            r["raw_text"] != lookup[r["case_id"]]["raw_text"] for r in own
                        ),
                        "truncated": sum(r["hit_max_tokens"] for r in own),
                        "invalid_not_truncated": sum(
                            not r["valid_complete_answer"] and not r["hit_max_tokens"] for r in own
                        ),
                    }
                )
    aggregate = {}
    for field in (
        "relative_l2_error",
        "cosine_similarity",
        "r_squared",
        "explained_variance",
        "positive_retained_count",
        "negative_retained_count",
    ):
        values = [row[field] for row in metrics if row[field] is not None]
        aggregate[field] = {
            "defined_n": len(values),
            "undefined_n": len(metrics) - len(values),
            "mean": sum(values) / len(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "layer": layer,
        "status": "completed_descriptive_cached_preflight" if complete else "partial",
        "n_cases": N_CASES,
        "n_baselines": N_CASES,
        "n_cached_baselines": N_CASES,
        "n_generated_baselines": 0,
        "baseline_labels": dict(Counter(row["answer_label"] for row in lookup.values())),
        "baseline_truncated": sum(row["hit_max_tokens"] for row in lookup.values()),
        "baseline_invalid_not_truncated": sum(
            not row["valid_complete_answer"] and not row["hit_max_tokens"]
            for row in lookup.values()
        ),
        "n_responses": len(rows),
        "n_interventions": len(rows),
        "n_generated_interventions": len(rows),
        "n_noop_reused": 0,
        "n_identity": sum(r["arm"] == "identity" for r in rows),
        "n_reconstruction": sum(r["arm"] == "reconstruction_only" for r in rows),
        "total_generated_responses": len(rows),
        "planned_generations": N_CASES * 2,
        "shared_four_layer_generated_responses": 544,
        "shared_cached_baselines": 68,
        "shared_unique_case_layer_arm_conditions": 612,
        "all_expected_case_layer_arms_present": bool(matrix and complete),
        "source_fidelity_gate": bool(fidelity and complete),
        "preflight_passed_technical": bool(matrix and fidelity and complete),
        "n_identity_raw_mismatches": sum(
            r["arm"] == "identity" and not r["raw_output_exact"] for r in checks
        ),
        "n_identity_token_mismatches": sum(
            r["arm"] == "identity" and not r["generated_token_ids_exact"] for r in checks
        ),
        "n_source_h0_mismatches": sum(not r["source_prefill_state_exact"] for r in checks),
        "n_injected_state_mismatches": sum(not r["actual_injected_state_exact"] for r in checks),
        "groups": groups,
        "reconstruction_metrics": aggregate,
        "scientific_sae_trust_established": False,
        "feature_selection_allowed": False,
        "automatic_reuse_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_validation": False,
        "numerical_quality_acceptance_threshold": None,
        "reconstruction_is_feature_ablation": False,
        "interpretation_limit": LIMITATION,
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    validation = validate_provenance_assets(config, ROOT)
    asset_raw = (ROOT / config["probe"]["cohort_path"]).read_bytes()
    anchor_raw = (ROOT / config["probe"]["anchor_path"]).read_bytes()
    if (
        digest(anchor_raw) != config["probe"]["anchor_sha256"]
        or digest(Path(__file__).read_bytes()) != config["provenance"]["job_source_sha256"]
        or digest(Path(original.__file__).read_bytes())
        != config["provenance"]["preflight_helper_sha256"]
    ):
        raise ValueError("Frozen_anchor_or_job_source_changed")
    asset = json.loads(asset_raw)
    states = torch.load(
        ROOT / config["probe"]["anchor_path"], map_location="cpu", weights_only=True
    )
    layer = validate_inputs(config, asset, states)
    destination = Path(output_root) / name_for_layer(layer)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "progress.json").exists():
        raise ValueError("Existing_cached_preflight_checkpoint_overwrite_forbidden")
    rows, metrics, checks, sparse, pre, post = [], [], [], {}, {}, {}
    replacements, reconstructions, columns = {}, {}, {}
    started = time.perf_counter()
    stage, model, processor, sae = "verified_model_load", None, None, None
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "frozen_source.json", asset)
    write_json(destination / "baselines.json", asset["cached_baselines"])
    write_json(destination / "provenance_validation.json", validation)
    save_tensor(states, destination / "cached_states.pt")

    def publish(complete=False, failure=None):
        summary = summarize(asset, rows, metrics, checks, layer=layer, complete=complete)
        if failure:
            summary.update(
                status="failed_cached_preflight",
                failure_stage=stage,
                failure_reason_code=failure,
                preflight_passed_technical=False,
            )
        for filename, value in (
            ("responses.json", rows),
            ("reconstruction_metrics.json", metrics),
            ("fidelity_checks.json", checks),
            ("retained_topk_activations.json", sparse),
            ("summary.json", summary),
        ):
            write_json(destination / filename, value)
        save_tensor(pre, destination / "captured_states.pt")
        save_tensor(post, destination / "applied_states.pt")
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 136,
                "complete": complete,
                "failed": failure is not None,
                "n_cached_baselines": 68,
                "n_generated_baselines": 0,
                "n_responses": len(rows),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        print(f"[{stage}] {len(rows)}/136 generated; 68 shared cached baselines", flush=True)

    publish()
    try:
        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        behavior.require_model_proof(model, proof)
        source_proof = asset["source_model_proof"]
        for key in (
            "revision",
            "config_sha256",
            "source_package_proof",
            "weight_manifest",
            "head_dtype",
            "head_shape",
            "attn_implementation_actual",
        ):
            if not behavior.typed_equal(proof[key], source_proof[key]):
                raise ValueError("Source_and_target_verified_model_proof_mismatch")
        write_json(
            destination / "runtime.json",
            {
                "model_proof": proof,
                "layer": layer,
                "policy": behavior.policy(False),
                "job_source_sha256": config["provenance"]["job_source_sha256"],
                "torch_version": str(torch.__version__),
                "cached_baselines": 68,
                "generated_baselines": 0,
                "single_full_sae_dictionary_in_memory": True,
                "actual_prefill_inside_generate": True,
                "additional_standalone_forward": False,
                "state_dtype": "torch.bfloat16",
                "head_dtype": "torch.bfloat16",
                "block_path": original.BLOCK_PATH,
                "decoder_bias_included": True,
                "sae_reconstruction_error_retained": False,
                "signed_topk_no_relu": True,
            },
        )
        stage = "one_layer_sae_reconstruction"
        sae, sae_proof = original.load_pinned_sae(layer)
        write_json(destination / "sae_provenance.json", sae_proof)
        cases = asset["cases"]
        batch = torch.stack([states[c["case_id"]][layer] for c in cases])
        decoded, values, indices = original.reconstruct_signed_topk(batch, sae)
        for index, case in enumerate(cases):
            cid = case["case_id"]
            x, y = states[cid][layer], decoded[index]
            z = y.to(torch.bfloat16)
            if not state_ok(z):
                raise ValueError("BF16_reconstruction_nonfinite_or_shape_mismatch")
            reconstructions[cid], replacements[cid] = y.clone(), z.clone()
            columns[cid] = sae.W_dec.index_select(1, indices[index]).clone()
            own_ids, own_values = indices[index].tolist(), values[index].tolist()
            sparse[cid] = {
                "indices": own_ids,
                "values": own_values,
                **retained_ties(own_ids, own_values),
            }
            metrics.append(
                {
                    "case_id": cid,
                    "layer": layer,
                    **original.reconstruction_metrics(x, y),
                    **original.activation_metrics(values[index]),
                    "realized_bf16": original.reconstruction_metrics(x, z),
                    "original_state_sha256": original.tensor_sha256(x),
                    "requested_fp32_reconstruction_sha256": original.tensor_sha256(y),
                    "realized_bf16_replacement_sha256": original.tensor_sha256(z),
                    "decoder_bias_included": True,
                    "sae_error_retained": False,
                }
            )
        save_tensor(reconstructions, destination / "reconstruction_states_fp32.pt")
        save_tensor(replacements, destination / "replacement_states_bf16.pt")
        save_tensor(
            {"columns": columns, "bias": sae.b_dec.clone()}, destination / "retained_decoder.pt"
        )
        bank = export_dictionary(sae, sparse)
        save_tensor(bank, destination / "decoder_bank.pt")
        write_json(
            destination / "decoder_export.json",
            export_receipt(
                bank, sae_proof, n_cases=len(cases), d_model=sae.d_model, d_sae=sae.d_sae
            ),
        )
        del bank
        del sae, batch, decoded, values, indices
        sae = None
        gc.collect()
        publish()
        for arm in ARMS:
            stage = arm
            for case, baseline in zip(cases, asset["cached_baselines"], strict=True):
                cid = case["case_id"]
                original_state = states[cid][layer]
                replacement = original_state if arm == "identity" else replacements[cid]
                inputs = prepare_qwen_inputs(
                    processor,
                    case["prompt"],
                    system_prompt=behavior.MAIN_SYSTEM,
                    enable_thinking=False,
                    use_chat_template=True,
                )
                if inputs["input_ids"][0].tolist() != baseline["prompt_token_ids"]:
                    raise ValueError("Actual_source_prompt_token_ids_mismatch")
                length = len(baseline["prompt_token_ids"])
                with prefill_state_hook(
                    model,
                    [layer],
                    prompt_length=length,
                    replacements={layer: replacement},
                    block_path_template=original.BLOCK_PATH,
                ) as trace:
                    with observe_applied(model, layer, prompt_length=length) as applied:
                        row = behavior.generate_record(model, processor, case)
                h0, after = trace.vectors[layer], applied["state"]
                if not state_ok(h0) or not state_ok(after) or trace.calls[layer] != 1:
                    raise ValueError("Actual_source_prefill_dtype_shape_or_calls_mismatch")
                key = cid + "::" + arm
                pre[key], post[key] = h0, after
                check = {
                    "case_id": cid,
                    "layer": layer,
                    "arm": arm,
                    **comparisons(baseline, row, original_state, h0, after, replacement),
                }
                checks.append(check)
                row.update(
                    arm=arm,
                    layer=layer,
                    evaluation_role=ROLE,
                    generation_reused_noop=False,
                    prefill_patch_count=trace.calls[layer],
                    applied_prefill_count=applied["calls"],
                    actual_prefill_state_sha256=original.tensor_sha256(h0),
                    actual_applied_state_sha256=original.tensor_sha256(after),
                    replacement_state_sha256=original.tensor_sha256(replacement),
                    edit_l2=float((after.float() - h0.float()).norm()),
                    feature_selection_allowed=False,
                    causal_interpretation_allowed=False,
                )
                rows.append(row)
                publish()
        publish(complete=True)
        print("DONE cached SAE quality preflight: 136 actual generations; 68 cached", flush=True)
        return destination
    except Exception as exc:
        publish(failure=type(exc).__name__)
        raise RuntimeError(
            "Cached_SAE_preflight_failed_" + stage + "_" + type(exc).__name__
        ) from None
    finally:
        del model, processor, sae
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
