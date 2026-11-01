"""Native, family-separated development for a bounded J-Lens generalization pilot.

Published-lens readout, donor patching, SAE contrast, and deployable steering are
separate measurements. Development never reads FINAL_TEST behavior or states.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_multimodel_behavior_v2 as behavior  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from mindscopex_analysis.activation_patching import _hidden_from_output  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.native_local_jacobian import hook_inventory  # noqa: E402

JOB = "jlens_generalization_20261010"
REGIONS = ("decisive_premise", "salient_cue", "question_target", "last_prefill")
ALPHAS = (0.25, 0.5, 1.0)
RD_SEEDS = (19101, 19102, 19103, 19104, 19105)


def sha(path):
    return behavior.file_digest(path)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def correct(row):
    return row.get("valid_complete_answer") is True and row.get("answer_label") == "correct"


def native_generate(model, processor, case, model_id, *, thinking=False, budget=1024):
    # Clone only this function's namespace; the old frozen job remains untouched.
    if not thinking:
        return behavior.generate_case(model, processor, case, False, model_id)
    native = behavior.native
    policy = {**native.policy(True), "max_new_tokens": budget}
    facade = SimpleNamespace(**vars(native))
    facade.policy = lambda _thinking: dict(policy)
    namespace = {**behavior.generate_case.__globals__, "native": facade}
    fn = FunctionType(behavior.generate_case.__code__, namespace)
    return fn(model, processor, case, True, model_id)


def token_regions(processor, case):
    inputs, messages, _ = behavior.native.strict_chat_inputs(processor, case["prompt"], False)
    ids = inputs["input_ids"][0].tolist()
    positions = {"last_prefill": len(ids) - 1}
    backend = getattr(processor, "tokenizer", processor)
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = backend(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != ids:
        raise ValueError("Native_offset_tokenization_must_match_actual_generate_prefix")
    question = case["question"]
    base = rendered.find(question)
    if base < 0 or rendered.count(question) != 1:
        raise ValueError("Unique_actual_native_question_span_required")
    for name in REGIONS[:-1]:
        region = case.get("semantic_regions", {}).get(name)
        if not region:
            continue
        start, end = base + region["char_start"], base + region["char_end"]
        matching = [
            i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > start and a < end
        ]
        if not matching:
            raise ValueError("Annotated_region_has_no_actual_native_tokens")
        positions[name] = matching[-1]
    return positions, len(ids)


@contextlib.contextmanager
def capture_regions(model, layers, positions, prompt_length):
    captured, handles = {}, []
    try:
        for layer in layers:
            block = get_module(model, behavior.native.BLOCK.format(layer=layer))

            def hook(_module, _args, output, layer=layer):
                if layer in captured:
                    return
                hidden = _hidden_from_output(output)
                if hidden.shape[:2] != (1, prompt_length) or hidden.dtype != torch.bfloat16:
                    raise ValueError("Native_BF16_actual_prefill_region_capture_required")
                captured[layer] = {
                    name: hidden[0, pos].detach().cpu().clone().contiguous()
                    for name, pos in positions.items()
                }

            handles.append(block.register_forward_hook(hook))
        yield captured
        if set(captured) != set(layers):
            raise ValueError("All_requested_native_layers_must_be_captured")
    finally:
        for handle in handles:
            handle.remove()


def generate_edit(model, processor, case, model_id, layer, replacement, *, position=None):
    inputs, _, _ = behavior.native.strict_chat_inputs(processor, case["prompt"], False)
    length = int(inputs["input_ids"].shape[1])
    target = length - 1 if position is None else position
    if (
        not torch.is_tensor(replacement)
        or replacement.ndim != 1
        or replacement.dtype != torch.bfloat16
        or not bool(torch.isfinite(replacement).all())
    ):
        raise ValueError("Actual_finite_BF16_replacement_vector_required")
    before_hooks = hook_inventory(model)
    block = get_module(model, behavior.native.BLOCK.format(layer=layer))
    observed = {}

    def observe(_module, _args, output):
        if observed:
            return
        hidden = _hidden_from_output(output)
        if hidden.shape[:2] != (1, length) or hidden.dtype != torch.bfloat16:
            raise ValueError("Actual_native_post_edit_BF16_prefill_required")
        actual = hidden[0, target].detach().cpu().clone().contiguous()
        if not torch.equal(actual, replacement.cpu()):
            raise ValueError("Actual_post_hook_state_differs_from_requested_BF16_replacement")
        observed.update(state=actual, calls=1)

    try:
        with prefill_state_hook(
            model,
            [layer],
            prompt_length=length,
            token_index=position,
            replacements={layer: replacement},
            block_path_template=behavior.native.BLOCK,
        ) as trace:
            # Registration order matters: observe the value returned by the edit.
            handle = block.register_forward_hook(observe)
            try:
                row, _ = native_generate(model, processor, case, model_id)
            finally:
                handle.remove()
        if observed.get("calls") != 1 or trace.calls != {layer: 1}:
            raise ValueError("One_actual_native_prefill_patch_and_post_observation_required")
    finally:
        if hook_inventory(model) != before_hooks:
            raise ValueError("Native_generation_hook_cleanup_failed")
    pre, post = trace.vectors[layer].contiguous(), observed["state"]
    row.update(
        physical_prefill_hook_calls=1,
        actual_post_observer_calls=1,
        requested_post_sha256=tensor_digest(replacement.cpu().contiguous()),
        actual_pre_sha256=tensor_digest(pre),
        observed_post_sha256=tensor_digest(post),
        actual_BF16_edit_l2=float((post.float() - pre.float()).norm()),
        edit_noop=torch.equal(post, pre),
        actual_BF16_replacement_verified=True,
        hooks_restored=True,
    )
    return row


def verify_identity(row, baseline):
    fields = ("prompt_token_ids", "generated_token_ids", "raw_text", "first_head_logits")
    if any(row[key] != baseline[key] for key in fields):
        raise ValueError("Physical_BF16_identity_must_replay_native_output_and_head_logits")


def pair_inventory(cases, baselines):
    units = defaultdict(dict)
    for case in cases:
        if case["split"] == "DISC" and case["condition"] in ("trap", "clean"):
            units[case["pair_id"]][case["condition"]] = case
    result = []
    for pair_id, pair in sorted(units.items()):
        tr, cl = pair["trap"], pair["clean"]
        a, b = baselines[tr["case_id"]], baselines[cl["case_id"]]
        if not correct(a) and a.get("valid_complete_answer") and correct(b):
            result.append(
                {
                    "pair_id": pair_id,
                    "family": tr["semantic_lineage"],
                    "trap": tr["case_id"],
                    "clean": cl["case_id"],
                    "error_stratum": "designated_lure" if a["answer_label"] == "lure" else "OTHER",
                }
            )
    return result


def shared_direction(pairs, states, layer):
    grouped = defaultdict(list)
    norms = []
    for pair in pairs:
        delta = (
            states[pair["clean"]][layer]["last_prefill"].float()
            - states[pair["trap"]][layer]["last_prefill"].float()
        )
        norm = float(delta.norm())
        if norm > 0:
            grouped[pair["family"]].append(delta / norm)
            norms.append(norm)
    if len(grouped) < 2:
        return None
    means = torch.stack([torch.stack(grouped[key]).mean(0) for key in sorted(grouped)])
    direction = means.mean(0)
    if direction.norm() <= 0:
        return None
    unit = direction / direction.norm()
    cosines = means @ unit
    if int((cosines > 0).sum()) < 2:
        return None
    return {
        "kind": "shared_paired_direction",
        "layer": layer,
        "direction": unit * statistics.median(norms),
        "families": sorted(grouped),
        "family_cosines": cosines.tolist(),
        "fit_pair_ids": [p["pair_id"] for p in pairs],
        "source": "DISC_only_equal_family_weighted_clean_minus_trap",
        "semantic_feature_interpretation_proven": False,
    }


def sae_checkpoint_entry(model_id, layer):
    """Read the existing immutable manifests in their actual published schema."""
    if model_id == "Qwen/Qwen3.5-27B":
        manifest = json.loads(
            (ROOT / "experiments/assets/targeted_27b_sae_layer_manifest_20261007.json").read_bytes()
        )
        entry = next(x for x in manifest["layers"] if x["layer"] == layer)
        repo, revision = manifest["repo_id"], manifest["revision"]
        training_match = "nominal_same_posttrained_model_not_weight_attested_training"
    else:
        manifest = json.loads(
            (ROOT / "experiments/assets/multisize_sae_manifest_20261008.json").read_bytes()
        )
        model_entry = next(x for x in manifest["models"].values() if x["model_id"] == model_id)
        entry = next(x for x in model_entry["sites"] if x["layer_zero_based"] == layer)
        repo, revision = entry["repo_id"], entry["revision"]
        training_match = "Base_to_posttrained_transfer_exploratory"
    return {**entry, "repo_id": repo, "revision": revision, "training_match": training_match}


def prepare_sae_candidate(model_id, layer, pairs, states):
    """Fixed positive-activation SAE suppression; require support in >=2 families."""
    from huggingface_hub import hf_hub_download

    from mindscopex_analysis.qwen_scope import QwenScopeSAE

    if len({p["family"] for p in pairs}) < 2:
        return None, None
    entry = sae_checkpoint_entry(model_id, layer)
    repo, revision, expected = entry["repo_id"], entry["revision"], entry["lfs_sha256"]
    path = hf_hub_download(repo, entry["filename"], revision=revision)
    if Path(path).stat().st_size != entry["file_bytes"] or sha(path) != expected:
        raise ValueError("Published_SAE_byte_hash_mismatch")
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sae = QwenScopeSAE(
        repo, layer, *(tensors[k].to(device) for k in ("W_enc", "W_dec", "b_enc", "b_dec")), 50
    )
    del tensors
    grouped = defaultdict(list)
    encodings = {}
    for case_id in {p[key] for p in pairs for key in ("trap", "clean")}:
        h = states[case_id][layer]["last_prefill"].to(device).float()
        pre = sae.W_enc @ (h - sae.b_dec) + sae.b_enc
        ids = torch.argsort(pre.abs(), descending=True, stable=True)[:50]
        sparse = torch.zeros_like(pre)
        sparse[ids] = pre[ids]
        encodings[case_id] = sparse
    for pair in pairs:
        difference = encodings[pair["trap"]].clamp_min(0) - encodings[pair["clean"]].clamp_min(0)
        grouped[pair["family"]].append(difference)
    means = torch.stack([torch.stack(grouped[f]).mean(0) for f in sorted(grouped)])
    support = (means > 0).sum(0)
    average = means.mean(0)
    qualified = torch.where((support >= 2) & (average > 0))[0]
    ranked = qualified[torch.argsort(average[qualified], descending=True, stable=True)][:8]
    if not len(ranked):
        return None, None
    return {
        "kind": "shared_SAE_positive_suppression",
        "layer": layer,
        "feature_ids": ranked.cpu().tolist(),
        "families": sorted(grouped),
        "fit_pair_ids": [p["pair_id"] for p in pairs],
        "feature_family_support": support[ranked].cpu().tolist(),
        "SAE_training_match": entry["training_match"],
        "repo_id": repo,
        "revision": revision,
        "checkpoint_sha256": expected,
        "semantic_feature_interpretation_proven": False,
        "positive_family_mean_differences": means[:, ranked].detach().cpu().tolist(),
        "selection_metric": "positive_signed_TopK_activation_trap_minus_clean",
        "local_Jacobian_gradient_used": False,
        "SAE_training_weight_identity_verified": False,
    }, sae


def post_for(h, candidate, alpha, sae=None):
    if candidate["kind"] == "shared_paired_direction":
        delta = alpha * candidate["direction"]
    else:
        x = h.to(sae.W_enc.device).float()
        pre = sae.W_enc @ (x - sae.b_dec) + sae.b_enc
        active = torch.argsort(pre.abs(), descending=True, stable=True)[:50]
        chosen = candidate["feature_ids"]
        ids = torch.tensor(
            [f for f in chosen if f in active.tolist()], device=x.device, dtype=torch.long
        )
        delta = torch.zeros_like(x)
        if len(ids):
            delta = -alpha * (sae.W_dec[:, ids] @ pre[ids].clamp_min(0))
        delta = delta.cpu()
    return (h.float() + delta.cpu()).to(torch.bfloat16).contiguous()


def quality_and_map(model, processor, controls, control_states, lens, layers, destination):
    """Forced paired concept contrasts, not full-vocabulary latent-concept proofs."""
    if isinstance(lens, dict):
        result = {**lens, "passed": False, "interpretation": "unmeasured_not_zero"}
        write(destination / "lens_quality.json", result)
        return result
    backend = getattr(processor, "tokenizer", processor)
    records = []
    for layer in lens.layers:
        for case in controls:
            labels = [case["expected_intermediate_concept"], case["foil_intermediate_concept"]]
            token_ids = []
            for label in labels:
                encodings = [
                    backend.encode(text, add_special_tokens=False) for text in (label, " " + label)
                ]
                token_ids.append(sorted({ids[0] for ids in encodings if len(ids) == 1}))
            if any(not ids for ids in token_ids) or set(token_ids[0]) & set(token_ids[1]):
                records.append(
                    {
                        "case_id": case["case_id"],
                        "pair_id": case["pair_id"],
                        "layer": layer,
                        "available": False,
                        "reason": "concept_not_single_token",
                    }
                )
                continue
            ids = sorted(set(token_ids[0] + token_ids[1]))
            for region, h in control_states[case["case_id"]][layer].items():
                values = lens.readout(h, layer, ids, model)
                j = [max(values["j_logits"][str(i)] for i in group) for group in token_ids]
                ll = [
                    max(values["logit_lens_logits"][str(i)] for i in group) for group in token_ids
                ]
                records.append(
                    {
                        "case_id": case["case_id"],
                        "pair_id": case["pair_id"],
                        "layer": layer,
                        "region": region,
                        "available": True,
                        "expected_concept": labels[0],
                        "foil_concept": labels[1],
                        "concept_token_variants": token_ids,
                        "j_expected_minus_foil": j[0] - j[1],
                        "ordinary_expected_minus_foil": ll[0] - ll[1],
                        "variant_rule": "max_of_predeclared_bare_and_space_prefixed_single_tokens",
                        **values,
                    }
                )
    write(destination / "lens_positive_readouts.json", records)
    # Layers chosen by an independent concept-control gate, never final answer agreement.
    by_layer = []
    for layer in lens.layers:
        rows = [
            r
            for r in records
            if r["layer"] == layer and r.get("available") and r["region"] == "probe_region"
        ]
        units = defaultdict(list)
        for row in rows:
            units[row["pair_id"]].append(row)
        paired = [unit for unit in units.values() if len(unit) == 2]
        jl = sum(r["j_expected_minus_foil"] > 0 for r in rows)
        ll = sum(r["ordinary_expected_minus_foil"] > 0 for r in rows)
        paired_jl = sum(all(r["j_expected_minus_foil"] > 0 for r in unit) for unit in paired)
        paired_ll = sum(all(r["ordinary_expected_minus_foil"] > 0 for r in unit) for unit in paired)
        by_layer.append(
            {
                "layer": layer,
                "n": len(rows),
                "jlens_correct_contrast": jl,
                "ordinary_correct_contrast": ll,
                "complete_paired_units": len(paired),
                "jlens_both_correct_pairs": paired_jl,
                "ordinary_both_correct_pairs": paired_ll,
                "eligible": len(paired) >= 8
                and paired_jl / len(paired) >= 0.75
                and paired_jl >= paired_ll,
            }
        )
    middle = [r for r in by_layer if r["eligible"] and r["layer"] < len(layers) - 2]
    result = {
        "status": "measured_forced_concept_contrasts",
        "passed": bool(middle),
        "metadata": lens.metadata,
        "layers": by_layer,
        "gate": (
            "prespecified_probe_region_at_least8_complete_pairs_"
            "75pct_both_concepts_correct_not_worse_than_ordinary"
        ),
        "independent_control_pairs_not24_independent_replicates": True,
        "latent_concept_proof": False,
        "exact_model_revision_attested": False,
        "interpretation": "positive_controls_only_not_trap_mechanism_or_causality",
    }
    write(destination / "lens_quality.json", result)
    return result


def run(config_path, output_root):
    config = load_toml(config_path)
    if config["run"]["job"] != JOB:
        raise ValueError("Dedicated_job_required")
    provenance = config["provenance"]
    helper_path = ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"
    model_manifest_path = ROOT / config["probe"]["model_manifest_path"]
    for path, field in (
        (Path(__file__), "job_source_sha256"),
        (helper_path, "jlens_helper_sha256"),
        (model_manifest_path, "model_manifest_sha256"),
    ):
        if sha(path) != provenance[field]:
            raise ValueError("Frozen_runtime_source_or_manifest_mismatch_" + field)
    model_id = config["model"]["id"]
    phase = config["probe"].get("phase", "development")
    if phase != "development":
        raise ValueError("Final_test_requires_separate_global_policy_freeze_job")
    dataset_path = ROOT / config["probe"]["dataset_path"]
    if sha(dataset_path) != config["probe"]["dataset_sha256"]:
        raise ValueError("Frozen_development_dataset_SHA_mismatch")
    cases = json.loads(dataset_path.read_bytes())["cases"]
    if len(cases) != 66 or any(c["split"] not in ("DISC", "VALID") for c in cases):
        raise ValueError("Exactly66_development_only_cases_FINAL_TEST_forbidden")
    cases = [{**c, "prompt": c["question"] + behavior.SUFFIX} for c in cases]
    controls_path = ROOT / config["probe"]["controls_path"]
    if sha(controls_path) != config["probe"]["controls_sha256"]:
        raise ValueError("Frozen_positive_controls_SHA_mismatch")
    controls = json.loads(controls_path.read_bytes())["cases"]
    if len(controls) != 24 or len({c["pair_id"] for c in controls}) != 12:
        raise ValueError("Exactly24_positive_control_rows_in12_paired_units_required")
    controls = [
        {**c, "primary_type": "premise", "prompt": c["question"] + behavior.SUFFIX}
        for c in controls
    ]
    manifest = json.loads(model_manifest_path.read_bytes())["models"][model_id]
    if config["model"]["revision"] != manifest["revision"]:
        raise ValueError("Pinned_model_revision_required")
    layers = list(range(manifest["num_hidden_layers"]))
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" for p in destination.iterdir()):
        raise ValueError("Fresh_output_directory_required")
    write(destination / "config_snapshot.json", config)
    write(destination / "case_metadata.json", cases)
    rows, states, positions, candidates, identities, timings = [], {}, {}, [], [], {}
    control_rows, on_rows, validation_rows = [], [], []
    t0 = time.perf_counter()
    stage = "model_load"

    def publish(status="running", failure=None):
        write(destination / "development.json", rows)
        result = {
            "job": JOB,
            "status": status,
            "stage": stage,
            "model_id": model_id,
            "dataset_sha256": config["probe"]["dataset_sha256"],
            "n_cases": 66,
            "development_baseline": {
                "generated": len(rows),
                "correct": sum(correct(r) for r in rows),
            },
            "FINAL_TEST_opened": False,
            "causal_screen_conditions": len(causal_rows),
            "runtime_seconds": time.perf_counter() - t0,
            "failure": failure,
            "all_layers_captured": layers,
            "native_BF16_head_preserved": True,
            "provenance_limitation": (
                "nominal_published_lens_model_match_not_exact_revision_attestation"
            ),
            "scientific_boundaries": {
                "FINAL_TEST_generalization_evaluated": False,
                "independent_family_generalization_proven": False,
                "JLens_guided_steering_performed": False,
                "local_Jacobian_gradient_computed": False,
                "finite_whole_state_patches": "DISC_only_localization_not_feature_proof",
                "direction_scope": "one_fixed_direction_not2_to4_dimension_subspace",
                "SAE_selection": "DISC_positive_activation_contrast_minimum2_families",
                "candidate_safety_selection": "VALID_only_tuning_not_final_evaluation",
                "random_direction_specificity_test": "deferred_to_globally_frozen_FINAL_TEST",
                "answer_map": "first_answer_token_forced_contrast_not_whole_answer_probability",
                "training_model_revision_attested_for_public_lens": False,
            },
            "identity_check_count": len(identities),
        }
        write(destination / "summary.json", result)
        write(destination / "progress.json", result)
        write(destination / "timings.json", timings)

    causal_rows = []
    write(destination / "candidates.json", [])
    write(destination / "causal_screen.json", [])
    write(destination / "causal_layer_scores.json", [])
    write(destination / "DISC_ON_solvability.json", [])
    write(destination / "VALID_interventions.json", [])
    try:
        publish()
        model, processor, proof = behavior.load_model(config, manifest)
        if proof["CPU_or_disk_offload"]:
            raise ValueError("GPU_capacity_insufficient_no_silent_CPU_offload")
        initial = weight_snapshot(model, model.get_output_embeddings())
        initial_hooks = hook_inventory(model)
        proof.update(initial_weight_snapshot=initial, whole_weight_continuity_checked=False)
        write(destination / "native_proof.json", proof)
        timings["model_load_and_verification_seconds"] = time.perf_counter() - t0
        stage = "development_baselines"
        started = time.perf_counter()
        for case in cases:
            pos, length = token_regions(processor, case)
            with capture_regions(model, layers, pos, length) as captured:
                row, _ = native_generate(model, processor, case, model_id)
            rows.append(row)
            states[case["case_id"]] = captured
            positions[case["case_id"]] = pos
            if len(rows) % 8 == 0:
                publish()
        baselines = {r["case_id"]: r for r in rows}
        write(destination / "region_token_positions.json", positions)
        timings["development_OFF_seconds"] = sum(r["elapsed_seconds"] for r in rows)
        timings["development_OFF_wall_seconds"] = time.perf_counter() - started
        # These physical identity checks run even when no trap/clean pair qualifies.
        stage = "unconditional_native_identity_checks"
        started = time.perf_counter()
        identity_cases = [
            cases[0],
            next(c for c in cases if c["condition"] == "ordinary"),
            next(c for c in cases if c["split"] == "VALID"),
        ]
        for case, layer in zip(
            identity_cases, (layers[0], layers[len(layers) // 2], layers[-1]), strict=True
        ):
            case_id = case["case_id"]
            identity = generate_edit(
                model, processor, case, model_id, layer, states[case_id][layer]["last_prefill"]
            )
            verify_identity(identity, baselines[case_id])
            identities.append(
                {
                    "case_id": case_id,
                    "layer": layer,
                    "region": "last_prefill",
                    "passed": True,
                    "unconditional_check": True,
                    "elapsed_seconds": identity["elapsed_seconds"],
                    "observed_post_sha256": identity["observed_post_sha256"],
                }
            )
        timings["unconditional_identity_wall_seconds"] = time.perf_counter() - started
        stage = "positive_controls_and_JLens"
        started = time.perf_counter()
        from mindscopex_analysis.jlens_published_20261010 import load_published_lens

        lens = load_published_lens(model_id, {"model_revision": manifest["revision"]})
        timings["published_lens_download_load_verify_seconds"] = time.perf_counter() - started
        control_states = {}
        started = time.perf_counter()
        if not isinstance(lens, dict):
            for case in controls:
                annotated = {**case, "semantic_regions": {"decisive_premise": case["probe_region"]}}
                pos, length = token_regions(processor, annotated)
                pos = {"last_prefill": pos["last_prefill"], "probe_region": pos["decisive_premise"]}
                with capture_regions(model, layers, pos, length) as captured:
                    row, _ = native_generate(model, processor, case, model_id)
                control_rows.append(row)
                control_states[case["case_id"]] = captured
                publish()
        write(destination / "positive_control_behavior.json", control_rows)
        timings["positive_controls_generation_seconds"] = sum(
            r["elapsed_seconds"] for r in control_rows
        )
        timings["positive_controls_wall_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        quality = quality_and_map(
            model, processor, controls, control_states, lens, layers, destination
        )
        timings["positive_controls_lens_readout_seconds"] = time.perf_counter() - started
        # All-layer answer contrast is explicitly labeled an answer-token diagnostic.
        lens_map = []
        started = time.perf_counter()
        if not isinstance(lens, dict):
            backend = getattr(processor, "tokenizer", processor)
            for layer in lens.layers:
                for case in cases:
                    if case["split"] != "DISC" or case["condition"] == "ordinary":
                        continue
                    ids = [
                        backend.encode(case[k], add_special_tokens=False)[0]
                        for k in ("correct_answer", "lure_answer")
                    ]
                    for region, h in states[case["case_id"]][layer].items():
                        values = lens.readout(h, layer, sorted(set(ids)), model)
                        lens_map.append(
                            {
                                "case_id": case["case_id"],
                                "layer": layer,
                                "region": region,
                                "readout_kind": "answer_first_token_not_hidden_concept",
                                "correct_first_token_id": ids[0],
                                "lure_first_token_id": ids[1],
                                "distinct_answer_first_tokens": ids[0] != ids[1],
                                "positive_control_quality_gate_passed": quality["passed"],
                                **values,
                            }
                        )
                publish()
        write(destination / "jlens_development_map.json", lens_map)
        timings["development_all_layer_answer_map_seconds"] = time.perf_counter() - started
        del control_states, lens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pairs = pair_inventory(cases, baselines)
        # Solvability is verified per fitting pair using DISC only; truncation != inability.
        stage = "DISC_reasoning_solvability"
        started = time.perf_counter()
        solved_pairs = []
        lookup = {c["case_id"]: c for c in cases}
        for pair in pairs:
            row, _ = native_generate(
                model, processor, lookup[pair["trap"]], model_id, thinking=True
            )
            row["solvability_budget"] = 1024
            on_rows.append(row)
            if row["hit_max_tokens"]:
                row, _ = native_generate(
                    model, processor, lookup[pair["trap"]], model_id, thinking=True, budget=2048
                )
                row["solvability_budget"] = 2048
                on_rows.append(row)
            if correct(row):
                solved_pairs.append(pair)
            write(destination / "DISC_ON_solvability.json", on_rows)
            publish()
        pairs = solved_pairs
        timings["DISC_reasoning_wall_seconds"] = time.perf_counter() - started
        timings["DISC_reasoning_generation_seconds"] = sum(r["elapsed_seconds"] for r in on_rows)
        write(destination / "eligible_DISC_pairs.json", pairs)
        families = sorted({p["family"] for p in pairs})
        selected_layers = []
        stage = "bidirectional_causal_layer_region_screen"
        started = time.perf_counter()
        if len(families) >= 2:
            # One pair per family: localization examples, not generalization proof.
            screen_pairs = [next(p for p in pairs if p["family"] == f) for f in families[:2]]
            layer_scores = []
            for layer in layers:
                repair, reverse_breaks, n = 0, 0, 0
                for region in REGIONS:
                    for pair in screen_pairs:
                        for recipient_key, donor_key in (("trap", "clean"), ("clean", "trap")):
                            case_id, donor_id = pair[recipient_key], pair[donor_key]
                            if (
                                region not in states[case_id][layer]
                                or region not in states[donor_id][layer]
                            ):
                                continue
                            case = lookup[case_id]
                            # Identity tested for the first family at every layer/region/direction.
                            if pair == screen_pairs[0]:
                                identity = generate_edit(
                                    model,
                                    processor,
                                    case,
                                    model_id,
                                    layer,
                                    states[case_id][layer][region],
                                    position=positions[case_id][region],
                                )
                                verify_identity(identity, baselines[case_id])
                                identities.append(
                                    {
                                        "case_id": case_id,
                                        "layer": layer,
                                        "region": region,
                                        "passed": True,
                                        "elapsed_seconds": identity["elapsed_seconds"],
                                        "observed_post_sha256": identity["observed_post_sha256"],
                                    }
                                )
                            patched = generate_edit(
                                model,
                                processor,
                                case,
                                model_id,
                                layer,
                                states[donor_id][layer][region],
                                position=positions[case_id][region],
                            )
                            patched.update(
                                arm="whole_state_donor_patch",
                                layer=layer,
                                region=region,
                                donor_case_id=donor_id,
                                localization_only=True,
                            )
                            causal_rows.append(patched)
                            if recipient_key == "trap":
                                repair += correct(patched)
                                n += 1
                            else:
                                reverse_breaks += not correct(patched)
                layer_scores.append(
                    {
                        "layer": layer,
                        "repair": repair,
                        "reverse_breaks": reverse_breaks,
                        "n_trap_patches": n,
                        "diagnostic_not_influence_from_abs_lens": True,
                    }
                )
                write(destination / "causal_screen.json", causal_rows)
                write(destination / "causal_layer_scores.json", layer_scores)
                publish()
            selected_layers = [
                r["layer"]
                for r in sorted(
                    layer_scores, key=lambda r: (-r["repair"], -r["reverse_breaks"], r["layer"])
                )
                if r["repair"] > 0 and r["layer"] != layers[-1]
            ][:3]
        timings["causal_screen_wall_seconds"] = time.perf_counter() - started
        timings["causal_screen_generation_seconds"] = sum(r["elapsed_seconds"] for r in causal_rows)
        validation_cases = [c for c in cases if c["split"] == "VALID"]
        candidate_summaries, available = [], []
        sae_layers = {
            "Qwen/Qwen3.5-2B": [17, 20, 23],
            "Qwen/Qwen3.5-9B": [23, 27, 31],
            "Qwen/Qwen3.5-27B": [47, 55, 63],
            "Qwen/Qwen3.5-35B-A3B": [29, 34, 39],
        }[model_id]
        stage = "VALID_only_candidate_safety"
        started = time.perf_counter()
        for layer in selected_layers:
            candidate = shared_direction(pairs, states, layer)
            if candidate:
                available.append((candidate, None))
        # SAE sites are prespecified checkpoint coverage, not assumed highest-impact layers.
        if len(families) >= 2:
            for layer in sae_layers[:-1]:
                candidate, sae = prepare_sae_candidate(model_id, layer, pairs, states)
                if candidate:
                    available.append((candidate, sae))
        for index, (candidate, sae) in enumerate(available):
            candidate_id = f"{candidate['kind']}_L{candidate['layer']}_{index}"
            candidate["candidate_id"] = candidate_id
            for alpha in ALPHAS:
                measured = []
                for case in validation_cases:
                    case_id = case["case_id"]
                    h = states[case_id][candidate["layer"]]["last_prefill"]
                    post = post_for(h, candidate, alpha, sae)
                    identity = generate_edit(
                        model, processor, case, model_id, candidate["layer"], h
                    )
                    verify_identity(identity, baselines[case_id])
                    identities.append(
                        {
                            "case_id": case_id,
                            "layer": candidate["layer"],
                            "region": "last_prefill",
                            "passed": True,
                            "elapsed_seconds": identity["elapsed_seconds"],
                            "observed_post_sha256": identity["observed_post_sha256"],
                        }
                    )
                    row = generate_edit(model, processor, case, model_id, candidate["layer"], post)
                    if row["actual_pre_sha256"] != tensor_digest(h.contiguous()):
                        raise ValueError(
                            "Candidate_edit_actual_recipient_differs_from_native_baseline"
                        )
                    row.update(candidate_id=candidate_id, alpha=alpha, layer=candidate["layer"])
                    measured.append(row)
                    validation_rows.append(row)
                repairs = sum(not correct(baselines[r["case_id"]]) and correct(r) for r in measured)
                harms = sum(correct(baselines[r["case_id"]]) and not correct(r) for r in measured)
                safe_harms = sum(
                    correct(baselines[r["case_id"]]) and not correct(r)
                    for r in measured
                    if r["condition"] != "trap"
                )
                result = {
                    "candidate_id": candidate_id,
                    "alpha": alpha,
                    "layer": candidate["layer"],
                    "n": len(measured),
                    "repairs": repairs,
                    "harms": harms,
                    "nontrap_correct_harms": safe_harms,
                    "eligible": repairs - harms >= 1 and safe_harms == 0,
                }
                candidate_summaries.append(result)
                write(destination / "VALID_interventions.json", validation_rows)
                write(destination / "candidates.json", candidate_summaries)
                publish()
            candidates.append(candidate)
        timings["VALID_candidate_wall_seconds"] = time.perf_counter() - started
        timings["VALID_intervention_generation_seconds"] = sum(
            r["elapsed_seconds"] for r in validation_rows
        )
        eligible = [r for r in candidate_summaries if r["eligible"]]
        chosen = (
            min(
                eligible,
                key=lambda r: (
                    -(r["repairs"] - r["harms"]),
                    r["alpha"],
                    r["layer"],
                    r["candidate_id"],
                ),
            )
            if eligible
            else None
        )
        policy = {
            "status": "frozen_safe_development_policy"
            if chosen
            else "frozen_identity_no_safe_candidate",
            "model_id": model_id,
            "chosen": chosen,
            "n_eligible_families": len(families),
            "fit_families": families,
            "token_rule": "last_actual_native_prefill_only",
            "recipient_condition_routing": False,
            "gold_directed_recipient_rule": False,
            "FINAL_TEST_opened": False,
            "positive_control_quality_gate_passed": quality["passed"],
            "candidate_source": "actual_DISC_patching_then_VALID_safety_not_abs_JLens",
            "JLens_semantic_mechanism_claim_allowed": False,
            "JLens_guided_steering_performed": False,
            "selection_rule": (
                "net_VALID_repair>=1_and_no_correct_nontrap_harm_then_netgain_lowdose_layer_id_tie"
            ),
        }
        chosen_candidate = next(
            (c for c in candidates if chosen and c["candidate_id"] == chosen["candidate_id"]), None
        )
        torch.save(chosen_candidate, destination / "frozen_candidate.pt")
        policy["frozen_candidate_sha256"] = sha(destination / "frozen_candidate.pt")
        write(destination / "policy.json", policy)
        final = weight_snapshot(model, model.get_output_embeddings())
        if initial != final:
            raise ValueError("Native_whole_weight_continuity_failed")
        if initial_hooks != hook_inventory(model) or len(identities) < 3:
            raise ValueError("Actual_native_hook_continuity_and_unconditional_identity_required")
        proof.update(
            final_weight_snapshot=final,
            whole_weight_continuity_checked=True,
            whole_weight_continuity_passed=True,
            identity_check_count=len(identities),
            weights_unchanged=True,
            all_identity_checks_passed=True,
            hooks_unchanged=True,
        )
        write(destination / "native_proof.json", proof)
        write(
            destination / "identity_checks.json",
            {
                "passed": True,
                "checks": identities,
                "note": "no_candidate_identity_not_causal_evidence",
            },
        )
        timings["total_seconds"] = time.perf_counter() - t0
        timings["OFF_per_case_seconds"] = [r["elapsed_seconds"] for r in rows]
        timings["identity_generation_seconds"] = sum(r["elapsed_seconds"] for r in identities)
        timings["actual_native_generation_calls"] = (
            len(rows)
            + len(control_rows)
            + len(on_rows)
            + len(identities)
            + len(causal_rows)
            + len(validation_rows)
        )
        timings["timing_policy"] = "native_generate_elapsed_excludes_model_and_lens_load"
        publish("completed_development_FINAL_TEST_sealed")
    except Exception as exc:
        publish("failed", type(exc).__name__ + ":" + str(exc)[:240])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
