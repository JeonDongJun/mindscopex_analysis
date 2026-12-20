"""Own-model Base SAE transfer: same100 native OFF baselines, then frozen edits.

This is an exploratory Base-to-post-trained SAE transfer experiment, not a
replication of the exact post-trained27B SAE or a cross-model feature identity.
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
import random
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_cat_component_precision as precision  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as native  # noqa: E402
from experiments.jobs import targeted_type_bank_causal as support  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as core  # noqa: E402
from mindscopex_analysis.activation_patching import _hidden_from_output  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import clear_device_cache, find_output_head  # noqa: E402

JOB = "multisize_sae_transfer_20261008"
PREFIX = "research_20261008_multisize_sae_"
ROLE = "OFF_only_own_Base_SAE_transfer_to_posttrained_same100"
ALPHAS = (0.5, 1.25)
SEEDS = (19101, 19102, 19103)
WIDTHS = (8, 24)
LAYERS = {
    native.MODELS["2B"]: (17, 20, 23),
    native.MODELS["9B"]: (23, 27, 31),
    native.MODELS["35B-A3B"]: (29, 34, 39),
}
GATE = "OFF_wrong_trap_clean_correct_reasoning_unverified_premise_pool"
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "original_cohort.json",
    "case_metadata.json",
    "model_manifest.json",
    "model_proof.json",
    "baselines.json",
    "responses.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "sparse_activations.json",
    "calibration.json",
    "feature_banks.json",
    "sae_receipts.json",
    "control_receipts.json",
    "runtime.json",
    "progress.json",
    "summary.json",
    "artifact_manifest.json",
)
TENSORS = (
    "prefill_states.pt",
    "edited_states.pt",
    "decoder_anchors.pt",
    "frozen_posts.pt",
    "source_anchors.pt",
)
LIMIT = (
    "Exploratory own-model Base SAE transfer to the existing post-trained model; "
    "same100 question bytes and native BF16 OFF64 greedy42, not reasoning verification. "
    "Three prespecified proportional-depth sites, not optimal layers or same circuits. "
    "Model-specific premise DISC/known trap-wrong clean-correct pairs fit the banks; "
    "lure and OTHER opportunities pool explicitly, equal weight per semantic family. "
    "No CF, HELD, numeric states or intervention outcomes select features/calibration. "
    "Calibration requires positive median explained energy on fitting states only; "
    "this energy ratio is not a centered population variance or a semantic guarantee. "
    "Signed TopK50 and FP64 own-row encoder; suppress only own positive retained "
    "coefficients, preserving decoder bias, SAE reconstruction error and nonpositive values. "
    "K8/K24 at fixed0.5/1.25 scale the BF16-rounded alpha1 edit. RD3 match K24 "
    "physical norm separately at each strength; no K8-matched RD superiority claim. "
    "Every bank applies to ALL100 without answer-aware routing/test clean donors. "
    "Final site is direct-readout diagnostic; known cases are posthoc and HELD "
    "parameters are same-family, not independent semantic generalization. "
    "Unavailable, wrong, invalid, truncated, inactive, exact aliases and damage remain visible. "
    "Head dtype never changes; named-weight continuity is not consumed-file attestation."
)


def clone(function, **bindings):
    result = FunctionType(
        function.__code__,
        {**function.__globals__, **bindings},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    result.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    return result


def checked_vector(value, dtype, hidden_size=None):
    if (
        not torch.is_tensor(value)
        or value.device.type != "cpu"
        or value.dtype != dtype
        or value.ndim != 1
        or value.numel() == 0
        or not value.is_contiguous()
        or (hidden_size is not None and value.numel() != hidden_size)
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("Finite_contiguous_own_dimension_CPU_vector_required")
    return value


def physical_norm(value):
    if not torch.is_tensor(value) or value.ndim != 1 or value.numel() == 0:
        raise ValueError("Nonempty_one_dimensional_physical_delta_required")
    items = value.detach().cpu().float().tolist()
    if not all(math.isfinite(x) for x in items):
        raise ValueError("Finite_physical_delta_required")
    return math.sqrt(math.fsum(x * x for x in items))


scaled_post = clone(precision.scaled_post, checked_vector=checked_vector)
match_norm = clone(
    precision.match_norm,
    checked_vector=checked_vector,
    physical_norm=physical_norm,
    scaled_post=scaled_post,
)


def random_directions(hidden_size):
    result = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        value = torch.tensor([rng.gauss(0, 1) for _ in range(hidden_size)], dtype=torch.float32)
        result[seed] = (value / physical_norm(value)).contiguous()
    return result


def canonical_encode(h0, sae, entry):
    algorithm = "multisize_ownrow_fp64_accum_fp32_preact_stable_signed_topk50_v1"
    result = clone(core.canonical_encode, ALGORITHM=algorithm)(h0, sae)
    result.update(
        layer_zero_based=entry["layer_zero_based"],
        feature_namespace=entry["feature_namespace"],
        sae_training_model_id=entry["sae_training_model_id"],
        base_to_posttrained_transfer=True,
    )
    return result


def eligible_pairs(cases, source_rows):
    """Use behavior only from permitted premise discovery/known pairs."""
    rows = source_rows if isinstance(source_rows, dict) else {r["case_id"]: r for r in source_rows}
    units = {}
    for case in cases:
        if case["condition"] in ("trap", "clean"):
            unit = units.setdefault(case["pair_id"], {})
            if case["condition"] in unit:
                raise ValueError("Unique_pair_condition_required")
            unit[case["condition"]] = case
    result = []
    for pid, unit in sorted(units.items()):
        if set(unit) != {"trap", "clean"}:
            raise ValueError("Complete_trap_clean_pairs_required")
        trap, clean = unit["trap"], unit["clean"]
        tr, cr = rows[trap["case_id"]], rows[clean["case_id"]]
        if (
            trap["split"] not in {"DISC", "exploratory_probe"}
            or clean["split"] != trap["split"]
            or trap["primary_type"] != "premise"
            or clean["primary_type"] != "premise"
            or trap["correct_answer"] != clean["correct_answer"]
            or tr["valid_complete_answer"] is not True
            or cr["valid_complete_answer"] is not True
            or tr["answer_label"] not in {"lure", "other"}
            or cr["answer_label"] != "correct"
        ):
            continue
        result.append(
            {
                "pair_id": pid,
                "trap_case_id": trap["case_id"],
                "clean_case_id": clean["case_id"],
                "semantic_group": trap["semantic_group"],
                "source_split": trap["split"],
                "primary_type": "premise",
                "trap_OFF_label": tr["answer_label"],
                "gate": GATE,
            }
        )
    return result


def select_banks(cases, source_rows, encodings, entry):
    pairs = eligible_pairs(cases, source_rows)
    families = sorted({p["semantic_group"] for p in pairs})
    minimum = 2 if len(families) >= 2 else 1
    contrasts, candidates = [], set()
    for pair in pairs:
        trap = core.sparse_mapping(encodings[pair["trap_case_id"]])
        clean = core.sparse_mapping(encodings[pair["clean_case_id"]])
        if any(fid >= entry["d_sae"] for fid in trap.keys() | clean.keys()):
            raise ValueError("Own_SAE_feature_ID_range_required")
        delta = {
            fid: value - max(0.0, clean.get(fid, 0.0)) for fid, value in trap.items() if value > 0
        }
        contrasts.append((pair["semantic_group"], delta))
        candidates.update(delta)

    def rank(used_families, minimum_support):
        ranked = []
        for fid in sorted(candidates):
            means = []
            for family in used_families:
                values = [d.get(fid, 0.0) for group, d in contrasts if group == family]
                means.append(
                    {"semantic_group": family, "mean_difference": math.fsum(values) / len(values)}
                )
            support_count = sum(v["mean_difference"] > 0 for v in means)
            mean = math.fsum(v["mean_difference"] for v in means) / len(means)
            ranked.append(
                {
                    "feature_id": fid,
                    "positive_family_support": support_count,
                    "equal_family_mean_difference": mean,
                    "family_means": means,
                    "eligible_for_bank": support_count >= minimum_support and mean > 0,
                }
            )
        return sorted(
            ranked,
            key=lambda r: (
                -r["positive_family_support"],
                -r["equal_family_mean_difference"],
                r["feature_id"],
            ),
        )

    used_families, fallback = families, False
    ranked = rank(used_families, minimum)
    qualified = [r for r in ranked if r["eligible_for_bank"]]
    if not qualified and len(families) >= 2:
        # Fixed lexical lineage fallback, not the largest contrast or best outcome.
        used_families, minimum, fallback = families[:1], 1, True
        ranked = rank(used_families, minimum)
        qualified = [r for r in ranked if r["eligible_for_bank"]]
    used_pairs = [p for p in pairs if p["semantic_group"] in used_families]
    banks, seen = [], {}
    for width in WIDTHS:
        ids = tuple(r["feature_id"] for r in qualified[:width])
        if not ids:
            continue
        if ids in seen:
            seen[ids]["requested_widths"].append(width)
            continue
        bank = {
            "bank_id": entry["feature_namespace"] + f":premise_pool_n{len(ids)}",
            "feature_namespace": entry["feature_namespace"],
            "layer_zero_based": entry["layer_zero_based"],
            "feature_ids": list(ids),
            "requested_widths": [width],
            "actual_width": len(ids),
            "primary_type": "premise",
            "gate": GATE,
            "scope": "type_common_OFF_contrast_candidate"
            if len(used_families) >= 2
            else "family_exploratory",
            "eligible_pair_ids": [p["pair_id"] for p in used_pairs],
            "semantic_groups": used_families,
            "causal_effect_tested": False,
            "feature_IDs_copied_from_other_model": False,
        }
        banks.append(bank)
        seen[ids] = bank
    return {
        "eligible_pairs": pairs,
        "used_fit_pair_ids": [p["pair_id"] for p in used_pairs],
        "used_fit_semantic_groups": used_families,
        "lexical_family_fallback": fallback,
        "groups": [
            {
                "ranked_features": ranked,
                "semantic_groups": used_families,
                "all_eligible_semantic_groups": families,
                "minimum_positive_family_support": minimum,
            }
        ],
        "banks": banks,
        "selection_recipe": {
            "source_splits": ["DISC", "exploratory_probe"],
            "primary_type": "premise",
            "lure_and_OTHER_opportunities_pooled": True,
            "equal_family_weighting": True,
            "heldout_CF_numeric_used": False,
            "requested_widths": list(WIDTHS),
            "padding": False,
            "family_fallback": "first_lexical_eligible_lineage_only_if_no_cross_family_candidate",
        },
    }


def calibration(h0, encoding, sae):
    checked_vector(h0, torch.bfloat16, sae.d_model)
    reconstruction = sae.b_dec.double().clone()
    for fid, coefficient in sorted(core.sparse_mapping(encoding).items()):
        reconstruction += float(coefficient) * sae.W_dec[:, fid].double()
    x, r = h0.double().tolist(), reconstruction.tolist()
    energy = math.fsum(v * v for v in x)
    reconstructed_energy = math.fsum(v * v for v in r)
    error = math.fsum((a - b) ** 2 for a, b in zip(x, r, strict=True))
    cosine = (
        math.fsum(a * b for a, b in zip(x, r, strict=True))
        / math.sqrt(energy * reconstructed_energy)
        if energy > 0 and reconstructed_energy > 0
        else 0.0
    )
    result = {
        "input_energy": energy,
        "reconstruction_error_energy": error,
        "explained_energy": 1.0 - error / energy if energy > 0 else None,
        "cosine_similarity": cosine,
        "retained_positive": encoding["retained_positive"],
        "retained_negative": encoding["retained_negative"],
        "retained_zero": encoding["retained_zero"],
        "retained_values_min": min(encoding["values"]),
        "retained_values_max": max(encoding["values"]),
        "definition": "1-sum((h-reconstruction)^2)/sum(h^2); not centered population variance",
    }
    result["finite"] = bool(
        energy > 0
        and all(
            isinstance(result[k], (int, float)) and math.isfinite(result[k])
            for k in (
                "input_energy",
                "reconstruction_error_energy",
                "explained_energy",
                "cosine_similarity",
            )
        )
    )
    return result


def calibration_gate(records, fit_case_ids):
    ids = sorted(set(fit_case_ids))
    finite = bool(ids) and all(records[cid]["finite"] is True for cid in ids)
    median = statistics.median(records[cid]["explained_energy"] for cid in ids) if finite else None
    passed = bool(finite and median > 0)
    return {
        "passed": passed,
        "fit_case_ids": ids,
        "median_explained_energy": median,
        "criterion": "finite fit states and median explained energy strictly greater than0",
        "reason": "passed"
        if passed
        else "no_eligible_fit_states"
        if not ids
        else "nonpositive_or_nonfinite_fit_explained_energy",
        "application_or_heldout_outcomes_used": False,
    }


def canonical_unit(h0, sparse, decoder, feature_ids):
    checked_vector(h0, torch.bfloat16)
    if len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Unique_feature_IDs_required")
    total = torch.zeros(h0.numel(), dtype=torch.float64)
    active = []
    for fid in sorted(feature_ids):
        vector = checked_vector(decoder[fid], torch.float32, h0.numel())
        coefficient = float(sparse.get(fid, 0.0))
        if not math.isfinite(coefficient):
            raise ValueError("Finite_coefficient_required")
        if coefficient > 0:
            total -= coefficient * vector.double()
            active.append({"feature_id": fid, "activation": coefficient, "removed": coefficient})
    return (h0.double() + total).bfloat16().contiguous(), active


def make_posts(h0, encoding, banks, decoder, rd, alpha):
    if type(alpha) is not float or alpha not in ALPHAS:
        raise ValueError("Prespecified_float_strength_required")
    posts, receipts = {"identity": h0.clone()}, {"identity": {"available": True, "actual_l2": 0.0}}
    for width in WIDTHS:
        found = [bank for bank in banks if width in bank["requested_widths"]]
        if len(found) != 1:
            raise ValueError("Exactly_one_bank_per_requested_width_required")
        bank = found[0]
        unit, active = canonical_unit(
            h0, core.sparse_mapping(encoding), decoder, bank["feature_ids"]
        )
        delta = (unit.float() - h0.float()).contiguous()
        arm = f"K{width}"
        posts[arm] = scaled_post(h0, delta, alpha)
        receipts[arm] = {
            "available": True,
            "bank_id": bank["bank_id"],
            "feature_namespace": bank["feature_namespace"],
            "requested_width_aliases": bank["requested_widths"],
            "nominal_feature_ids": bank["feature_ids"],
            "active_features": active,
            "alpha": alpha,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "alpha1_actual_l2": physical_norm(delta),
            "actual_l2": physical_norm(posts[arm].float() - h0.float()),
            "own_recipient_encoding": True,
            "outcomes_read": False,
        }
    target = receipts["K24"]["actual_l2"]
    for seed in SEEDS:
        direction = checked_vector(rd[seed], torch.float32, h0.numel())
        arm = f"RD_{seed}"
        posts[arm], receipts[arm] = match_norm(
            h0, direction, float(target), max_scale=float(max(1.0, 2.0 * target))
        )
        receipts[arm].update(
            target_arm="K24",
            alpha=alpha,
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
        )
    return posts, receipts


def condition_key(case_id, layer=None, arm="baseline", alpha=None):
    if arm == "baseline":
        return case_id + ":baseline"
    stem = f"{case_id}|L{layer:02}"
    return stem + "|identity" if arm == "identity" else stem + f"|a{alpha:g}|{arm}"


def planned_attempts(cases, sites):
    if len({c["case_id"] for c in cases}) != len(cases) or len(set(sites)) != len(sites):
        raise ValueError("Unique_case_and_site_inventory_required")
    result = [
        {
            "case_id": c["case_id"],
            "arm": "baseline",
            "alpha": None,
            "key": condition_key(c["case_id"]),
            "status": "not_run",
        }
        for c in cases
    ]
    for layer in sites:
        for case in cases:
            for arm, alpha in [
                ("identity", None),
                *[
                    (arm, alpha)
                    for alpha in ALPHAS
                    for arm in ("K8", "K24", *(f"RD_{seed}" for seed in SEEDS))
                ],
            ]:
                result.append(
                    {
                        "case_id": case["case_id"],
                        "layer_zero_based": layer,
                        "arm": arm,
                        "alpha": alpha,
                        "key": condition_key(case["case_id"], layer, arm, alpha),
                        "status": "not_run",
                    }
                )
    return result


@contextmanager
def observe_applied(model, layer, prompt_length, hidden_size):
    observed = {}
    block = get_module(model, native.native.BLOCK.format(layer=layer, i=layer))

    def hook(_module, _args, output):
        if observed:
            return
        hidden = _hidden_from_output(output)
        if hidden.ndim != 3 or hidden.shape[:2] != (1, prompt_length):
            raise ValueError("Actual_single_full_prompt_prefill_required")
        observed.update(
            actual=checked_vector(
                hidden[0, -1].detach().cpu().clone().contiguous(), torch.bfloat16, hidden_size
            ),
            calls=1,
        )

    handle = block.register_forward_hook(hook)
    try:
        yield observed
        if observed.get("calls") != 1:
            raise ValueError("Actual_post_hook_did_not_fire")
    finally:
        handle.remove()


def generate_site(model, processor, case, *, model_id, layer, hidden_size, arm, replacement=None):
    if model_id not in LAYERS or layer not in LAYERS[model_id]:
        raise ValueError("Own_model_prespecified_layer_required")
    if replacement is not None:
        checked_vector(replacement, torch.bfloat16, hidden_size)
    hooks = support.hook_inventory(model)
    inputs, _, _ = native.native.strict_chat_inputs(processor, case["prompt"], False)
    length = len(inputs["input_ids"][0])
    with (
        prefill_state_hook(
            model,
            [layer],
            prompt_length=length,
            replacements=None if replacement is None else {layer: replacement},
            block_path_template=native.native.BLOCK,
        ) as trace,
        observe_applied(model, layer, length, hidden_size) as observed,
    ):
        row, state = native.generate_case(model, processor, case, False, model_id)
    h0 = checked_vector(trace.vectors[layer].contiguous(), torch.bfloat16, hidden_size)
    actual = observed["actual"]
    if (
        trace.calls != {layer: 1}
        or support.hook_inventory(model) != hooks
        or not torch.equal(actual, h0 if replacement is None else replacement)
    ):
        raise ValueError("Single_own_layer_actual_edit_and_hook_cleanup_required")
    row.update(
        arm=arm,
        layer_zero_based=layer,
        module_path=native.native.BLOCK.format(layer=layer),
        token_position="last_actual_native_prefill_token",
        h0_sha256=tensor_digest(h0),
        observed_post_sha256=tensor_digest(actual),
        actual_delta_sha256=tensor_digest(actual.float() - h0.float()),
        actual_edit_l2=physical_norm(actual.float() - h0.float()),
        prefill_capture_count=1,
        applied_prefill_capture_count=1,
        evaluation_role=ROLE,
        generation_reused_noop=False,
    )
    return row, {"h0": h0, "actual": actual, "head_input": state["head_input"]}


def verify_replay(row, state, expected, expected_head):
    for field in ("raw_text", "prompt_token_ids", "generated_token_ids", "first_head_logits"):
        if not typed_equal(row[field], expected[field]):
            raise ValueError("Exact_source_OFF_output_prefix_and_head_replay_required")
    if not torch.equal(state["head_input"], expected_head):
        raise ValueError("Exact_source_native_head_input_replay_required")


def evaluate(rows, attempts, *, complete, identity, source, continuity):
    finished = all(a["status"] in {"completed", "aliased", "unavailable"} for a in attempts)
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "technical_completed": bool(complete and finished),
        "causal_protocol_gate": bool(complete and finished and identity and source and continuity),
        "n_planned_conditions": len(attempts),
        "n_response_conditions": len(rows),
        "n_actual_generations": sum(r["generation_calls"] for r in rows),
        "n_aliases": sum(a["status"] == "aliased" for a in attempts),
        "n_unavailable": sum(a["status"] == "unavailable" for a in attempts),
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "identity_passed": identity,
        "source_replay_passed": source,
        "restoration_passed": continuity,
        "reasoning_solvability_verified": False,
        "base_to_posttrained_transfer": True,
        "RD_norm_reference_arm": "K24",
        "alphas": list(ALPHAS),
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_multisize_sae_transfer_20261008 as builder

    config = load_toml(config_path)
    asset, cases, manifest, anchors = builder.load_inputs(config, root=ROOT)
    sites, model_id, dimension = tuple(asset["sites"]), manifest["id"], manifest["hidden_size"]
    if sites != LAYERS.get(model_id) or len(cases) != 100:
        raise ValueError("Exact_own_model_100_input_matrix_required")
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(
        destination / "startup_validation.json",
        native.startup.validate_startup_directory(destination),
    )
    attempts = planned_attempts(cases, sites)
    rows, baselines, edited, frozen_posts, receipts = [], {}, {}, {}, {}
    encodings, calibrations, banks, decoder_anchors, sae_receipts = {}, {}, {}, {}, {}
    runtime = {
        "SAE_loaded": False,
        "head_precision_cross_performed": False,
        "head_dtype_modified": False,
        "restoration": {"passed": False},
    }
    model = head = initial = sae = None
    complete, identity, source = False, True, False
    started, calls, last_checkpoint_calls = time.perf_counter(), 0, -1
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", cases),
        ("model_manifest.json", manifest),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def checkpoint(stage, force=False):
        nonlocal last_checkpoint_calls
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "total": len(attempts),
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "n_actual_generations": calls,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        if not force and (calls % 20 or calls == last_checkpoint_calls):
            return
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
            ("sparse_activations.json", encodings),
            ("calibration.json", calibrations),
            ("feature_banks.json", banks),
            ("sae_receipts.json", sae_receipts),
            ("control_receipts.json", receipts),
            ("runtime.json", runtime),
            (
                "summary.json",
                evaluate(
                    rows,
                    attempts,
                    complete=complete,
                    identity=identity,
                    source=source,
                    continuity=runtime["restoration"]["passed"],
                ),
            ),
        ):
            atomic_json(destination / name, value)
        for name, value in (
            ("prefill_states.pt", baselines),
            ("edited_states.pt", edited),
            ("decoder_anchors.pt", decoder_anchors),
            ("frozen_posts.pt", frozen_posts),
        ):
            save_tensor(value, destination / name)
        last_checkpoint_calls = calls

    checkpoint("model_load", True)
    try:
        model, processor, proof = native.load_model(config, manifest)
        _, head = find_output_head(model)
        initial, hooks = weight_snapshot(model, head), support.hook_inventory(model)
        if not typed_equal(initial, anchors["named_weight_snapshot"]):
            raise ValueError("Actual_source_whole_named_weights_must_match")
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            initial_hook_inventory=hooks,
            source_named_weight_snapshot_matched=True,
        )
        atomic_json(destination / "model_proof.json", proof)
        for case, attempt in zip(cases, attempts[:100], strict=True):
            row, state = native.generate_case(model, processor, case, False, model_id, sites)
            verify_replay(
                row,
                state,
                anchors["baseline_rows"][case["case_id"]],
                anchors["head_inputs"][case["case_id"]],
            )
            row.update(
                arm="baseline", alpha=None, condition_key=attempt["key"], evaluation_role=ROLE
            )
            baselines[case["case_id"]] = state
            rows.append(row)
            attempt["status"], calls = "completed", calls + 1
            checkpoint("OFF_source_replay")
        source = True
        checkpoint("OFF_source_replay_complete", True)
        baseline_rows = {r["case_id"]: r for r in rows}
        fit_pairs = eligible_pairs(cases, baseline_rows)
        fit_ids = {p[k] for p in fit_pairs for k in ("trap_case_id", "clean_case_id")}
        entries = {entry["layer_zero_based"]: entry for entry in asset["sae_manifest"]["sites"]}
        for layer in sites:
            key, entry = str(layer), entries[layer]
            checkpoint(f"SAE_load_L{layer}", True)
            sae, receipt = builder.load_sae(entry)
            sae_receipts[key] = receipt
            runtime["SAE_loaded"] = True
            encodings[key], records = {}, {}
            for case in cases:
                cid, h0 = case["case_id"], baselines[case["case_id"]]["residuals"][layer]
                encodings[key][cid] = canonical_encode(h0, sae, entry)
                records[cid] = calibration(h0, encodings[key][cid], sae)
            gate = calibration_gate(records, fit_ids)
            calibrations[key] = {
                "records": records,
                "gate": gate,
                "application_all100_metrics_are_diagnostics_only": True,
            }
            banks[key] = select_banks(cases, baseline_rows, encodings[key], entry)
            ids = sorted({fid for bank in banks[key]["banks"] for fid in bank["feature_ids"]})
            decoder_anchors[key] = {fid: sae.W_dec[:, fid].clone().contiguous() for fid in ids}
            del sae
            sae = None
            gc.collect()
            clear_device_cache()
            checkpoint(f"SAE_fit_L{layer}_frozen", True)
        checkpoint("all_banks_frozen_before_any_intervention", True)
        lookup, rd, cache, actual = (
            {c["case_id"]: c for c in cases},
            random_directions(dimension),
            {},
            {},
        )
        for attempt in attempts[100:]:
            cid, layer, arm, alpha = (
                attempt[k] for k in ("case_id", "layer_zero_based", "arm", "alpha")
            )
            key, h0 = str(layer), baselines[cid]["residuals"][layer]
            if arm == "identity":
                replacement, geometry = (
                    h0.clone(),
                    {"available": True, "actual_l2": 0.0, "outcomes_read": False},
                )
            else:
                if not calibrations[key]["gate"]["passed"] or not banks[key]["banks"]:
                    reason = (
                        calibrations[key]["gate"]["reason"]
                        if not calibrations[key]["gate"]["passed"]
                        else "no_positive_supported_candidates"
                    )
                    attempt.update(
                        status="unavailable",
                        unavailable_reason=reason,
                        control_geometry={
                            "available": False,
                            "reason": reason,
                            "outcomes_read": False,
                        },
                    )
                    receipts[attempt["key"]] = attempt["control_geometry"]
                    checkpoint("SAE_interventions")
                    continue
                ck = cid, layer, alpha
                if ck not in cache:
                    cache[ck] = make_posts(
                        h0,
                        encodings[key][cid],
                        banks[key]["banks"],
                        decoder_anchors[key],
                        rd,
                        alpha,
                    )
                posts, geometries = cache[ck]
                replacement, geometry = posts[arm], geometries[arm]
                if not geometry["available"]:
                    attempt.update(
                        status="unavailable",
                        unavailable_reason="norm_match_unavailable",
                        control_geometry=geometry,
                    )
                    receipts[attempt["key"]] = geometry
                    checkpoint("SAE_interventions")
                    continue
            attempt["control_geometry"] = geometry
            receipts[attempt["key"]], frozen_posts[attempt["key"]] = geometry, replacement
            signature = cid, layer, tensor_digest(replacement)
            parent = actual.get(signature) if arm != "identity" else None
            if parent is not None:
                row = copy.deepcopy(parent)
                row.update(
                    generation_calls=0,
                    generation_reused_noop=True,
                    alias_of_condition_key=parent["condition_key"],
                    alias_reason="exact_same_case_same_layer_BF16_post_already_actually_generated",
                )
                state = edited[parent["condition_key"]]
                attempt["status"] = "aliased"
            else:
                row, state = generate_site(
                    model,
                    processor,
                    lookup[cid],
                    model_id=model_id,
                    layer=layer,
                    hidden_size=dimension,
                    arm=arm,
                    replacement=replacement,
                )
                if not torch.equal(state["h0"], h0):
                    raise ValueError("Recipient_own_prefill_state_changed")
                attempt["status"], calls = "completed", calls + 1
            if arm == "identity":
                verify_replay(row, state, baseline_rows[cid], baselines[cid]["head_input"])
            row.update(
                arm=arm,
                alpha=alpha,
                condition_key=attempt["key"],
                layer_zero_based=layer,
                control_geometry=geometry,
                evaluation_role=ROLE,
                scope="direct_readout_diagnostic"
                if layer == sites[-1]
                else "upstream_Base_SAE_transfer",
            )
            rows.append(row)
            edited[attempt["key"]] = state
            if row["generation_calls"] == 1:
                actual[signature] = row
            checkpoint("SAE_interventions")
        if support.hook_inventory(model) != hooks:
            raise ValueError("Hook_inventory_changed")
        complete = True
    except BaseException as error:
        if "Identity" in str(error) or "replay" in str(error):
            identity = False
        runtime["failure"] = {
            "type": type(error).__name__,
            "details": support.safe_failure_details(error),
        }
        raise
    finally:
        if initial is not None:
            try:
                final = weight_snapshot(model, head)
                final_hooks = support.hook_inventory(model)
                runtime.update(final_weight_snapshot=final, final_hook_inventory=final_hooks)
                runtime["restoration"] = {
                    "attempted": False,
                    "weight_modification_performed": False,
                    "passed": typed_equal(initial, final) and typed_equal(hooks, final_hooks),
                    "snapshot": final,
                }
            except BaseException as error:
                runtime["continuity_audit_failure"] = {
                    "type": type(error).__name__,
                    "details": support.safe_failure_details(error),
                }
        runtime["elapsed_seconds"] = time.perf_counter() - started
        checkpoint("complete" if complete else "failed", True)
        if sae is not None:
            del sae
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        complete=complete,
        identity=identity,
        source=source,
        continuity=runtime["restoration"]["passed"],
    )
    if not summary["causal_protocol_gate"]:
        raise ValueError("Complete_source_identity_and_continuity_required_before_DONE")
    print(
        f"DONE multisize SAE transfer {model_id}: "
        f"{summary['n_actual_generations']}/{len(attempts)} actual; "
        f"{summary['n_aliases']} aliases; {summary['n_unavailable']} unavailable",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
