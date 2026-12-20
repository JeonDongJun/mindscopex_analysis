"""All frozen cat-bank components at two posthoc DEV doses, two head precisions.

Bank-specific alpha1 REALIZED BF16 deltas are scaled: this is NOT recomputation
of sum(alpha * coefficient * decoder), nor removal of the original SAE error.
No SAE/model selection, gradients, training or outcome-dependent controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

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
    MODEL,
    PHASES,
    POLICY,
    SYSTEM,
    PrecisionController,
    first_head_logits,
    observe_applied_prefill,
    tensor_digest,
)
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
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

JOB = "greedy_cat_component_precision"
PREFIX = "research_20261006_greedy_l55_cat_component_precision_c"
ROLE = "posthoc_development_known_cat_component_precision_diagnostic"
ALPHAS = (1.25, 1.5)
SEEDS = (19101, 19102, 19103)
EXPECTED = 4630
NORM_RTOL = 0.03
SEARCH = {
    "grid_points": 128,
    "bisection_steps": 32,
    "RA_max_scale": 1.5,
    "outcomes_read": False,
    "norm_definition": "sqrt(math.fsum(float(delta_i)**2))",
}
FEATURES = (
    74064,
    80014,
    638,
    24971,
    32872,
    67640,
    25264,
    24433,
    3995,
    56136,
    31746,
    35159,
    31867,
    19492,
    14554,
    22431,
    33137,
    33852,
    18738,
    63168,
    27275,
    10174,
    52589,
    53200,
)
LIMIT = (
    "Posthoc DEVELOPMENT on one known cat family plus six old arithmetic controls; "
    "9 inputs repeated across 3 chunks, not 27 independent questions. All original "
    "24 components, including inactive 10174, retained. Doses 1.25/1.5 were chosen "
    "after the old strength curve and are over-suppression of frozen physical "
    "alpha1 deltas, not raw sum(alpha*a*d), re-encoding or literal zero ablation. "
    "Bank-specific BF16 rounding is nonlinear; component deltas need not add to full. "
    "Norm-matched whole-bank controls do not match active count. No best-feature/dose "
    "selection, minimal set, synergy, intuition semantics, independent generalization, "
    "J-Lens or circuit proof. RA/RD unavailable and no-op conditions stay in denominators. "
    "Parameter SHA does not cover all dynamic buffers; tokenizer bytes not attested."
)


def checked_vector(value, dtype):
    if (
        not torch.is_tensor(value)
        or value.dtype != dtype
        or tuple(value.shape) != (5120,)
        or not value.is_contiguous()
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("Finite_contiguous_declared_dtype_5120_vector_required")
    return value


def physical_norm(delta):
    """Fixed float64 scalar norm oracle, no CPU BLAS/reduction replay tolerance."""
    if not torch.is_tensor(delta) or tuple(delta.shape) != (5120,):
        raise ValueError("Physical_norm_requires_5120_coordinates")
    values = delta.detach().cpu().float().tolist()
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Physical_norm_nonfinite")
    return math.sqrt(math.fsum(x * x for x in values))


def bank_ids(bank):
    if bank == "full24":
        return list(FEATURES)
    kind, feature = bank.split("_", 1)
    fid = int(feature)
    if fid not in FEATURES or kind not in ("single", "loo"):
        raise ValueError("Unknown_prespecified_bank")
    return [fid] if kind == "single" else [v for v in FEATURES if v != fid]


def banks_for_chunk(chunk):
    if type(chunk) is not int or chunk not in (1, 2, 3):
        raise ValueError("Three_original_order_chunks_required")
    ids = FEATURES[(chunk - 1) * 8 : chunk * 8]
    return ["full24", *["single_" + str(v) for v in ids], *["loo_" + str(v) for v in ids]]


def key(item):
    return f"{item['phase']}:{item['case_id']}:{item['arm']}"


def post_key(case_id, bank, alpha, kind, seed=None):
    return f"{case_id}:{bank}:{alpha:g}:{kind}:{seed if seed is not None else 'none'}"


def planned_attempts(cases, chunk):
    if len(cases) != 9 or len({c["case_id"] for c in cases}) != 9:
        raise ValueError("All_nine_known_source_inputs_required")
    banks = banks_for_chunk(chunk)
    rows = []
    for phase in PHASES[:2]:
        # All baseline/identity controls before interventions within each head phase.
        for case in cases:
            for arm in ("baseline", "identity"):
                rows.append(
                    {
                        "phase": phase,
                        "case_id": case["case_id"],
                        "arm": arm,
                        "bank": None,
                        "fraction": 0.0,
                        "control_kind": arm,
                        "random_seed": None,
                        "scope": "source_identity",
                        "status": "not_run",
                    }
                )
        # Full reference precedes component interventions and checks old curve output.
        for bank in banks:
            for case in cases:
                for alpha in ALPHAS:
                    for kind, seed in (
                        ("main", None),
                        *(("RD", s) for s in SEEDS),
                        *(("RA", s) for s in SEEDS),
                    ):
                        arm = f"{bank}_a{alpha:g}_{kind}_{seed if seed is not None else 'none'}"
                        rows.append(
                            {
                                "phase": phase,
                                "case_id": case["case_id"],
                                "arm": arm,
                                "bank": bank,
                                "fraction": alpha,
                                "control_kind": kind,
                                "random_seed": seed,
                                "scope": "component_diagnostic",
                                "status": "not_run",
                            }
                        )
                    if bank.startswith("loo_"):
                        rows.append(
                            {
                                "phase": phase,
                                "case_id": case["case_id"],
                                "arm": f"{bank}_a{alpha:g}_norm_scaled_full",
                                "bank": bank,
                                "fraction": alpha,
                                "control_kind": "norm_scaled_full",
                                "random_seed": None,
                                "scope": "component_diagnostic",
                                "status": "not_run",
                            }
                        )
    for case in cases:
        for arm, alpha in (
            ("baseline", 0.0),
            ("identity", 0.0),
            *((("full_alpha1", 1.0),) if case["case_id"] in CASE_IDS else ()),
        ):
            rows.append(
                {
                    "phase": PHASES[2],
                    "case_id": case["case_id"],
                    "arm": arm,
                    "bank": "full24" if alpha else None,
                    "fraction": alpha,
                    "control_kind": "restoration",
                    "random_seed": None,
                    "scope": "weight_output_restoration",
                    "status": "not_run",
                }
            )
    if len(rows) != EXPECTED or len({key(r) for r in rows}) != EXPECTED:
        raise ValueError("Exactly_4630_unique_planned_conditions_required")
    return rows


def scaled_post(h0, delta, alpha):
    checked_vector(h0, torch.bfloat16)
    checked_vector(delta, torch.float32)
    if type(alpha) is not float or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Finite_nonnegative_float_scale_required")
    return (h0.float() + alpha * delta).to(torch.bfloat16).contiguous()


def match_norm(h0, delta, target, *, max_scale):
    """Scalar-only bounded search on a frozen direction; never generation/outcome."""
    checked_vector(h0, torch.bfloat16)
    checked_vector(delta, torch.float32)
    if (
        type(target) is not float
        or not math.isfinite(target)
        or target < 0
        or type(max_scale) is not float
        or not math.isfinite(max_scale)
        or max_scale <= 0
    ):
        raise ValueError("Finite_declared_target_and_scale_bound_required")
    base = physical_norm(delta)
    if target == 0:
        return h0.clone(), {
            "available": True,
            "scale": 0.0,
            "target_l2": 0.0,
            "actual_l2": 0.0,
            "relative_gap": 0.0,
            "evaluations": 1,
        }
    if base == 0:
        return h0.clone(), {
            "available": False,
            "scale": 0.0,
            "target_l2": target,
            "actual_l2": 0.0,
            "relative_gap": 1.0,
            "evaluations": 1,
        }
    count = 0

    def evaluate(scale):
        nonlocal count
        count += 1
        post = scaled_post(h0, delta, float(scale))
        value = physical_norm(post.float() - h0.float())
        return post, value, abs(value - target) / target

    best_scale = min(max_scale, target / base)
    best, actual, gap = evaluate(best_scale)
    # Every rounded coordinate's distance from h0 is monotone for a fixed sign.
    # A bounded direction that cannot reach the target needs no 128-point scan.
    if gap > NORM_RTOL:
        edge, edge_value, edge_gap = evaluate(max_scale)
        if edge_value < target * (1.0 - NORM_RTOL):
            return edge, {
                "available": False,
                "scale": max_scale,
                "target_l2": target,
                "actual_l2": edge_value,
                "relative_gap": edge_gap,
                "evaluations": count,
            }
    if gap > NORM_RTOL:
        samples = []
        for index in range(SEARCH["grid_points"]):
            scale = max_scale * index / (SEARCH["grid_points"] - 1)
            post, value, distance = evaluate(scale)
            samples.append((scale, value))
            if distance < gap:
                best_scale, best, actual, gap = scale, post, value, distance
        lower = [scale for scale, value in samples if value <= target]
        upper = [scale for scale, value in samples if value >= target]
        if lower and upper:
            lo, hi = max(lower), min(upper)
            if lo <= hi:
                for _ in range(SEARCH["bisection_steps"]):
                    scale = (lo + hi) / 2.0
                    post, value, distance = evaluate(scale)
                    if distance < gap:
                        best_scale, best, actual, gap = scale, post, value, distance
                    if value < target:
                        lo = scale
                    else:
                        hi = scale
    return best, {
        "available": bool(gap <= NORM_RTOL),
        "scale": float(best_scale),
        "target_l2": target,
        "actual_l2": actual,
        "relative_gap": gap,
        "evaluations": count,
    }


def freeze_controls(cases, basis):
    """Producer-only, prior to GPU outcomes. Freeze physical posts and their geometry."""
    posts, receipts, pool = {}, {}, {}

    def store(name, post, receipt):
        digest = tensor_digest(post)
        pool.setdefault(digest, post)
        posts[name] = digest
        receipts[name] = {**receipt, "replacement_sha256": digest}

    for case in cases:
        cid, h0 = case["case_id"], basis["states"][case["case_id"]]
        sparse = basis["sparse"][cid]
        for bank in ("full24", *[f"single_{f}" for f in FEATURES], *[f"loo_{f}" for f in FEATURES]):
            ids = bank_ids(bank)
            active = sorted(f for f in ids if float(sparse.get(f, 0.0)) > 0)
            for alpha in ALPHAS:
                main = scaled_post(h0, basis["bank_deltas"][cid][bank], alpha)
                target = physical_norm(main.float() - h0.float())
                common = {
                    "available": True,
                    "target_l2": target,
                    "actual_l2": target,
                    "relative_gap": 0.0,
                    "active_feature_ids": active,
                    "active_feature_count": len(active),
                    "nominal_feature_count": len(ids),
                    "scale": alpha,
                    "evaluations": 0,
                }
                store(post_key(cid, bank, alpha, "main"), main, common)
                for seed in SEEDS:
                    direction = basis["RD_directions"][seed]
                    post, receipt = match_norm(
                        h0, direction, target, max_scale=max(2.0 * target, 1.0)
                    )
                    store(
                        post_key(cid, bank, alpha, "RD", seed),
                        post,
                        {
                            **receipt,
                            "random_seed": seed,
                            "direction_sha256": tensor_digest(direction),
                            "active_feature_count_matched": False,
                            "active_feature_ids": [],
                        },
                    )
                    control = basis["RA_basis"][cid][bank][seed]
                    post, receipt = match_norm(
                        h0, control["delta"], target, max_scale=SEARCH["RA_max_scale"]
                    )
                    store(
                        post_key(cid, bank, alpha, "RA", seed),
                        post,
                        {
                            **receipt,
                            "random_seed": seed,
                            "active_feature_ids": control["ids"],
                            "active_feature_count": len(control["ids"]),
                            "target_active_feature_count": len(active),
                            "active_feature_count_matched": len(control["ids"]) == len(active),
                            "direction_sha256": tensor_digest(control["delta"]),
                            "available": receipt["available"] and control["available"],
                        },
                    )
                if bank.startswith("loo_"):
                    post, receipt = match_norm(
                        h0, basis["bank_deltas"][cid]["full24"], target, max_scale=alpha
                    )
                    store(
                        post_key(cid, bank, alpha, "norm_scaled_full"),
                        post,
                        {
                            **receipt,
                            "matched_count": False,
                            "active_feature_ids": sorted(
                                f for f in FEATURES if sparse.get(f, 0) > 0
                            ),
                            "target_active_feature_count": len(active),
                            "direction_sha256": tensor_digest(basis["bank_deltas"][cid]["full24"]),
                        },
                    )
    basis["post_pool"], basis["post_lookup"], basis["control_receipts"] = pool, posts, receipts
    return basis


def expected_post(attempt, basis):
    cid, kind = attempt["case_id"], attempt["control_kind"]
    if attempt["fraction"] == 0:
        return basis["states"][cid], {"available": True, "actual_l2": 0.0}
    if attempt["phase"] == PHASES[2]:
        post = scaled_post(basis["states"][cid], basis["bank_deltas"][cid]["full24"], 1.0)
        return post, {
            "available": True,
            "actual_l2": physical_norm(post.float() - basis["states"][cid].float()),
        }
    name = post_key(cid, attempt["bank"], attempt["fraction"], kind, attempt["random_seed"])
    return basis["post_pool"][basis["post_lookup"][name]], basis["control_receipts"][name]


def summarize(
    rows, attempts, asset, *, technical_completed, source_identity, source_weights, restoration
):
    states = Counter(a["status"] for a in attempts)
    complete = (
        len(attempts) == EXPECTED
        and sum(states[s] for s in ("completed", "noop_reused", "unavailable")) == EXPECTED
    )
    valid = sum(r["valid_complete_answer"] for r in rows)
    groups = []
    for phase in PHASES[:2]:
        for bank in banks_for_chunk(asset["chunk"]):
            for alpha in ALPHAS:
                for kind in ("main", "RD", "RA", "norm_scaled_full"):
                    planned = [
                        a
                        for a in attempts
                        if a["phase"] == phase
                        and a["bank"] == bank
                        and a["fraction"] == alpha
                        and a["control_kind"] == kind
                    ]
                    if not planned:
                        continue
                    own = [
                        r
                        for r in rows
                        if r["phase"] == phase
                        and r["bank"] == bank
                        and r["fraction"] == alpha
                        and r["control_kind"] == kind
                    ]
                    baseline = {
                        r["case_id"]: r
                        for r in rows
                        if r["phase"] == phase and r["arm"] == "baseline"
                    }
                    groups.append(
                        {
                            "phase": phase,
                            "bank": bank,
                            "fraction": alpha,
                            "control_kind": kind,
                            "planned": len(planned),
                            "actual_generations": sum(
                                r["generation_reused_noop"] is False for r in own
                            ),
                            "noop_reused": sum(a["status"] == "noop_reused" for a in planned),
                            "unavailable": sum(a["status"] == "unavailable" for a in planned),
                            "not_run": sum(a["status"] == "not_run" for a in planned),
                            "n_evaluated": len(own),
                            "correct": sum(r["evaluation_label"] == "correct" for r in own),
                            "lure_to_correct": sum(
                                baseline[r["case_id"]]["evaluation_label"] == "lure"
                                and r["evaluation_label"] == "correct"
                                for r in own
                            ),
                            "OTHER_to_correct": sum(
                                baseline[r["case_id"]]["evaluation_label"] == "other"
                                and r["evaluation_label"] == "correct"
                                for r in own
                            ),
                            "correct_to_noncorrect": sum(
                                baseline[r["case_id"]]["evaluation_label"] == "correct"
                                and r["evaluation_label"] != "correct"
                                for r in own
                            ),
                            "invalid": sum(r["evaluation_label"] == "invalid" for r in own),
                            "truncated": sum(r["evaluation_label"] == "truncated" for r in own),
                            "by_condition": [
                                {
                                    "condition": condition,
                                    "unique_inputs": sum(
                                        c["condition"] == condition for c in asset["cases"]
                                    ),
                                    "planned": sum(a["case_id"] in condition_ids for a in planned),
                                    "evaluated": sum(r["case_id"] in condition_ids for r in own),
                                    "unavailable": sum(
                                        a["case_id"] in condition_ids
                                        and a["status"] == "unavailable"
                                        for a in planned
                                    ),
                                    "not_run": sum(
                                        a["case_id"] in condition_ids and a["status"] == "not_run"
                                        for a in planned
                                    ),
                                    "lure_to_correct": sum(
                                        r["case_id"] in condition_ids
                                        and baseline[r["case_id"]]["evaluation_label"] == "lure"
                                        and r["evaluation_label"] == "correct"
                                        for r in own
                                    ),
                                    "OTHER_to_correct": sum(
                                        r["case_id"] in condition_ids
                                        and baseline[r["case_id"]]["evaluation_label"] == "other"
                                        and r["evaluation_label"] == "correct"
                                        for r in own
                                    ),
                                    "correct_to_noncorrect": sum(
                                        r["case_id"] in condition_ids
                                        and baseline[r["case_id"]]["evaluation_label"] == "correct"
                                        and r["evaluation_label"] != "correct"
                                        for r in own
                                    ),
                                    "correct_preserved": sum(
                                        r["case_id"] in condition_ids
                                        and baseline[r["case_id"]]["evaluation_label"] == "correct"
                                        and r["evaluation_label"] == "correct"
                                        for r in own
                                    ),
                                    "invalid": sum(
                                        r["case_id"] in condition_ids
                                        and r["evaluation_label"] == "invalid"
                                        for r in own
                                    ),
                                    "truncated": sum(
                                        r["case_id"] in condition_ids
                                        and r["evaluation_label"] == "truncated"
                                        for r in own
                                    ),
                                }
                                for condition in sorted({c["condition"] for c in asset["cases"]})
                                for condition_ids in [
                                    {
                                        c["case_id"]
                                        for c in asset["cases"]
                                        if c["condition"] == condition
                                    }
                                ]
                            ],
                        }
                    )
    gate = bool(
        technical_completed
        and complete
        and source_identity
        and source_weights
        and restoration.get("passed") is True
    )
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "status": "completed_known_development_diagnostic"
        if gate
        else "completed_unvalidated_diagnostic",
        "technical_completed": technical_completed,
        "matrix_complete": complete,
        "component_precision_gate": gate,
        "source_identity_passed": source_identity,
        "source_weight_identity_passed": source_weights,
        "restoration_passed": restoration.get("passed") is True,
        "n_cases": 9,
        "unique_inputs_across_chunks": 9,
        "chunks_are_independent_samples": False,
        "planned_generations_max": EXPECTED,
        "planned_intervention_slots": 4572,
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_responses": sum(r["arm"] != "baseline" for r in rows),
        "n_interventions": sum(r["arm"] != "baseline" for r in rows),
        "n_generated_interventions": sum(
            r["arm"] != "baseline" and not r["generation_reused_noop"] for r in rows
        ),
        "n_noop_reused": states["noop_reused"],
        "n_zero_edit_reused": sum(
            r["generation_reused_noop"] and r["actual_edit_l2"] == 0.0 for r in rows
        ),
        "n_equivalent_nonzero_reused": sum(
            r["generation_reused_noop"] and r["actual_edit_l2"] > 0.0 for r in rows
        ),
        "reuse_definition": (
            "Exact replacement reuse, not necessarily a zero physical edit or a new sample"
        ),
        "n_unavailable": states["unavailable"],
        "total_generated_responses": sum(not r["generation_reused_noop"] for r in rows),
        "valid_complete_responses": valid,
        "invalid_or_truncated": len(rows) - valid,
        "all_24_components_prespecified": True,
        "nominal_bank_features": 24,
        "original_trap_active_features": 23,
        "original_trap_inactive_ids": [10174],
        "groups": groups,
        "independent_generalization": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import append_greedy_cat_component_precision_20261006 as builder

    config = load_toml(config_path)
    validated = validate_provenance_assets(config, ROOT)
    raw_basis = (ROOT / builder.BASIS_PATH).read_bytes()
    asset = json.loads((ROOT / builder.ASSET_PATH).read_bytes())
    basis = torch.load(ROOT / builder.BASIS_PATH, map_location="cpu", weights_only=True)
    builder.validate_inputs(config, asset, basis, raw_basis, root=ROOT)
    asset = {**asset, "chunk": config["component_precision"]["chunk"]}
    cases = asset["cases"]
    attempts, rows, captured, applied, tokens, snapshots = (
        planned_attempts(cases, asset["chunk"]),
        [],
        {},
        {},
        {},
        [],
    )
    name = config["run"]["name"]
    destination = Path(output_root) / name
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_component_checkpoint_overwrite_forbidden")
    started, controller, model, stage = time.perf_counter(), None, None, "model_load"
    completed, identity, weights, failure = False, True, False, None
    runtime = {
        "evaluation_role": ROLE,
        "effective_generation_policy": POLICY,
        "restoration": {"passed": False},
        "source_weight_identity_passed": False,
        "checkpoint_policy": {
            "atomic_block_conditions": 32,
            "full_ledger_every_conditions": 32,
            "actual_pre_post_preserved_each_condition": True,
        },
    }
    for filename, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("provenance_validation.json", validated),
        ("frozen_control_receipts.json", basis["control_receipts"]),
    ):
        atomic_json(destination / filename, value)
    (destination / "frozen_basis.pt").write_bytes(raw_basis)

    def save(*, tensors=True):
        for filename, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("runtime.json", runtime),
            ("phase_weight_snapshots.json", snapshots),
            ("prompt_token_ids.json", tokens),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
        ):
            atomic_json(destination / filename, value)
        if tensors:
            save_tensor(captured, destination / "captured_states.pt")
            save_tensor(applied, destination / "applied_states.pt")
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "total": EXPECTED,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    save()

    def checkpoint(attempt_index):
        # Keep only the current 32-condition block hot. This avoids repeatedly
        # serializing an ever-growing multi-MB full ledger after every response.
        # Every completed/unavailable condition and actual observed tensor is
        # nevertheless durable before the next model call.
        block = attempt_index // 32
        first, last = block * 32, attempt_index + 1
        selected = attempts[first:last]
        keys = {key(a) for a in selected}
        atomic_json(
            destination / f"checkpoint_{block:04d}.json",
            {
                "first_condition_index": first,
                "end_condition_index_exclusive": last,
                "attempts": selected,
                "responses": [r for r in rows if r["condition_key"] in keys],
            },
        )
        save_tensor(
            {k: v for k, v in captured.items() if k in keys},
            destination / f"checkpoint_pre_{block:04d}.pt",
        )
        save_tensor(
            {k: v for k, v in applied.items() if k in keys},
            destination / f"checkpoint_post_{block:04d}.pt",
        )
        if last % 32 == 0:
            save()
        else:
            atomic_json(
                destination / "progress.json",
                {
                    "stage": stage,
                    "completed": sum(a["status"] != "not_run" for a in attempts),
                    "total": EXPECTED,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )

    attempt_indices = {key(a): index for index, a in enumerate(attempts)}
    try:
        model, tokenizer = load_qwen_text_generation_model(
            MODEL, device_map="auto", dtype="bfloat16"
        )
        model.eval()
        model.requires_grad_(False)
        controller = PrecisionController(model)
        source_initial = {
            k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"
        }
        weights = typed_equal(controller.original, source_initial)
        if not weights:
            raise ValueError("Loaded_named_head_and_trunk_SHA_differ_from_source_strength")
        runtime.update(
            model_id=MODEL,
            layer_zero_based=55,
            model_training=model.training,
            backend=runtime_backend(model),
            head_path=controller.path,
            source_weight_identity_passed=True,
            loaded_initial_weight_snapshot=controller.original,
            frozen_basis_sha256=config["component_precision"]["basis_sha256"],
        )
        backend = getattr(tokenizer, "tokenizer", tokenizer)
        first_ids = {}
        for case in cases:
            encoded = [
                backend.encode(case[f], add_special_tokens=False)
                for f in ("correct_answer", "lure_answer")
            ]
            if any(not v or type(v[0]) is not int for v in encoded):
                raise ValueError("Native_answer_first_token_ids_missing")
            first_ids[case["case_id"]] = {
                "correct_first_token_id": encoded[0][0],
                "lure_first_token_id": encoded[1][0],
            }
        runtime["answer_first_token_ids"] = first_ids
        by_case = {c["case_id"]: c for c in cases}
        actual_by_key, identical = {}, {}
        source_curve = {
            (r["phase"], r["case_id"], r["fraction"]): r
            for r in asset["source_curve_full_references"]
        }
        for phase, expected_snapshot in zip(PHASES, asset["source_weight_snapshots"], strict=True):
            stage = phase + "_weights"
            snapshot = (
                controller.fp32()
                if phase == PHASES[1]
                else controller.restore()
                if phase == PHASES[2]
                else controller.snapshot()
            )
            snapshots.append({"phase": phase, **snapshot})
            if not typed_equal(snapshots[-1], expected_snapshot):
                weights = False
                raise ValueError("Head_only_phase_weight_identity_failed")
            for attempt in (a for a in attempts if a["phase"] == phase):
                cid, arm = attempt["case_id"], attempt["arm"]
                source = by_case[cid]
                post, geometry = expected_post(attempt, basis)
                if geometry["available"] is not True:
                    attempt.update(status="unavailable", geometry=geometry)
                    checkpoint(attempt_indices[key(attempt)])
                    continue
                cached_key = (phase, cid, tensor_digest(post))
                bridge_reference = (
                    attempt["bank"] == "full24"
                    and attempt["control_kind"] == "main"
                    and cid in CASE_IDS
                )
                reuse = (
                    identical.get(cached_key)
                    if attempt["scope"] == "component_diagnostic" and not bridge_reference
                    else None
                )
                source_state = basis["states"][cid]
                stage = phase + "_" + arm
                if reuse is not None:
                    row = {
                        **reuse,
                        **{k: v for k, v in attempt.items() if k != "status"},
                        "generation_reused_noop": True,
                        "reused_from_condition_key": reuse["condition_key"],
                        "condition_key": key(attempt),
                        "control_geometry": geometry,
                        "capture_evidence_scope": "prior_actual_identical_replacement",
                        "actual_capture_calls_this_condition": 0,
                    }
                    rows.append(row)
                    captured[key(attempt)] = captured[reuse["condition_key"]]
                    applied[key(attempt)] = applied[reuse["condition_key"]]
                    attempt["status"] = "noop_reused"
                    checkpoint(attempt_indices[key(attempt)])
                    continue
                case = LureCase(
                    cid,
                    source["condition"],
                    source["prompt"],
                    source["correct_answer"],
                    source["lure_answer"],
                )
                prepared = prepare_qwen_inputs(
                    tokenizer,
                    case.prompt,
                    system_prompt=SYSTEM,
                    enable_thinking=False,
                    use_chat_template=True,
                )
                actual_tokens = prepared["input_ids"][0].tolist()
                if actual_tokens != source["source_prompt_token_ids"]:
                    identity = False
                    raise ValueError("Original_prompt_token_identity_failed")
                tokens[f"{phase}:{cid}"] = actual_tokens
                fids = [
                    first_ids[cid][v] for v in ("correct_first_token_id", "lure_first_token_id")
                ]
                with (
                    torch.inference_mode(),
                    prefill_state_hook(
                        model,
                        [55],
                        prompt_length=len(actual_tokens),
                        replacements=None if arm == "baseline" else {55: post},
                    ) as trace,
                    observe_applied_prefill(model, prompt_length=len(actual_tokens)) as observed,
                    first_head_logits(controller.head, *fids) as logits,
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
                pre, actual_post = trace.vectors[55], observed["state"]
                exact = (
                    pre.dtype == torch.bfloat16
                    and pre.shape == (5120,)
                    and torch.equal(pre, source_state)
                )
                post_exact = (
                    actual_post.dtype == torch.bfloat16
                    and actual_post.shape == (5120,)
                    and torch.equal(actual_post, post)
                )
                identity = identity and exact and post_exact
                checked_vector(pre, torch.bfloat16)
                checked_vector(actual_post, torch.bfloat16)
                valid = bool(
                    strict_numeric_output(row["raw_text"])
                    and not row["hit_max_tokens"]
                    and row["thinking_protocol_ok"]
                    and row["reasoning_tokens"] == 0
                )
                row.update(
                    **{k: v for k, v in attempt.items() if k != "status"},
                    condition=source["condition"],
                    known_development=True,
                    evaluation_role=ROLE,
                    effective_generation_policy=POLICY,
                    valid_complete_answer=valid,
                    evaluation_label=row["answer_label"]
                    if valid
                    else "truncated"
                    if row["hit_max_tokens"]
                    else "invalid",
                    source_h0_bit_exact=exact,
                    applied_state_bit_exact=post_exact,
                    h0_sha256=tensor_digest(pre),
                    observed_post_sha256=tensor_digest(actual_post),
                    actual_delta_sha256=tensor_digest(actual_post.float() - pre.float()),
                    actual_edit_l2=physical_norm(actual_post.float() - pre.float()),
                    prefill_capture_count=trace.calls[55],
                    applied_prefill_capture_count=observed["calls"],
                    prompt_token_ids=actual_tokens,
                    first_token_logits=dict(logits),
                    head_dtype=snapshot["head_dtype"],
                    control_geometry=geometry,
                    generation_reused_noop=False,
                    capture_evidence_scope="actual_current_condition",
                    actual_capture_calls_this_condition=1,
                    reused_from_condition_key=None,
                    condition_key=key(attempt),
                )
                rows.append(row)
                captured[key(attempt)], applied[key(attempt)] = pre, actual_post
                actual_by_key[key(attempt)] = row
                identical.setdefault(cached_key, row)
                attempt["status"] = "completed"
                checkpoint(attempt_indices[key(attempt)])
                if not exact or not post_exact:
                    raise ValueError("Observed_pre_post_source_state_identity_failed")
                if (
                    arm == "baseline"
                    and phase == PHASES[0]
                    and row["raw_text"] != source["source_raw_text"]
                ):
                    identity = False
                    raise ValueError("All_nine_original_baseline_raw_identity_failed")
                if arm == "identity":
                    reference = actual_by_key[f"{phase}:{cid}:baseline"]
                    if any(
                        not typed_equal(row[f], reference[f])
                        for f in ("raw_text", "first_token_logits", "prompt_token_ids")
                    ):
                        identity = False
                        raise ValueError("Zero_edit_identity_output_failed")
                if (
                    attempt["bank"] == "full24"
                    and attempt["control_kind"] == "main"
                    and cid in CASE_IDS
                ):
                    reference = source_curve[(phase, cid, attempt["fraction"])]
                    if row["raw_text"] != reference["raw_text"] or not typed_equal(
                        row["first_token_logits"], reference["first_token_logits"]
                    ):
                        identity = False
                        raise ValueError("Original_strength_full_reference_identity_failed")
                if phase == PHASES[2]:
                    if arm == "full_alpha1":
                        reference = next(
                            r
                            for r in asset["source_restoration_references"]
                            if r["case_id"] == cid and r["arm"] == "fixed_alpha1"
                        )
                    else:
                        reference = actual_by_key[f"{PHASES[0]}:{cid}:{arm}"]
                    if row["raw_text"] != reference["raw_text"] or not typed_equal(
                        row["first_token_logits"], reference["first_token_logits"]
                    ):
                        identity = False
                        raise ValueError("Restored_raw_and_first_logits_identity_failed")
        completed = True
    except Exception as error:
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
            except Exception as error:
                completed = False
                failure = {"stage": "final_restoration", "exception_type": type(error).__name__}
            runtime["restoration"] = controller.restoration
        runtime["source_weight_identity_passed"] = weights
        runtime["failure"] = failure
        result = summarize(
            rows,
            attempts,
            asset,
            technical_completed=completed,
            source_identity=identity,
            source_weights=weights,
            restoration=runtime["restoration"],
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(destination / "summary.json", result)
        stage = "complete" if completed else "technical_failure"
        save()
        if model is not None:
            del model
        clear_device_cache()
    print(
        f"DONE cat component precision: {result['status']}; {EXPECTED} planned conditions",
        flush=True,
    )
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
