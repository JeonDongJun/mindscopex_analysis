"""Prespecified DISC-only dose geometry; no model, outcomes, downloads or queues."""

from __future__ import annotations

import copy

import torch

from experiments.jobs import targeted_j_guided_bank_causal as frozen
from experiments.jobs.sae_precision_bridge import tensor_digest

DOSES = (0.25, 0.5, 1.0, 1.5, 2.0)
ROLE = "DISC_only_prespecified_J_helpful15_native_BF16_dose_development"
RULE = "minimum_fixed_grid_alpha_with_nonnoop_trap_correct_and_clean_preserved"
REFERENCE_ARMS = (frozen.HELPFUL, *(f"RD_{s}" for s in frozen.SEEDS))
LIMIT = (
    "A dose follow-up motivated by the already observed DISC first-token gap, not a "
    "new independent validation. Five strengths fixed before their generated outcomes; "
    "only the same DISC trap/clean pair can choose the smallest qualifying strength. "
    "Original alpha1.25 conditions are exact audited archived references, never replayed. "
    "No CF, arithmetic, heldout or other family is used for strength selection. A selected "
    "dose requires a separately frozen transfer experiment; one pair is not generalization. "
    "Wrong10-first-token1 versus gold7 is not whole-answer probability or designated foil3. "
    "Unavailable/noop/physical aliases and actual generation counts stay explicit."
)


def dose_tag(alpha):
    if type(alpha) is not float or alpha not in DOSES:
        raise ValueError("Exactly_prespecified_float_dose_required")
    return str(alpha).replace(".", "p")


def arms():
    return (
        "baseline",
        "identity",
        *(a for alpha in DOSES for a in dose_arms(alpha)),
    )


def dose_arms(alpha):
    tag = dose_tag(alpha)
    return (f"helpful15_a{tag}", *(f"RD_{s}_a{tag}" for s in frozen.SEEDS))


def validate_cases(cases):
    if (
        len(cases) != 2
        or {c["condition"] for c in cases} != {"trap", "clean"}
        or len({c["case_id"] for c in cases}) != 2
        or any(c["split"] != "discovery" or c["pair_id"] != frozen.PAIR_ID for c in cases)
    ):
        raise ValueError("Only_the_original_DISC_transport02_trap_clean_pair_required")


def planned_attempts(cases):
    validate_cases(cases)
    return [{"case_id": c["case_id"], "arm": a, "status": "not_run"} for c in cases for a in arms()]


def make_posts(h0, encoding, banks, directions, random_directions):
    selected = frozen.bank_arms(banks)[frozen.HELPFUL]
    unit, active = frozen.base.canonical_unit(
        h0, frozen.base.sparse_mapping(encoding), directions, selected["feature_ids"]
    )
    delta = (unit.float() - h0.float()).contiguous()
    posts = {"identity": h0.clone()}
    receipts = {"identity": {"available": True, "actual_l2": 0.0, "outcomes_read": False}}
    for alpha in DOSES:
        helpful, *random_arms = dose_arms(alpha)
        post = frozen.base.scaled_post(h0, delta, alpha)
        posts[helpful] = post
        target = frozen.base.physical_norm(post.float() - h0.float())
        receipts[helpful] = {
            "available": True,
            "alpha": alpha,
            "bank_id": selected["bank_id"],
            "nominal_feature_ids": selected["feature_ids"],
            "active_features": active,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "actual_l2": target,
            "own_recipient_encoding": True,
            "fixed_before_new_outcomes": True,
            "outcomes_read": False,
        }
        for seed, arm in zip(frozen.SEEDS, random_arms, strict=True):
            direction = frozen.base.checked_vector(random_directions[seed], torch.float32)
            posts[arm], receipts[arm] = frozen.base.match_norm(
                h0,
                direction,
                target,
                max_scale=float(max(1.0, 2.0 * target)),
            )
            receipts[arm].update(
                alpha=alpha,
                target_arm=helpful,
                random_seed=seed,
                direction_sha256=tensor_digest(direction),
                outcomes_read=False,
                same_random_direction_across_doses=True,
            )
    return posts, receipts


def alias_row(original, arm, receipt):
    key = original["case_id"] + ":" + arm
    actual_key = original.get("alias_of_condition_key", original["condition_key"])
    return {
        **copy.deepcopy(original),
        "arm": arm,
        "condition_key": key,
        "generation_calls": 0,
        "generation_reused_noop": True,
        "alias_of_condition_key": actual_key,
        "alias_reason": "identical_actual_BF16_physical_state",
        "control_geometry": receipt,
    }


def selection(rows, attempts, cases):
    """Outcomes are consulted only after all fixed arms, never during geometry."""
    validate_cases(cases)
    trap, clean = (
        next(c["case_id"] for c in cases if c["condition"] == k) for k in ("trap", "clean")
    )
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    status = {(a["case_id"], a["arm"]): a["status"] for a in attempts}
    baseline_trap = lookup.get((trap, "baseline"))
    baseline_clean = lookup.get((clean, "baseline"))
    baseline_eligible = bool(
        baseline_trap is not None
        and baseline_trap["answer_label"] in {"lure", "other"}
        and baseline_clean is not None
        and baseline_clean["answer_label"] == "correct"
    )
    candidates = []
    for alpha in DOSES:
        arm = dose_arms(alpha)[0]
        pair = [lookup.get((cid, arm)) for cid in (trap, clean)]
        qualifies = bool(
            baseline_eligible
            and all(r is not None and r["answer_label"] == "correct" for r in pair)
            and all(status.get((cid, arm)) in {"completed", "aliased"} for cid in (trap, clean))
            and pair[0]["actual_edit_l2"] > 0
        )
        candidates.append(
            {
                "alpha": alpha,
                "qualifies": qualifies,
                "trap_answer_label": pair[0]["answer_label"] if pair[0] else None,
                "clean_answer_label": pair[1]["answer_label"] if pair[1] else None,
            }
        )
    chosen = next((r["alpha"] for r in candidates if r["qualifies"]), None)
    return {
        "rule": RULE,
        "fixed_grid": list(DOSES),
        "selected_alpha": chosen,
        "candidates": candidates,
        "baseline_trap_wrong_clean_correct": baseline_eligible,
        "DISC_only": True,
        "CF_math_heldout_used": False,
        "whole_dataset_optimal_alpha_claim": False,
        "independent_transfer_required": True,
        "evaluation_role": ROLE,
    }


def evaluate(rows, attempts, asset, *, completed, identity, source, weights, restoration):
    technical = bool(
        completed
        and len(attempts) == 44
        and all(a["status"] in {"completed", "aliased", "unavailable"} for a in attempts)
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": bool(technical and identity and source and weights and restoration),
        "identity_passed": bool(identity),
        "source_replay_passed": bool(source),
        "source_weight_identity_passed": bool(weights),
        "restoration_passed": bool(restoration),
        "n_unique_inputs": 2,
        "n_planned_conditions": 44,
        "n_generated_conditions": sum(r["generation_calls"] == 1 for r in rows),
        "n_aliased_conditions": sum(a["status"] == "aliased" for a in attempts),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "n_reference_conditions": 8,
        "reference_generation_calls": 0,
        "selection": selection(rows, attempts, asset["cases"]) if technical else None,
        "layer_zero_based": 55,
        "independent_final_validation": False,
        "interpretation_limit": LIMIT,
    }
