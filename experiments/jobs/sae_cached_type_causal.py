"""Frozen development SAE banks: positive contribution subtraction, not reconstruction.

Selection consumes only discovery behavior and cached signed TopK activations.
Family support, independent questions, controls and actual generation counts are
kept distinct. The Base SAE is not automatically trusted on the Post model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

JOB = "sae_cached_type_causal"
PREFIX = "research_20261006_greedy_9b_cached_type_causal_l"
ROLE = "development_frozen_positive_sae_causal_probe"
LAYERS = (15, 23, 27, 31)
WIDTHS = (6, 12)
FRACTIONS = (0.5, 1.0)
RANDOM_SEEDS = (9701, 9702, 9703)
GENERATION_SEED = 42
NORM_RELATIVE_TOLERANCE = 0.03
NORM_ABSOLUTE_TOLERANCE = 1e-5
RANDOM_ACTIVE_ATTEMPTS = 32
TYPES = ("relation", "role", "premise", "familiar")
GATES = ("strict_foil_observed", "relaxed_OTHER")
ARITHMETIC = (
    ("numeric_control_subtract_zero", "What is 7 minus 7?", "0", "50"),
    ("numeric_control_add_fifty", "What is 25 plus 25?", "50", "0"),
    ("numeric_control_add_two", "What is 1 plus 1?", "2", "3"),
    ("numeric_control_add_three", "What is 1 plus 2?", "3", "2"),
    ("numeric_control_add_seven", "What is 3 plus 4?", "7", "0"),
    ("numeric_control_multiply_twelve", "What is 3 times 4?", "12", "3"),
)
SELECTION_RECIPE = {
    "version": "preregistered_positive_group_contrast_v1",
    "fit_split": "discovery",
    "requested_widths": list(WIDTHS),
    "actual_width": "min(requested_width,n_eligible_positive_features)",
    "duplicate_ordered_feature_sets": "one_bank_with_all_requested_widths",
    "score": "mean_equal_semantic_groups(trap_positive-clean_positive)*decoder_l2",
    "one_eligible_group_support": 1,
    "two_or_more_eligible_groups_support": 2,
    "family_support_not_variant_count": True,
    "tie_break": "ascending_feature_id",
    "negative_retained_values": "preserved_in_source_and_stats_not_edited",
    "edited_state": "BF16(original_h-minus-alpha*original_positive_decoder_contributions)",
    "decoder_sum_order": "ascending_feature_id",
    "reconstruction_error": "retain_original_error_with_respect_to_original_signed_reconstruction",
    "reencode_original_68": False,
    "reconstruction_quality_acceptance_threshold": None,
    "fresh_or_heldout_results_used_for_selection": False,
    "independent_final_test": False,
}
LIMITATION = (
    "Exploratory DEVELOPMENT causal intervention using a Base-trained SAE on the Post model. "
    "Only discovery16 pairs select banks; OTHER errors are not designated lure evidence. "
    "Internal heldout8 pairs reuse known template families, not independent final tests. "
    "A one-family bank is family-exploratory; support>=2 distinct lineages is provisional "
    "type-common evidence, not proof of a semantic trap concept. Whole reconstruction quality "
    "is descriptive only. Original residual reconstruction error and negative signed TopK "
    "values are retained during positive contribution subtraction. Invalid, truncated, no-op "
    "and unavailable controls remain in their planned denominators."
)


def name_for_layer(layer):
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Unsupported_fixed_causal_layer")
    return PREFIX + str(layer)


def arithmetic_cases():
    """Keep existing math literals; only normalize their terminal runtime suffix."""
    from experiments.jobs.free_generation_sae_falsification import numeric_controls
    from scripts.build_greedy_type_screen_20261006 import RUNTIME_SUFFIX

    controls = numeric_controls()
    actual = [
        (c.case_id, c.prompt.removesuffix("\nAnswer:"), c.correct_answer, c.lure_answer)
        for c in controls
    ]
    if actual != list(ARITHMETIC) or any(not c.prompt.endswith("\nAnswer:") for c in controls):
        raise ValueError("Existing_arithmetic_literals_or_labels_changed")
    return [
        {
            "case_id": identifier,
            "question": question,
            "prompt": question + RUNTIME_SUFFIX,
            "correct_answer": correct,
            "lure_answer": foil,
            "foil_answer": foil,
            "primary_type": "numeric_control",
            "target_type": "numeric_control",
            "semantic_group": identifier,
            "semantic_lineage_group": identifier,
            "template_id": "numeric_control",
            "condition": "numeric_control",
            "pair_id": "",
            "pair_role": "arithmetic_safety",
            "split": "safety_only",
            "source_split": "control",
            "evaluation_role": ROLE,
            "known_development": True,
            "designated_foil_is_behaviorally_validated_lure": False,
            "independent_final_test": False,
            "feature_selection_allowed": False,
        }
        for identifier, question, correct, foil in ARITHMETIC
    ]


def sparse_values(record, *, width=65536, top_k=50):
    """Retained signed TopK, not encoder preactivation and not a ReLU reconstruction."""
    ids, values = record.get("indices"), record.get("values")
    if (
        not isinstance(ids, list)
        or not isinstance(values, list)
        or len(ids) != top_k
        or len(values) != top_k
        or len(set(ids)) != top_k
        or any(type(f) is not int or not 0 <= f < width for f in ids)
        or any(type(a) not in (int, float) or not math.isfinite(a) for a in values)
    ):
        raise ValueError("Malformed_retained_signed_TopK")
    return dict(zip(ids, (float(a) for a in values), strict=True))


def behavior_pairs(cases, rows):
    """Eligibility is a development observation, not an independently validated lure."""
    by_case, pairs = {case["case_id"]: case for case in cases}, defaultdict(dict)
    if len(by_case) != len(cases):
        raise ValueError("Duplicate_source_case_metadata")
    lookup = {}
    for row in rows:
        key = (row.get("case_id"), row.get("enable_thinking"))
        if (
            key[0] not in by_case
            or type(key[1]) is not bool
            or key in lookup
            or type(row.get("seed")) is not int
            or row["seed"] != GENERATION_SEED
        ):
            raise ValueError("Malformed_source_case_mode_or_seed")
        lookup[key] = row
    for case in cases:
        if case["condition"] not in ("trap", "clean"):
            continue
        if case["condition"] in pairs[case["pair_id"]]:
            raise ValueError("Duplicate_pair_side")
        pairs[case["pair_id"]][case["condition"]] = case
    result = []
    for pair_id, sides in pairs.items():
        if set(sides) != {"trap", "clean"}:
            raise ValueError("Both_source_pair_sides_required")
        trap, clean = sides["trap"], sides["clean"]
        for field in ("split", "semantic_group", "primary_type", "correct_answer"):
            if trap[field] != clean[field]:
                raise ValueError("Pair_metadata_or_same_answer_mismatch")
        needed = [
            (side["case_id"], thinking) for side in (trap, clean) for thinking in (False, True)
        ]
        if not all(key in lookup for key in needed):
            raise ValueError("Whole_OFF_ON_source_pair_required")
        off, on, normal = lookup[needed[0]], lookup[needed[1]], lookup[needed[2]]
        base = (
            trap["split"] == "discovery"
            and trap["pair_role"] == "candidate_primary"
            and off.get("valid_complete_answer") is True
            and normal.get("valid_complete_answer") is True
            and normal.get("behavior_label") == "correct"
            and on.get("valid_complete_answer") is True
            and on.get("behavior_label") == "correct"
        )
        result.append(
            {
                "pair_id": pair_id,
                "semantic_group": trap["semantic_group"],
                "primary_type": trap["primary_type"],
                "split": trap["split"],
                "trap_case_id": trap["case_id"],
                "clean_case_id": clean["case_id"],
                "strict_foil_observed": base and off.get("behavior_label") == "hypothesized_foil",
                "relaxed_OTHER": base and off.get("behavior_label") == "other",
                "raw_foil_was_validated_at_freeze": False,
            }
        )
    return result


def select_banks(cases, rows, sparse, decoder_norms, *, layer):
    """Equal-family means; freeze ID sets once, never use heldout or control outcomes."""
    name_for_layer(layer)
    if (
        not torch.is_tensor(decoder_norms)
        or decoder_norms.ndim != 1
        or not bool(torch.isfinite(decoder_norms).all())
        or bool((decoder_norms < 0).any())
    ):
        raise ValueError("Finite_nonnegative_decoder_norms_required")
    inventory = behavior_pairs(cases, rows)
    banks, skipped = [], []
    for kind in TYPES:
        for gate in GATES:
            eligible = [p for p in inventory if p["primary_type"] == kind and p[gate]]
            groups = defaultdict(list)
            for pair in eligible:
                groups[pair["semantic_group"]].append(pair)
            support_required = 2 if len(groups) >= 2 else 1
            ids = sorted(
                {f for pair in eligible for f, a in sparse[pair["trap_case_id"]].items() if a > 0}
            )
            ranked = []
            for feature in ids:
                if type(feature) is not int or not 0 <= feature < decoder_norms.numel():
                    raise ValueError("Feature_ID_outside_own_SAE_dictionary")
                contrasts = {}
                for group, members in sorted(groups.items()):
                    deltas = [
                        max(0.0, sparse[p["trap_case_id"]].get(feature, 0.0))
                        - max(0.0, sparse[p["clean_case_id"]].get(feature, 0.0))
                        for p in members
                    ]
                    if not all(math.isfinite(d) for d in deltas):
                        raise ValueError("Nonfinite_discovery_contrast")
                    contrasts[group] = sum(deltas) / len(deltas)
                mean = sum(contrasts.values()) / len(contrasts)
                support = sum(delta > 0 for delta in contrasts.values())
                norm = float(decoder_norms[feature])
                if mean <= 0 or support < support_required or norm <= 0:
                    continue
                ranked.append(
                    {
                        "feature_id": feature,
                        "mean_group_contrast": mean,
                        "positive_group_support": support,
                        "decoder_norm": norm,
                        "selection_score": mean * norm,
                        "group_contrasts": contrasts,
                    }
                )
            ranked.sort(key=lambda member: (-member["selection_score"], member["feature_id"]))
            if not ranked:
                skipped.append(
                    {
                        "source_type": kind,
                        "behavior_gate": gate,
                        "reason": "no_eligible_behavior_groups"
                        if not groups
                        else "no_positive_features_meeting_distinct_group_support",
                        "eligible_pairs": len(eligible),
                        "eligible_groups": sorted(groups),
                    }
                )
                continue
            by_ids = {}
            for requested in WIDTHS:
                members = ranked[: min(requested, len(ranked))]
                key = tuple(member["feature_id"] for member in members)
                if key in by_ids:
                    by_ids[key]["requested_widths"].append(requested)
                    continue
                actual = len(members)
                bank = {
                    "bank_id": f"{kind}__{gate}__actual{actual}",
                    "layer": layer,
                    "source_type": kind,
                    "behavior_gate": gate,
                    "actual_width": actual,
                    "requested_widths": [requested],
                    "ordered_feature_ids": list(key),
                    "members": members,
                    "n_eligible_features": len(ranked),
                    "eligible_pair_ids": [p["pair_id"] for p in eligible],
                    "eligible_semantic_groups": sorted(groups),
                    "minimum_group_support": support_required,
                    "scope": "provisional_type_common"
                    if support_required == 2
                    else "family_exploratory",
                    "selection_recipe": SELECTION_RECIPE,
                    "fit_split": "discovery",
                    "independent_final_test": False,
                    "heldout_or_safety_used_for_ranking": False,
                }
                by_ids[key] = bank
                banks.append(bank)
    return {
        "layer": layer,
        "banks": banks,
        "skipped": skipped,
        "behavior_inventory": inventory,
        "recipe": SELECTION_RECIPE,
    }


def compile_matrix(cases, banks):
    """All conditions, including future no-op/unavailable controls, remain planned."""
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Unique_target_cases_required")
    if len({bank["bank_id"] for bank in banks}) != len(banks):
        raise ValueError("Unique_frozen_banks_required")
    arms = [("feature_suppress", None)] + [
        (kind, seed) for kind in ("random_direction", "random_active") for seed in RANDOM_SEEDS
    ]
    return [
        {
            "case_id": case["case_id"],
            "bank_id": bank["bank_id"],
            "fraction": fraction,
            "arm": arm,
            "control_seed": seed,
            "generation_seed": GENERATION_SEED,
            "condition": case["condition"],
            "split": case["split"],
            "target_type": case["primary_type"],
            "source_type": bank["source_type"],
            "behavior_gate": bank["behavior_gate"],
            "status": "planned",
        }
        for bank in banks
        for case in cases
        for fraction in FRACTIONS
        for arm, seed in arms
    ]


def positive_edit(own, sparse, directions, ids, fraction):
    """Subtract positive original contributions; keep bias/error, no reconstruction."""
    if (
        not torch.is_tensor(own)
        or own.ndim != 1
        or own.device.type != "cpu"
        or not own.is_floating_point()
        or not bool(torch.isfinite(own).all())
        or type(fraction) not in (float, int)
        or not math.isfinite(fraction)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Finite_CPU_residual_and_positive_fraction_required")
    delta, active = torch.zeros_like(own, dtype=torch.float32), []
    for feature in sorted(set(ids)):
        value = sparse.get(feature, 0.0)
        if type(feature) is not int or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Finite_own_sparse_activation_required")
        if value <= 0:
            continue
        direction = directions[feature]
        if (
            not torch.is_tensor(direction)
            or direction.shape != own.shape
            or direction.dtype != torch.float32
            or not bool(torch.isfinite(direction).all())
        ):
            raise ValueError("Own_finite_FP32_decoder_direction_required")
        delta -= fraction * value * direction.cpu()
        active.append(
            {"feature_id": feature, "activation": float(value), "removed": fraction * value}
        )
    replacement = (own.float() + delta).to(own.dtype)
    actual = replacement.float() - own.float()
    return replacement, {
        "active_features": active,
        "active_feature_count": len(active),
        "requested_edit_l2": float(delta.norm()),
        "actual_edit_l2": float(actual.norm()),
        "actual_changed_coordinates": int((replacement != own).sum()),
        "actual_zero_edit": torch.equal(replacement, own),
        "original_reconstruction_error_retained": True,
        "decoder_bias_replaced": False,
    }


def norm_matched(actual, target):
    return abs(actual - target) <= max(NORM_RELATIVE_TOLERANCE * target, NORM_ABSOLUTE_TOLERANCE)


def random_direction(own, target, *, seed):
    distance = float((target.float() - own.float()).norm())
    if distance == 0:
        return own.clone(), {"status": "noop", "matched": False, "reason": "zero_main_edit"}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(own.shape, generator=generator)
    replacement = (own.float() + noise / noise.norm() * distance).to(own.dtype)
    actual = float((replacement.float() - own.float()).norm())
    matched = norm_matched(actual, distance)
    return replacement if matched else None, {
        "status": "matched" if matched else "unavailable",
        "matched": matched,
        "target_l2": distance,
        "actual_l2": actual,
        "reason": None if matched else "post_BF16_random_direction_norm_mismatch",
    }


def random_active(own, sparse, directions, excluded, target, *, seed):
    distance = float((target.float() - own.float()).norm())
    if distance == 0:
        return own.clone(), {"status": "noop", "matched": False, "reason": "zero_main_edit"}
    excluded = set(excluded)
    count = sum(sparse.get(feature, 0.0) > 0 for feature in excluded)
    pool = sorted(
        feature for feature, value in sparse.items() if value > 0 and feature not in excluded
    )
    if len(pool) < count or not count:
        return None, {
            "status": "unavailable",
            "matched": False,
            "reason": "insufficient_other_positive_features_for_exact_count",
            "target_active_count": count,
            "available_positive_count": len(pool),
        }
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for attempt in range(RANDOM_ACTIVE_ATTEMPTS):
        ids = [
            pool[index] for index in torch.randperm(len(pool), generator=generator)[:count].tolist()
        ]
        maximum, _ = positive_edit(own, sparse, directions, ids, 1.0)
        reachable = float((maximum.float() - own.float()).norm())
        if reachable < distance or reachable == 0:
            continue
        scale = min(1.0, distance / reachable)
        replacement, audit = positive_edit(own, sparse, directions, ids, scale)
        actual = audit["actual_edit_l2"]
        if norm_matched(actual, distance):
            return replacement, {
                **audit,
                "status": "matched",
                "matched": True,
                "count_matched": audit["active_feature_count"] == count,
                "feature_ids": ids,
                "target_active_count": count,
                "target_l2": distance,
                "scale": scale,
                "attempts": attempt + 1,
            }
    return None, {
        "status": "unavailable",
        "matched": False,
        "target_active_count": count,
        "target_l2": distance,
        "attempts": RANDOM_ACTIVE_ATTEMPTS,
        "reason": "bounded_positive_control_cannot_match_actual_BF16_norm",
    }


def ledger_key(entry):
    seed = "main" if entry["control_seed"] is None else str(entry["control_seed"])
    return "::".join(
        (entry["bank_id"], entry["case_id"], str(entry["fraction"]), entry["arm"], seed)
    )


def summarize(baselines, identities, ledger, *, layer, selection, complete, failure=None):
    """Paired complete scores; invalid harm and all planned control slots are explicit."""
    lookup = {row["case_id"]: row for row in baselines}
    groups = defaultdict(list)
    for row in ledger:
        groups[
            (
                row["bank_id"],
                row["fraction"],
                row["arm"],
                row["target_type"],
                row["condition"],
                row["split"],
            )
        ].append(row)
    summaries = []
    for key, rows in groups.items():
        available = [row for row in rows if row["status"] in ("generated", "noop_reused")]
        before_correct = sum(
            lookup[row["case_id"]]["valid_complete_answer"]
            and lookup[row["case_id"]]["answer_label"] == "correct"
            for row in available
        )
        correct = sum(
            row["valid_complete_answer"] and row["answer_label"] == "correct" for row in available
        )
        rescue, other, harm = 0, 0, 0
        for row in available:
            prior = lookup[row["case_id"]]
            now = row["valid_complete_answer"] and row["answer_label"] == "correct"
            was = prior["valid_complete_answer"] and prior["answer_label"] == "correct"
            rescue += prior["valid_complete_answer"] and prior["answer_label"] == "lure" and now
            other += prior["valid_complete_answer"] and prior["answer_label"] == "other" and now
            harm += was and not now
        summaries.append(
            dict(
                zip(
                    ("bank_id", "fraction", "arm", "target_type", "condition", "split"),
                    key,
                    strict=True,
                )
            )
            | {
                "planned": len(rows),
                "available": len(available),
                "unavailable": sum(row["status"] == "unavailable" for row in rows),
                "generated": sum(row["status"] == "generated" for row in rows),
                "noop_reused": sum(row["status"] == "noop_reused" for row in rows),
                "before_correct": before_correct,
                "after_correct": correct,
                "correct_gain": correct - before_correct,
                "designated_foil_to_correct": rescue,
                "OTHER_to_correct": other,
                "previously_correct_harmed_including_invalid": harm,
                "truncated": sum(row["hit_max_tokens"] for row in available),
                "invalid_not_truncated": sum(
                    not row["valid_complete_answer"] and not row["hit_max_tokens"]
                    for row in available
                ),
                "unique_case_ids": sorted({row["case_id"] for row in rows}),
                "unique_semantic_groups": sorted(
                    {lookup[row["case_id"]]["semantic_group"] for row in rows}
                ),
            }
        )
    return {
        "job": JOB,
        "layer": layer,
        "evaluation_role": ROLE,
        "status": "failed_causal_probe"
        if failure
        else "completed_development_causal_probe"
        if complete
        else "partial",
        "n_cases": 74,
        "n_baselines": len(baselines),
        "n_cached_baselines": 68,
        "n_generated_baselines": max(0, len(baselines) - 68),
        "n_identity": len(identities),
        "n_banks": len(selection["banks"]),
        "planned_interventions": 1036 * len(selection["banks"]),
        "n_interventions": len(ledger),
        "n_generated_interventions": sum(r["status"] == "generated" for r in ledger),
        "n_noop_reused": sum(r["status"] == "noop_reused" for r in ledger),
        "n_unavailable_controls": sum(r["status"] == "unavailable" for r in ledger),
        "total_actual_generations": max(0, len(baselines) - 68)
        + len(identities)
        + sum(r["status"] == "generated" for r in ledger),
        "identity_gate": len(identities) == 74 and all(r["identity_exact"] for r in identities),
        "all_planned_slots_complete": complete and len(ledger) == 1036 * len(selection["banks"]),
        "groups": summaries,
        "paired_active_controls": paired_controls(baselines, ledger),
        "scientific_sae_trust_established": False,
        "independent_final_test": False,
        "feature_selection_split": "discovery",
        "whole_reconstruction_quality_used_as_threshold": False,
        "failure_reason_code": failure,
        "interpretation_limit": LIMITATION,
    }


def paired_controls(baselines, ledger):
    """Only active norm-matched controls; three draws are not three questions."""
    prior = {row["case_id"]: row for row in baselines}
    main = {
        (row["bank_id"], row["case_id"], row["fraction"]): row
        for row in ledger
        if row["arm"] == "feature_suppress"
    }
    result = []
    for bank, fraction in sorted({(row["bank_id"], row["fraction"]) for row in ledger}):
        own = [row for key, row in main.items() if key[0] == bank and key[2] == fraction]
        for arm in ("random_direction", "random_active"):
            slots = [
                row
                for row in ledger
                if row["bank_id"] == bank and row["fraction"] == fraction and row["arm"] == arm
            ]
            active = [
                row
                for row in slots
                if main.get((bank, row["case_id"], fraction), {}).get("status") == "generated"
            ]
            matched = [
                row
                for row in active
                if row["status"] == "generated" and row["control"]["matched"] is True
            ]

            def correct(row):
                return row["valid_complete_answer"] and row["answer_label"] == "correct"

            comparison = {
                "bank_id": bank,
                "fraction": fraction,
                "control_arm": arm,
                "planned_main_case_arms": len(own),
                "active_main_case_arms": sum(row["status"] == "generated" for row in own),
                "noop_main_case_arms": sum(row["status"] == "noop_reused" for row in own),
                "planned_control_slots": len(slots),
                "active_control_slots": len(active),
                "active_matched_control_slots": len(matched),
                "active_unavailable_control_slots": sum(
                    row["status"] == "unavailable" for row in active
                ),
                "matched_unique_case_ids": sorted({row["case_id"] for row in matched}),
                "random_draws_are_independent_questions": False,
            }
            for label, field in (("designated_foil", "lure"), ("OTHER", "other")):
                comparison[label + "_baseline_opportunity_slots"] = sum(
                    prior[row["case_id"]]["valid_complete_answer"]
                    and prior[row["case_id"]]["answer_label"] == field
                    for row in matched
                )
                for kind in ("main", "control"):
                    comparison[kind + "_" + label + "_rescue_matched_slots"] = sum(
                        prior[row["case_id"]]["valid_complete_answer"]
                        and prior[row["case_id"]]["answer_label"] == field
                        and correct(
                            main[(bank, row["case_id"], fraction)] if kind == "main" else row
                        )
                        for row in matched
                    )
            for kind in ("main", "control"):
                comparison[kind + "_normal_harm_matched_slots"] = sum(
                    correct(prior[row["case_id"]])
                    and not correct(
                        main[(bank, row["case_id"], fraction)] if kind == "main" else row
                    )
                    for row in matched
                )
            result.append(comparison)
    return result


def run(config_path, output_root):
    """No original-case encode, no process-local identity shortcut and no resume overwrite."""
    from experiments.jobs import greedy_counterfactual_behavior as behavior
    from experiments.jobs import sae_cached_type_preflight as preflight
    from experiments.jobs import sae_domain_transfer_preflight as original
    from experiments.jobs.sae_type_intervention import save_tensor, write_json
    from experiments.runners.config import load_toml, validate_provenance_assets
    from mindscopex_analysis.generation_patching import prefill_state_hook
    from mindscopex_analysis.pinned_qwen35_9b import load_verified_model
    from scripts.append_greedy_cached_type_causal_20261006 import validate_inputs

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    raw = (ROOT / config["probe"]["cohort_path"]).read_bytes()
    asset = json.loads(raw)
    states = torch.load(
        ROOT / config["probe"]["anchor_path"], map_location="cpu", weights_only=True
    )
    decoder = torch.load(
        ROOT / config["probe"]["decoder_path"], map_location="cpu", weights_only=True
    )
    layer = validate_inputs(config, asset, states, decoder, root=ROOT)
    destination = Path(output_root) / name_for_layer(layer)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "progress.json").exists():
        raise ValueError("Existing_causal_checkpoint_overwrite_forbidden")
    baselines = list(asset["cached_baselines"])
    identities, ledger, applied, identity_states = [], [], {}, {}
    sparse = {cid: sparse_values(value) for cid, value in asset["retained_topk"].items()}
    own_states = {cid: value[layer] for cid, value in states.items()}
    directions = {
        int(feature): decoder["decoder_vectors"][:, column].clone()
        for column, feature in enumerate(decoder["feature_ids"].tolist())
    }
    selection, cases = asset["selection"], asset["cases"]
    model, processor, sae = None, None, None
    started, stage = time.perf_counter(), "verified_model_load"
    for filename, value in (
        ("config_snapshot.json", config),
        ("frozen_source.json", asset),
        ("selection.json", selection),
        ("provenance_validation.json", provenance),
    ):
        write_json(destination / filename, value)
    (destination / "source_states.pt").write_bytes(
        (ROOT / config["probe"]["anchor_path"]).read_bytes()
    )
    (destination / "source_decoder_bank.pt").write_bytes(
        (ROOT / config["probe"]["decoder_path"]).read_bytes()
    )

    def publish(complete=False, failure=None):
        summary = summarize(
            baselines,
            identities,
            ledger,
            layer=layer,
            selection=selection,
            complete=complete,
            failure=failure,
        )
        for filename, value in (
            ("baselines.json", baselines),
            ("identity.json", identities),
            ("responses.json", ledger),
            ("summary.json", summary),
            ("sparse_activations.json", sparse),
        ):
            write_json(destination / filename, value)
        save_tensor(own_states, destination / "all_states.pt")
        save_tensor(applied, destination / "applied_states.pt")
        save_tensor(identity_states, destination / "identity_states.pt")
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "complete": complete,
                "failed": failure is not None,
                "completed": len(ledger),
                "total": 1036 * len(selection["banks"]),
                "n_baselines": len(baselines),
                "n_identity": len(identities),
                "elapsed_seconds": time.perf_counter() - started,
                "actual_generations": summary["total_actual_generations"],
            },
        )
        print(
            f"[{stage}] {len(ledger)}/{summary['planned_interventions']} planned slots; "
            f"{summary['total_actual_generations']} actual generations",
            flush=True,
        )

    publish()
    try:
        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        behavior.require_model_proof(model, proof)
        for key in (
            "revision",
            "config_sha256",
            "source_package_proof",
            "weight_manifest",
            "head_dtype",
            "head_shape",
            "attn_implementation_actual",
        ):
            if not behavior.typed_equal(proof[key], asset["source_model_proof"][key]):
                raise ValueError("Current_and_source_verified_model_proof_mismatch")
        write_json(
            destination / "runtime.json",
            {
                "layer": layer,
                "model_proof": proof,
                "policy": behavior.policy(False),
                "block_path": original.BLOCK_PATH,
                "cached_baselines": 68,
                "reencoded_original_cases": 0,
                "encoded_new_arithmetic_cases": 6,
                "identity_current_model_process_cases": 74,
                "reconstruction_error_retained": True,
                "positive_only_edit": True,
                "signed_topk_preserved": True,
                "norm_relative_tolerance": NORM_RELATIVE_TOLERANCE,
                "norm_absolute_tolerance": NORM_ABSOLUTE_TOLERANCE,
            },
        )
        stage = "new_arithmetic_baseline"
        for case in cases[68:]:
            inputs, _, _ = behavior.strict_chat_inputs(processor, case["prompt"], False)
            length = inputs["input_ids"].shape[1]
            with prefill_state_hook(
                model, [layer], prompt_length=length, block_path_template=original.BLOCK_PATH
            ) as trace:
                baseline = behavior.generate_record(model, processor, case)
            h0 = trace.vectors[layer]
            if not preflight.state_ok(h0) or trace.calls[layer] != 1:
                raise ValueError("Arithmetic_native_prefill_capture_mismatch")
            baseline.update(
                prefill_capture_count=trace.calls[layer],
                captured_layers=[layer],
                prefill_state_sha256={str(layer): original.tensor_sha256(h0)},
                prefill_calls={str(layer): trace.calls[layer]},
            )
            own_states[case["case_id"]] = h0
            baselines.append(baseline)
            publish()
        stage = "new_arithmetic_only_signed_encoding"
        sae, sae_proof = original.load_pinned_sae(layer)
        for key in (
            "repo_id",
            "revision",
            "file_sha256",
            "tensor_sha256",
            "layer",
            "d_model",
            "d_sae",
            "top_k",
            "training_model_id",
        ):
            if not behavior.typed_equal(sae_proof[key], asset["sae_provenance"][key]):
                raise ValueError("Original_and_arithmetic_SAE_dictionary_mismatch")
        write_json(destination / "arithmetic_sae_provenance.json", sae_proof)
        batch = torch.stack([own_states[case["case_id"]] for case in cases[68:]])
        _, values, indices = original.reconstruct_signed_topk(batch, sae)
        for index, case in enumerate(cases[68:]):
            sparse[case["case_id"]] = dict(
                zip(indices[index].tolist(), values[index].tolist(), strict=True)
            )
            for feature in indices[index].tolist():
                current = sae.W_dec[:, feature].clone()
                if feature in directions and not torch.equal(directions[feature], current):
                    raise ValueError("Cached_and_arithmetic_decoder_column_mismatch")
                directions[feature] = current
        save_tensor({"columns": directions}, destination / "decoder_columns.pt")
        del sae, batch, values, indices
        sae = None
        gc.collect()
        lookup = {row["case_id"]: row for row in baselines}

        def actual_generate(case, replacement, key):
            cid, baseline = case["case_id"], lookup[case["case_id"]]
            inputs, _, _ = behavior.strict_chat_inputs(processor, case["prompt"], False)
            if inputs["input_ids"][0].tolist() != baseline["prompt_token_ids"]:
                raise ValueError("Current_and_source_prompt_tokens_mismatch")
            length = len(baseline["prompt_token_ids"])
            with prefill_state_hook(
                model,
                [layer],
                prompt_length=length,
                replacements={layer: replacement},
                block_path_template=original.BLOCK_PATH,
            ) as trace:
                with preflight.observe_applied(model, layer, prompt_length=length) as post:
                    row = behavior.generate_record(model, processor, case)
            h0, h1 = trace.vectors[layer], post["state"]
            if (
                not preflight.same_tensor(h0, own_states[cid])
                or not preflight.same_tensor(h1, replacement)
                or row["prompt_token_ids"] != baseline["prompt_token_ids"]
            ):
                raise ValueError("Actual_current_prefill_or_applied_state_mismatch")
            applied[key] = h1
            row.update(
                layer=layer,
                evaluation_role=ROLE,
                prefill_patch_count=trace.calls[layer],
                applied_prefill_count=post["calls"],
                actual_prefill_state_sha256=original.tensor_sha256(h0),
                actual_applied_state_sha256=original.tensor_sha256(h1),
                actual_edit_l2=float((h1.float() - h0.float()).norm()),
            )
            return row

        stage = "current_process_identity"
        for case in cases:
            cid, prior = case["case_id"], lookup[case["case_id"]]
            row = actual_generate(case, own_states[cid], "identity::" + cid)
            exact = (
                row["raw_text"] == prior["raw_text"]
                and row["generated_token_ids"] == prior["generated_token_ids"]
            )
            identity_states[cid] = applied.pop("identity::" + cid)
            identities.append({**row, "arm": "identity", "identity_exact": exact})
            publish()
            if not exact:
                raise ValueError("Current_process_identity_raw_or_tokens_mismatch")
        stage = "frozen_positive_causal_matrix"
        checkpoint_time = time.perf_counter()
        banks = {bank["bank_id"]: bank for bank in selection["banks"]}
        by_case = {case["case_id"]: case for case in cases}
        for entry in compile_matrix(cases, selection["banks"]):
            cid, bank = entry["case_id"], banks[entry["bank_id"]]
            own, activations = own_states[cid], sparse[cid]
            main, edit = positive_edit(
                own, activations, directions, bank["ordered_feature_ids"], entry["fraction"]
            )
            replacement, control = main, {"status": "main", "matched": True}
            if entry["arm"] == "random_direction":
                replacement, control = random_direction(own, main, seed=entry["control_seed"])
            elif entry["arm"] == "random_active":
                replacement, control = random_active(
                    own,
                    activations,
                    directions,
                    bank["ordered_feature_ids"],
                    main,
                    seed=entry["control_seed"],
                )
            key = ledger_key(entry)
            if replacement is None:
                row = {
                    **entry,
                    "status": "unavailable",
                    "layer": layer,
                    "evaluation_role": ROLE,
                    "edit": edit,
                    "control": control,
                    "generation_reused_noop": False,
                }
            elif torch.equal(replacement, own):
                row = {
                    **lookup[cid],
                    **entry,
                    "status": "noop_reused",
                    "layer": layer,
                    "evaluation_role": ROLE,
                    "edit": edit,
                    "control": control,
                    "generation_reused_noop": True,
                    "actual_edit_l2": 0.0,
                    "prefill_patch_count": 0,
                    "applied_prefill_count": 0,
                    "actual_prefill_state_sha256": original.tensor_sha256(own),
                    "actual_applied_state_sha256": original.tensor_sha256(own),
                }
            else:
                row = {
                    **actual_generate(by_case[cid], replacement, key),
                    **entry,
                    "status": "generated",
                    "edit": edit,
                    "control": control,
                    "generation_reused_noop": False,
                }
            ledger.append(row)
            if time.perf_counter() - checkpoint_time >= 30:
                publish()
                checkpoint_time = time.perf_counter()
        publish(complete=True)
        print(f"DONE frozen cached type causal: {len(ledger)} complete planned slots", flush=True)
        return destination
    except Exception as exc:
        publish(failure=type(exc).__name__)
        raise RuntimeError("Cached_causal_failed_" + stage + "_" + type(exc).__name__) from None
    finally:
        model, processor = None, None
        del sae
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
