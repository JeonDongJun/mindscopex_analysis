"""Discover lure-associated SAE sets by semantic group, then test type transfer.

Selection uses only presplit discovery pairs. Interventions subtract the current
recipient's positive SAE coefficients, at the final prompt token once. Opt-in
amplification adds those coefficients using a previously frozen, validated bank.
Repeated seeds are repeated responses, never independent questions. Arithmetic
and clean cases expose answer bias and general damage.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    numeric_output_text,
    numeric_response_row,
    strict_numeric_output,
)
from experiments.runners.config import (  # noqa: E402
    load_toml,
    run_name,
    table,
    validate_provenance_assets,
)
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
    qwen_recommended_sampling_kwargs,
)
from mindscopex_analysis.generation_patching import (  # noqa: E402
    norm_matched_random_state,
    prefill_state_hook,
)
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)
from mindscopex_analysis.qwen_scope import encode_qwen_scope_topk, load_qwen_scope_sae  # noqa: E402


def write_json(path, value):
    """Publish complete checkpoint files; BUSY collection never sees a rewrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_tensor(value, path):
    """Avoid exposing partially rewritten tensor checkpoints to collectors."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def intervention_response_row(response):
    """Preserve raw labels, while never counting truncated/invalid output correct."""
    row = numeric_response_row(response)
    row["strict_answer_label"] = row["answer_label"]
    row["numeric_scoring_text"] = numeric_output_text(response.raw_text)
    row["valid_complete_answer"] = not row["hit_max_tokens"] and strict_numeric_output(
        response.raw_text
    )
    if row["hit_max_tokens"]:
        row["answer_label"] = row["evaluation_label"] = "truncated"
    elif not strict_numeric_output(response.raw_text):
        row["answer_label"] = row["evaluation_label"] = "invalid"
    return row


def generation_execution_policy(generation):
    """Resolve sampled legacy defaults or an explicitly requested greedy run.

    Temperature zero is a declaration only with do_sample=false; passing it to
    a sampling generator is invalid. Greedy ignores sampling parameters and
    uses one generation seed, while separate random-control seeds remain free.
    """
    do_sample = generation.get("do_sample", True)
    num_beams = generation.get("num_beams", 1)
    if type(do_sample) is not bool:
        raise ValueError("generation.do_sample must be a boolean")
    if type(num_beams) is not int or num_beams != 1:
        raise ValueError("This SAE job requires generation.num_beams=1")
    seeds = [int(seed) for seed in generation["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Unique nonempty generation seeds required")
    if not do_sample and len(seeds) != 1:
        raise ValueError("Greedy generation requires exactly one seed; repeats are redundant")
    declared_temperature = generation.get("temperature")
    if declared_temperature is not None:
        if (
            isinstance(declared_temperature, bool)
            or not isinstance(declared_temperature, (int, float))
            or not math.isfinite(declared_temperature)
            or declared_temperature < 0
        ):
            raise ValueError("generation.temperature must be a finite nonnegative number")
        if do_sample and declared_temperature == 0:
            raise ValueError("temperature=0 requires explicit generation.do_sample=false")
    sampling = qwen_recommended_sampling_kwargs(False) if do_sample else {}
    call_overrides = {"num_beams": 1}
    if do_sample and declared_temperature is not None:
        sampling["temperature"] = float(declared_temperature)
        call_overrides["temperature"] = float(declared_temperature)
    return {
        "mode": "sampled" if do_sample else "greedy",
        "do_sample": do_sample,
        "num_beams": 1,
        "temperature": sampling.get("temperature"),
        "declared_temperature": declared_temperature,
        "top_p": sampling.get("top_p"),
        "top_k": sampling.get("top_k"),
        "min_p": None,
        "sampling_parameters_applied": do_sample,
        "generation_seeds": seeds,
        "generation_kwargs": call_overrides,
    }


def load_cohort(*, seed=20261004, include_role_extension=False):
    """Import lazily so numerical helpers remain usable without cohort resources."""
    from mindscopex_analysis.feature_type_cohort import build_cohort

    cohort = build_cohort(seed=seed)
    if include_role_extension:
        from mindscopex_analysis.role_type_extension import augment_cohort

        cohort = augment_cohort(cohort, seed=seed)
    return cohort


def discovery_gate_status(config, cohort):
    """Respect explicit discovery prohibitions without changing legacy defaults."""
    reasons = []
    for scope, values in (("config.diagnostic", config.get("diagnostic")),
                          ("config.probe", config.get("probe")), ("cohort", cohort)):
        if not isinstance(values, dict):
            continue
        for flag in ("feature_selection_allowed", "automatic_sae_discovery_gate_allowed"):
            if values.get(flag) is False:
                reasons.append(f"{scope}.{flag}=false")
    return {"discovery_gate_disabled": bool(reasons), "disable_reasons": reasons,
            "explicit_boolean_false_only": True}


def require_feature_discovery_allowed(config, cohort):
    """Fail before loading a model; frozen evaluation and behavior-only are safe."""
    gate = discovery_gate_status(config, cohort)
    if table(config, "sae").get("feature_bank_path"):
        mode = "frozen_confirmation"
    elif table(config, "probe").get("baseline_only") is True:
        mode = "baseline_only"
    else:
        mode = "discovery"
    gate["selection_mode"] = mode
    gate["new_feature_discovery_requested"] = mode == "discovery"
    if gate["discovery_gate_disabled"] and mode == "discovery":
        raise ValueError(
            "SAE feature discovery is forbidden by " + "; ".join(gate["disable_reasons"])
            + ". Use a validated frozen feature_bank_path for evaluation, not a new selection."
        )
    return gate


def cohort_cases(cohort):
    """Require numeric same-answer pairs and disjoint complete semantic groups."""
    from decimal import Decimal

    cases, metadata, splits = [], {}, defaultdict(set)
    for pair in cohort["pairs"]:
        split = pair["split"]
        if split not in {"discovery", "heldout"}:
            raise ValueError(f"Unknown semantic split: {split}")
        group = pair["semantic_group"]
        splits[group].add(split)
        trap, clean = pair["trap"], pair["clean"]
        if Decimal(trap["correct_answer"]) != Decimal(clean["correct_answer"]):
            raise ValueError(f"Not a same-answer pair: {pair['pair_id']}")
        for condition in ("trap", "clean"):
            row = pair[condition]
            if Decimal(row["correct_answer"]) == Decimal(row["lure_answer"]):
                raise ValueError(f"Correct answer equals lure: {row['case_id']}")
            if row["case_id"] in metadata:
                raise ValueError(f"Duplicate case ID: {row['case_id']}")
            cases.append(
                LureCase(
                    case_id=row["case_id"],
                    family=pair["primary_type"],
                    prompt=row["prompt"],
                    correct_answer=row["correct_answer"],
                    lure_answer=row["lure_answer"],
                    pair_id=pair["pair_id"],
                    condition=condition,
                )
            )
            metadata[row["case_id"]] = {
                "pair_id": pair["pair_id"],
                "target_type": pair["primary_type"],
                "semantic_group": group,
                "split": split,
                "condition": condition,
                "dataset": pair["dataset"],
                "known_development": bool(pair.get("known_development", False)),
            }
            for field in (
                "source_split",
                "development_split",
                "lineage_id",
                "domain",
                "primary_trap_structure",
                "secondary_types",
                "taxonomy_tags",
                "source_kind",
                "source_screening_status",
            ):
                if field in pair or field in row:
                    metadata[row["case_id"]][field] = copy.deepcopy(pair.get(field, row.get(field)))
    if any(len(values) != 1 for values in splits.values()):
        raise ValueError("Semantic group occurs in discovery and heldout")
    return cases, metadata


def select_case_inputs(cohort, cases, metadata, selection):
    """Select prespecified chunks, retaining both members of every selected pair.

    This allowlist is an operational chunk boundary, never a filter based on
    this run's correctness. Frozen banks can be tested on a subset of existing
    development variants; independent final evaluation needs its own cohort.
    """
    ids = selection.get("case_ids") if isinstance(selection, dict) else None
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(value, str) or not value for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Case selection requires nonempty unique string case_ids")
    selected = set(ids)
    unknown = selected - set(metadata)
    if unknown:
        raise ValueError(f"Unknown selected case IDs: {sorted(unknown)}")
    pairs = []
    for pair in cohort["pairs"]:
        members = {pair[condition]["case_id"] for condition in ("trap", "clean")}
        if selected & members:
            if not members <= selected:
                raise ValueError(f"SAE chunks must retain both trap/clean: {pair['pair_id']}")
            pairs.append(pair)
    chosen = copy.deepcopy(cohort)
    chosen["pairs"] = pairs
    return (
        chosen,
        [case for case in cases if case.case_id in selected],
        {key: value for key, value in metadata.items() if key in selected},
    )


def additional_case_inputs(payload, *, existing_ids):
    """Read explicit numeric nonpair controls without using them for selection."""
    from decimal import Decimal, InvalidOperation

    rows = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Additional cases require a nonempty cases list")
    cases, metadata, ids = [], {}, set(existing_ids)
    for row in rows:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError("Additional case IDs must be nonempty and unique")
        try:
            correct, lure = (Decimal(str(row[key])) for key in ("correct_answer", "lure_answer"))
        except (KeyError, InvalidOperation) as exc:
            raise ValueError("Additional case requires numeric correct/lure labels") from exc
        if not correct.is_finite() or not lure.is_finite() or correct == lure:
            raise ValueError("Additional case labels must be finite and distinct")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Additional case requires prompt")
        target_type = str(row.get("primary_type", row.get("target_type", "diagnostic")))
        condition = str(row.get("condition", "counterfactual"))
        cases.append(
            LureCase(
                case_id=case_id,
                family=target_type,
                prompt=prompt,
                correct_answer=str(correct),
                lure_answer=str(lure),
                condition=condition,
            )
        )
        metadata[case_id] = {
            "pair_id": "",
            "target_type": target_type,
            "semantic_group": str(row.get("semantic_group", case_id)),
            "split": "control",
            "condition": condition,
            "dataset": str(row.get("dataset", "additional_development_diagnostic")),
            "known_development": bool(row.get("known_development", True)),
        }
        ids.add(case_id)
    return cases, metadata


def behavior_inventory(pairs, baselines, *, min_trap_lure=1, min_clean_correct=1):
    """A relaxed prespecified gate; retain failed pairs in the inventory."""
    by_case = defaultdict(list)
    for row in baselines:
        by_case[row["case_id"]].append(row)
    inventory = []
    for pair in pairs:
        trap_rows = by_case[pair["trap"]["case_id"]]
        clean_rows = by_case[pair["clean"]["case_id"]]
        trap_lure = sum(r["answer_label"] == "lure" for r in trap_rows)
        clean_correct = sum(r["answer_label"] == "correct" for r in clean_rows)
        inventory.append(
            {
                "pair_id": pair["pair_id"],
                "primary_type": pair["primary_type"],
                "semantic_group": pair["semantic_group"],
                "split": pair["split"],
                "trap_n": len(trap_rows),
                "trap_correct": sum(r["answer_label"] == "correct" for r in trap_rows),
                "trap_lure": trap_lure,
                "clean_n": len(clean_rows),
                "clean_correct": clean_correct,
                "behavior_eligible": trap_lure >= min_trap_lure
                and clean_correct >= min_clean_correct,
            }
        )
    return inventory


def discover_type_features(
    pairs,
    sparse,
    decoder,
    inventory,
    *,
    top_n=10,
    min_group_support=2,
    require_behavior=True,
):
    """Rank equal-weight semantic-group contrasts using discovery only.

    Positive support counts distinct groups with positive mean contrast, rather
    than paraphrases or repeated responses. Heldout states never enter ranking.
    """
    if top_n < 1 or min_group_support < 1:
        raise ValueError("Positive top_n and min_group_support required")
    eligible = {row["pair_id"] for row in inventory if row["behavior_eligible"]}
    by_type = {p["primary_type"]: defaultdict(list) for p in pairs}
    for pair in pairs:
        if pair["split"] != "discovery":
            continue
        if require_behavior and pair["pair_id"] not in eligible:
            continue
        by_type[pair["primary_type"]][pair["semantic_group"]].append(pair)
    selections = {}
    for primary_type, groups in sorted(by_type.items()):
        ids = set()
        for members in groups.values():
            for pair in members:
                ids.update(sparse[pair["trap"]["case_id"]])
        ranked = []
        for feature in sorted(ids):
            deltas = []
            for members in groups.values():
                pair_deltas = [
                    max(0.0, sparse[p["trap"]["case_id"]].get(feature, 0.0))
                    - max(0.0, sparse[p["clean"]["case_id"]].get(feature, 0.0))
                    for p in members
                ]
                deltas.append(sum(pair_deltas) / len(pair_deltas))
            support = sum(delta > 0 for delta in deltas)
            mean = sum(deltas) / len(deltas) if deltas else 0.0
            if support < min_group_support or mean <= 0:
                continue
            norm = float(decoder[:, feature].float().norm())
            ranked.append(
                {
                    "feature_id": feature,
                    "mean_group_contrast": mean,
                    "positive_group_support": support,
                    "n_discovery_groups": len(groups),
                    "decoder_norm": norm,
                    "selection_score": mean * norm,
                }
            )
        ranked.sort(key=lambda row: (-row["selection_score"], row["feature_id"]))
        selections[primary_type] = {
            "source_type": primary_type,
            "n_discovery_groups": len(groups),
            "n_discovery_pairs": sum(len(group) for group in groups.values()),
            "discovery_groups": sorted(groups),
            "require_behavior": require_behavior,
            "min_group_support": min_group_support,
            "top_n": top_n,
            "n_eligible_features": len(ranked),
            "members": ranked[:top_n],
        }
    return selections


def sae_operation(sae_config):
    """Resolve the legacy suppression default or explicit frozen-bank amplification."""
    operation = sae_config.get("operation", "suppress")
    if operation not in ("suppress", "amplify"):
        raise ValueError("sae.operation must be suppress or amplify")
    if operation == "amplify":
        if not sae_config.get("feature_bank_path"):
            raise ValueError("Amplification requires a validated frozen feature_bank_path")
        if sae_config.get("frozen_feature_ids") or sae_config.get("frozen_feature_path"):
            raise ValueError("All amplification candidates must belong to the validated bank")
    return operation


def adaptive_feature_edit(own, sparse, directions, feature_ids, fraction, *, operation="suppress"):
    """Edit only current positive coefficients; never reconstruct or inject inactive IDs.

    Adding/subtracting decoder contributions leaves the original SAE error in
    place. Re-encoding the edited state need not recover the nominal coefficient
    multiplier because of SAE sparsity and nonlinear downstream computation.
    """
    if operation not in ("suppress", "amplify"):
        raise ValueError("SAE edit operation must be suppress or amplify")
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Suppression fraction must be between zero and one")
    sign = -1 if operation == "suppress" else 1
    amount_field = "removed" if operation == "suppress" else "added"
    delta = torch.zeros_like(own, dtype=torch.float32, device="cpu")
    active = []
    for feature in sorted(set(feature_ids)):
        coefficient = max(0.0, float(sparse.get(feature, 0.0)))
        if not math.isfinite(coefficient):
            raise ValueError("Nonfinite SAE coefficient")
        if coefficient == 0:
            continue
        amount = fraction * coefficient
        delta += sign * amount * directions[feature].float().cpu()
        active.append({"feature_id": feature, "activation": coefficient, amount_field: amount})
    return (own.float().cpu() + delta).to(own.dtype), active


def adaptive_suppression(own, sparse, directions, feature_ids, fraction):
    """Legacy signature and result: decrease only positive recipient coefficients."""
    return adaptive_feature_edit(own, sparse, directions, feature_ids, fraction)


def heldout_feature_trends(pairs, sparse, selections):
    """Read frozen IDs on heldout groups without selecting on those values."""
    by_type = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        if pair["split"] == "heldout":
            by_type[pair["primary_type"]][pair["semantic_group"]].append(pair)
    rows = []
    for source_type, selection in sorted(selections.items()):
        for member in selection["members"]:
            feature = member["feature_id"]
            for target_type, groups in sorted(by_type.items()):
                contrasts, trap_active, clean_active = [], [], []
                for members in groups.values():
                    trap = [
                        max(0.0, sparse[p["trap"]["case_id"]].get(feature, 0.0)) for p in members
                    ]
                    clean = [
                        max(0.0, sparse[p["clean"]["case_id"]].get(feature, 0.0)) for p in members
                    ]
                    contrasts.append(
                        sum(a - b for a, b in zip(trap, clean, strict=True)) / len(members)
                    )
                    trap_active.append(sum(a > 0 for a in trap) / len(members))
                    clean_active.append(sum(a > 0 for a in clean) / len(members))
                rows.append(
                    {
                        "source_type": source_type,
                        "target_type": target_type,
                        "feature_id": feature,
                        "n_heldout_groups": len(groups),
                        "n_heldout_pairs": sum(len(g) for g in groups.values()),
                        "mean_group_contrast": sum(contrasts) / len(contrasts),
                        "positive_group_fraction": sum(c > 0 for c in contrasts) / len(contrasts),
                        "trap_active_group_mean": sum(trap_active) / len(trap_active),
                        "clean_active_group_mean": sum(clean_active) / len(clean_active),
                    }
                )
    return rows


def feature_overlaps(selections):
    rows = []
    names = sorted(selections)
    for index, a in enumerate(names):
        a_ids = {r["feature_id"] for r in selections[a]["members"]}
        for b in names[index + 1 :]:
            b_ids = {r["feature_id"] for r in selections[b]["members"]}
            rows.append(
                {
                    "source_type_a": a,
                    "source_type_b": b,
                    "n_a": len(a_ids),
                    "n_b": len(b_ids),
                    "n_shared": len(a_ids & b_ids),
                    "shared_ids": sorted(a_ids & b_ids),
                    "jaccard": len(a_ids & b_ids) / len(a_ids | b_ids) if a_ids | b_ids else None,
                }
            )
    return rows


def validate_frozen_source(source, *, layer, model_id, sae_repo_id):
    """Feature integers are meaningful only in their exact model and SAE."""
    if int(source["layer"]) != layer:
        raise ValueError("Frozen feature IDs belong to another SAE layer")
    for field, expected in (("model_id", model_id), ("sae_repo_id", sae_repo_id)):
        if field in source and source[field] != expected:
            raise ValueError(f"Frozen feature {field} does not match this run")


def validated_feature_bank(bank, *, layer, model_id, sae_repo_id, width):
    """Retain prior selection metadata while preventing confirmation re-ranking."""
    if not isinstance(bank, dict):
        raise ValueError("Feature bank must be a JSON object")
    for field, expected in (("layer", layer), ("model_id", model_id), ("sae_repo_id", sae_repo_id)):
        if field not in bank or bank[field] != expected:
            raise ValueError(f"Feature bank {field} does not match this run")
    selections = bank.get("selections")
    if not isinstance(selections, dict) or not selections:
        raise ValueError("Feature bank requires nonempty selections object")
    for name, selection in selections.items():
        if not isinstance(name, str) or not name or not isinstance(selection, dict):
            raise ValueError("Feature bank has invalid source type")
        if selection.get("source_type", name) != name:
            raise ValueError("Feature bank source_type does not match its key")
        members = selection.get("members")
        if not isinstance(members, list):
            raise ValueError("Feature bank selection requires members list")
        ids = []
        for member in members:
            if not isinstance(member, dict):
                raise ValueError("Feature bank member must be an object")
            feature = member.get("feature_id")
            if type(feature) is not int or not 0 <= feature < width:
                raise ValueError("Feature bank feature ID outside SAE width")
            ids.append(feature)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate feature IDs within feature bank source type")
    return copy.deepcopy(selections)


def random_active_control(
    own, sparse, directions, feature_ids, target, *, seed, attempts=32, operation="suppress"
):
    """Use other active features, with the same operation and honest norm matching.

    Removal/addition is bounded by the current coefficient. If the remaining
    active set cannot reach the target norm, record an unmatched control. An
    isotropic matched control is always evaluated separately.
    """
    if operation not in ("suppress", "amplify"):
        raise ValueError("SAE edit operation must be suppress or amplify")
    excluded = set(feature_ids)
    active_target = sum(max(0.0, sparse.get(f, 0.0)) > 0 for f in excluded)
    pool = sorted(f for f, a in sparse.items() if a > 0 and f not in excluded)
    target_norm = float((target.float() - own.float()).norm())
    count = min(active_target, len(pool))
    if target_norm <= 1e-12:
        return own.clone(), {
            "matched": True,
            "feature_ids": [],
            "scale": 0.0,
            "edit_l2": 0.0,
            "active_features": [],
            "sae_operation": operation,
        }
    if not count:
        return None, {
            "matched": False,
            "reason": "no_other_active_features",
            "feature_ids": [],
            "sae_operation": operation,
        }
    if len(pool) < active_target:
        return None, {
            "matched": False,
            "reason": "insufficient_other_active_features_for_count_match",
            "feature_ids": [],
            "target_active_count": active_target,
            "control_active_count": len(pool),
            "count_matched": False,
            "target_l2": target_norm,
            "sae_operation": operation,
        }
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    for _ in range(attempts):
        ids = [pool[i] for i in torch.randperm(len(pool), generator=generator)[:count].tolist()]
        replacement, _ = adaptive_feature_edit(
            own, sparse, directions, ids, 1.0, operation=operation
        )
        delta = replacement.float() - own.float()
        distance = float(delta.norm())
        if best is None or distance > best[0]:
            best = (distance, ids)
        if distance + 1e-8 < target_norm:
            continue
        scale = min(1.0, target_norm / max(distance, 1e-12))
        # Recompute from coefficients, avoiding compounding bf16 roundoff.
        matched, active = adaptive_feature_edit(
            own, sparse, directions, ids, scale, operation=operation
        )
        actual_norm = float((matched.float() - own.float()).norm())
        return matched, {
            "matched": abs(actual_norm - target_norm) <= max(0.03 * target_norm, 1e-5),
            "feature_ids": ids,
            "scale": scale,
            "edit_l2": actual_norm,
            "target_l2": target_norm,
            "target_active_count": active_target,
            "control_active_count": len(ids),
            "count_matched": len(ids) == active_target,
            "active_features": active,
            "sae_operation": operation,
        }
    return None, {
        "matched": False,
        "reason": "bounded_other_active_set_cannot_match_norm",
        "feature_ids": best[1] if best else [],
        "max_observed_l2": best[0] if best else 0.0,
        "target_l2": target_norm,
        "target_active_count": active_target,
        "control_active_count": count,
        "sae_operation": operation,
    }


def summarize_responses(rows):
    """Both per-case counts and the heldout cross-type transfer matrix."""
    groups = defaultdict(list)
    for row in rows:
        key = (
            row["source_type"],
            row["target_type"],
            row["split"],
            row["condition"],
            row["arm"],
            row["fraction"],
            row["case_id"],
        )
        groups[key].append(row)
    per_case = []
    for key, group in sorted(groups.items()):
        source, target, split, condition, arm, fraction, case_id = key
        per_case.append(
            {
                "source_type": source,
                "target_type": target,
                "split": split,
                "condition": condition,
                "arm": arm,
                "fraction": fraction,
                "case_id": case_id,
                "semantic_group": group[0]["semantic_group"],
                "n": len(group),
                "baseline_correct": sum(r["baseline_label"] == "correct" for r in group),
                "baseline_lure": sum(r["baseline_label"] == "lure" for r in group),
                "correct": sum(r["answer_label"] == "correct" for r in group),
                "lure": sum(r["answer_label"] == "lure" for r in group),
                "other": sum(r["answer_label"] == "other" for r in group),
                "lure_to_correct": sum(
                    r["baseline_label"] == "lure" and r["answer_label"] == "correct" for r in group
                ),
                "correct_to_wrong": sum(
                    r["baseline_label"] == "correct" and r["answer_label"] != "correct"
                    for r in group
                ),
                "correct_to_lure": sum(
                    r["baseline_label"] == "correct" and r["answer_label"] == "lure"
                    for r in group
                ),
                "invalid": sum(not r["strict_numeric_output"] for r in group),
                "truncated": sum(r["hit_max_tokens"] for r in group),
                "edit_l2": group[0]["edit_l2"],
                "active_feature_count": group[0]["active_feature_count"],
            }
        )
    matrix_groups = defaultdict(list)
    for row in per_case:
        key = tuple(
            row[k] for k in ("source_type", "target_type", "split", "condition", "arm", "fraction")
        )
        matrix_groups[key].append(row)
    matrix = []
    for key, group in sorted(matrix_groups.items()):
        item = dict(
            zip(
                ("source_type", "target_type", "split", "condition", "arm", "fraction"),
                key,
                strict=True,
            )
        )
        item["n_cases"] = len(group)
        item["n_semantic_groups"] = len({r["semantic_group"] for r in group})
        for field in (
            "n",
            "baseline_correct",
            "baseline_lure",
            "correct",
            "lure",
            "other",
            "lure_to_correct",
            "correct_to_wrong",
            "correct_to_lure",
            "invalid",
            "truncated",
        ):
            item[field] = sum(r[field] for r in group)
        matrix.append(item)
    return {"per_case": per_case, "transfer_matrix": matrix}


def run(config_path, output_root):
    config = load_toml(config_path)
    provenance_validation = validate_provenance_assets(config, ROOT)
    cfg, gen, sae_cfg, probe = (table(config, k) for k in ("model", "generation", "sae", "probe"))
    generation_policy = generation_execution_policy(gen)
    operation = sae_operation(sae_cfg)
    if probe.get("cohort_path"):
        path = Path(probe["cohort_path"])
        cohort = json.loads(
            (path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8")
        )
    else:
        cohort = load_cohort(
            seed=int(probe.get("split_seed", 20261004)),
            include_role_extension=bool(probe.get("include_role_extension", False)),
        )
    discovery_gate = require_feature_discovery_allowed(config, cohort)
    original_cohort = copy.deepcopy(cohort)
    cases, metadata = cohort_cases(cohort)
    controls = numeric_controls() if probe.get("include_numeric_controls", True) else []
    if probe.get("include_transfer_probes", False):
        from experiments.jobs.sae_causal_screen import transfer_probes

        controls += transfer_probes()[0]
    for case in controls:
        if case.case_id in metadata:
            raise ValueError(f"Duplicate control case ID: {case.case_id}")
        cases.append(case)
        metadata[case.case_id] = {
            "pair_id": "",
            "target_type": (
                "numeric_control"
                if case.family == "numeric_control"
                else "premise"
                if case.family == "dead"
                else "role"
            ),
            "semantic_group": case.case_id,
            "split": "control",
            "condition": case.condition,
            "dataset": "numeric_control"
            if case.family == "numeric_control"
            else "development_probe",
            "known_development": case.family != "numeric_control",
        }
    if probe.get("additional_cases_path"):
        path = Path(probe["additional_cases_path"])
        payload = json.loads(
            (path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8")
        )
        extra_cases, extra_metadata = additional_case_inputs(payload, existing_ids=metadata)
        cases.extend(extra_cases)
        metadata.update(extra_metadata)
    original_n_cases = len(cases)
    case_selection = None
    if probe.get("case_selection_path"):
        path = Path(probe["case_selection_path"])
        case_selection = json.loads(
            (path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8")
        )
        cohort, cases, metadata = select_case_inputs(cohort, cases, metadata, case_selection)
        if not sae_cfg.get("feature_bank_path"):
            original_by_group = defaultdict(set)
            chosen_by_group = defaultdict(set)
            for pair in original_cohort["pairs"]:
                original_by_group[pair["semantic_group"]].add(pair["pair_id"])
            for pair in cohort["pairs"]:
                if pair["split"] == "discovery":
                    chosen_by_group[pair["semantic_group"]].add(pair["pair_id"])
            if any(ids != original_by_group[group] for group, ids in chosen_by_group.items()):
                raise ValueError("Discovery chunks must retain complete semantic groups")
    evaluation_role = str(probe.get("evaluation_role", "exploratory"))
    for item in metadata.values():
        item["evaluation_role"] = evaluation_role
        item["source_known_development"] = item["known_development"]
        if evaluation_role == "development":
            item["known_development"] = True
    cohort["evaluation_role"] = evaluation_role
    if probe.get("token_site", "last") != "last":
        raise ValueError("This job requires token_site=last; decisive spans are not annotated")
    layer, model_id = int(cfg["layer"]), str(cfg["id"])
    seeds = generation_policy["generation_seeds"]
    random_seeds = [int(s) for s in sae_cfg.get("random_seeds", [9301])]
    fractions = [float(f) for f in sae_cfg.get("fractions", [0.5, 1.0])]
    if not seeds or len(set(seeds)) != len(seeds) or not random_seeds:
        raise ValueError("Unique nonempty generation seeds and random controls required")
    if not fractions or any(not math.isfinite(f) or not 0 < f <= 1 for f in fractions):
        raise ValueError("Fractions must lie in (0, 1]")
    destination = output_root / run_name(config)
    destination.mkdir(parents=True, exist_ok=True)
    if provenance_validation:
        write_json(destination / "provenance_validation.json", provenance_validation)
    write_json(destination / "feature_discovery_gate.json", discovery_gate)
    write_json(
        destination / "config_snapshot.json",
        {**config, "effective_generation_policy": generation_policy, "sae_operation": operation},
    )
    write_json(destination / "cohort.json", cohort)
    write_json(destination / "original_cohort.json", original_cohort)
    write_json(
        destination / "case_selection.json",
        {
            "source_path": probe.get("case_selection_path"),
            "selection": case_selection,
            "original_n_cases": original_n_cases,
            "selected_case_ids": [case.case_id for case in cases],
            "evaluation_role": evaluation_role,
            "paired_chunks": True,
        },
    )
    started = time.perf_counter()
    dtype = str(cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        model_id,
        dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    block = str(cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    states, baseline, lengths, inputs_by_case, rows, random_audit, vectors = (
        {},
        {},
        {},
        {},
        [],
        [],
        {},
    )
    stage_times = {"model_load_seconds": load_seconds}
    try:
        model.eval()
        generation_policy["model_training"] = bool(getattr(model, "training", False))
        model_generation_config = getattr(model, "generation_config", None)
        generation_policy["min_p"] = (
            getattr(model_generation_config, "min_p", None)
            if generation_policy["do_sample"]
            else None
        )
        write_json(
            destination / "config_snapshot.json",
            {
                **config,
                "effective_generation_policy": generation_policy,
                "sae_operation": operation,
            },
        )
        write_json(
            destination / "runtime.json",
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "model_id": model_id,
                "model_revision": getattr(model.config, "_commit_hash", None),
                "layer_zero_based": layer,
                "token_site": "last",
                "generation_seeds": seeds,
                "effective_generation_policy": generation_policy,
                "sae_operation": operation,
                "feature_discovery_gate": discovery_gate,
            },
        )

        def checkpoint(stage, completed, total):
            elapsed = time.perf_counter() - started
            write_json(
                destination / "progress.json",
                {
                    "stage": stage,
                    "completed": completed,
                    "total": total,
                    "elapsed_seconds": elapsed,
                    "stage_times": stage_times,
                    "n_baselines": len(baseline),
                    "n_responses": len(rows),
                },
            )
            print(
                f"[{stage}] L{layer} {completed}/{total}; "
                f"{elapsed:.1f}s; {len(rows)} intervention rows",
                flush=True,
            )

        def generate(case, seed):
            response = intervention_response_row(
                generate_qwen_text_response(
                    model,
                    tokenizer,
                    case,
                    model_id=model_id,
                    enable_thinking=False,
                    system_prompt=str(gen["system_prompt"]),
                    max_new_tokens=int(gen["max_new_tokens"]),
                    do_sample=generation_policy["do_sample"],
                    seed=seed,
                    generation_kwargs=generation_policy["generation_kwargs"],
                )
            )
            response["effective_generation_policy"] = copy.deepcopy(generation_policy)
            response["sae_operation"] = operation
            return response

        baseline_started = time.perf_counter()
        for index, case in enumerate(cases, start=1):
            inputs = prepare_qwen_inputs(
                tokenizer,
                case.prompt,
                system_prompt=str(gen["system_prompt"]),
                enable_thinking=False,
                use_chat_template=True,
            )
            inputs_by_case[case.case_id] = inputs["input_ids"][0].tolist()
            lengths[case.case_id] = len(inputs_by_case[case.case_id])
            with prefill_state_hook(
                model, [layer], prompt_length=lengths[case.case_id], block_path_template=block
            ) as trace:
                first = generate(case, seeds[0])
            states[case.case_id] = trace.vectors[layer]
            for seed in seeds:
                response = first if seed == seeds[0] else generate(case, seed)
                baseline[(case.case_id, seed)] = {**response, **metadata[case.case_id]}
            write_json(destination / "baselines.json", list(baseline.values()))
            save_tensor(states, destination / "states.pt")
            checkpoint("baseline", index, len(cases))
        stage_times["baseline_seconds"] = time.perf_counter() - baseline_started
        write_json(destination / "prompt_token_ids.json", inputs_by_case)
        save_tensor(states, destination / "states.pt")
        inventory = behavior_inventory(
            cohort["pairs"],
            list(baseline.values()),
            min_trap_lure=int(probe.get("min_trap_lure", 1)),
            min_clean_correct=int(probe.get("min_clean_correct", 1)),
        )
        write_json(destination / "behavior_inventory.json", inventory)
        if probe.get("baseline_only", False):
            summary = {
                "mode": "baseline_only",
                "effective_generation_policy": generation_policy,
                "sae_operation": operation,
                "evaluation_role": evaluation_role,
                "original_n_cases": original_n_cases,
                "layer": layer,
                "n_cases": len(cases),
                "n_pairs": len(cohort["pairs"]),
                "n_semantic_groups": len({p["semantic_group"] for p in cohort["pairs"]}),
                "n_baselines": len(baseline),
                "n_interventions": 0,
                "n_generated_interventions": 0,
                "n_noop_reused": 0,
                "identity_mismatches": None,
                "stage_times": stage_times,
                "behavior_inventory": inventory,
                "feature_discovery_gate": discovery_gate,
                "selections": {},
                "per_case": [],
                "transfer_matrix": [],
                "elapsed_seconds": time.perf_counter() - started,
                "generation_seconds": sum(r["elapsed_seconds"] for r in baseline.values()),
                "strict_numeric_errors": sum(
                    not strict_numeric_output(r["raw_text"]) for r in baseline.values()
                ),
                "truncated": sum(r["hit_max_tokens"] for r in baseline.values()),
                "interpretation_limit": (
                    "Behavior repeats only, no SAE feature discovery or intervention. "
                    "Seeds are repeated responses, not independent questions."
                ),
            }
            write_json(destination / "summary.json", summary)
            checkpoint("complete", len(cases), len(cases))
            print(f"DONE baseline only L{layer}: {len(baseline)} responses", flush=True)
            return destination

        sae_started = time.perf_counter()
        sae = load_qwen_scope_sae(str(sae_cfg["repo_id"]), layer, device="cpu", dtype=torch.float32)
        sparse = {}
        batch_size = int(sae_cfg.get("encode_batch_size", 32))
        if batch_size < 1:
            raise ValueError("Positive SAE batch size required")
        with torch.inference_mode():
            for offset in range(0, len(cases), batch_size):
                selected = cases[offset : offset + batch_size]
                values, indices = encode_qwen_scope_topk(
                    torch.stack([states[c.case_id].float() for c in selected]), sae
                )
                for case, idx, val in zip(selected, indices, values, strict=True):
                    sparse[case.case_id] = dict(zip(idx.tolist(), val.tolist(), strict=True))
        feature_bank_source = None
        selection_mode = "discovery"
        if sae_cfg.get("feature_bank_path"):
            path = Path(sae_cfg["feature_bank_path"])
            if not path.is_absolute():
                path = ROOT / path
            feature_bank_source = json.loads(path.read_text(encoding="utf-8"))
            selections = validated_feature_bank(
                feature_bank_source,
                layer=layer,
                model_id=model_id,
                sae_repo_id=str(sae_cfg["repo_id"]),
                width=sae.W_dec.shape[1],
            )
            selection_mode = "frozen_confirmation"
            write_json(
                destination / "feature_bank_source.json",
                {
                    "path": str(sae_cfg["feature_bank_path"]),
                    "bank": feature_bank_source,
                },
            )
        else:
            selections = discover_type_features(
                cohort["pairs"],
                sparse,
                sae.W_dec,
                inventory,
                top_n=int(sae_cfg.get("top_n_per_type", 10)),
                min_group_support=int(sae_cfg.get("min_group_support", 2)),
                require_behavior=bool(probe.get("discovery_requires_behavior", True)),
            )
        frozen = [int(f) for f in sae_cfg.get("frozen_feature_ids", [])]
        frozen_layer = int(sae_cfg.get("frozen_layer", layer))
        if sae_cfg.get("frozen_feature_path"):
            path = Path(sae_cfg["frozen_feature_path"])
            if not path.is_absolute():
                path = ROOT / path
            frozen_source = json.loads(path.read_text(encoding="utf-8"))
            validate_frozen_source(
                frozen_source,
                layer=layer,
                model_id=model_id,
                sae_repo_id=str(sae_cfg["repo_id"]),
            )
            frozen = (
                [int(f) for f in frozen_source["feature_ids"]]
                if "feature_ids" in frozen_source
                else [int(row["feature_id"]) for row in frozen_source["members"]]
            )
            frozen_layer = int(frozen_source["layer"])
            write_json(destination / "frozen_source_metadata.json", frozen_source)
        if frozen:
            if frozen_layer != layer:
                raise ValueError("Frozen feature IDs belong to another SAE layer")
            if min(frozen) < 0 or max(frozen) >= sae.W_dec.shape[1]:
                raise ValueError("Frozen feature outside SAE width")
            name = str(sae_cfg.get("frozen_name", "frozen_cat_43"))
            if name in selections:
                raise ValueError("Frozen source name collides with a taxonomy type")
            selections[name] = {
                "source_type": name,
                "external_development_candidate": True,
                "members": [{"feature_id": f} for f in sorted(set(frozen))],
            }
        # Freeze every candidate before interventions begin, including empty types.
        write_json(destination / "selected_features.json", selections)
        write_json(destination / "sparse_activations.json", sparse)
        feature_trends = heldout_feature_trends(cohort["pairs"], sparse, selections)
        overlaps = feature_overlaps(selections)
        write_json(destination / "feature_trends.json", feature_trends)
        write_json(destination / "feature_overlaps.json", overlaps)
        all_ids = set(frozen)
        for selection in selections.values():
            all_ids.update(member["feature_id"] for member in selection["members"])
        for activations in sparse.values():
            all_ids.update(activations)
        directions = {f: sae.W_dec[:, f].float().clone() for f in all_ids}
        del sae
        save_tensor(directions, destination / "decoder_directions.pt")
        stage_times["sae_load_encode_select_seconds"] = time.perf_counter() - sae_started

        def evaluate(
            case, source_type, arm, fraction, replacement, active, *, control=None, allow_noop=False
        ):
            own = states[case.case_id]
            edit_l2 = float((replacement.float() - own.float()).norm())
            is_noop = torch.equal(replacement, own)
            for seed in seeds:
                original = baseline[(case.case_id, seed)]
                reused = allow_noop and is_noop
                if reused:
                    response, patch_count = original, 0
                else:
                    with prefill_state_hook(
                        model,
                        [layer],
                        prompt_length=lengths[case.case_id],
                        replacements={layer: replacement},
                        block_path_template=block,
                    ) as trace:
                        response = generate(case, seed)
                    patch_count = trace.calls[layer]
                rows.append(
                    {
                        **response,
                        **metadata[case.case_id],
                        "source_type": source_type,
                        "source_parent_type": selections.get(source_type, {}).get(
                            "parent_type", source_type
                        ),
                        "refinement_kind": selections.get(source_type, {}).get(
                            "refinement_kind", "group"
                        ),
                        "arm": arm,
                        "fraction": fraction,
                        "layer": layer,
                        "baseline_label": original["answer_label"],
                        "baseline_raw_text": original["raw_text"],
                        "edit_l2": edit_l2,
                        "active_feature_count": len(active),
                        "active_features": active,
                        "prefill_patch_count": patch_count,
                        "generation_reused_noop": reused,
                        "strict_numeric_output": strict_numeric_output(response["raw_text"]),
                        "control_metadata": control or {},
                    }
                )

        identity_started = time.perf_counter()
        for index, case in enumerate(cases, start=1):
            evaluate(case, "identity", "self", 0.0, states[case.case_id], [], allow_noop=False)
            write_json(destination / "responses.json", rows)
            checkpoint("identity", index, len(cases))
        mismatches = sum(r["raw_text"] != r["baseline_raw_text"] for r in rows)
        write_json(
            destination / "identity_audit.json",
            {"n": len(rows), "mismatches": mismatches, "all_cases_all_seeds": True},
        )
        if mismatches:
            raise RuntimeError(f"Identity mismatches: {mismatches}")
        stage_times["identity_seconds"] = time.perf_counter() - identity_started
        targets = [
            c
            for c in cases
            if metadata[c.case_id]["split"] != "discovery" or probe.get("evaluate_discovery", False)
        ]
        planned = (
            sum(bool(s["members"]) for s in selections.values()) * len(targets) * len(fractions)
        )
        completed = 0
        for source_type, selection in sorted(selections.items()):
            ids = [r["feature_id"] for r in selection["members"]]
            if not ids:
                checkpoint("empty_candidate_type", completed, planned)
                continue
            for case in targets:
                for fraction in fractions:
                    own = states[case.case_id]
                    replacement, active = adaptive_feature_edit(
                        own, sparse[case.case_id], directions, ids, fraction, operation=operation
                    )
                    vector_key = f"{source_type}:{case.case_id}:{fraction}"
                    vectors[vector_key] = replacement.float() - own.float()
                    evaluate(
                        case,
                        source_type,
                        operation,
                        fraction,
                        replacement,
                        active,
                        allow_noop=True,
                    )
                    for random_seed in random_seeds:
                        random_state = norm_matched_random_state(own, replacement, seed=random_seed)
                        evaluate(
                            case,
                            source_type,
                            f"random_direction_{random_seed}",
                            fraction,
                            random_state,
                            [],
                            allow_noop=True,
                        )
                        random_state, audit = random_active_control(
                            own,
                            sparse[case.case_id],
                            directions,
                            ids,
                            replacement,
                            seed=random_seed,
                            attempts=int(sae_cfg.get("random_match_attempts", 32)),
                            operation=operation,
                        )
                        random_audit.append(
                            {
                                "source_type": source_type,
                                "case_id": case.case_id,
                                "fraction": fraction,
                                "seed": random_seed,
                                "sae_operation": operation,
                                **audit,
                            }
                        )
                        if random_state is not None and audit["matched"]:
                            control_active = audit["active_features"]
                            evaluate(
                                case,
                                source_type,
                                f"random_active_{random_seed}",
                                fraction,
                                random_state,
                                control_active,
                                control=audit,
                                allow_noop=True,
                            )
                    completed += 1
                write_json(destination / "responses.json", rows)
                write_json(destination / "random_active_audit.json", random_audit)
                write_json(destination / "group_summary.json", summarize_responses(rows))
                save_tensor(vectors, destination / "edit_deltas.pt")
                checkpoint("intervention", completed, planned)
        summary = {
            "layer": layer,
            "effective_generation_policy": generation_policy,
            "sae_operation": operation,
            "evaluation_role": evaluation_role,
            "original_n_cases": original_n_cases,
            "case_selection_path": probe.get("case_selection_path"),
            "n_cases": len(cases),
            "n_pairs": len(cohort["pairs"]),
            "n_semantic_groups": len({p["semantic_group"] for p in cohort["pairs"]}),
            "n_baselines": len(baseline),
            "n_interventions": len(rows),
            "n_generated_interventions": sum(not r["generation_reused_noop"] for r in rows),
            "n_noop_reused": sum(r["generation_reused_noop"] for r in rows),
            "identity_mismatches": mismatches,
            "elapsed_seconds": time.perf_counter() - started,
            "stage_times": stage_times,
            "selections": selections,
            "selection_mode": selection_mode,
            "feature_discovery_gate": discovery_gate,
            "feature_bank_source_path": sae_cfg.get("feature_bank_path"),
            "random_active_control_audit": {
                "attempted": len(random_audit),
                "matched": sum(row["matched"] for row in random_audit),
                "unmatched": sum(not row["matched"] for row in random_audit),
                "unmatched_reasons": dict(
                    Counter(
                        row.get("reason", "post_quantization_norm_mismatch")
                        for row in random_audit
                        if not row["matched"]
                    )
                ),
            },
            "behavior_inventory": inventory,
            "feature_trends": feature_trends,
            "feature_overlaps": overlaps,
            "strict_numeric_errors": sum(not r["strict_numeric_output"] for r in rows),
            "raw_think_tag_rows": sum(
                "<think>" in r["raw_text"] or "</think>" in r["raw_text"] for r in rows
            ),
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "generation_seconds": sum(r["elapsed_seconds"] for r in baseline.values())
            + sum(r["elapsed_seconds"] for r in rows if not r["generation_reused_noop"]),
            **summarize_responses(rows),
            "interpretation_limit": (
                "Exploratory semantically grouped type transfer. Known development provenance "
                "remains visible. Seeds are repeated responses. Sparse coefficients are locally "
                f"{'subtracted' if operation == 'suppress' else 'added'}, not guaranteed after "
                "re-encoding; nonlinear downstream interactions "
                "remain. Same-answer clean contrasts can still reflect wording. Random active "
                f"controls that cannot match under bounded "
                f"{'removal' if operation == 'suppress' else 'addition'} are recorded and omitted; "
                "isotropic norm controls remain. No-op reuse follows a successful all-case "
                "all-seed identity audit."
            ),
        }
        write_json(destination / "summary.json", summary)
        checkpoint("complete", completed, planned)
        print(f"DONE L{layer}: {len(rows)} intervention rows", flush=True)
        return destination
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)
