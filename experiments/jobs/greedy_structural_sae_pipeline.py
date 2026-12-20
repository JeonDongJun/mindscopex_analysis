"""Two-phase cached DEVELOPMENT SAE study; original 68/74 protocols stay immutable.

Encode exports signed TopK once for 112 new inputs, preserves 74 cached encodings,
and records all 186 identity/reconstruction conditions. Causal consumes frozen
DISC-only banks and applies them to every target without answer-dependent routing.
"""

from __future__ import annotations

import argparse
import gc
import json
import stat
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as behavior  # noqa: E402
from experiments.jobs import sae_cached_type_causal as causal  # noqa: E402
from experiments.jobs import sae_cached_type_preflight as preflight  # noqa: E402
from experiments.jobs import sae_domain_transfer_preflight as original  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.pinned_qwen35_9b import (  # noqa: E402
    load_verified_model,
    validate_model_proof,
)

JOB = "greedy_structural_sae_pipeline"
PREFIX = "research_20261006_greedy_9b_structural_sae"
ENCODE_ROLE = "development_pooled_signed_sae_quality_encode"
CAUSAL_ROLE = "development_pooled_disc32_frozen_sae_causal"
LAYERS = (15, 23, 27)
N_CASES = 186
N_REUSED = 74
N_NEW = 112
N_FIT_PAIRS = 32
MAX_BANKS_PER_CHUNK = 4
EMPTY_SHA = preflight.digest(b"")
STARTUP_CONTRACT = {
    "allowed_preexisting_files": [{"name": "job.log", "size_bytes": 0, "sha256": EMPTY_SHA}],
    "empty_directory_allowed": True,
    "existing_scientific_checkpoint_reuse_allowed": False,
}
PROOF_FIELDS = (
    "revision",
    "config_sha256",
    "source_package_proof",
    "weight_manifest",
    "head_dtype",
    "head_shape",
    "attn_implementation_actual",
)
PARTITIONS = {
    "discovery": 64,
    "original_parameter_dev": 16,
    "new_family_dev": 16,
    "counterfactual_safety": 68,
    "original_clean_auxiliary": 16,
    "arithmetic_safety": 6,
}
LIMITATION = (
    "Posthoc DEVELOPMENT study, not an independent final benchmark. Only explicitly "
    "authorized DISC32 same-answer pairs select candidates. Original parameter heldout "
    "and new whole-family heldout are separate; old clean and CF/math are safety only. "
    "The Base-trained SAE is not semantically validated on the Post model. Signed "
    "negative coefficients and original reconstruction error are retained by suppression. "
    "All layers, banks, strengths, no-ops and unavailable controls remain reported. "
    "Random draws and repeated banks/layers are not additional independent questions."
)


def name_for(phase, layer, chunk=0):
    if type(layer) is not int or layer not in LAYERS or phase not in ("encode", "causal"):
        raise ValueError("Prespecified_phase_and_layer_required")
    if type(chunk) is not int or chunk < 0 or (phase == "encode" and chunk != 0):
        raise ValueError("Valid_fixed_chunk_required")
    suffix = "" if phase == "encode" else f"_c{chunk:02d}"
    return f"{PREFIX}_l{layer}_{phase}{suffix}"


def validate_startup_directory(destination):
    """Allow only the bootstrap's initial empty regular log, never a checkpoint."""
    destination = Path(destination)
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Regular_startup_directory_required")
    files = []
    for entry in sorted(destination.iterdir(), key=lambda path: path.name):
        before = entry.lstat()
        if entry.name != "job.log" or not stat.S_ISREG(before.st_mode) or entry.is_symlink():
            raise ValueError("Existing_pipeline_checkpoint_overwrite_forbidden")
        raw = entry.read_bytes()
        after = entry.lstat()

        def observed(value):
            return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns

        if observed(before) != observed(after) or before.st_size != 0 or raw != b"":
            raise ValueError("Bootstrap_initial_job_log_must_be_exact_empty_regular_file")
        files.append({"name": "job.log", "size_bytes": 0, "sha256": EMPTY_SHA})
    return {
        "schema_version": 1,
        "status": "validated_initial_bootstrap_directory",
        "contract": STARTUP_CONTRACT,
        "preexisting_files": files,
        "existing_scientific_checkpoint_reused": False,
    }


def validate_startup_receipt(receipt):
    expected = {
        "schema_version": 1,
        "status": "validated_initial_bootstrap_directory",
        "contract": STARTUP_CONTRACT,
        "preexisting_files": receipt.get("preexisting_files") if type(receipt) is dict else None,
        "existing_scientific_checkpoint_reused": False,
    }
    choices = [[], STARTUP_CONTRACT["allowed_preexisting_files"]]
    if not behavior.typed_equal(receipt, expected) or not any(
        behavior.typed_equal(receipt["preexisting_files"], choice) for choice in choices
    ):
        raise ValueError("Exact_pipeline_initial_startup_receipt_required")
    return True


def sparse_record(own):
    if type(own) is not dict or len(own) != 50:
        raise ValueError("Exactly_50_signed_cached_coefficients_required")
    ids, values = [], []
    for key, value in own.items():
        feature = int(key)
        if str(feature) != str(key) or type(value) not in (float, int):
            raise ValueError("Canonical_sparse_feature_and_finite_value_required")
        ids.append(feature)
        values.append(float(value))
    record = {"indices": ids, "values": values, **preflight.retained_ties(ids, values)}
    causal.sparse_values(record)
    return record


def validate_asset(asset, states):
    """Validate the explicit fit permission without changing source permission flags."""
    if (
        type(asset) is not dict
        or type(asset.get("schema_version")) is not int
        or asset.get("schema_version") != 1
        or asset.get("independent_final_test") is not False
        or asset.get("scientific_sae_trust_established") is not False
        or asset.get("automatic_source_feature_gate_reinterpreted") is not False
        or asset.get("explicit_compiler_permission") != "exactly_DISC32_fit_pairs_only"
        or not behavior.typed_equal(
            asset.get("source_feature_permissions_unchanged"),
            {
                "original_behavior": False,
                "clean_clarification": False,
                "structural_behavior": False,
                "original_preflight": False,
            },
        )
    ):
        raise ValueError("Explicit_development_permission_manifest_required")
    validate_model_proof(asset["source_model_proof"])
    if asset.get("layer") not in LAYERS or type(asset.get("layer")) is not int:
        raise ValueError("Only_prespecified_15_23_27_layers_allowed")
    closure = asset.get("source_closure")
    if (
        type(closure) is not list
        or len(closure) != 7
        or len({c.get("job_id") for c in closure}) != 7
    ):
        raise ValueError("Seven_verified_immutable_source_jobs_required")
    cases, baselines, pairs = asset["cases"], asset["cached_baselines"], asset["fit_pairs"]
    if (
        type(cases) is not list
        or len(cases) != N_CASES
        or type(baselines) is not list
        or len(baselines) != N_CASES
        or len({c["case_id"] for c in cases}) != N_CASES
        or [c["case_id"] for c in cases] != [r["case_id"] for r in baselines]
        or type(states) is not dict
        or set(states) != {c["case_id"] for c in cases}
        or Counter(c["evaluation_partition"] for c in cases) != PARTITIONS
        or type(pairs) is not list
        or len(pairs) != N_FIT_PAIRS
        or len({p["pair_id"] for p in pairs}) != N_FIT_PAIRS
    ):
        raise ValueError("All_186_inputs_and_32_fit_pairs_required")
    lookup = {c["case_id"]: c for c in cases}
    paired_ids = []
    for pair in pairs:
        if (
            pair.get("feature_selection_allowed") is not True
            or pair.get("fit_split") != "discovery"
        ):
            raise ValueError("Only_explicit_DISC32_selection_permission_allowed")
        trap, clean = lookup[pair["trap_case_id"]], lookup[pair["clean_case_id"]]
        if (
            trap["condition"] != "trap"
            or clean["condition"] != "clean"
            or trap["evaluation_partition"] != "discovery"
            or clean["evaluation_partition"] != "discovery"
            or any(
                trap[k] != clean[k] for k in ("correct_answer", "semantic_group", "primary_type")
            )
            or pair["semantic_group"] != trap["semantic_group"]
            or pair["primary_type"] != trap["primary_type"]
        ):
            raise ValueError("Same_answer_DISC_pair_metadata_required")
        paired_ids.extend((trap["case_id"], clean["case_id"]))
    if len(set(paired_ids)) != 64 or set(paired_ids) != {
        c["case_id"] for c in cases if c["evaluation_partition"] == "discovery"
    }:
        raise ValueError("DISC_fit_inventory_must_cover_exactly_64_inputs")
    for case, row in zip(cases, baselines, strict=True):
        cid = case["case_id"]
        if (
            row.get("enable_thinking") is not False
            or not behavior.typed_equal(
                row.get("effective_generation_policy"), behavior.policy(False)
            )
            or any(
                row.get(k) != case[k]
                for k in ("case_id", "prompt", "correct_answer", "lure_answer")
            )
            or not preflight.state_ok(states[cid])
        ):
            raise ValueError("Cached_OFF_prompt_policy_or_BF16_state_mismatch")
        if row.get("prefill_state_sha256", {}).get(str(asset["layer"])) != original.tensor_sha256(
            states[cid]
        ):
            raise ValueError("Cached_source_state_SHA_mismatch")
    return cases


def validate_decoder(bank, sparse):
    ids = bank.get("feature_ids")
    vectors, norms, bias = bank.get("decoder_vectors"), bank.get("decoder_norms"), bank.get("bias")
    union = sorted({feature for own in sparse.values() for feature in causal.sparse_values(own)})
    if (
        not torch.is_tensor(ids)
        or ids.dtype != torch.long
        or ids.ndim != 1
        or ids.tolist() != union
        or not torch.is_tensor(vectors)
        or vectors.dtype != torch.float32
        or tuple(vectors.shape) != (4096, len(union))
        or not torch.is_tensor(norms)
        or norms.dtype != torch.float32
        or tuple(norms.shape) != (65536,)
        or not preflight.state_ok(bias, dtype=torch.float32)
        or any(not bool(torch.isfinite(t).all()) for t in (vectors, norms, bias))
        or bool((norms < 0).any())
    ):
        raise ValueError("Signed_union_decoder_bias_and_65536_norms_required")
    actual = vectors.norm(dim=0)
    if not torch.allclose(
        actual,
        norms.index_select(0, ids),
        rtol=preflight.DECODER_RECOMPUTE_RTOL,
        atol=preflight.DECODER_RECOMPUTE_ATOL,
    ):
        raise ValueError("Exported_decoder_column_norms_mismatch")
    return {feature: vectors[:, j] for j, feature in enumerate(union)}


def fit_banks(asset, sparse, decoder_norms):
    """DISC-only, equal-lineage rank; no target/held/safety outputs are consulted."""
    rows = {(r["case_id"], r["enable_thinking"]): r for r in asset["behavior_rows"]}
    if len(rows) != len(asset["behavior_rows"]):
        raise ValueError("Unique_behavior_case_mode_inventory_required")
    eligibility = []
    for pair in asset["fit_pairs"]:
        if (
            pair.get("feature_selection_allowed") is not True
            or pair.get("fit_split") != "discovery"
        ):
            raise ValueError("Unauthorized_pair_in_feature_fit")
        off, on, normal = [
            rows[(cid, mode)]
            for cid, mode in (
                (pair["trap_case_id"], False),
                (pair["trap_case_id"], True),
                (pair["clean_case_id"], False),
            )
        ]
        valid = (
            off.get("valid_complete_answer") is True
            and on.get("valid_complete_answer") is True
            and on["answer_label"] == "correct"
            and normal.get("valid_complete_answer") is True
            and normal["answer_label"] == "correct"
        )
        eligibility.append(
            {
                **pair,
                "strict_foil_observed": valid and off["answer_label"] == "lure",
                "relaxed_OTHER": valid and off["answer_label"] == "other",
            }
        )
    banks, skipped, rankings = [], [], []
    for kind in causal.TYPES:
        for gate in causal.GATES:
            eligible = [p for p in eligibility if p["primary_type"] == kind and p[gate]]
            groups = defaultdict(list)
            for pair in eligible:
                groups[pair["semantic_group"]].append(pair)
            required = 2 if len(groups) >= 2 else 1
            ids = sorted(
                {
                    feature
                    for pair in eligible
                    for feature, value in causal.sparse_values(sparse[pair["trap_case_id"]]).items()
                    if value > 0
                }
            )
            members = []
            for feature in ids:
                contrasts = {}
                for family, pairs in sorted(groups.items()):
                    values = [
                        max(0.0, causal.sparse_values(sparse[p["trap_case_id"]]).get(feature, 0.0))
                        - max(
                            0.0, causal.sparse_values(sparse[p["clean_case_id"]]).get(feature, 0.0)
                        )
                        for p in pairs
                    ]
                    contrasts[family] = sum(values) / len(values)
                mean = sum(contrasts.values()) / len(contrasts)
                support = sum(v > 0 for v in contrasts.values())
                norm = float(decoder_norms[feature])
                if mean > 0 and support >= required and norm > 0:
                    members.append(
                        {
                            "feature_id": feature,
                            "mean_group_contrast": mean,
                            "positive_group_support": support,
                            "group_contrasts": contrasts,
                            "decoder_norm": norm,
                            "selection_score": mean * norm,
                        }
                    )
            members.sort(key=lambda m: (-m["selection_score"], m["feature_id"]))
            rankings.append(
                {
                    "source_type": kind,
                    "behavior_gate": gate,
                    "eligible_pair_ids": [p["pair_id"] for p in eligible],
                    "eligible_semantic_groups": sorted(groups),
                    "minimum_group_support": required,
                    "ranked_positive_members": members,
                    "target_outcomes_used": False,
                }
            )
            if not members:
                skipped.append(
                    {
                        "source_type": kind,
                        "behavior_gate": gate,
                        "reason": "no_eligible_behavior_groups"
                        if not groups
                        else "no_supported_positive_features",
                        "eligible_pair_ids": [p["pair_id"] for p in eligible],
                        "eligible_semantic_groups": sorted(groups),
                    }
                )
                continue
            duplicates = {}
            for width in causal.WIDTHS:
                chosen = members[:width]
                key = tuple(m["feature_id"] for m in chosen)
                if key in duplicates:
                    duplicates[key]["requested_widths"].append(width)
                    continue
                bank = {
                    "bank_id": f"{kind}__{gate}__actual{len(chosen)}",
                    "layer": asset["layer"],
                    "source_type": kind,
                    "behavior_gate": gate,
                    "actual_width": len(chosen),
                    "requested_widths": [width],
                    "ordered_feature_ids": list(key),
                    "members": chosen,
                    "eligible_pair_ids": [p["pair_id"] for p in eligible],
                    "eligible_semantic_groups": sorted(groups),
                    "minimum_group_support": required,
                    "scope": "provisional_type_common" if required == 2 else "family_exploratory",
                    "fit_split": "discovery",
                    "independent_final_test": False,
                    "heldout_or_safety_used_for_ranking": False,
                }
                duplicates[key] = bank
                banks.append(bank)
    # Exact physical ID sets are one intervention even if multiple taxonomy/gate
    # hypotheses select them; retain every provenance alias without repeating it.
    deduplicated = {}
    for bank in banks:
        key = tuple(sorted(bank["ordered_feature_ids"]))
        alias = {k: copy_value for k, copy_value in bank.items() if k != "aliases"}
        if key in deduplicated:
            deduplicated[key]["aliases"].append(alias)
        else:
            bank["aliases"] = [alias]
            deduplicated[key] = bank
    return {
        "schema_version": 1,
        "layer": asset["layer"],
        "banks": list(deduplicated.values()),
        "skipped": skipped,
        "rankings": rankings,
        "behavior_inventory": eligibility,
        "fit_pair_ids": [p["pair_id"] for p in asset["fit_pairs"]],
        "recipe": {
            **causal.SELECTION_RECIPE,
            "reencode_original_68": False,
            "fit_pairs": 32,
            "fit_permission": "explicit_new_compiler_DISC32_only",
        },
        "fresh_or_target_outcomes_used_for_selection": False,
    }


def encode_additions(asset, states, reuse, sae):
    """The encoder sees exactly the new112; old signed values and columns are immutable."""
    sparse = dict(reuse["sparse"])
    if len(sparse) != N_REUSED or set(sparse) != set(asset["reused_case_ids"]):
        raise ValueError("Exactly_74_reused_encodings_required")
    additions = [c["case_id"] for c in asset["cases"] if c["case_id"] not in sparse]
    if len(additions) != N_NEW:
        raise ValueError("Exactly_112_new_encodings_required")
    reconstructed = {cid: value.clone() for cid, value in reuse["reconstruction"].items()}
    bias = sae.b_dec.clone()
    if not preflight.same_tensor(bias, reuse["bias"]):
        raise ValueError("Pinned_SAE_decoder_bias_changed")
    for feature, column in reuse["columns"].items():
        if not preflight.same_tensor(column, sae.W_dec[:, feature]):
            raise ValueError("Pinned_reused_decoder_column_changed")
    decoded, values, indices = original.reconstruct_signed_topk(
        torch.stack([states[cid] for cid in additions]),
        sae,
    )
    for j, cid in enumerate(additions):
        ids, vals = indices[j].tolist(), values[j].tolist()
        sparse[cid] = {"indices": ids, "values": vals, **preflight.retained_ties(ids, vals)}
        reconstructed[cid] = decoded[j].clone()
    for cid in asset["reused_case_ids"]:
        if cid not in reconstructed:
            record = sparse[cid]
            reconstructed[cid] = (
                sae.W_dec[:, record["indices"]]
                @ torch.tensor(record["values"], dtype=torch.float32)
                + bias
            )
    bank = preflight.export_dictionary(sae, sparse)
    bank["decoder_norms"] = reuse["decoder_norms"].clone()
    bank["bias"] = bias
    validate_decoder(bank, sparse)
    return sparse, reconstructed, bank


def matrix(cases, banks):
    if len(banks) > MAX_BANKS_PER_CHUNK:
        raise ValueError("At_most_four_frozen_banks_per_chunk")
    result = causal.compile_matrix(cases, banks)
    lookup = {c["case_id"]: c for c in cases}
    for row in result:
        row["evaluation_partition"] = lookup[row["case_id"]]["evaluation_partition"]
        row["source_scope"] = lookup[row["case_id"]].get(
            "source_scope",
            "original_numeric_development",
        )
    return result


def identity_gate(asset, rows, checks):
    ids = {c["case_id"] for c in asset["cases"]}
    own = [r for r in rows if r["arm"] == "identity"]
    return (
        len(own) == len(ids)
        and {r["case_id"] for r in own} == ids
        and len([c for c in checks if c["arm"] == "identity"]) == len(ids)
        and {c["case_id"] for c in checks if c["arm"] == "identity"} == ids
        and all(
            all(
                c[key] is True
                for key in (
                    "raw_output_exact",
                    "generated_token_ids_exact",
                    "prompt_token_ids_exact",
                    "source_prefill_state_exact",
                    "actual_injected_state_exact",
                )
            )
            for c in checks
            if c["arm"] == "identity"
        )
    )


def stratified_matched_controls(baselines, rows):
    """Matched opportunities only, without mixing held/safety/goal strata."""
    strata = defaultdict(list)
    for row in rows:
        strata[
            (
                row["evaluation_partition"],
                row["target_type"],
                row["condition"],
                row.get("source_scope", "original_numeric_development"),
            )
        ].append(row)
    results = []
    for key, subset in sorted(strata.items()):
        for comparison in causal.paired_controls(baselines, subset):
            results.append(
                {
                    **dict(
                        zip(
                            ("evaluation_partition", "target_type", "condition", "source_scope"),
                            key,
                            strict=True,
                        )
                    ),
                    **comparison,
                }
            )
    return results


def summarize(asset, rows, identities, checks, *, phase, complete, selection=None, failure=None):
    lookup = {r["case_id"]: r for r in asset["cached_baselines"]}
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row.get("bank_id"),
                row.get("fraction"),
                row["arm"],
                row["target_type"],
                row["condition"],
                row["evaluation_partition"],
                row.get("source_scope", "original_numeric_development"),
            )
        ].append(row)
    aggregate = []
    for key, own in sorted(groups.items(), key=lambda item: str(item[0])):
        available = [r for r in own if r.get("status") != "unavailable"]
        transitions = Counter()
        for row in available:
            prior = lookup[row["case_id"]]
            before = prior["answer_label"] if prior["valid_complete_answer"] else "invalid"
            after = row["answer_label"] if row["valid_complete_answer"] else "invalid"
            transitions[(before, after)] += 1
        aggregate.append(
            dict(
                zip(
                    (
                        "bank_id",
                        "fraction",
                        "arm",
                        "target_type",
                        "condition",
                        "evaluation_partition",
                        "source_scope",
                    ),
                    key,
                    strict=True,
                )
            )
            | {
                "planned": len(own),
                "available": len(available),
                "generated": sum(r.get("status", "generated") == "generated" for r in own),
                "noop_reused": sum(r.get("status") == "noop_reused" for r in own),
                "unavailable": len(own) - len(available),
                "designated_foil_to_correct": transitions[("lure", "correct")],
                "OTHER_to_correct": transitions[("other", "correct")],
                "before_correct": sum(
                    v for (before, _), v in transitions.items() if before == "correct"
                ),
                "after_correct": sum(
                    v for (_, after), v in transitions.items() if after == "correct"
                ),
                "previously_correct_harmed_including_invalid": sum(
                    v
                    for (before, after), v in transitions.items()
                    if before == "correct" and after != "correct"
                ),
                "truncated": sum(r["hit_max_tokens"] for r in available),
                "invalid_not_truncated": sum(
                    not r["valid_complete_answer"] and not r["hit_max_tokens"] for r in available
                ),
                "unique_case_ids": sorted({r["case_id"] for r in own}),
            }
        )
    banks = [] if selection is None else selection["banks"]
    planned = N_CASES * 2 if phase == "encode" else N_CASES * 14 * len(banks)
    complete_keys = (
        len(rows) == planned
        and len(
            {
                causal.ledger_key(r) if phase == "causal" else r["case_id"] + "::" + r["arm"]
                for r in rows
            }
        )
        == planned
    )
    gate_rows = rows if phase == "encode" else identities
    fidelity = identity_gate(asset, gate_rows, checks)
    fidelity = fidelity and all(
        c["source_prefill_state_exact"] is True
        and c["actual_injected_state_exact"] is True
        and c["prompt_token_ids_exact"] is True
        for c in checks
    )
    generated = identities + [r for r in rows if r.get("status", "generated") == "generated"]
    elapsed = sum(float(r.get("elapsed_seconds", 0.0)) for r in generated)
    return {
        "job": JOB,
        "phase": phase,
        "layer": asset["layer"],
        "evaluation_role": ENCODE_ROLE if phase == "encode" else CAUSAL_ROLE,
        "status": "failed" if failure else "complete" if complete else "partial",
        "n_cases": N_CASES,
        "n_cached_baselines": N_CASES,
        "n_generated_baselines": 0,
        "n_baselines": N_CASES,
        "n_interventions": len(rows),
        "n_responses": len(rows),
        "n_identity": sum(r["arm"] == "identity" for r in rows)
        if phase == "encode"
        else len(identities),
        "n_generated_interventions": sum(r.get("status", "generated") == "generated" for r in rows),
        "n_noop_reused": sum(r.get("status") == "noop_reused" for r in rows),
        "n_unavailable_controls": sum(r.get("status") == "unavailable" for r in rows),
        "total_actual_generations": len(identities)
        + sum(r.get("status", "generated") == "generated" for r in rows),
        "actual_generation_seconds": elapsed,
        "mean_actual_generation_seconds": elapsed / len(generated) if generated else None,
        "planned_interventions": planned,
        "all_planned_slots_complete": complete and complete_keys,
        "source_fidelity_gate": bool(complete and complete_keys and fidelity),
        "source_h0_mismatches": sum(c["source_prefill_state_exact"] is not True for c in checks),
        "identity_output_mismatches": sum(
            c["arm"] == "identity"
            and (c["raw_output_exact"] is not True or c["generated_token_ids_exact"] is not True)
            for c in checks
        ),
        "n_banks": len(banks),
        "n_source_bank_aliases": sum(len(b.get("aliases", [b])) for b in banks),
        "groups": aggregate,
        "paired_active_controls": causal.paired_controls(asset["cached_baselines"], rows)
        if phase == "causal"
        else [],
        "paired_active_controls_stratified": stratified_matched_controls(
            asset["cached_baselines"], rows
        )
        if phase == "causal"
        else [],
        "encoded_new_cases": N_NEW if phase == "encode" else 0,
        "reencoded_cached_cases": 0,
        "fit_pairs": 32,
        "evaluation_partitions": PARTITIONS,
        "scientific_sae_trust_established": False,
        "independent_final_test": False,
        "whole_reconstruction_is_feature_ablation": False,
        "whole_reconstruction_quality_threshold": None,
        "failure_reason_code": failure,
        "interpretation_limit": LIMITATION,
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    from scripts.append_greedy_structural_sae_pipeline_20261006 import validate_inputs

    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    states = torch.load(
        ROOT / config["probe"]["anchor_path"], map_location="cpu", weights_only=True
    )
    extra = torch.load(ROOT / config["probe"]["data_path"], map_location="cpu", weights_only=True)
    phase, layer = validate_inputs(config, asset, states, extra, root=ROOT)
    name = config["run"]["name"]
    destination = Path(output_root) / name
    destination.mkdir(parents=True, exist_ok=True)
    startup = validate_startup_directory(destination)
    write_json(destination / "startup_validation.json", startup)
    rows, identities, checks, pre, post, metrics = [], [], [], {}, {}, []
    sparse, decoder, reconstruction, error = {}, None, {}, {}
    model, processor, sae = None, None, None
    started, stage = time.perf_counter(), "verified_model_load"
    selection = asset.get("selection")
    for filename, value in (
        ("config_snapshot.json", config),
        ("frozen_source.json", asset),
        ("baselines.json", asset["cached_baselines"]),
        ("provenance_validation.json", provenance),
    ):
        write_json(destination / filename, value)
    save_tensor(states, destination / "cached_states.pt")
    save_tensor(extra, destination / "cached_data.pt")

    def publish(complete=False, failure=None):
        summary = summarize(
            asset,
            rows,
            identities,
            checks,
            phase=phase,
            complete=complete,
            selection=selection,
            failure=failure,
        )
        for filename, value in (
            ("responses.json", rows),
            ("identity.json", identities),
            ("fidelity_checks.json", checks),
            ("reconstruction_metrics.json", metrics),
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
                "complete": complete,
                "failed": failure is not None,
                "completed": len(rows),
                "total": summary["planned_interventions"],
                "n_cached_baselines": N_CASES,
                "n_identity": summary["n_identity"],
                "actual_generations": summary["total_actual_generations"],
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        print(f"[{stage}] {len(rows)}/{summary['planned_interventions']} slots", flush=True)

    publish()
    try:
        model, processor, proof = load_verified_model(
            config,
            receipt_path=destination / "model_proof.json",
        )
        behavior.require_model_proof(model, proof)
        if any(
            not behavior.typed_equal(proof[k], asset["source_model_proof"][k]) for k in PROOF_FIELDS
        ):
            raise ValueError("Current_and_all_source_model_proofs_mismatch")
        write_json(
            destination / "runtime.json",
            {
                "phase": phase,
                "layer": layer,
                "model_proof": proof,
                "policy": behavior.policy(False),
                "block_path": original.BLOCK_PATH,
                "torch_version": str(torch.__version__),
                "source_baselines": N_CASES,
                "model_training": model.training,
                "signed_topk_preserved": True,
                "reconstruction_error_retained": phase == "causal",
                "head_dtype": "torch.bfloat16",
                "actual_prefill_inside_generate": True,
            },
        )
        cases = asset["cases"]
        baseline_lookup = {r["case_id"]: r for r in asset["cached_baselines"]}
        if phase == "encode":
            stage = "encode_new_112_only"
            sae, sae_proof = original.load_pinned_sae(layer)
            for key, value in asset["sae_provenance"].items():
                if not behavior.typed_equal(sae_proof.get(key), value):
                    raise ValueError("Loaded_and_cached_pinned_SAE_proof_mismatch")
            sparse, reconstruction, decoder = encode_additions(asset, states, extra, sae)
            write_json(destination / "sae_provenance.json", sae_proof)
            save_tensor(decoder, destination / "decoder_bank.pt")
            for case in cases:
                cid, y = case["case_id"], reconstruction[case["case_id"]]
                error[cid] = states[cid].float() - y
                values = torch.tensor(sparse[cid]["values"], dtype=torch.float32)
                metrics.append(
                    {
                        "case_id": cid,
                        **original.reconstruction_metrics(states[cid], y),
                        **original.activation_metrics(values),
                        "realized_bf16": original.reconstruction_metrics(
                            states[cid], y.to(torch.bfloat16)
                        ),
                        "state_sha256": original.tensor_sha256(states[cid]),
                        "reconstruction_sha256": original.tensor_sha256(y),
                        "error_sha256": original.tensor_sha256(error[cid]),
                    }
                )
            save_tensor(reconstruction, destination / "reconstruction_states_fp32.pt")
            save_tensor(error, destination / "reconstruction_error_fp32.pt")
            save_tensor(
                {cid: y.to(torch.bfloat16) for cid, y in reconstruction.items()},
                destination / "replacement_states_bf16.pt",
            )
            del sae
            sae = None
            gc.collect()
        else:
            sparse, decoder = asset["retained_topk"], extra
            validate_decoder(decoder, sparse)
            write_json(destination / "selection.json", selection)
        publish()

        def actual(case, replacement, key, arm):
            cid, baseline = case["case_id"], baseline_lookup[case["case_id"]]
            inputs, _, _ = behavior.strict_chat_inputs(processor, case["prompt"], False)
            if inputs["input_ids"][0].tolist() != baseline["prompt_token_ids"]:
                raise ValueError("Source_prompt_token_IDS_mismatch")
            length = len(baseline["prompt_token_ids"])
            with prefill_state_hook(
                model,
                [layer],
                prompt_length=length,
                replacements={layer: replacement},
                block_path_template=original.BLOCK_PATH,
            ) as trace:
                with preflight.observe_applied(model, layer, prompt_length=length) as after:
                    row = behavior.generate_record(model, processor, case)
            h0, h1 = trace.vectors[layer], after["state"]
            if not preflight.state_ok(h0) or not preflight.state_ok(h1) or trace.calls[layer] != 1:
                raise ValueError("Actual_prefill_shape_dtype_finite_or_capture_mismatch")
            pre[key], post[key] = h0, h1
            check = {
                "case_id": cid,
                "arm": arm,
                "key": key,
                **preflight.comparisons(baseline, row, states[cid], h0, h1, replacement),
            }
            checks.append(check)
            row.update(
                arm=arm,
                layer=layer,
                evaluation_partition=case["evaluation_partition"],
                evaluation_role=ENCODE_ROLE if phase == "encode" else CAUSAL_ROLE,
                status="generated",
                generation_reused_noop=False,
                prefill_patch_count=trace.calls[layer],
                applied_prefill_count=after["calls"],
                actual_prefill_state_sha256=original.tensor_sha256(h0),
                actual_applied_state_sha256=original.tensor_sha256(h1),
                actual_edit_l2=float((h1.float() - h0.float()).norm()),
            )
            return row

        stage = "identity_all_186"
        for case in cases:
            cid = case["case_id"]
            row = actual(case, states[cid], "identity::" + cid, "identity")
            if phase == "encode":
                rows.append(row)
            else:
                identities.append(row)
            publish()
        if phase == "encode":
            stage = "whole_signed_reconstruction_all_186"
            for case in cases:
                cid = case["case_id"]
                rows.append(
                    actual(
                        case,
                        reconstruction[cid].to(torch.bfloat16),
                        "reconstruction_only::" + cid,
                        "reconstruction_only",
                    )
                )
                publish()
        else:
            if not identity_gate(asset, identities, checks):
                raise ValueError("Current_identity_fidelity_false_causal_promotion_forbidden")
            stage = "frozen_all_target_causal_matrix"
            directions = validate_decoder(decoder, sparse)
            coefficients = {cid: causal.sparse_values(record) for cid, record in sparse.items()}
            bank_lookup = {b["bank_id"]: b for b in selection["banks"]}
            case_lookup = {c["case_id"]: c for c in cases}
            matrix_started = time.perf_counter()
            case_rows, case_vectors, last_case = [], {}, None
            for entry in matrix(cases, selection["banks"]):
                cid, bank = entry["case_id"], bank_lookup[entry["bank_id"]]
                case_key = (entry["bank_id"], cid)
                if last_case is not None and case_key != last_case:
                    checkpoint_name = preflight.digest(repr(last_case).encode())
                    checkpoint = destination / "case_checkpoints"
                    checkpoint.mkdir(exist_ok=True)
                    write_json(checkpoint / (checkpoint_name + ".json"), case_rows)
                    save_tensor(case_vectors, checkpoint / (checkpoint_name + ".pt"))
                    case_rows, case_vectors = [], {}
                    if time.perf_counter() - matrix_started >= 15:
                        publish()
                        matrix_started = time.perf_counter()
                last_case = case_key
                own = states[cid]
                main, edit = causal.positive_edit(
                    own,
                    coefficients[cid],
                    directions,
                    bank["ordered_feature_ids"],
                    entry["fraction"],
                )
                replacement, control = main, {"status": "main", "matched": True}
                if entry["arm"] == "random_direction":
                    replacement, control = causal.random_direction(
                        own, main, seed=entry["control_seed"]
                    )
                elif entry["arm"] == "random_active":
                    replacement, control = causal.random_active(
                        own,
                        coefficients[cid],
                        directions,
                        bank["ordered_feature_ids"],
                        main,
                        seed=entry["control_seed"],
                    )
                key = causal.ledger_key(entry)
                if replacement is None:
                    row = {
                        **entry,
                        "evaluation_role": CAUSAL_ROLE,
                        "status": "unavailable",
                        "edit": edit,
                        "control": control,
                        "generation_reused_noop": False,
                    }
                elif preflight.same_tensor(replacement, own):
                    row = {
                        **baseline_lookup[cid],
                        **entry,
                        "evaluation_role": CAUSAL_ROLE,
                        "status": "noop_reused",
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
                        **actual(case_lookup[cid], replacement, key, entry["arm"]),
                        **entry,
                        "status": "generated",
                        "edit": edit,
                        "control": control,
                    }
                rows.append(row)
                case_rows.append(row)
                if key in post:
                    case_vectors[key] = {"pre": pre[key], "post": post[key]}
            if last_case is not None:
                checkpoint_name = preflight.digest(repr(last_case).encode())
                checkpoint = destination / "case_checkpoints"
                checkpoint.mkdir(exist_ok=True)
                write_json(checkpoint / (checkpoint_name + ".json"), case_rows)
                save_tensor(case_vectors, checkpoint / (checkpoint_name + ".pt"))
        publish(complete=True)
        print(f"DONE structural SAE pipeline {phase}: {len(rows)} complete slots", flush=True)
        return destination
    except Exception as exc:
        publish(failure=type(exc).__name__)
        raise RuntimeError(
            "Structural_SAE_pipeline_failed_" + stage + "_" + type(exc).__name__
        ) from None
    finally:
        model = processor = sae = None
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
