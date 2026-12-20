"""Pure OFF-only own-layer SAE banks for the complete frozen 100-input source.

Preparation audits the original FULL once and encodes each layer's 100 states
once. Runtime consumes only sealed assets, anchors and code, never local history.
This module does not write queues, start models, download weights or select layers.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import layer_data_sae_intervention_20261007 as science  # noqa: E402
from scripts import prepare_layer_data_causal_screen_20261007 as source  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen  # noqa: E402

JOB_PATH = "experiments/jobs/layer_data_sae_intervention_20261007.py"
SCRIPT_PATH = "scripts/prepare_layer_data_sae_intervention_20261007.py"
AUDIT_PATH = "scripts/audit_layer_data_sae_intervention_20261007.py"
SOURCE_RUN = "results/runs/20261007-225956_research_20261007_layer_data_27b_00f6f7a7240d"
SOURCE_NAME = "research_20261007_layer_data_27b_00f6f7a7240d"
SOURCE_ARCHIVE_SHA = "0260648e7ed20ab8880da6115c231bf4e3dbdb5a7f0834ba9910c13ff96812fd"
ASSET_PATH, ASSET_SHA = source.DATASET_PATH, source.DATASET_SHA
LAYERS = (47, 55, 63)
GROUPS = ("fresh_route", "fresh_warranty", "known_premise_pooled")
JOB_ORDER = (
    (55, "known_premise_pooled"),
    (47, "known_premise_pooled"),
    (55, "fresh_route"),
    (47, "fresh_route"),
    (55, "fresh_warranty"),
    (47, "fresh_warranty"),
    (63, "known_premise_pooled"),
    (63, "fresh_route"),
    (63, "fresh_warranty"),
)
GATE = "OFF_wrong_trap_clean_correct_reasoning_unverified"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
core, own, base_builder = frozen.core, frozen.own, frozen.base_builder
typed_equal, tensor_digest = frozen.typed_equal, frozen.tensor_digest
tensor_tree_equal, encoded, digest = frozen.tensor_tree_equal, frozen.encoded, frozen.planner.digest
render_toml, ANCHOR_KEYS, REQUIRED = frozen.render_toml, frozen.ANCHOR_KEYS, frozen.REQUIRED
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            AUDIT_PATH,
            ASSET_PATH,
            "scripts/prepare_layer_data_causal_screen_20261007.py",
            "experiments/jobs/layer_data_causal_screen_20261007.py",
            *source.SOURCE_CLOSURE,
            *frozen.SOURCE_CLOSURE,
        )
    )
)


def verify_frozen_support(root=ROOT):
    frozen.verify_frozen_support(root)
    science.verify_frozen_execution(root)
    if core.file_sha(Path(root) / ASSET_PATH) != ASSET_SHA:
        raise ValueError("Original_layer_data100_asset_changed")
    return True


def read_source(*, root=ROOT):
    """One genuine original FULL science audit, no SAE/model loading."""
    root = Path(root).resolve()
    verify_frozen_support(root)
    run = root / SOURCE_RUN
    proof = source.audit_run(run, root=root)
    saved = json.loads((run / "analysis.json").read_bytes())
    if (
        not typed_equal(proof, saved)
        or proof["status"] != source.STATUS
        or proof["archive_sha256"] != SOURCE_ARCHIVE_SHA
        or proof["run_name"] != SOURCE_NAME
    ):
        raise ValueError("Exact_original_scientific_FULL_source_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    _, case_list, manifest = source.load_inputs(config, root=root)
    cases = {c["case_id"]: c for c in case_list}
    raw_rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    rows = {r["case_id"]: r for r in raw_rows}
    runtime = json.loads((run / "artifacts/runtime.json").read_bytes())
    snapshot = runtime["loaded_initial_weight_snapshot"]
    model_proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    if (
        len(case_list) != 100
        or len(cases) != 100
        or len(raw_rows) != 100
        or set(rows) != set(cases)
        or manifest["id"] != core.MODEL
        or not isinstance(snapshot, dict)
        or snapshot.get("head_dtype") != "torch.bfloat16"
        or not typed_equal(snapshot, runtime["final_weight_snapshot"])
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(runtime["restoration"].get("snapshot"), snapshot)
        or not typed_equal(runtime["model_proof"], model_proof)
    ):
        raise ValueError("100_actual_OFF_and_source_whole_named_weights_required")
    cache = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    if set(cache) != set(cases):
        raise ValueError("Source_cache_keys_are_exact_caseIDs_not_generic_OFF_suffix")
    for cid, state in cache.items():
        row = rows[cid]
        if (
            set(state) != {"residuals", "head_input"}
            or set(state["residuals"]) != set(range(64))
            or row["enable_thinking"] is not False
            or not typed_equal(row["generation_calls"], 1)
            or row["captured_residual_layers"] != list(range(64))
        ):
            raise ValueError("Actual100_OFF_all64_native_captures_required")
        source.checked_state(state["head_input"], 5120)
        if tensor_digest(state["head_input"]) != row["first_head_input_sha256"]:
            raise ValueError("Source_actual_head_input_SHA_changed")
        for layer in LAYERS:
            source.checked_state(state["residuals"][layer], 5120)
            if tensor_digest(state["residuals"][layer]) != row["residual_sha256"][str(layer)]:
                raise ValueError("Own_layer_actual_source_h0_SHA_changed")
    record = {
        "run_directory": SOURCE_RUN,
        "job_id": SOURCE_NAME,
        "archive_sha256": proof["archive_sha256"],
        "source_zip_sha256": proof["source_archive_sha256"],
        "config_sha256": core.file_sha(run / "config.toml"),
        "analysis_sha256": core.file_sha(run / "analysis.json"),
        "collection_receipt_sha256": core.file_sha(run / "collection_receipt.json"),
        "full_file_sha256": proof["file_sha256"],
        "whole_source_cases": 100,
        "actual_OFF_baselines": 100,
        "scientific_status": proof["status"],
        "source_named_snapshot_available": True,
        "original_workflow_modified": False,
        "SAE_source_interventions_used_for_fit": False,
    }
    return record, cases, rows, cache, model_proof, snapshot, manifest


def eligible_pairs(cases, rows):
    """OFF-only observed opportunities; all heldout/CF/normal states are non-fit."""
    units = defaultdict(dict)
    for cid, case in cases.items():
        if case["condition"] in {"trap", "clean"}:
            condition = case["condition"]
            if condition in units[case["pair_id"]]:
                raise ValueError("Unique_source_pair_condition_required")
            units[case["pair_id"]][condition] = cid
    result = []
    for pid, unit in sorted(units.items()):
        if set(unit) != {"trap", "clean"}:
            raise ValueError("Whole_original_trap_clean_pairs_required")
        trap_id, clean_id = unit["trap"], unit["clean"]
        trap, clean = cases[trap_id], cases[clean_id]
        tr, cr = rows[trap_id], rows[clean_id]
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
                "trap_case_id": trap_id,
                "clean_case_id": clean_id,
                "semantic_group": trap["semantic_group"],
                "source_split": trap["split"],
                "primary_type": "premise",
                "trap_OFF_label": tr["answer_label"],
                "gate": GATE,
                "reasoning_solvability_verified": False,
            }
        )
    return result


def group_pairs(cases, rows):
    eligible = eligible_pairs(cases, rows)
    result = {
        "fresh_route": [
            p
            for p in eligible
            if p["pair_id"] == "layerdata1007_route_v02" and p["source_split"] == "DISC"
        ],
        "fresh_warranty": [
            p
            for p in eligible
            if p["pair_id"] == "layerdata1007_warranty_v02" and p["source_split"] == "DISC"
        ],
        "known_premise_pooled": [p for p in eligible if p["source_split"] == "exploratory_probe"],
    }
    return result


def select_banks(pairs, encodings, layer, group):
    """Equal-family means; no heldout/causal observations and no best-family search."""
    own.checked_layers((layer,))
    if group not in GROUPS or not pairs:
        raise ValueError("Prespecified_nonempty_OFF_only_bank_group_required")
    ids = {p[k] for p in pairs for k in ("trap_case_id", "clean_case_id")}
    if (
        set(encodings) != ids
        or len({p["pair_id"] for p in pairs}) != len(pairs)
        or any(
            p["source_split"] not in {"DISC", "exploratory_probe"} or p["gate"] != GATE
            for p in pairs
        )
        or any(not typed_equal(e.get("layer_zero_based"), layer) for e in encodings.values())
    ):
        raise ValueError("Exactly_eligible_own_layer_trap_clean_encodings_required")
    deltas, candidates = [], set()
    for pair in pairs:
        trap = core.sparse_mapping(encodings[pair["trap_case_id"]])
        clean = core.sparse_mapping(encodings[pair["clean_case_id"]])
        if any(fid >= 81920 for fid in trap.keys() | clean.keys()):
            raise ValueError("Own_27B_SAE_feature_ID_range_required")
        delta = {
            fid: value - max(0.0, clean.get(fid, 0.0)) for fid, value in trap.items() if value > 0
        }
        candidates.update(delta)
        deltas.append((pair["semantic_group"], delta))
    families = sorted({p["semantic_group"] for p in pairs})

    def rank(selected_families):
        ranked = []
        for fid in sorted(candidates):
            means = []
            for family in selected_families:
                values = [d.get(fid, 0.0) for f, d in deltas if f == family]
                means.append(
                    {
                        "semantic_group": family,
                        "mean_positive_difference": math.fsum(values) / len(values),
                    }
                )
            support = sum(r["mean_positive_difference"] > 0 for r in means)
            mean = math.fsum(r["mean_positive_difference"] for r in means) / len(means)
            ranked.append(
                {
                    "feature_id": fid,
                    "positive_family_support": support,
                    "positive_family_fraction": support / len(selected_families),
                    "equal_family_mean_difference": mean,
                    "family_means": means,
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

    used = families
    minimum = 2 if len(used) >= 2 else 1
    ranked = rank(used)
    qualified = [
        r
        for r in ranked
        if r["positive_family_support"] >= minimum and r["equal_family_mean_difference"] > 0
    ]
    fallback = False
    if not qualified and len(families) >= 2:
        # Prespecified lexical lineage, never the largest contrast or best outcome.
        used, minimum, fallback = families[:1], 1, True
        ranked = rank(used)
        qualified = [
            r
            for r in ranked
            if r["positive_family_support"] >= 1 and r["equal_family_mean_difference"] > 0
        ]
    used_pairs = [p for p in pairs if p["semantic_group"] in used]
    banks, seen = [], {}
    scope = "type_common_OFF_contrast_candidate" if len(used) >= 2 else "family_exploratory"
    for width in (8, 24):
        features = tuple(r["feature_id"] for r in qualified[:width])
        if not features:
            continue
        if features in seen:
            seen[features]["requested_widths"].append(width)
            continue
        bank = {
            "bank_id": f"L{layer}_{group}_n{len(features)}",
            "primary_type": "premise",
            "gate": GATE,
            "scope": scope,
            "layer_zero_based": layer,
            "feature_IDs_copied_from_other_layer": False,
            "feature_ids": list(features),
            "requested_widths": [width],
            "actual_width": len(features),
            "eligible_pair_ids": [p["pair_id"] for p in used_pairs],
            "all_eligible_pairs": len(pairs),
            "all_eligible_families": len(families),
            "used_fit_pair_ids": [p["pair_id"] for p in used_pairs],
            "used_fit_semantic_groups": used,
            "coefficient_policy": "current_recipient_positive_retained_TopK_only",
            "causal_effect_tested": False,
        }
        banks.append(bank)
        seen[features] = bank
    return {
        "bank_group": group,
        "banks": banks,
        "ranked_features": ranked,
        "eligible_pairs": pairs,
        "eligible_pair_count": len(pairs),
        "eligible_family_count": len(families),
        "used_fit_semantic_groups": used,
        "used_fit_pair_ids": [p["pair_id"] for p in used_pairs],
        "nominal_pooled_group_fallback_to_single_family": fallback,
        "trap_OFF_designated_foil_pairs": sum(p["trap_OFF_label"] == "lure" for p in pairs),
        "trap_OFF_OTHER_pairs": sum(p["trap_OFF_label"] == "other" for p in pairs),
        "scope": scope,
        "positive_supported_candidates": len(qualified),
        "selection_recipe": {
            "fit": "eligible_OFF_trap_clean_only",
            "gate": GATE,
            "rank": [
                "positive_family_support_desc",
                "equal_family_mean_difference_desc",
                "feature_ID_asc",
            ],
            "minimum_family_support": minimum,
            "requested_widths": [8, 24],
            "fallback": "first_lexical_eligible_lineage_only_if_pool_has_zero",
            "CF_HELD_numeric_or_ON_used": False,
            "causal_outcomes_read": False,
            "padding_allowed": False,
            "optimum_layer_claim": False,
        },
    }


def run_name_for(asset):
    identity = digest(encoded({k: v for k, v in asset.items() if k != "run_name"}))[:12]
    return science.PREFIX + f"L{asset['layer_zero_based']}_{asset['bank_group']}_{identity}"


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = base_builder.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    config["probe"]["layer_zero_based"] = asset["layer_zero_based"]
    config["causal"].update(
        stage="discovery_causal",
        max_unique_inputs=100,
        paired_CF_inputs=100,
        maximum_condition_slots=len(science.base.planned_attempts(asset["cases"], asset["banks"])),
        bank_group=asset["bank_group"],
        encoder_algorithm=asset["encoder_algorithm"],
        OFF_only_discovery=True,
        reasoning_success_required=False,
        metadata_family_protocol=science.FAMILY_PROTOCOL,
        source_named_weight_snapshot_available=True,
        source_named_weight_snapshot_matched=False,
        source_named_weight_snapshot_runtime_match_required=True,
        historical_named_snapshot_claimed=True,
        whole100_FULL_required=True,
        RD_norm_reference_arm="K24",
        recipient_condition_routing=False,
    )
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    layer = asset["layer_zero_based"]
    own.checked_layers((layer,))
    if (
        asset["evaluation_role"] != science.ROLE
        or not typed_equal(asset["alpha"], 1.25)
        or asset["metadata_family_protocol"] != science.FAMILY_PROTOCOL
        or asset["behavior_gate"] != GATE
        or asset["bank_group"] not in GROUPS
        or asset["dataset_sha256"] != ASSET_SHA
        or asset["asset_path"] != ASSET_PATH
        or asset["stage"] != "discovery_causal"
        or asset["reasoning_solvability_verified"] is not False
        or asset["CF_or_HELD_or_numeric_used_for_fit"] is not False
        or asset["feature_selection_allowed"] is not False
        or asset["heldout_reranking_allowed"] is not False
        or asset["source_named_weight_snapshot_available"] is not True
        or not isinstance(asset["source_named_weight_snapshot"], dict)
        or asset["source_named_weight_snapshot"].get("head_dtype") != "torch.bfloat16"
        or not typed_equal(asset["encoder_protocol"], own.encoder_protocol(layer, root=root))
        or asset["encoder_algorithm"] != asset["encoder_protocol"]["algorithm"]
        or asset["run_name"] != run_name_for(asset)
        or asset["HELD_CF_numeric_encodings_used_for_fit"] is not False
        or asset["application_encoding_selection_policy"]
        != "all100_encoded_once_eligible_trap_clean_subset_only_fits"
    ):
        raise ValueError("Exact_layer_data_OFF_only_all100_protocol_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    literal = source.native.cases_from_asset(json.loads((Path(root) / ASSET_PATH).read_bytes()))
    if (
        len(asset["cases"]) != 100
        or not typed_equal(asset["cases"], literal)
        or len(cases) != 100
        or set(asset["source_OFF_rows"]) != set(cases)
    ):
        raise ValueError("Original100_all_metadata_and_prompts_must_remain_exact")
    eligible = group_pairs(cases, asset["source_OFF_rows"])[asset["bank_group"]]
    fit_ids = {p[k] for p in eligible for k in ("trap_case_id", "clean_case_id")}
    if set(asset["source_fit_encodings"]) != fit_ids:
        raise ValueError("Only_current_eligible_trap_clean_states_may_fit")
    selection = select_banks(eligible, asset["source_fit_encodings"], layer, asset["bank_group"])
    if (
        not typed_equal(selection, asset["selection"])
        or not typed_equal(selection["banks"], asset["banks"])
        or asset["fit_pair_ids"] != selection["used_fit_pair_ids"]
        or asset["tested_pair_ids"] != sorted({c["pair_id"] for c in literal})
    ):
        raise ValueError("Frozen_bank_fit_or_all100_application_inventory_changed")
    science.base.bank_arms(asset["banks"])
    ids = sorted({fid for b in asset["banks"] for fid in b["feature_ids"]})
    if (
        set(anchors) != ANCHOR_KEYS
        or not typed_equal(anchors["layer_zero_based"], layer)
        or anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or anchors["decoder_vectors"].dtype != torch.float32
        or anchors["decoder_vectors"].shape != (5120, len(ids))
        or not bool(torch.isfinite(anchors["decoder_vectors"]).all())
        or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]
        or set(anchors["h0_by_case"]) != set(cases)
        or set(anchors["head_input_by_case"]) != set(cases)
        or set(asset["source_h0_sha256"]) != set(cases)
        or not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions())
    ):
        raise ValueError("Exact_all100_native_h0_head_decoder_RD_anchors_required")
    for cid in cases:
        h0, head = anchors["h0_by_case"][cid], anchors["head_input_by_case"][cid]
        science.base.checked_vector(h0, torch.bfloat16)
        science.base.checked_vector(head, torch.bfloat16)
        if (
            tensor_digest(h0) != asset["source_h0_sha256"][cid]
            or tensor_digest(head) != asset["source_OFF_rows"][cid]["first_head_input_sha256"]
        ):
            raise ValueError("Actual_source_recipient_state_SHA_changed")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    manifest = own.load_manifest(root)
    entry = next(e for e in manifest["layers"] if e["layer"] == layer)
    for key, expected in (
        ("repo_id", manifest["repo_id"]),
        ("revision", manifest["revision"]),
        ("filename", entry["filename"]),
        ("file_sha256", entry["lfs_sha256"]),
        ("layer_zero_based", layer),
    ):
        if not typed_equal(asset["sae_checkpoint_receipt"].get(key), expected):
            raise ValueError("Own_layer_official_SAE_namespace_changed")
    if asset["source_evidence"]["archive_sha256"] != SOURCE_ARCHIVE_SHA:
        raise ValueError("Exact_original_source_FULL_archive_required")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    """History-free remote model entry: sealed input/code verification only."""
    verify_frozen_support(root)
    p = config["provenance"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Sealed_layer_data_SAE_inputs_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_native_OFF64_SAE_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE) or any(
        core.file_sha(Path(root) / path) != sha for path, sha in asset["source_code_sha256"].items()
    ):
        raise ValueError("Frozen_full_SAE_execution_source_closure_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def source_cases(asset, *, root=ROOT, plan=None, state=None):
    record, cases, rows, cache, proof, snapshot, _ = read_source(root=root)
    if (
        not typed_equal(record, asset["source_evidence"])
        or not typed_equal(proof, asset["source_model_regime"]["model_proof"])
        or not typed_equal(snapshot, asset["source_named_weight_snapshot"])
    ):
        raise ValueError("Original100_FULL_model_and_source_named_snapshot_changed")
    layer = asset["layer_zero_based"]
    return (
        cases,
        rows,
        {cid: c["residuals"][layer] for cid, c in cache.items()},
        {cid: c["head_input"] for cid, c in cache.items()},
    )


def verify_scanner_link(asset, anchors, *, root=ROOT):
    validate_asset_anchors(asset, anchors, root=root)
    cases, rows, h0s, heads = source_cases(asset, root=root)
    if (
        not typed_equal(asset["cases"], list(cases.values()))
        or not typed_equal(asset["source_OFF_rows"], rows)
        or not tensor_tree_equal(h0s, anchors["h0_by_case"])
        or not tensor_tree_equal(heads, anchors["head_input_by_case"])
    ):
        raise ValueError("Actual_FULL_all100_native_source_anchors_changed")
    return True


def verify_bank_fit(asset, anchors, sae, receipt, *, root=ROOT):
    layer = asset["layer_zero_based"]
    if not typed_equal(receipt, asset["sae_checkpoint_receipt"]) or sae.layer != layer:
        raise ValueError("Actual_own_SAE_namespace_changed")
    fit = {
        cid: own.canonical_layer_encode(anchors["h0_by_case"][cid], sae)
        for cid in sorted(asset["source_fit_encodings"])
    }
    pairs = group_pairs({c["case_id"]: c for c in asset["cases"]}, asset["source_OFF_rows"])[
        asset["bank_group"]
    ]
    if (
        not typed_equal(fit, asset["source_fit_encodings"])
        or not typed_equal(select_banks(pairs, fit, layer, asset["bank_group"]), asset["selection"])
        or not torch.equal(anchors["decoder_vectors"], sae.W_dec[:, anchors["feature_ids"]])
        or not torch.equal(anchors["decoder_bias"], sae.b_dec)
    ):
        raise ValueError("Original_DISC_only_OFF_bank_numeric_reconstruction_changed")
    return True


def build_inputs(*, checkpoint_paths=None, layers=LAYERS, root=ROOT):
    """Returns immutable bytes/jobs/info; never saves files or touches a GPU."""
    root = Path(root).resolve()
    requested = own.checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if set(paths) - set(requested):
        raise ValueError("Unrequested_SAE_layer_checkpoint")
    record, cases, rows, cache, proof, snapshot, model_manifest = read_source(root=root)
    groups = group_pairs(cases, rows)
    manifest = own.load_manifest(root)
    code_sha = {p: core.file_sha(root / p) for p in SOURCE_CLOSURE}
    files, jobs, waiting = {}, [], []
    all_cases = list(cases.values())
    heads = {cid: state["head_input"].clone() for cid, state in cache.items()}
    random_directions = science.base.frozen_random_directions()
    for layer in requested:
        if layer not in paths:
            from huggingface_hub import hf_hub_download

            entry = next(e for e in manifest["layers"] if e["layer"] == layer)
            try:
                paths[layer] = hf_hub_download(
                    manifest["repo_id"],
                    entry["filename"],
                    revision=manifest["revision"],
                    local_files_only=True,
                )
            except FileNotFoundError:
                waiting.append({"layer": layer, "reason": "local_checkpoint_missing"})
                continue
        sae, pin = own.load_local_layer_sae(paths[layer], layer, manifest)
        h0s = {cid: state["residuals"][layer].clone() for cid, state in cache.items()}
        # Held/CF/normal encodings are application records, never passed to fit.
        all_encodings = {cid: own.canonical_layer_encode(h0s[cid], sae) for cid in sorted(cases)}
        for group in GROUPS:
            pairs = groups[group]
            if not pairs:
                waiting.append(
                    {
                        "layer": layer,
                        "bank_group": group,
                        "reason": "no_OFF_behavior_eligible_pairs",
                    }
                )
                continue
            fit_ids = {p[k] for p in pairs for k in ("trap_case_id", "clean_case_id")}
            fit = {cid: all_encodings[cid] for cid in sorted(fit_ids)}
            selection = select_banks(pairs, fit, layer, group)
            if not selection["banks"]:
                waiting.append(
                    {
                        "layer": layer,
                        "bank_group": group,
                        "reason": "no_positive_supported_features",
                    }
                )
                continue
            ids = sorted({fid for b in selection["banks"] for fid in b["feature_ids"]})
            asset = {
                "schema_version": 1,
                "run_name": "pending_content_identity",
                "evaluation_role": science.ROLE,
                "metadata_family_protocol": science.FAMILY_PROTOCOL,
                "stage": "discovery_causal",
                "layer_zero_based": layer,
                "bank_group": group,
                "bundle_id": f"layer_data_L{layer}_{group}",
                "banks": selection["banks"],
                "selection": selection,
                "bank_scope": selection["scope"],
                "primary_type": "premise",
                "behavior_gate": GATE,
                "alpha": science.ALPHA,
                "encoder_protocol": own.encoder_protocol(layer, root=root),
                "encoder_algorithm": own.encoder_protocol(layer, root=root)["algorithm"],
                "cases": all_cases,
                "source_OFF_rows": rows,
                "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in sorted(cases)},
                "source_fit_encodings": fit,
                "application_all100_encodings_sha256": digest(encoded(all_encodings)),
                "HELD_CF_numeric_encodings_used_for_fit": False,
                "application_encoding_selection_policy": (
                    "all100_encoded_once_eligible_trap_clean_subset_only_fits"
                ),
                "source_model_regime": {
                    "key": "source_named_FULL:" + digest(encoded(snapshot)),
                    "model_proof": proof,
                    "cross_regime_pooling_allowed": False,
                },
                "source_named_weight_snapshot": snapshot,
                "source_named_weight_snapshot_available": True,
                "source_named_weight_snapshot_matched": False,
                "historical_named_snapshot_claimed": True,
                "model_manifest": model_manifest,
                "sae_checkpoint_receipt": pin,
                "decoder_sha256": tensor_digest(sae.W_dec[:, ids].contiguous()),
                "source_code_sha256": code_sha,
                "source_runs": [record],
                "source_evidence": record,
                "original_DISC_pair_ids": selection["used_fit_pair_ids"],
                "fit_pair_ids": selection["used_fit_pair_ids"],
                "tested_pair_ids": sorted({c["pair_id"] for c in all_cases}),
                "feature_selection_allowed": False,
                "heldout_reranking_allowed": False,
                "whole100_FULL_required": True,
                "all_source_cases_FULL_verified": True,
                "reasoning_solvability_verified": False,
                "CF_or_HELD_or_numeric_used_for_fit": False,
                "recipient_condition_routing": False,
                "interpretation_limit": science.LIMIT,
                "dataset_sha256": ASSET_SHA,
                "asset_path": ASSET_PATH,
            }
            asset["run_name"] = run_name_for(asset)
            anchors = {
                "layer_zero_based": layer,
                "h0_by_case": h0s,
                "head_input_by_case": heads,
                "feature_ids": torch.tensor(ids, dtype=torch.long),
                "decoder_vectors": sae.W_dec[:, ids].clone().contiguous(),
                "decoder_bias": sae.b_dec.clone(),
                "RD_directions": random_directions,
            }
            validate_asset_anchors(asset, anchors, root=root)
            name = asset["run_name"]
            ap, pp, cp = (
                "experiments/" + folder + "/" + name + suffix
                for folder, suffix in (("assets", ".json"), ("assets", ".pt"), ("configs", ".toml"))
            )
            raw, buffer = encoded(asset), io.BytesIO()
            torch.save(anchors, buffer)
            pt = buffer.getvalue()
            if (root / pp).exists():
                old = (root / pp).read_bytes()
                if not tensor_tree_equal(torch.load(io.BytesIO(old), weights_only=True), anchors):
                    raise ValueError("Existing_layer_data_SAE_anchors_immutable")
                pt = old
            config = config_for(asset, ap, raw, pp, pt)
            proposed = {ap: raw, pp: pt, cp: render_toml(config).encode()}
            for path, payload in proposed.items():
                if (root / path).exists() and (root / path).read_bytes() != payload:
                    raise ValueError("Existing_same_name_SAE_inputs_immutable")
            files.update(proposed)
            entry = frozen.job(name, cp, science.LIMIT, timeout=10800)
            nslots = len(science.base.planned_attempts(all_cases, selection["banks"]))
            entry.update(
                model_id=core.MODEL,
                layer_zero_based=layer,
                bank_group=group,
                evaluation_role=science.ROLE,
                expected_unique_inputs=100,
                expected_baselines=100,
                expected_condition_slots=nslots,
                max_attempts=1,
                collection_timeout_seconds=600,
                max_collection_attempts=3,
                min_remaining_seconds=1800,
                feature_selection_allowed=False,
                source_full_preconditions_validated_at_prepare=True,
                reasoning_success_required=False,
            )
            entry["analysis"] = [
                {
                    "argv": [CPU_PYTHON, AUDIT_PATH, "--analyze-run", "{run_dir}"],
                    "timeout_seconds": 3600,
                }
            ]
            jobs.append(entry)
        del sae, all_encodings
        gc.collect()
    jobs.sort(key=lambda job: JOB_ORDER.index((job["layer_zero_based"], job["bank_group"])))
    return (
        files,
        jobs,
        {
            "status": "pure_layer_data_SAE_OFF_only_proposal" if jobs else "waiting_no_candidates",
            "proposals": len(jobs),
            "layers": list(requested),
            "bank_groups": list(GROUPS),
            "waiting": waiting,
            "planned_conditions": sum(j["expected_condition_slots"] for j in jobs),
            "unique_inputs_per_job": 100,
            "source_FULL_audits_per_prepare": 1,
            "canonical_encodings_per_present_layer": 100,
            "SAE_checkpoint_downloads": 0,
            "GPU_calls": 0,
            "queue_writes": 0,
            "input_writes": 0,
            "proposed_files": [
                {"path": p, "sha256": digest(b), "bytes": len(b)} for p, b in files.items()
            ],
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-all", action="store_true", help="pure proposal, no file writes")
    parser.add_argument("--wsl-sae-root", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=list(LAYERS))
    args = parser.parse_args(argv)
    paths = (
        None
        if args.wsl_sae_root is None
        else {layer: args.wsl_sae_root / f"layer{layer}.sae.pt" for layer in args.layers}
    )
    _, _, info = build_inputs(checkpoint_paths=paths, layers=args.layers)
    print(json.dumps(info, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
