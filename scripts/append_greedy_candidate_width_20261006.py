"""Prepare DEV positive-contrast prefix12/24/48 and all-positive candidate tests.

The original top6 selection is verified, not repeated. Complete ranks are
reconstructed with the original selector from recorded TopK activations and
verified decoder columns: no model inference, SAE download, target responses or
fresh outcomes enter ranking. All-positive is an independent prespecified rule,
not a fallback for an unavailable prefix48. Source66 cases and the source's exact
SYSTEM stay unchanged. Wider sets also change edit strength; improvement alone
does not establish cooperative features or a universal four-type mechanism.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.sae_type_intervention import (  # noqa: E402
    behavior_inventory,
    discover_type_features,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts import append_greedy_discovered_transfer_20261006 as legacy  # noqa: E402
from scripts import append_greedy_layer_discovery_20261006 as discovery  # noqa: E402
from scripts import append_greedy_layer_transfer_20261006 as newer  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import verified_payloads  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

LAYERS = (47, 55, 31, 39, 63)
PREFIXES = (12, 24, 48)
TYPES = ("premise", "role")
NORM_SCORE_REL_TOLERANCE = 5e-6
ROLE = "exploratory_development_candidate_width"
SOURCE_IDS = {
    layer: f"research_20261006_greedy_new_types_l{layer}_discovery" for layer in LAYERS
}
LEGACY_SYSTEM = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation."
)
LIMITATION = (
    "Outcome-informed DEV width diagnostic on the same source66 cases, not fresh or independent "
    "four-type confirmation. Original positive-contrast rank and behavioral gate are retained; "
    "prefix sizes and the separate all-positive rule are prespecified and never padded with "
    "nonpositive features. All-positive is not a substitute for an unavailable prefix48; "
    "identical banks and existing top6 are not rerun. Broader sets change edit norm as well "
    "as composition, so a gain alone "
    "does not show synergy or necessity. Matched random comparisons may be unavailable and "
    "must remain explicitly unavailable. Source cohort contains trap, clean and arithmetic "
    "controls but no separately constructed counterfactuals."
)


def sha256(content):
    return hashlib.sha256(content).hexdigest()


class ColumnDecoder:
    """Use verified archived columns without allocating the full 1.7GB decoder."""

    def __init__(self, columns):
        self.columns = columns

    def __getitem__(self, key):
        rows, feature = key
        if rows != slice(None) or feature not in self.columns:
            raise ValueError("Missing archived decoder column needed for source ranking")
        return self.columns[feature]


def reconstruct_rank(cohort, baselines, sparse, columns, original):
    """Reproduce all eligible positive contrasts and verify the archived top6."""
    inventory = behavior_inventory(cohort["pairs"], baselines,
                                   min_trap_lure=1, min_clean_correct=1)
    ranks = discover_type_features(
        cohort["pairs"], sparse, ColumnDecoder(columns), inventory,
        top_n=newer.WIDTH, min_group_support=1, require_behavior=True,
    )
    if set(ranks) != set(original):
        raise ValueError("Reconstructed rank source types differ from archived top6")
    for kind, ranked in ranks.items():
        source = original[kind]
        for field in ("source_type", "n_discovery_groups", "n_discovery_pairs",
                      "discovery_groups", "require_behavior", "min_group_support",
                      "n_eligible_features"):
            if ranked[field] != source.get(field):
                raise ValueError("Source positive-contrast rank metadata disagrees: " + kind)
        if source.get("top_n") != 6 or len(ranked["members"]) != source["n_eligible_features"]:
            raise ValueError("Expected an archived top6 selection and complete positive rank")
        prefix = ranked["members"][:6]
        if [m["feature_id"] for m in prefix] != [m["feature_id"] for m in source["members"]]:
            raise ValueError("Reconstructed positive-contrast top6 ordering changed")
        for new, old in zip(prefix, source["members"], strict=True):
            for field in ("positive_group_support", "n_discovery_groups"):
                if new[field] != old[field]:
                    raise ValueError("Source semantic group support changed")
            if new["mean_group_contrast"] != old["mean_group_contrast"]:
                raise ValueError("Reconstructed source positive contrast changed")
            # A stored contiguous column and the original strided matrix column
            # use different FP32 reduction orders. Contrasts/IDs remain exact.
            for field in ("decoder_norm", "selection_score"):
                if not math.isclose(new[field], old[field],
                                    rel_tol=NORM_SCORE_REL_TOLERANCE, abs_tol=1e-8):
                    raise ValueError("Reconstructed source contrast/norm/score changed")
    return ranks, inventory


def verified_source(root, layer, plan, state):
    if layer in (47, 55):
        source, config = legacy.verified_source(root, layer, plan, state)
    else:
        _, source = newer.verified_source(root, layer, plan, state)
        config = tomllib.loads(
            (root / ("experiments/configs/" + SOURCE_IDS[layer] + ".toml"))
            .read_text(encoding="utf-8")
        )
    run = root / source["source_run_directory"]
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    if receipt.get("scope") != "full" or not (run / "artifacts/decoder_directions.pt").is_file():
        raise legacy.SourceUnavailable("whole_rank_decoder_columns_not_collected_need_full_archive")
    values, hashes, receipt = verified_payloads(
        run, (*legacy.VERIFIED_FILES, "sparse_activations.json", "artifact_manifest.json",
              "behavior_inventory.json"),
    )
    current = root / ("experiments/configs/" + SOURCE_IDS[layer] + ".toml")
    if current.read_bytes() != (run / "config.toml").read_bytes():
        raise ValueError("Authoritative source configuration bytes changed")
    expected_system = LEGACY_SYSTEM if layer in (47, 55) else discovery.SYSTEM
    if (config["generation"]["system_prompt"] != expected_system
            or config["generation"]["max_new_tokens"] != 64
            or config["generation"].get("do_sample") is not False
            or config["generation"].get("num_beams") != 1
            or config["generation"]["seeds"] != [42]
            or config["sae"].get("top_n_per_type") != 6
            or config["sae"].get("min_group_support") != 1):
        raise ValueError("Source must retain its exact greedy top6 behavioral gate protocol")
    cohort = discovery.frozen_cohort(root)
    if values["original_cohort.json"] != cohort:
        raise ValueError("Source discovery is not the frozen common DEV cohort")
    decoder_file = run / "artifacts/decoder_directions.pt"
    decoder_bytes = decoder_file.read_bytes()
    remote = {r["name"]: r for r in values["artifact_manifest.json"]["files"]}
    recorded = remote.get("decoder_directions.pt", {})
    if (values["artifact_manifest.json"].get("job_returncode") != 0
            or recorded.get("sha256") != sha256(decoder_bytes)
            or recorded.get("size") != len(decoder_bytes)):
        raise ValueError("Archived decoder columns failed original remote manifest verification")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        if archive.read("decoder_directions.pt") != decoder_bytes:
            raise ValueError("Archived and unpacked decoder columns disagree")
    columns = torch.load(decoder_file, map_location="cpu", weights_only=True)
    if not isinstance(columns, dict) or any(
        type(fid) is not int or not 0 <= fid < newer.WIDTH
        or not isinstance(vector, torch.Tensor) or tuple(vector.shape) != (5120,)
        or vector.dtype != torch.float32 or not bool(torch.isfinite(vector).all())
        for fid, vector in columns.items()
    ):
        raise ValueError("Invalid archived decoder column dictionary")
    sparse = {case: {int(fid): float(value) for fid, value in items.items()}
              for case, items in values["sparse_activations.json"].items()}
    baseline = values["baselines.json"]
    if (len(baseline) != 66 or {r["case_id"] for r in baseline} != set(sparse)
            or any(len(items) != 50 or any(fid not in columns or not math.isfinite(value)
                                          for fid, value in items.items())
                   for items in sparse.values())):
        raise ValueError("Source rank requires all66 recorded TopK50 recipient activations")
    ranks, inventory = reconstruct_rank(
        cohort, baseline, sparse, columns, values["selected_features.json"]
    )
    if (inventory != values["behavior_inventory.json"]
            or inventory != values["summary.json"]["behavior_inventory"]):
        raise ValueError("Recomputed source behavior gate disagrees with archived inventory")
    proof = {
        **source, "source_job_id": SOURCE_IDS[layer],
        "source_config_sha256": sha256(current.read_bytes()),
        "source_archive_sha256": receipt["archive_sha256"],
        "source_sparse_activations_sha256": hashes["sparse_activations.json"],
        "source_decoder_columns_sha256": sha256(decoder_bytes),
        "source_discovery_system_prompt": expected_system,
        "source_system_protocol": "legacy" if layer in (47, 55) else "main",
        "whole_positive_rank_reconstructed": True, "source_top6_order_and_scores_verified": True,
        "source_behavior_gate_recomputed": True,
        "decoder_norm_score_relative_tolerance": NORM_SCORE_REL_TOLERANCE,
    }
    return config, ranks, proof


def prefix_selections(ranks):
    """Select fixed widths and independently all eligible positive contrasts."""
    selections, skipped = {}, []
    for kind in TYPES:
        ranking = ranks[kind]
        available = len(ranking["members"])
        for width in PREFIXES:
            if available < width:
                skipped.append({"source_type": kind, "requested_prefix": width,
                                "available_positive_features": available,
                                "reason": ("insufficient_positive_rank_no_padding"
                                           "_or_fullset_substitute")
                                })
                continue
            if width < available:
                last, following = (ranking["members"][i]["selection_score"]
                                   for i in (width - 1, width))
                uncertainty = 2 * NORM_SCORE_REL_TOLERANCE * max(abs(last), abs(following))
                if last - following <= uncertainty:
                    skipped.append({"source_type": kind, "requested_prefix": width,
                                    "available_positive_features": available,
                                    "reason": "prefix_boundary_within_fp32_norm_tolerance"})
                    continue
            key = f"{kind}__positive_prefix_{width}"
            selection = copy.deepcopy(ranking)
            selection.update(source_type=key, parent_type=kind, top_n=width,
                             members=copy.deepcopy(ranking["members"][:width]),
                             candidate_width=width, source_top_n=6,
                             selection_kind="prespecified_original_positive_rank_prefix")
            selections[key] = selection
        # This rule is fixed before any intervention outcome is inspected. An
        # insufficient prefix48 remains skipped even when this separate bank
        # contains every available positive feature (e.g. 42, not 48).
        if available <= 6:
            skipped.append({"source_type": kind, "requested_rule": "all_positive",
                            "available_positive_features": available,
                            "reason": "empty_or_existing_top6_bank_not_repeated"})
            continue
        duplicate = next((key for key, selection in selections.items()
                          if selection["parent_type"] == kind
                          and selection["members"] == ranking["members"]), None)
        if duplicate is not None:
            skipped.append({"source_type": kind, "requested_rule": "all_positive",
                            "available_positive_features": available,
                            "duplicate_bank": duplicate,
                            "reason": "identical_prespecified_prefix_bank_not_repeated"})
            continue
        key = f"{kind}__all_positive_{available}"
        selection = copy.deepcopy(ranking)
        selection.update(source_type=key, parent_type=kind, top_n=available,
                         candidate_width=available, source_top_n=6,
                         selection_kind="prespecified_all_positive_source_development",
                         all_positive_not_prefix_fallback=True)
        selections[key] = selection
    return selections, skipped


def build_inputs(root, plan, state):
    root = Path(root).resolve()
    files, jobs, skipped = {}, [], []
    for layer in LAYERS:
        try:
            source_config, ranks, source = verified_source(root, layer, plan, state)
        except legacy.SourceUnavailable as error:
            skipped.append({"layer": layer, "source_job_id": SOURCE_IDS[layer],
                            "reason": str(error)})
            continue
        selections, unsupported = prefix_selections(ranks)
        skipped.extend({"layer": layer, **item} for item in unsupported)
        if not selections:
            skipped.append({"layer": layer, "reason": "no_supported_prespecified_candidate_rule"})
            continue
        stem = f"experiments/assets/greedy_20261006_width_l{layer}"
        rank_path, bank_path = stem + "_full_rank.json", stem + "_bank.json"
        rank_payload = {"evaluation_role": ROLE, "source_provenance": source, "ranks": ranks,
                        "unsupported_prefixes": [r for r in unsupported
                                                  if "requested_prefix" in r],
                        "skipped_candidate_rules": unsupported,
                        "all_positive_prespecified": True,
                        "interpretation_limit": LIMITATION}
        files[rank_path] = json.dumps(rank_payload, ensure_ascii=False, indent=2) + "\n"
        bank = {"model_id": discovery.MODEL, "layer": layer, "sae_repo_id": discovery.SAE_REPO,
                "evaluation_role": ROLE, "selections": selections, "source_provenance": source,
                "prefixes_prespecified": list(PREFIXES), "all_positive_prespecified": True,
                "all_positive_not_prefix_fallback": True, "independent_final_test": False}
        files[bank_path] = json.dumps(bank, ensure_ascii=False, indent=2) + "\n"
        name = f"research_20261006_greedy_candidate_width_l{layer}"
        provenance = {
            **source, "cohort_path": discovery.COHORT_PATH,
            "cohort_sha256": discovery.COHORT_SHA256, "feature_bank_path": bank_path,
            "feature_bank_sha256": sha256(files[bank_path].encode("utf-8")),
            "source_full_rank_path": rank_path,
            "source_full_rank_sha256": sha256(files[rank_path].encode("utf-8")),
            "evaluation_role": ROLE, "feature_selection_allowed": False,
            "source_prefix_expansion_allowed": True, "feature_reranking_allowed": False,
            "all_positive_prespecified": True, "all_positive_not_prefix_fallback": True,
            "fresh_outcomes_read_for_selection": False, "independent_final_test": False,
            "independent_generalization": False, "type_universal_claim": False,
            "source_cases_reused_as_development": True, "has_counterfactual_cases": False,
            "source_target_system_prompt_identical": True, "interpretation_limit": LIMITATION,
        }
        config = {
            "run": {"name": name, "job": "sae_type_intervention"},
            "model": copy.deepcopy(source_config["model"]),
            "sae": {"repo_id": discovery.SAE_REPO, "operation": "suppress",
                    "feature_bank_path": bank_path, "fractions": [0.5, 1.0],
                    "encode_batch_size": 32, "random_seeds": [19101, 19102, 19103],
                    "random_match_attempts": 64},
            "generation": copy.deepcopy(source_config["generation"]),
            "probe": {"cohort_path": discovery.COHORT_PATH, "include_numeric_controls": True,
                      "include_transfer_probes": False, "evaluate_discovery": True,
                      "discovery_requires_behavior": False, "token_site": "last",
                      "evaluation_role": ROLE},
            "candidate_width": {"prespecified_prefixes": list(PREFIXES),
                                "all_positive_prespecified": True,
                                "all_positive_not_prefix_fallback": True,
                                "duplicate_banks_skipped": True,
                                "source_top6_repeated": False, "source_cases": 66,
                                "trap_cases": 30, "clean_cases": 30, "arithmetic_cases": 6,
                                "counterfactual_cases": 0,
                                "prefix_effect_confounded_with_edit_norm": True},
            "provenance": provenance,
            "colab": {"gpu": "G4"},
            "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                       "output_root": "/content/mindscopex_artifacts"},
        }
        path = "experiments/configs/" + name + ".toml"
        files[path] = discovery.render_toml(config)
        entry = job(name, path, LIMITATION, timeout=3600, dependencies=[SOURCE_IDS[layer]])
        entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                     expected_total_cases=66, expected_pair_cases=60, expected_arithmetic_cases=6,
                     expected_counterfactual_cases=0, source_top6_repeated=False,
                     expected_main_case_arms=66 * len(selections) * 2,
                     candidate_widths=list(PREFIXES), all_positive_prespecified=True,
                     all_positive_not_prefix_fallback=True, independent_final_test=False)
        jobs.append(entry)
    return files, jobs, skipped


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / newer.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan["deadline"] != state.get("deadline"):
        raise ValueError("Source queue/state deadlines disagree")
    files, additions, skipped = build_inputs(root, plan, state)
    newer.save_fixed_inputs(root, files)
    for entry in additions:
        validate_provenance_assets(
            tomllib.loads((root / entry["config"]).read_text(encoding="utf-8")), root
        )
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during preparation; retry the latest snapshot")
    validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
    if apply and additions:
        atomic_json(queue_path, updated)
    return {"applied": bool(apply and additions), "new_jobs": additions, "skipped": skipped,
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(updated["jobs"]),
            "prespecified_layers": list(LAYERS), "prespecified_prefixes": list(PREFIXES),
            "all_positive_prespecified": True, "all_positive_not_prefix_fallback": True,
            "evaluation_role": ROLE, "independent_final_test": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / newer.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / newer.STATE_PATH)
    parser.add_argument("--apply", action="store_true",
                        help="Explicitly append five DEV width jobs")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, state_path=args.state, apply=args.apply),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
