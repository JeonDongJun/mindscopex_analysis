"""Read-only, FULL-source behavioral gates for a later matched 27B SAE study.

This is a planner, not a feature fitter or a GPU/queue launcher. The existing
source auditor is mandatory; cached summaries or partial checkpoints never
substitute for FULL verification. Hypothesized-foil and OTHER gates remain apart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
MODEL = "Qwen/Qwen3.5-27B"
LAYERS = (47, 55, 63)
TYPES = ("relation", "premise", "role", "familiar")
SAE = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
BLOCK = "model.language_model.layers.{layer}"
TARGETED_JOB = "targeted_multimodel_behavior"
STRUCTURAL_JOB = "greedy_structural_numeric_screen_27b"
ASSETS = {
    "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json":
        "4d35ccc1266538711d3593b655425abd5b679c09ba4093e0dce55c772dcd519c",
    "experiments/assets/targeted_type_expansion_20261007_v2.json":
        "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051",
}
SHA = re.compile(r"[0-9a-f]{64}\Z")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")
LIMITS = [
    "Known synthetic development data; no independent final benchmark.",
    "Whole-family heldout within this development cohort is not external validation.",
    "Declared semantic lineages are not proven independent cognitive mechanisms.",
    "One greedy OFF/ON trial establishes an observed gate, not stochastic reliability.",
    "A designated foil was a hypothesis before this trial; OTHER is not relabeled lure.",
    "Eligible family counts are behavioral support, not shared SAE feature evidence.",
    "No features have been encoded, ranked, fitted, edited or selected by this planner.",
    "Model-regime partitions are not pooled merely because their model ID matches.",
]


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def typed_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            typed_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            typed_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def numeric(text):
    if type(text) is not str or not NUMBER.fullmatch(text.strip()):
        raise ValueError("Native_whole_numeric_label_required")
    value = Decimal(text.strip())
    if not value.is_finite():
        raise ValueError("Finite_numeric_label_required")
    return value


def numeric_generated_output(text):
    """Match native scoring: remove ONLY repeated trailing Qwen stop markers."""
    if type(text) is not str:
        raise ValueError("Actual_generated_text_required")
    raw = text.strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if raw.endswith(marker):
                raw = raw[:-len(marker)].strip()
                break
        else:
            return numeric(raw)


def repository_run(run_dir, root):
    root = Path(root).resolve()
    supplied = Path(run_dir)
    run = (supplied if supplied.is_absolute() else root / supplied).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Repository_results_run_required")
    return run


def audit_source(run, *, root=ROOT, plan=None, state=None):
    """Call scientific auditors only; never --analyze-run or model code."""
    config = tomllib.loads((Path(run) / "config.toml").read_text(encoding="utf8"))
    job = config.get("run", {}).get("job")
    if config.get("model", {}).get("id") != MODEL:
        raise ValueError("Matched_27B_only_no_Base_Post_transplant")
    if job == TARGETED_JOB:
        from scripts import append_targeted_multimodel_behavior_20261007 as source

        return source.audit_run(run, root=root)
    if job == STRUCTURAL_JOB and config.get("probe", {}).get("chunk") in (1, 2, 3):
        from scripts import append_greedy_structural_numeric_screen_27b_20261006 as source

        return source.audit_run(run, root=root, plan=plan, state=state)
    raise ValueError("Supported_behavior_source_required_not_bridge_or_SAE")


def _asset_path(config):
    path = config.get("probe", {}).get("cohort_path")
    if config["run"]["job"] == STRUCTURAL_JOB:
        path = next(iter(ASSETS))
    if path not in ASSETS:
        raise ValueError("Frozen_supported_cohort_path_required")
    return path


def validate_asset(asset):
    """The family split is checked over the whole asset, not just the current shard."""
    cases = asset.get("cases") if type(asset) is dict else None
    if type(cases) is not list or not cases:
        raise ValueError("Whole_frozen_case_inventory_required")
    seen, group_splits, pairs = set(), defaultdict(set), defaultdict(dict)
    for case in cases:
        if type(case) is not dict or any(type(case.get(k)) is not str or not case[k]
                                      for k in ("case_id", "pair_id", "primary_type",
                                                "semantic_group", "condition", "split")):
            raise ValueError("Typed_case_metadata_required")
        cid = case["case_id"]
        if cid in seen or case["primary_type"] not in TYPES:
            raise ValueError("Unique_case_and_supported_type_required")
        seen.add(cid)
        numeric(case["correct_answer"])
        if numeric(case["correct_answer"]) == numeric(case["lure_answer"]):
            raise ValueError("Distinct_designated_foil_required")
        condition = case["condition"]
        if condition in ("trap", "clean"):
            if case["split"] not in ("discovery", "internal_heldout_development"):
                raise ValueError("Whole_family_development_split_required")
            group_splits[case["semantic_group"]].add(case["split"])
            if condition in pairs[case["pair_id"]]:
                raise ValueError("Duplicate_pair_condition")
            pairs[case["pair_id"]][condition] = case
        elif condition in ("counterfactual", "counterfactual_1", "counterfactual_2"):
            if case["split"] != "safety_only":
                raise ValueError("Counterfactuals_are_safety_only")
        else:
            raise ValueError("Unknown_case_condition")
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("Semantic_family_leak_between_discovery_and_holdout")
    for pair in pairs.values():
        if set(pair) != {"trap", "clean"}:
            raise ValueError("Complete_same_answer_pair_required")
        trap, clean = pair["trap"], pair["clean"]
        for field in ("pair_id", "primary_type", "semantic_group", "split",
                      "correct_answer", "lure_answer"):
            if not typed_equal(trap[field], clean[field]):
                raise ValueError("Trap_clean_identity_or_same_answer_mismatch")
        facts = "factual_sentences" if "factual_sentences" in trap else "facts"
        if facts not in trap or not typed_equal(trap[facts], clean.get(facts)):
            raise ValueError("Trap_clean_fact_metadata_mismatch")
        if "question_target" in trap and trap["question_target"] != clean.get("question_target"):
            raise ValueError("Trap_clean_target_metadata_mismatch")
    return {case["case_id"]: case for case in cases}


def validate_rows(cases, rows):
    """Additional typed matrix/recount gate after the full source's native audit."""
    if type(cases) is not list or type(rows) is not list or len(rows) != 2 * len(cases):
        raise ValueError("Full_once_per_input_and_mode_required")
    by_case = {case["case_id"]: case for case in cases}
    if len(by_case) != len(cases):
        raise ValueError("Unique_local_cases_required")
    lookup = {}
    for row in rows:
        if type(row) is not dict or row.get("case_id") not in by_case:
            raise ValueError("Known_row_case_required")
        cid, mode = row["case_id"], row.get("enable_thinking")
        if type(mode) is not bool or type(row.get("seed")) is not int or row["seed"] != 42:
            raise ValueError("Greedy42_and_typed_mode_required")
        key = (cid, mode)
        if key in lookup:
            raise ValueError("Duplicate_actual_case_mode")
        case = by_case[cid]
        if row.get("model_id") != MODEL or any(
            not typed_equal(row.get(k), case[k]) for k in (
                "pair_id", "primary_type", "semantic_group", "condition", "split",
                "correct_answer", "lure_answer", "prompt"
            )
        ):
            raise ValueError("Actual_source_case_model_identity_required")
        complete, truncated, status = (row.get(k) for k in (
            "valid_complete_answer", "hit_max_tokens", "scoring_status"
        ))
        if type(complete) is not bool or type(truncated) is not bool:
            raise ValueError("Typed_protocol_status_required")
        labels = {"completed": {"correct", "lure", "other"},
                  "truncated": {"truncated"}, "invalid_format": {"invalid"},
                  "invalid_protocol": {"invalid"}}
        if (status not in labels or row.get("answer_label") not in labels[status]
                or complete is not (status == "completed")
                or truncated is not (status == "truncated")):
            raise ValueError("Protocol_label_or_truncation_mismatch")
        if complete:
            text = row.get("answer") if mode else row.get("raw_text")
            value = numeric_generated_output(text)
            label = ("correct" if value == numeric(case["correct_answer"])
                     else "lure" if value == numeric(case["lure_answer"]) else "other")
            if row["answer_label"] != label:
                raise ValueError("Whole_numeric_answer_label_mismatch")
        lookup[key] = row
    if set(lookup) != {(cid, mode) for cid in by_case for mode in (False, True)}:
        raise ValueError("Missing_actual_case_mode")
    return lookup


def pair_gates(cases, rows, *, allow_partial_pairs=False):
    """Report ALL paired outcomes; only discovery gates can enter future fitting."""
    lookup = validate_rows(cases, rows)
    pairs = defaultdict(dict)
    for case in cases:
        if case["condition"] in ("trap", "clean"):
            pairs[case["pair_id"]][case["condition"]] = case
    output = []
    for pid, pair in sorted(pairs.items()):
        if set(pair) != {"trap", "clean"}:
            if not allow_partial_pairs:
                raise ValueError("A_pair_must_not_cross_an_uncollected_shard")
            case = next(iter(pair.values()))
            output.append({
                "pair_id": pid, "primary_type": case["primary_type"],
                "semantic_group": case["semantic_group"], "split": case["split"],
                "complete_pair_inputs": False, "behavior_gate": None,
                "ineligible_reasons": ["paired_condition_not_yet_FULL_collected"],
                "discovery_candidate": False, "heldout_never_select":
                    case["split"] != "discovery",
            })
            continue
        trap, clean = pair["trap"], pair["clean"]
        off, on, control = lookup[trap["case_id"], False], lookup[trap["case_id"], True], \
            lookup[clean["case_id"], False]
        reasons = []
        for name, row in (("trap_OFF", off), ("clean_OFF", control), ("trap_ON", on)):
            if row["valid_complete_answer"] is not True:
                reasons.append(name + "_" + row["scoring_status"])
        if control["answer_label"] != "correct":
            reasons.append("clean_OFF_not_correct")
        if on["answer_label"] != "correct":
            reasons.append("trap_ON_not_completed_correct")
        if off["answer_label"] not in ("lure", "other"):
            reasons.append("trap_OFF_not_completed_error")
        gate = None if reasons else ("A_designated_foil" if off["answer_label"] == "lure"
                                    else "B_OTHER")
        split = trap["split"]
        output.append({
            "pair_id": pid, "primary_type": trap["primary_type"],
            "semantic_group": trap["semantic_group"], "split": split,
            "trap_case_id": trap["case_id"], "clean_case_id": clean["case_id"],
            "trap_question": trap["question"], "clean_question": clean["question"],
            "correct_answer": trap["correct_answer"], "designated_foil": trap["lure_answer"],
            "trap_OFF_label": off["answer_label"], "clean_OFF_label": control["answer_label"],
            "trap_ON_label": on["answer_label"], "clean_ON_label":
                lookup[clean["case_id"], True]["answer_label"],
            "trap_OFF_answer": off.get("answer"), "trap_ON_answer": on.get("answer"),
            "clean_OFF_answer": control.get("answer"),
            "behavior_gate": gate, "ineligible_reasons": reasons,
            "complete_pair_inputs": True,
            "discovery_candidate": gate is not None and split == "discovery",
            "heldout_never_select": split != "discovery",
            "foil_observed_this_trial": off["answer_label"] == "lure"
                and off["valid_complete_answer"] is True,
            "repeated_stochastic_lure_reliability_established": False,
        })
    return output


def support_table(pairs):
    records = []
    for kind in TYPES:
        for gate in ("A_designated_foil", "B_OTHER"):
            eligible = [pair for pair in pairs if pair["primary_type"] == kind
                        and pair["discovery_candidate"] and pair["behavior_gate"] == gate]
            groups = sorted({pair["semantic_group"] for pair in eligible})
            status = ("type_common_candidate_contrast" if len(groups) >= 2 else
                      "family_exploratory_candidate_contrast" if groups else "no_feature_fit")
            records.append({
                "primary_type": kind, "gate": gate, "eligible_pairs": len(eligible),
                "eligible_semantic_families": len(groups), "semantic_groups": groups,
                "pair_ids": sorted(pair["pair_id"] for pair in eligible),
                "contrast_status": status, "actual_shared_features_found": 0,
                "automatic_feature_fit_allowed": False,
                "next_stage": "canonical_cached_activation_contrast" if groups
                    else "behavior_dataset_or_clarification_needed",
            })
    return records


def _cached_states(run, config, cases, rows):
    import torch

    from experiments.jobs.sae_domain_transfer_preflight import tensor_sha256
    from experiments.jobs.sae_precision_bridge import tensor_digest

    generic = config["run"]["job"] == TARGETED_JOB
    filename = "prefill_states.pt" if generic else "off_prefill_states.pt"
    path = run / "artifacts" / filename
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = ({case["case_id"] + suffix for case in cases for suffix in ("::OFF", "::ON")}
                if generic else {case["case_id"] for case in cases})
    if type(saved) is not dict or set(saved) != expected:
        raise ValueError("Exact_actual_cached_state_inventory_required")
    off = {row["case_id"]: row for row in rows if row["enable_thinking"] is False}
    anchors = {}
    for case in cases:
        cid = case["case_id"]
        values = saved[cid + "::OFF"]["residuals"] if generic else saved[cid]
        if type(values) is not dict or set(values) != set(LAYERS) or any(
            type(k) is not int for k in values
        ):
            raise ValueError("Exact_zero_based_27B_layer_coordinates_required")
        hashes, shaped_hashes = {}, {}
        for layer, vector in values.items():
            if (not torch.is_tensor(vector) or vector.dtype != torch.bfloat16
                    or vector.shape != (5120,) or not bool(torch.isfinite(vector).all())):
                raise ValueError("Finite_BF16_5120_layer_output_required")
            hashes[str(layer)] = tensor_digest(vector) if generic else tensor_sha256(vector)
            shaped_hashes[str(layer)] = tensor_digest(vector)
        field = "residual_sha256" if generic else "prefill_state_sha256"
        if not typed_equal(hashes, off[cid].get(field)):
            raise ValueError("Actual_row_and_cached_h0_SHA_mismatch")
        anchors[cid] = {"row_recorded_h0_sha256": hashes,
                        "shape_dtype_and_h0_sha256": shaped_hashes,
                        "prompt_token_ids_sha256": digest(encoded(off[cid]["prompt_token_ids"]))}
    return {"file": filename, "file_sha256": digest(path.read_bytes()),
            "layers_zero_based": list(LAYERS), "hidden_size": 5120,
            "dtype": "torch.bfloat16", "site": "transformer_block_output_last_prefill_token",
            "block_path_template": BLOCK, "cases": anchors,
            "encoding_performed": False, "same_current_model_identity_replay_required": True}


def _model_regime(config, model_proof):
    if config["run"]["job"] == STRUCTURAL_JOB:
        snapshot = model_proof.get("named_parameter_snapshot")
        if (type(snapshot) is not dict or not snapshot or
                model_proof.get("source_checkpoint_parameter_continuity_established") is not True):
            raise ValueError("Original_named_parameter_continuity_proof_required")
        key = "named_parameters:" + digest(encoded(snapshot))
        caveat = "Named parameter continuity; buffers/tokenizer/transitive code not fully attested."
    else:
        shards = model_proof.get("verified_snapshot_shards")
        if (type(shards) is not list or not shards or
                model_proof.get("native_consumed_files_attested") is not False):
            raise ValueError("Honest_snapshot_bytes_and_consumed_file_limitation_required")
        key = "snapshot_bytes:" + digest(encoded({"revision": config["model"]["revision"],
                                                  "shards": shards}))
        caveat = ("Pinned snapshot shard bytes; native consumed files are not "
                  "cryptographically attested.")
    return {"key": key, "model_id": MODEL, "model_proof": model_proof,
            "cross_regime_pooling_allowed": False, "limitation": caveat}


def collect_source(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), repository_run(run_dir, root)
    relative = run.relative_to(root).as_posix()
    if not (run / "config.toml").is_file():
        return {"run_directory": relative, "status": "waiting_missing_config"}, None
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if config.get("model", {}).get("id") != MODEL:
        return {"run_directory": relative, "status": "excluded_non_27B"}, None
    if config.get("run", {}).get("job") not in (TARGETED_JOB, STRUCTURAL_JOB):
        return {"run_directory": relative, "status": "excluded_unsupported_job"}, None
    if config["run"]["job"] == STRUCTURAL_JOB and config.get("probe", {}).get("chunk") == 0:
        return {"run_directory": relative, "status": "excluded_bridge_not_type_cohort"}, None
    if any(not (run / filename).is_file() for filename in (
        "artifacts.zip", "collection_receipt.json", "exec_status.json"
    )):
        return {"run_directory": relative, "run_name": config["run"]["name"],
                "status": "waiting_FULL_archive", "partial_rows_used": 0}, None
    proof = audit_source(run, root=root, plan=plan, state=state)
    expected = ("verified_complete_multimodel_behavior" if config["run"]["job"] == TARGETED_JOB
                else "verified_complete_27B_structural_screen")
    if (type(proof) is not dict or proof.get("status") != expected
            or proof.get("model_id") != MODEL or proof.get("run_name") != config["run"]["name"]
            or not SHA.fullmatch(str(proof.get("archive_sha256", "")))):
        raise ValueError("Exact_FULL_audit_proof_required")
    asset_path = _asset_path(config)
    raw = (root / asset_path).read_bytes()
    if digest(raw) != ASSETS[asset_path]:
        raise ValueError("Frozen_dataset_SHA_mismatch")
    asset = json.loads(raw)
    whole = validate_asset(asset)
    artifacts = run / "artifacts"
    cases = json.loads((artifacts / "case_metadata.json").read_bytes())
    rows = json.loads((artifacts / "baselines.json").read_bytes())
    for case in cases:
        if case["case_id"] not in whole or any(
            not typed_equal(case.get(k), v) for k, v in whole[case["case_id"]].items()
            if k != "prompt"
        ):
            raise ValueError("Frozen_source_metadata_changed")
    pairs = pair_gates(cases, rows, allow_partial_pairs=True)
    for pair in pairs:
        pair["discovery_split_behavior_gate"] = pair["discovery_candidate"]
        pair["discovery_candidate"] = False
        pair["selection_decision_deferred_to_cohort_pool"] = True
    progress = json.loads((artifacts / "progress.json").read_bytes())
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    for actual, wanted in ((progress.get("completed"), len(rows)),
                           (progress.get("total"), len(rows)),
                           (receipt.get("baseline_rows"), len(rows)),
                           (receipt.get("intervention_rows"), 0)):
        if type(actual) is not int or actual != wanted:
            raise ValueError("Exact_integer_complete_counts_required")
    model_proof = json.loads((artifacts / "model_proof.json").read_bytes())
    cache = _cached_states(run, config, cases, rows)
    regime = _model_regime(config, model_proof)
    counts = []
    for mode in (False, True):
        own = [row for row in rows if row["enable_thinking"] is mode]
        counts.append({"enable_thinking": mode, "all_responses": len(own),
                       "labels": dict(sorted(Counter(row["answer_label"] for row in own).items())),
                       "invalid": sum(row["answer_label"] == "invalid" for row in own),
                       "truncated": sum(row["hit_max_tokens"] for row in own),
                       "valid_complete": sum(row["valid_complete_answer"] for row in own)})
    record = {
        "run_directory": relative, "run_name": config["run"]["name"], "job": config["run"]["job"],
        "status": "verified_FULL_behavior_and_cached_states", "source_audit_status": expected,
        "source_config_sha256": digest((run / "config.toml").read_bytes()),
        "source_zip_sha256": digest((run / "source.zip").read_bytes()),
        "archive_sha256": proof["archive_sha256"],
        "receipt_sha256": digest((run / "collection_receipt.json").read_bytes()),
        "source_audit_file_sha256": proof.get("file_sha256"),
        "asset_path": asset_path, "dataset_sha256": digest(raw), "cache": cache,
        "model_regime": regime, "mode_counts": counts, "paired_gates": pairs,
        "n_actual_generations": len(rows), "n_cases": len(cases),
        "n_interventions": 0, "partial_rows_used": 0,
    }
    bundle = {"asset_path": asset_path, "dataset_sha256": digest(raw), "whole_cases": whole,
              "cases": cases, "rows": rows, "model_regime": regime}
    return record, bundle


def followup_stages(support, complete):
    eligible = sum(row["eligible_pairs"] for row in support)
    return [
        {"priority": 1, "stage": "canonical_cached_SAE_activation_contrast",
         "status": "behavior_gated_candidates_available" if eligible else "no_eligible_pairs",
         "eligible_pairs": eligible, "layers_zero_based": list(LAYERS),
         "requires": ["Matched 27B W80K checkpoint/revision/SHA and layer coordinates",
                      "Frozen canonical encoder arithmetic audited without tolerance relaxation",
                      "Current model native prompt/h0/raw/token identity replay"],
         "candidate_selection": ("Discovery only; A and B separately; "
                                 "equal semantic-family weighting"),
         "planned_score": (
             "decoder_norm[f] * mean_over_eligible_families("
             "mean_within_family(max(z_trap[f],0)-max(z_clean[f],0)))"
         ),
         "planned_feature_support": (
             "Positive family-level contrast in >=2 families for a type-common candidate; "
             "one-family banks remain family exploratory; never pad with unsupported features"
         ),
         "feature_fit_performed": False},
        {"priority": 2, "stage": "finite_clean_state_patch_diagnostic",
         "status": "proposal_only_after_identity_gate" if eligible else "not_indicated_by_gate",
         "requires": ["Exact source model and token-location continuity",
                      "Preserve ALL clean/heldout/CF/normal denominators and invalid outcomes"],
         "interpretation": ("Full clean h0 may carry answer information; "
                            "not a pure trap-feature test"),
         "same_answer_pairs_only": True, "independent_validation": False},
        {"priority": 3, "stage": "frozen_positive_feature_causal_check",
         "status": "blocked_until_actual_feature_and_identity_audits",
         "requires_complete_cohort": True, "complete_cohort_FULL_gate": complete,
         "requires": ["No heldout/CF reranking or coefficient/layer tuning",
                      "Widths 6/12 actual=min(available,width), duplicate banks deduplicated",
                      "Positive coefficients only; signed reconstruction/bias/residual retained",
                      "Alpha .5/1; RD3 and active RA3 with count/actual-norm matching",
                      "Six fixed arithmetic controls; unavailable/no-op denominators explicit"],
         "causal_execution_allowed": False},
    ]


def plan_runs(run_dirs, *, root=ROOT, plan=None, state=None):
    """Pure report: rejected/waiting sources never contribute a row or candidate."""
    root = Path(root).resolve()
    normalized = [repository_run(path, root) for path in run_dirs]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate_source_run_not_allowed")
    sources, pools = [], {}
    for run in normalized:
        try:
            record, bundle = collect_source(run, root=root, plan=plan, state=state)
        except Exception as error:
            record, bundle = {
                "run_directory": run.relative_to(root).as_posix(), "status": "rejected_FULL_audit",
                "error_class": type(error).__name__, "partial_rows_used": 0,
            }, None
        sources.append(record)
        if bundle is None:
            continue
        key = bundle["dataset_sha256"], bundle["model_regime"]["key"]
        pool = pools.setdefault(key, {**bundle, "cases": [], "rows": [], "source_runs": []})
        existing = {case["case_id"] for case in pool["cases"]}
        if existing & {case["case_id"] for case in bundle["cases"]}:
            raise ValueError("Duplicate_source_cases_no_posthoc_run_choice")
        pool["cases"].extend(bundle["cases"])
        pool["rows"].extend(bundle["rows"])
        pool["source_runs"].append(record["run_directory"])
    cohorts = []
    for (_, _), pool in sorted(pools.items()):
        actual = {case["case_id"] for case in pool["cases"]}
        whole = pool["whole_cases"]
        complete = actual == set(whole)
        family_cases = defaultdict(set)
        for case in whole.values():
            family_cases[case["semantic_group"]].add(case["case_id"])
        families = [group for group, ids in family_cases.items() if ids <= actual]
        family_types = {
            group: sorted({whole[cid]["primary_type"] for cid in ids})
            for group, ids in family_cases.items()
        }
        pairs = pair_gates(pool["cases"], pool["rows"], allow_partial_pairs=True)
        for pair in pairs:
            pair["whole_family_FULL_collected"] = pair["semantic_group"] in families
            if pair["discovery_candidate"] and not pair["whole_family_FULL_collected"]:
                pair["discovery_candidate"] = False
                pair["ineligible_reasons"].append("whole_semantic_family_not_yet_FULL_collected")
        support = support_table(pairs)
        evaluation = {
            split: sorted(case["case_id"] for case in whole.values() if case["split"] == split)
            for split in ("discovery", "internal_heldout_development", "safety_only")
        }
        cohorts.append({
            "asset_path": pool["asset_path"], "dataset_sha256": pool["dataset_sha256"],
            "model_regime": pool["model_regime"], "source_runs": sorted(pool["source_runs"]),
            "whole_expected_cases": len(whole), "verified_cases": len(actual),
            "all_cohort_cases_FULL_verified": complete,
            "missing_case_ids": sorted(set(whole) - actual),
            "complete_declared_families": sorted(families),
            "multi_type_semantic_groups": {group: types for group, types in family_types.items()
                                           if len(types) > 1},
            "candidate_support": support, "paired_gates": pairs,
            "required_later_evaluation_case_ids": evaluation,
            "heldout_and_CF_selection_allowed": False, "arithmetic_controls_to_preregister": 6,
            "followup_stages": followup_stages(support, complete),
        })
    return {"schema_version": 1, "status": "development_behavior_gate_plan_only",
            "model_id": MODEL, "sources": sources, "cohorts": cohorts,
            "sae_followup_contract": {"repo_id": SAE, "training_target_model": MODEL,
                "d_model": 5120, "d_sae": 81920, "topk": 50, "layers_zero_based": list(LAYERS),
                "block_path_template": BLOCK, "SAE_loaded": False,
                "revision_and_file_SHA_required": True,
                "same_behavior_checkpoint_identity_required": True,
                "Base_or_other_model_feature_ID_reuse_allowed": False},
            "feature_fit_performed": False, "GPU_calls": 0, "queue_writes": 0,
            "scientific_shared_feature_claim_allowed": False, "interpretation_limits": LIMITS}


def write_report(path, value, *, root=ROOT):
    """Explicit local report output only, immutable; never source-run analysis."""
    root = Path(root).resolve()
    target = Path(path)
    target = (target if target.is_absolute() else root / target).resolve()
    if (not target.is_relative_to(root / "results/analysis/targeted_20261007")
            or target.suffix != ".json"):
        raise ValueError("Dedicated_local_planner_report_path_required")
    raw = encoded(value)
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("Existing_planner_report_is_frozen_use_new_name")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".plan_", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        # Same-name reports cannot be overwritten by an unrelated writer.
        os.link(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[], help="Actual local results/runs path")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--output", type=Path, help="Explicit immutable local JSON report only")
    args = parser.parse_args()
    state = json.loads(args.state.read_bytes()) if args.state else None
    queue = json.loads(args.queue.read_bytes()) if args.queue else None
    result = plan_runs(args.run, plan=queue, state=state)
    if args.output:
        write_report(args.output, result)
    print(encoded(result).decode(), end="")


if __name__ == "__main__":
    main()
