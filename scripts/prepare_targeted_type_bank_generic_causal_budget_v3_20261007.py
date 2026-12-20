"""Separate ON8192 authority, original OFF-only L55 native causal proposals/audits."""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import json
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_generic_causal_budget_v3 as science  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import plan_targeted_budget_composite_20261007 as composite  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen  # noqa: E402
from scripts import scan_targeted_budget_composite_20261007 as scanner  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_type_bank_generic_causal_budget_v3.py"
SCRIPT_PATH = "scripts/prepare_targeted_type_bank_generic_causal_budget_v3_20261007.py"
FROZEN_HELPER_PATH = "scripts/prepare_targeted_type_bank_generic_causal_v2_20261007.py"
FROZEN_HELPER_SHA = "28e735b2d6306cb248fb5577b3a965b81e74d0b15942163c353b8fb8ed15d77f"
SOURCE_CLOSURE = tuple(dict.fromkeys((
    JOB_PATH, SCRIPT_PATH, *frozen.SOURCE_CLOSURE,
    composite.SCRIPT_PATH, scanner.SCRIPT_PATH, *composite.PINNED_SUPPORT,
    *composite.budget.SOURCE_CLOSURE,
)))
EXTENDED_GATE = composite.GATES["other"]
STATUS = "verified_FULL_separate_ON8192_original_OFF_L55_native_causal_development_v3"
encoded, digest, core, own = frozen.encoded, frozen.planner.digest, frozen.core, frozen.own
base_builder, ANCHOR_KEYS, REQUIRED = frozen.base_builder, frozen.ANCHOR_KEYS, frozen.REQUIRED
ASSET_PATH, ASSET_SHA, planner = frozen.ASSET_PATH, frozen.ASSET_SHA, frozen.planner
tensor_digest, render_toml = frozen.tensor_digest, frozen.render_toml


def _clone(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def verify_frozen_support(root=ROOT):
    frozen.verify_frozen_support(root)
    science.verify_frozen_execution(root)
    if core.file_sha(Path(root) / FROZEN_HELPER_PATH) != FROZEN_HELPER_SHA:
        raise ValueError("Frozen_generic_FULL_audit_recipe_changed")
    scanner.provenance(root=root)
    return True


def validate_authority(authority, *, source_runs=None):
    if not isinstance(authority, dict):
        raise ValueError("Separate_actual_budget_FULL_authority_required")
    view = {k: v for k, v in authority.items() if k != "authority_sha256"}
    if digest(encoded(view)) != authority.get("authority_sha256"):
        raise ValueError("Self_excluded_budget_authority_SHA_changed")
    if (authority.get("protocol") != composite.PROTOCOL
            or authority.get("source_dataset_sha256") != frozen.ASSET_SHA
            or authority.get("fit_state_mode") != "original_OFF_only"
            or any(authority.get(key) is not expected for key, expected in (
                ("original_behavior_gates_unchanged", True), ("original_rows_modified", False),
                ("whole96_required_before_SAE_load", True),
                ("all_cohort_cases_FULL_verified", True),
                ("heldout_CF_or_steering_outcomes_used_for_selection", False),
                ("combine_with_ON4096_accuracy_allowed", False)))):
        raise ValueError("Explicit_whole96_original_OFF_separate_budget_protocol_required")
    parents = authority.get("original_source_run_directories")
    if (not isinstance(parents, list) or len(parents) != 3
            or any(not isinstance(p, str) or not p for p in parents)
            or len(set(parents)) != 3):
        raise ValueError("Three_original_FULL_sources_required")
    if source_runs is not None and (not isinstance(source_runs, list)
            or len(source_runs) != 3 or any(not isinstance(r, dict)
                or not isinstance(r.get("run_directory"), str) for r in source_runs)):
        raise ValueError("Typed_three_original_FULL_source_records_required")
    if source_runs is not None and sorted(parents) != sorted(
            row["run_directory"] for row in source_runs):
        raise ValueError("Budget_authority_original_source_inventory_changed")
    packets, pairs = authority.get("budget_source_runs"), authority.get("composite_pairs")
    if (not isinstance(packets, list) or len(packets) != 1
            or not isinstance(packets[0], dict)
            or not isinstance(packets[0].get("run_directory"), str)
            or not packets[0]["run_directory"] or not isinstance(pairs, list)
            or len(pairs) != 1 or not isinstance(pairs[0], dict)):
        raise ValueError("First_stage_one_actual_budget_source_and_DISC_pair_only")
    pair = pairs[0]
    if (pair.get("pair_id") != science.PAIR_ID or pair.get("split") != "discovery"
            or pair.get("behavior_gate") is not None
            or pair.get("original_behavior_gate") is not None
            or pair.get("extended_behavior_gate") != EXTENDED_GATE
            or pair.get("fit_state_mode") != "original_OFF_only"
            or pair.get("budget_composite_candidate") is not True
            or pair.get("whole_family_FULL_collected") is not True
            or pair.get("original_rows_modified") is not False
            or pair.get("original_ON4096_retained_as_truncated") is not True
            or not typed_equal(pair.get("source_budget"), 4096)
            or not typed_equal(pair.get("followup_budget"), 8192)
            or pair.get("first_token_J_endpoint_applicable") is not False):
        raise ValueError("Original_gate_None_extended_OTHER_route_DISC_only")
    return True


def fresh_composite(bundle, *, root=ROOT, plan=None, state=None):
    validate_authority(bundle.get("budget_composite_authority"), source_runs=bundle["source_runs"])
    runs = bundle.get("budget_run_directories")
    expected = [r["run_directory"] for r in bundle["budget_composite_authority"][
        "budget_source_runs"]]
    if not typed_equal(runs, expected):
        raise ValueError("Exact_actual_budget_FULL_run_inventory_required")
    report = composite.plan_runs([r["run_directory"] for r in bundle["source_runs"]],
                                 budget_run_dirs=runs, root=root, plan=plan, state=state)
    matches = [c for c in report["cohorts"] if c["dataset_sha256"] == bundle["dataset_sha256"]
               and c["model_regime"]["key"] == bundle["model_regime"]["key"]]
    if len(matches) != 1 or not typed_equal(matches[0]["budget_composite_authority"],
                                           bundle["budget_composite_authority"]):
        raise ValueError("Fresh_complete_original_and_budget_FULL_authority_changed")
    return report, matches[0]


def verify_candidate_bundle(bundle, tensors, sae, sae_receipt, *, root=ROOT, plan=None,
                            state=None):
    layer = science.checked_layer(bundle["layer_zero_based"])
    if (not typed_equal(bundle["encoder_protocol"], own.encoder_protocol(layer, root=root))
            or bundle["encoder_algorithm"] != bundle["encoder_protocol"]["algorithm"]
            or not typed_equal(bundle["sae_checkpoint_receipt"], sae_receipt)
            or type(sae.layer) is not int or sae.layer != layer
            or bundle.get("original_ON4096_gates_unchanged") is not True
            or bundle.get("fit_state_mode") != "original_OFF_only"
            or bundle.get("first_token_J_endpoint_used_for_selection") is not False
            or not typed_equal(bundle.get("adapter_provenance"), scanner.provenance(root=root))):
        raise ValueError("Exact_original_OFF_own_L55_SAE_and_budget_adapter_required")
    cases, rows, h0s, heads = _BOUND["recovered_source_cases"](
        bundle, root=root, plan=plan, state=state)
    _BOUND["require_complete_generic"](bundle, cases, root=root)
    fit_ids = {science.PAIR_ID + "__trap", science.PAIR_ID + "__clean"}
    saved = tensors[bundle["tensor_bundle_key"]]
    if (set(bundle["fit_case_ids"]) != fit_ids or set(saved["h0_by_case"]) != fit_ids
            or not typed_equal(saved.get("layer_zero_based"), layer)):
        raise ValueError("Exact_two_original_OFF_DISC_fit_rows_required")
    for cid in fit_ids:
        if not torch.equal(saved["h0_by_case"][cid], h0s[cid]):
            raise ValueError("Original_OFF_fit_h0_changed")
    encodings = {cid: own.canonical_layer_encode(h0s[cid], sae) for cid in sorted(fit_ids)}
    if not typed_equal(encodings, bundle["signed_topk50_encodings"]):
        raise ValueError("Original_OFF_canonical_signed_encoding_changed")
    _, cohort = fresh_composite(bundle, root=root, plan=plan, state=state)
    compiled = scanner.compile_budget_layer_banks(cohort["composite_pairs"], encodings, layer)
    for bank in compiled["banks"]:
        bank["decoder_columns_sha256"] = core.tensor_sha(
            sae.W_dec[:, bank["feature_ids"]].contiguous())
    if not typed_equal(compiled, bundle["selection"]):
        raise ValueError("Frozen_extended_DISC_bank_numeric_recipe_changed")
    union = sorted({fid for bank in compiled["banks"] for fid in bank["feature_ids"]})
    if (saved["feature_ids"].dtype != torch.long or saved["feature_ids"].tolist() != union
            or not torch.equal(saved["decoder_vectors"], sae.W_dec[:, union])
            or not torch.equal(saved["decoder_bias"], sae.b_dec)
            or frozen.tensor_digest(saved["decoder_vectors"]) != bundle["decoder_tensor_sha256"]):
        raise ValueError("Own_L55_selected_decoder_namespace_changed")
    for cid, expected in ((science.PAIR_ID + "__trap", "13"),
                          (science.PAIR_ID + "__clean", "10")):
        if (rows[cid].get("valid_complete_answer") is not True
                or frozen.planner.numeric_generated_output(rows[cid]["answer"])
                != frozen.planner.numeric(expected)):
            raise ValueError("Original_13_OTHER_and_clean_10_behavior_changed")
    return cases, rows, h0s, heads, encodings


def attach_authority(asset, bundle):
    validate_authority(bundle["budget_composite_authority"], source_runs=bundle["source_runs"])
    expected_runs = [r["run_directory"] for r in bundle["budget_composite_authority"][
        "budget_source_runs"]]
    if not typed_equal(bundle.get("budget_run_directories"), expected_runs):
        raise ValueError("Exact_actual_budget_FULL_run_inventory_required")
    return {**asset,
            "budget_composite_authority": copy.deepcopy(bundle["budget_composite_authority"]),
            "budget_run_directories": list(bundle["budget_run_directories"]),
            "source_gate_protocol": composite.PROTOCOL, "original_ON4096_behavior_gate": None,
            "original_ON4096_rows_modified": False, "fit_state_mode": "original_OFF_only",
            "first_token_J_endpoint_used_for_selection": False}


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    _PLAIN_VALIDATE(asset, anchors, root=root)
    validate_authority(asset.get("budget_composite_authority"), source_runs=asset["source_runs"])
    if not typed_equal(asset.get("budget_run_directories"), [r["run_directory"]
            for r in asset["budget_composite_authority"]["budget_source_runs"]]):
        raise ValueError("Exact_actual_budget_FULL_run_inventory_required")
    expected = {science.PAIR_ID + "__" + c for c in ("trap", "clean", "counterfactual")}
    if (set(c["case_id"] for c in asset["cases"]) != expected
            or asset["tested_pair_ids"] != [science.PAIR_ID]
            or asset["behavior_gate"] != EXTENDED_GATE
            or asset.get("original_ON4096_behavior_gate") is not None
            or "original_ON4096_behavior_gate" not in asset
            or asset.get("original_ON4096_rows_modified") is not False
            or asset.get("source_gate_protocol") != composite.PROTOCOL
            or asset.get("fit_state_mode") != "original_OFF_only"
            or asset.get("first_token_J_endpoint_used_for_selection") is not False
            or asset["layer_zero_based"] != 55):
        raise ValueError("Three_predeclared_route_inputs_original_gate_None_required")
    if (asset["budget_composite_authority"]["source_model_regime_key"]
            != asset["source_model_regime"]["key"]):
        raise ValueError("Budget_and_original_OFF_model_regime_must_match")
    return asset, anchors


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = _PLAIN_CONFIG(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["causal"].update(budget_composite_protocol=composite.PROTOCOL,
                            source_reasoning_budget_qualification=8192,
                            original_reasoning_budget=4096, causal_generation_budget=64,
                            first_token_J_selection=False,
                            budget_composite_authority_sha256=asset[
                                "budget_composite_authority"]["authority_sha256"])
    return config


def verify_scanner_link(asset, anchors, *, root=ROOT):
    _PLAIN_SCANNER_LINK(asset, anchors, root=root)
    report, _, _ = base_builder.read_scanner_bundle(
        asset["scanner_provenance"]["scanner_directory"], root=root)
    matches = [b for b in report["bundles"] if b["bundle_id"] == asset["bundle_id"]]
    if len(matches) != 1 or not typed_equal(
            attach_authority({}, matches[0]),
            {k: asset[k] for k in attach_authority({}, matches[0])}):
        raise ValueError("Exact_immutable_scanner_budget_authority_required")
    return True


def bound_helper_namespace():
    namespace = {**vars(frozen), "science": science, "JOB_PATH": JOB_PATH,
                 "SCRIPT_PATH": SCRIPT_PATH, "SOURCE_CLOSURE": SOURCE_CLOSURE}
    for key, value in vars(frozen).items():
        if isinstance(value, FunctionType) and value.__module__ == frozen.__name__:
            namespace[key] = _clone(value, namespace)
    return namespace


_BOUND = bound_helper_namespace()
_PLAIN_VALIDATE, _PLAIN_CONFIG, _PLAIN_SCANNER_LINK = (
    _BOUND[key] for key in ("validate_asset_anchors", "config_for", "verify_scanner_link"))
_BOUND.update(verify_frozen_support=verify_frozen_support,
              verify_candidate_bundle=verify_candidate_bundle,
              validate_asset_anchors=validate_asset_anchors, config_for=config_for,
              verify_scanner_link=verify_scanner_link)


def bound_build():
    tree = ast.parse(inspect.getsource(frozen.build_inputs))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == "asset" and isinstance(node.value, ast.Dict)]
    if len(matches) != 1:
        raise ValueError("Exactly_one_frozen_asset_construction_binding_required")
    # Add explicit authority before the original validation/byte freezing;
    # all numeric, matrix, input-selection and existing-file checks stay intact.
    matches[0].value = ast.Call(func=ast.Name(id="attach_authority", ctx=ast.Load()),
                                args=[matches[0].value, ast.Name(id="bundle", ctx=ast.Load())],
                                keywords=[])
    namespace = {**_BOUND, "attach_authority": attach_authority}
    compiled = compile(ast.fix_missing_locations(tree), str(ROOT / FROZEN_HELPER_PATH), "exec")
    exec(compiled, namespace)
    return namespace["build_inputs"]


_BUILD = bound_build()
load_inputs, execution_case = _BOUND["load_inputs"], _BOUND["execution_case"]
source_cases = _BOUND["source_cases"]


def build_inputs(bundle_dir, *, checkpoint_paths=None, layers=(55,), root=ROOT,
                 plan=None, state=None):
    if not typed_equal(list(layers), [55]):
        raise ValueError("Budget_composite_initial_stage_L55_only")
    verify_frozen_support(root)
    files, jobs, status = _BUILD(bundle_dir, checkpoint_paths=checkpoint_paths,
                                layers=layers, root=root, plan=plan, state=state)
    if jobs and (len(jobs) != 1 or jobs[0]["expected_unique_inputs"] != 3
                 or jobs[0]["expected_condition_slots"] not in (18, 21)):
        raise ValueError("One_route_DISC_pair_CF_maximum_21_slots_only")
    for entry in jobs:
        entry.update(source_completion_authority="separate_verified_ON8192_budget_composite_FULL",
                     original_ON4096_eligibility_unchanged=True,
                     source_reasoning_budget_qualification=8192,
                     causal_generation_budget=64, first_token_J_used_for_selection=False,
                     min_remaining_seconds=1200)
    status.update(budget_composite_regime=True, original_ON4096_rows_modified=False,
                  scientific_success_predicted=False)
    return files, jobs, status


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _BOUND["audit_run"](run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    result.update(status=STATUS, original_ON4096_rows_modified=False,
                  source_reasoning_budget_qualification=8192, causal_generation_budget=64,
                  first_token_J_used_for_selection=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run, checkpoint=args.checkpoint,
                           plan=plan, state=state)
        if args.analyze_run:
            frozen.atomic_json(Path(args.analyze_run) / "analysis.json", result)
    else:
        if not args.bundle_dir:
            parser.error("--bundle-dir is required")
        files, jobs, status = build_inputs(args.bundle_dir,
            checkpoint_paths={55: args.checkpoint} if args.checkpoint else None,
            plan=plan, state=state)
        if args.prepare:
            for path, raw in files.items():
                frozen.save_fixed(ROOT / path, raw)
        result = {**status, "applied": False, "new_jobs": jobs,
                  "proposed_files": {p: {"bytes": len(v), "sha256": digest(v)}
                                     for p, v in files.items()}}
        if args.proposal_path:
            if not args.prepare:
                parser.error("--proposal-path requires --prepare")
            frozen.save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
