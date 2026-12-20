"""Own-layer SAE contrast under explicit, separate ON8192 recovery authority."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import plan_targeted_budget_composite_20261007 as composite  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as frozen  # noqa: E402

SCRIPT_PATH = "scripts/scan_targeted_budget_composite_20261007.py"
FROZEN_PATH = "scripts/scan_targeted_type_features_multilayer_20261007.py"
FROZEN_SHA = "d88233c6d7efb9b9384c353894c9c8a90119d7499b81583e187d954688eae36a"
LAYERS = frozen.LAYERS
BASE_GATES = {value: "A_designated_foil" if key == "lure" else "B_OTHER"
              for key, value in composite.GATES.items()}
EXTENDED_GATES = {value: key for key, value in BASE_GATES.items()}
canonical_layer_encode = frozen.canonical_layer_encode
load_local_layer_sae = frozen.load_local_layer_sae
save_multilayer_bundle = frozen.save_multilayer_bundle


def provenance(*, root=ROOT):
    proof = composite.provenance(root=root)
    if composite.digest((Path(root) / FROZEN_PATH).read_bytes()) != FROZEN_SHA:
        raise ValueError("Frozen_numeric_own_layer_scanner_changed")
    return {
        "protocol": "separate_budget_gate_original_OFF_numeric_fit_view_v1",
        "composite_planner": proof,
        "source_code_sha256": {
            path: composite.digest((Path(root) / path).read_bytes())
            for path in (SCRIPT_PATH, FROZEN_PATH)
        },
        "original_scanner_compile_encoder_code_unchanged": True,
        "original_module_globals_modified": False,
        "numeric_gate_projection_is_not_original_4k_eligibility": True,
        "ON8192_hidden_states_used": False,
    }


def numeric_fit_view(report):
    """Only a new ephemeral numeric input, never change a source gate or row."""
    view = copy.deepcopy(report["original_behavior_plan"])
    selected, projection = [], []
    for cohort in report["cohorts"]:
        if cohort["all_cohort_cases_FULL_verified"] is not True:
            continue
        pairs = []
        for pair in cohort["composite_pairs"]:
            if pair["budget_composite_candidate"] is not True:
                continue
            if (pair["original_behavior_gate"] is not None
                    or pair["behavior_gate"] is not None
                    or pair["extended_behavior_gate"] not in BASE_GATES
                    or pair["split"] != "discovery"
                    or pair["whole_family_FULL_collected"] is not True
                    or pair["fit_state_mode"] != "original_OFF_only"):
                raise ValueError("Explicit_FULL_DISC_extended_gate_only_required")
            fit = copy.deepcopy(pair)
            fit["behavior_gate"] = BASE_GATES[pair["extended_behavior_gate"]]
            fit["discovery_candidate"] = True
            fit["numeric_only_projection_not_original_behavior_gate"] = True
            pairs.append(fit)
            projection.append({"pair_id": pair["pair_id"],
                "original_behavior_gate": None,
                "extended_behavior_gate": pair["extended_behavior_gate"],
                "numeric_compiler_projected_gate": fit["behavior_gate"],
                "original_ON4096_still_truncated": True})
        if pairs:
            current = copy.deepcopy(cohort)
            current["paired_gates"] = pairs
            selected.append(current)
    view["cohorts"] = selected
    return view, projection


class NumericFitPlan:
    """One just-audited in-memory view, bound to the same actual source paths."""

    def __init__(self, report, runs, root):
        self.report, self.root = report, Path(root).resolve()
        self.runs = [composite.repository_run(p, self.root) for p in runs]

    def __getattr__(self, name):
        return getattr(composite.original, name)

    def plan_runs(self, runs, *, root=ROOT, plan=None, state=None):
        if (Path(root).resolve() != self.root or
                [composite.repository_run(p, self.root) for p in runs] != self.runs):
            raise ValueError("Exact_fresh_original_source_view_required")
        return copy.deepcopy(self.report)


def annotate_selection(selection, layer):
    """The frozen rank math is unchanged; expose its separate gate explicitly."""
    for record in (*selection["groups"], *selection["banks"]):
        gate = record["gate"]
        if gate not in EXTENDED_GATES:
            raise ValueError("Only_explicit_extended_gate_numeric_projection_allowed")
        record["numeric_compiler_projected_gate"] = gate
        record["gate"] = EXTENDED_GATES[gate]
        record["original_behavior_gate"] = None
        record["composite_gate"] = EXTENDED_GATES[gate]
        if "bank_id" in record:
            prefix = f"L{layer}_"
            if not record["bank_id"].startswith(prefix):
                raise ValueError("Own_layer_compiler_bank_namespace_required")
            suffix = record["bank_id"][len(prefix):].replace(
                "_" + gate + "_", "_" + EXTENDED_GATES[gate] + "_")
            record["bank_id"] = prefix + "budget8192_" + suffix
    selection["selection_recipe"].update(
        reasoning_budget_regimes_pooled=False,
        original_OFF_states_only=True,
        numeric_gate_projection_is_not_4k_eligibility=True)
    return selection


def compile_budget_layer_banks(pairs, encodings, layer):
    """Public deterministic recheck; metadata authority is checked by the caller."""
    frozen.checked_layers((layer,))
    synthetic = {"original_behavior_plan": {"cohorts": []}, "cohorts": [{
        "all_cohort_cases_FULL_verified": True, "composite_pairs": pairs,
    }]}
    view, _ = numeric_fit_view(synthetic)
    fit_pairs = [pair for cohort in view["cohorts"] for pair in cohort["paired_gates"]]
    selection = frozen.compile_layer_banks(fit_pairs, encodings, layer)
    return annotate_selection(selection, layer)


def annotate_extended(report, tensors, composite_plan, projection, own_provenance):
    """Expose only the extended authority; ordinary gates stay in original plan."""
    report["behavior_gate_plan"] = composite_plan
    report["budget_composite_plan"] = composite_plan
    report["numeric_projection_receipt"] = projection
    report["adapter_provenance"] = own_provenance
    report["original_4k_rows_gates_modified"] = False
    report["common_four_model_metric_allowed"] = False
    by_key = {(c["dataset_sha256"], c["model_regime"]["key"]): c
              for c in composite_plan["cohorts"]}
    new_tensors = {}
    for bundle in report["bundles"]:
        cohort = by_key[bundle["dataset_sha256"], bundle["model_regime"]["key"]]
        authority = cohort["budget_composite_authority"]
        old_id, new_id = bundle["bundle_id"], "budget8192_" + bundle["bundle_id"]
        bundle.update(bundle_id=new_id, tensor_bundle_key=new_id,
            budget_composite_authority=copy.deepcopy(authority),
            budget_run_directories=[r["run_directory"] for r in authority["budget_source_runs"]],
            original_behavior_gates={p["pair_id"]: p["behavior_gate"]
                                     for p in cohort["composite_pairs"]},
            original_ON4096_gates_unchanged=True,
            fit_state_mode="original_OFF_only",
            first_token_J_endpoint_used_for_selection=False,
            adapter_provenance=own_provenance)
        annotate_selection(bundle["selection"], bundle["layer_zero_based"])
        if tensors is not None:
            new_tensors[new_id] = tensors[old_id]
    return report, new_tensors or None


def scan_runs_multilayer(run_dirs, *, budget_run_dirs, checkpoint_paths=None,
                         layers=(55,), root=ROOT, plan=None, state=None):
    root, runs = Path(root).resolve(), list(run_dirs)
    layers = frozen.checked_layers(layers)
    own_proof = provenance(root=root)
    behavior = composite.plan_runs(runs, budget_run_dirs=budget_run_dirs,
                                  root=root, plan=plan, state=state)
    fit_view, projection = numeric_fit_view(behavior)
    private_plan = NumericFitPlan(fit_view, runs, root)
    core = composite.original.isolated_clone(
        frozen.scan_runs_multilayer, {**vars(frozen), "planner": private_plan})
    report, tensors = core(runs, checkpoint_paths=checkpoint_paths, layers=layers,
                           root=root, plan=plan, state=state)
    result, tensors = annotate_extended(report, tensors, behavior, projection, own_proof)
    if not fit_view["cohorts"]:
        result["status"] = "waiting_whole96_or_no_verified_budget_recovery"
        for layer in result["layer_status"]:
            layer["status"] = result["status"]
    return result, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--budget-run", action="append", default=[])
    parser.add_argument("--layers", type=int, nargs="+", default=[55])
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    paths = {}
    for value in args.checkpoint:
        key, sep, path = value.partition("=")
        if not sep or not key.isascii() or not key.isdigit() or not path or int(key) in paths:
            raise ValueError("Unique_LAYER_equals_existing_local_path_required")
        paths[int(key)] = path
    report, tensors = scan_runs_multilayer(args.run, budget_run_dirs=args.budget_run,
        checkpoint_paths=paths, layers=args.layers,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None)
    if args.output_dir:
        print(json.dumps(save_multilayer_bundle(args.output_dir, report, tensors)))
    else:
        print(composite.encoded(report).decode(), end="")


if __name__ == "__main__":
    main()
