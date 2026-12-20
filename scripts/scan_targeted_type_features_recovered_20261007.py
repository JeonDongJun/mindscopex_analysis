"""Fresh FULL three-shard gate around the frozen own-layer numerical scanner."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import plan_targeted_feature_followups_recovered_20261007 as planner  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as frozen  # noqa: E402

SCRIPT_PATH = "scripts/scan_targeted_type_features_recovered_20261007.py"
FROZEN_PATH = "scripts/scan_targeted_type_features_multilayer_20261007.py"
FROZEN_SHA = "d88233c6d7efb9b9384c353894c9c8a90119d7499b81583e187d954688eae36a"
LAYERS, MANIFEST_PATH, MANIFEST_SHA = frozen.LAYERS, frozen.MANIFEST_PATH, frozen.MANIFEST_SHA
checked_layers, encoder_protocol = frozen.checked_layers, frozen.encoder_protocol
canonical_layer_encode, compile_layer_banks = (
    frozen.canonical_layer_encode,
    frozen.compile_layer_banks,
)
read_own_candidates, load_local_layer_sae = frozen.read_own_candidates, frozen.load_local_layer_sae
save_multilayer_bundle = frozen.save_multilayer_bundle
SOURCE_CLOSURE = (
    SCRIPT_PATH,
    FROZEN_PATH,
    *planner.SOURCE_CLOSURE,
    MANIFEST_PATH,
    frozen.CORE_PATH,
)


def adapter_provenance(*, root=ROOT):
    root = Path(root)
    proof = planner.adapter_provenance(root=root)
    if planner.digest((root / FROZEN_PATH).read_bytes()) != FROZEN_SHA:
        raise ValueError("Frozen_own_layer_scanner_source_SHA_required")
    return {
        "id": "fresh_three_FULL_typepilot_shards_original_ownlayer_scan_bytecode_v1",
        "source_code_sha256": {p: planner.digest((root / p).read_bytes()) for p in SOURCE_CLOSURE},
        "planner_adapter": proof,
        "original_scan_body_unchanged": True,
        "original_module_globals_modified": False,
        "original_encoder_and_compile_recipe_unchanged": True,
        "full_three_shards_before_SAE_load": True,
        "copy_feature_IDs_between_layers": False,
        "cached_analysis_sidecar_accepted_as_authority": False,
    }


def whole_three_shards_ready(behavior):
    sources, cohorts = behavior["sources"], behavior["cohorts"]
    return bool(
        len(sources) == 3
        and len(cohorts) == 1
        and all(
            s["status"] == "verified_FULL_behavior_and_cached_states"
            and s["asset_path"] == planner.recovery.ASSET
            and s["dataset_sha256"] == planner.recovery.ASSET_SHA
            and s["n_cases"] == 32
            and "family_collision_recovery" in s["fresh_source_auditor_proof"]
            for s in sources
        )
        and cohorts[0]["dataset_sha256"] == planner.recovery.ASSET_SHA
        and cohorts[0]["whole_expected_cases"] == 96
        and cohorts[0]["verified_cases"] == 96
        and cohorts[0]["all_cohort_cases_FULL_verified"] is True
        and not cohorts[0]["missing_case_ids"]
    )


class FreshPlanView:
    """Per-call in-memory proof, freshly audited now; not a persisted sidecar."""

    def __init__(self, report, run_dirs, root):
        self.report = report
        self.root = Path(root).resolve()
        self.runs = [planner.repository_run(p, self.root) for p in run_dirs]

    def __getattr__(self, name):
        return getattr(planner, name)

    def plan_runs(self, run_dirs, *, root=ROOT, plan=None, state=None):
        if (
            Path(root).resolve() != self.root
            or [planner.repository_run(p, self.root) for p in run_dirs] != self.runs
        ):
            raise ValueError("Fresh_in_memory_FULL_plan_must_match_same_exact_sources")
        return copy.deepcopy(self.report)


def scan_runs_multilayer(
    run_dirs, *, checkpoint_paths=None, layers=LAYERS, root=ROOT, plan=None, state=None
):
    root = Path(root).resolve()
    runs, layers = list(run_dirs), checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if any(type(layer) is not int or layer not in layers for layer in paths):
        raise ValueError("Checkpoint_mapping_has_unknown_or_unrequested_layer")
    proof = adapter_provenance(root=root)
    # One fresh authoritative audit per supplied run, before ANY SAE load.
    behavior = planner.plan_runs(runs, root=root, plan=plan, state=state)
    if not whole_three_shards_ready(behavior):
        return {
            "schema_version": 1,
            "status": "waiting_three_FULL_typepilot_shards",
            "layers_zero_based": list(layers),
            "behavior_gate_plan": behavior,
            "manifest_path": MANIFEST_PATH,
            "manifest_sha256": MANIFEST_SHA,
            "layer_status": [
                {
                    "layer_zero_based": layer,
                    "SAE_loaded": False,
                    "status": "waiting_three_FULL_typepilot_shards",
                }
                for layer in layers
            ],
            "bundles": [],
            "model_generation_calls": 0,
            "queue_writes": 0,
            "layer_influence_maximum_claim": False,
            "feature_ID_copy_between_layers": False,
            "same_DISC_pairs_per_layer": True,
            "causal_effect_tested": False,
            "adapter_provenance": proof,
        }, None
    view = FreshPlanView(behavior, runs, root)
    namespace = {**vars(frozen), "planner": view}
    core = planner.isolated_clone(frozen.scan_runs_multilayer, namespace)
    report, tensors = core(
        runs, checkpoint_paths=paths, layers=layers, root=root, plan=plan, state=state
    )
    report["adapter_provenance"] = proof
    for bundle in report["bundles"]:
        bundle["adapter_provenance"] = proof
    return report, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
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
    report, tensors = scan_runs_multilayer(
        args.run,
        checkpoint_paths=paths,
        layers=args.layers,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    if args.output_dir:
        print(json.dumps(save_multilayer_bundle(args.output_dir, report, tensors)))
    else:
        print(planner.encoded(report).decode(), end="")


if __name__ == "__main__":
    main()
