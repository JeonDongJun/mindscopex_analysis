"""Fresh FULL authority adapter; original planner bytecode and globals stay frozen."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import audit_targeted_typepilot_family_recovery_20261007 as recovery  # noqa: E402
from scripts import export_targeted_causal_presentation_20261007 as reporting  # noqa: E402
from scripts import plan_targeted_feature_followups_20261007 as frozen  # noqa: E402

SCRIPT_PATH = "scripts/plan_targeted_feature_followups_recovered_20261007.py"
FROZEN_PATH = "scripts/plan_targeted_feature_followups_20261007.py"
FROZEN_SHA = "26b9d44c3ec7d4f543784de6ece0cdc9323d9cd22186d48477436934a2edae5a"
RECOVERY_PATH = "scripts/audit_targeted_typepilot_family_recovery_20261007.py"
RECOVERY_SHA = "5d63370216ac7c52629d121b89dade6edf30c45b252afbec14199397eabc8ff7"
REPORTING_PATH = "scripts/export_targeted_causal_presentation_20261007.py"
REPORTING_SHA = "90bcb1630a3845a5d8b0c9de707deabc927a1f66f890a9a837f462b2f0ee60ec"
SOURCE_CLOSURE = (SCRIPT_PATH, FROZEN_PATH, RECOVERY_PATH, REPORTING_PATH)
MODEL, TARGETED_JOB, STRUCTURAL_JOB = frozen.MODEL, frozen.TARGETED_JOB, frozen.STRUCTURAL_JOB
LAYERS, TYPES, BLOCK, ASSETS, SHA = (
    frozen.LAYERS,
    frozen.TYPES,
    frozen.BLOCK,
    frozen.ASSETS,
    frozen.SHA,
)
encoded, digest, typed_equal = frozen.encoded, frozen.digest, frozen.typed_equal
repository_run, write_report = frozen.repository_run, frozen.write_report
validate_asset, validate_rows, pair_gates = (
    frozen.validate_asset,
    frozen.validate_rows,
    frozen.pair_gates,
)
support_table, numeric, numeric_generated_output = (
    frozen.support_table,
    frozen.numeric,
    frozen.numeric_generated_output,
)


def adapter_provenance(*, root=ROOT):
    root = Path(root)
    if digest((root / FROZEN_PATH).read_bytes()) != FROZEN_SHA:
        raise ValueError("Frozen_original_planner_source_SHA_required")
    if digest((root / RECOVERY_PATH).read_bytes()) != RECOVERY_SHA:
        raise ValueError("Frozen_independently_reviewed_recovery_authority_required")
    if digest((root / REPORTING_PATH).read_bytes()) != REPORTING_SHA:
        raise ValueError("Frozen_original_workflow_evidence_reader_required")
    return {
        "id": "fresh_FULL_authority_with_isolated_original_planner_bytecode_v1",
        "source_code_sha256": {
            p: digest((root / p).read_bytes()) for p in SOURCE_CLOSURE
        },
        "original_collect_source_body_unchanged": True,
        "original_plan_runs_body_unchanged": True,
        "original_metadata_rows_cache_numeric_model_regime_unchanged": True,
        "original_module_globals_modified": False,
        "cached_analysis_sidecar_accepted_as_authority": False,
        "GPU_calls": 0,
        "queue_writes": 0,
        "state_writes": 0,
    }


def audit_source(run, *, root=ROOT, plan=None, state=None):
    """Only the exact metadata-v2/V1-runner asset receives the fresh recovery."""
    adapter_provenance(root=root)
    config = tomllib.loads((Path(run) / "config.toml").read_text(encoding="utf8"))
    if (
        config.get("model", {}).get("id") == MODEL
        and config.get("run", {}).get("job") == TARGETED_JOB
        and config.get("probe", {}).get("cohort_path") == recovery.ASSET
    ):
        proof = recovery.audit_run(run, root=root)
        gate = proof.get("family_collision_recovery", {})
        if (
            gate.get("id") != recovery.RECOVERY_ID
            or gate.get("status") != "scientific_audit_passed_original_workflow_not_modified"
            or gate.get("original_FULL_audit_body_AST_identical") is not True
            or gate.get("source_semantic_family_preserved_in_case_metadata") is not True
            or gate.get("row_scorer_family_strictly_primary_type") is not True
            or gate.get("all_other_metadata_exact") is not True
            or gate.get("all_original_later_row_gates_called_unchanged") is not True
            or gate.get("original_workflow_state_modified") is not False
            or gate.get("original_helper_and_runner_modified") is not False
            or gate.get("frozen_asset_sha256") != recovery.ASSET_SHA
            or gate.get("recovery_auditor_sha256") != RECOVERY_SHA
            or not isinstance(gate.get("FULL_all_member_sha256"), dict)
        ):
            raise ValueError("Fresh_exact_family_boundary_FULL_authority_required")
        return proof
    return frozen.audit_source(run, root=root, plan=plan, state=state)


def isolated_clone(function, namespace):
    """Same code object/defaults; a NEW globals dict, never monkeypatch a module."""
    clone = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    clone.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    clone.__annotations__ = copy.copy(function.__annotations__)
    return clone


def collect_source(run_dir, *, root=ROOT, plan=None, state=None):
    provenance = adapter_provenance(root=root)
    proofs = []

    def fresh_audit(*args, **kwargs):
        proof = audit_source(*args, **kwargs)
        proofs.append(proof)
        return proof

    namespace = {**vars(frozen), "audit_source": fresh_audit}
    core = isolated_clone(frozen.collect_source, namespace)
    record, bundle = core(run_dir, root=root, plan=plan, state=state)
    if bundle is None:
        return record, bundle
    if len(proofs) != 1:
        raise ValueError("Exactly_one_fresh_FULL_authority_per_source_required")
    proof = proofs[0]
    run = repository_run(run_dir, Path(root).resolve())
    gate = proof.get("family_collision_recovery")
    if gate is not None:
        for name, expected in gate["FULL_all_member_sha256"].items():
            if (
                Path(name).name != name
                or digest((run / "artifacts" / name).read_bytes()) != expected
            ):
                raise ValueError("Every_current_FULL_member_bound_to_fresh_authority_required")
        if gate["source_zip_sha256"] != record["source_zip_sha256"]:
            raise ValueError("Actual_source_zip_fresh_authority_identity_required")
        if (
            record["cache"]["file_sha256"]
            != gate["FULL_all_member_sha256"][record["cache"]["file"]]
        ):
            raise ValueError("Cached_native_states_must_belong_to_actual_FULL_archive")
    record["fresh_source_auditor_proof"] = proof
    record["adapter_provenance"] = provenance
    record["original_workflow_evidence"] = reporting.workflow_evidence(
        record["run_name"],
        run,
        root=root,
        plan=plan,
        state=state,
    )
    return record, bundle


def plan_runs(run_dirs, *, root=ROOT, plan=None, state=None):
    provenance = adapter_provenance(root=root)
    namespace = {**vars(frozen), "collect_source": collect_source}
    core = isolated_clone(frozen.plan_runs, namespace)
    report = core(run_dirs, root=root, plan=plan, state=state)
    report["adapter_provenance"] = provenance
    report["recovered_original_workflow_success_inferred"] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = plan_runs(
        args.run,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    if args.output:
        write_report(args.output, report)
    print(encoded(report).decode(), end="")


if __name__ == "__main__":
    main()
