"""Pinned cat-pair FULL recovery when the original launcher CLI receipt is missing.

No CLI success is imputed or written. Only the original launcher's transport
receipt predicates are replaced by genuine remote job rc0/DONE/FULL evidence.
Every original archive and native numerical gate executes in private namespaces.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import append_greedy_cat_norm_diagnostic_20261006 as payload  # noqa: E402
from scripts import append_greedy_strength_precision_curve_20261006 as full  # noqa: E402
from scripts import export_targeted_position_and_pair_20261007 as exporter  # noqa: E402
from scripts import prepare_targeted_cat_pair_sufficiency_20261007 as frozen  # noqa: E402

SCRIPT_PATH = "scripts/audit_targeted_cat_pair_transport_recovery_20261007.py"
RUN = "results/runs/20261007-064034_research_20261007_cat_pair_a1e75312a1be"
NAME = "research_20261007_cat_pair_a1e75312a1be"
FULL_SHA = "f4b961662f650c9bb40eb6e7064fa1509b97c1013ce79d96310c9c3d90aa71a8"
RECOVERY_ID = "pinned_cat_pair18_missing_original_CLI_genuine_remote_FULL_v1"
PINS = {
    frozen.JOB_PATH: "2b9e49764a811be0e836f7dd807aa7cf73d4826f885c8fb59da14f9f0324e9f0",
    frozen.SCRIPT_PATH: "e58f8efc074d727c0deb45000af1528c11d01bf42c75f2e66079a82b7daf04ba",
    "scripts/append_greedy_cat_norm_diagnostic_20261006.py":
        "e91cff484917f1d6cfa0a482ed3d1513c659f08199cb20a8e72b8610af8c7f76",
    "scripts/append_greedy_strength_precision_curve_20261006.py":
        "981e07f6eb770fa2426e76b82c86ac53b9b552b199f81052f97a4e76408a4b7e",
}


def validate_support(root=ROOT):
    for path, expected in PINS.items():
        if frozen.digest((Path(root) / path).read_bytes()) != expected:
            raise ValueError("Pinned_original_pair_or_transport_auditor_changed")


def _references_execution(node):
    return any(isinstance(n, ast.Name) and n.id == "execution" for n in ast.walk(node))


def transport_function(module, name, *, expected_predicates, bindings=None):
    """Delete ONLY the literal original missing-CLI assignment/predicates."""
    raw = Path(module.__file__).read_bytes()
    tree = ast.parse(raw)
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    changed = copy.deepcopy(original)
    assignments, removed = 0, 0
    result = []
    for node in changed.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ) and node.targets[0].id == "execution":
            if "exec_status.json" not in ast.unparse(node.value):
                raise ValueError("Only_original_exec_status_assignment_may_be_excluded")
            assignments += 1
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
            kept = []
            for clause in node.test.values:
                if _references_execution(clause):
                    removed += 1
                else:
                    kept.append(clause)
            if not kept:
                raise ValueError("No_non_CLI_transport_predicate_may_be_removed")
            node.test = ast.BoolOp(op=node.test.op, values=kept) if len(kept) > 1 else kept[0]
        result.append(node)
    changed.body = result
    if assignments != 1 or removed != expected_predicates or _references_execution(changed):
        raise ValueError("Exact_missing_CLI_only_AST_change_required")
    namespace = {**vars(module), **(bindings or {})}
    adapted = ast.Module(body=[changed], type_ignores=[])
    ast.fix_missing_locations(adapted)
    exec(compile(adapted, str(Path(module.__file__)), "exec"), namespace)
    evidence = {
        "function": name,
        "original_source_sha256": frozen.digest(raw),
        "original_body_AST_sha256": frozen.digest(ast.dump(original).encode()),
        "adapted_body_AST_sha256": frozen.digest(ast.dump(changed).encode()),
        "removed_original_exec_status_assignments": assignments,
        "removed_original_CLI_predicates": removed,
        "remaining_body_copied_without_other_edits": True,
    }
    return namespace[name], evidence


def validate_remote_completion(run, *, root=ROOT):
    """Scope only this actual missing-receipt FULL; never accept a failed CLI file."""
    root, run = Path(root).resolve(), Path(run).resolve()
    if run != (root / RUN).resolve() or not run.is_relative_to(root / "results/runs"):
        raise ValueError("Only_the_pinned_actual_cat_pair_run_is_recoverable")
    if (run / "exec_status.json").exists():
        raise ValueError("Missing_original_CLI_only_not_existing_failed_CLI")
    raw = (run / "artifacts.zip").read_bytes()
    if frozen.digest(raw) != FULL_SHA:
        raise ValueError("Exact_original_recovered_FULL_SHA_required")
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    progress = json.loads((run / "artifacts/progress.json").read_bytes())
    log = (run / "artifacts/job.log").read_text(encoding="utf8")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    marker = "DONE native cat-v4 LOFO24: 18 collected conditions"
    if (
        config["run"] != {"name": NAME, "job": frozen.science.JOB}
        or manifest.get("run_name") != NAME
        or manifest.get("job") != frozen.science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir") != config["remote"]["output_root"] + "/" + NAME
        or progress.get("stage") != "complete"
        or type(progress.get("completed")) is not int
        or progress["completed"] != 18
        or type(progress.get("total")) is not int
        or progress["total"] != 18
        or log.splitlines().count(marker) != 1
        or "JOB_FAILED" in log
    ):
        raise ValueError("Genuine_original_remote_rc0_DONE_typed18_completion_required")
    return {
        "id": RECOVERY_ID,
        "original_CLI_completion": "unavailable_missing_original_launcher_receipt",
        "original_CLI_returncode_imputed": False,
        "original_CLI_DONE_receipt_imputed": False,
        "original_exec_status_created": False,
        "genuine_remote_job_returncode": 0,
        "genuine_remote_job_DONE": marker,
        "typed_remote_progress": progress,
        "archive_sha256": FULL_SHA,
        "new_model_generations": 0,
    }


def recovered_verifier(*, root=ROOT):
    validate_support(root)
    adapted_payload, payload_AST = transport_function(
        payload, "verified_payloads", expected_predicates=4
    )
    adapted_full, full_AST = transport_function(
        full, "verify_full_bundle", expected_predicates=4,
        bindings={"verified_payloads": adapted_payload},
    )

    def verify(run, required=full.REQUIRED):
        run = Path(run).resolve()
        if run != (Path(root).resolve() / RUN).resolve():
            return full.verify_full_bundle(run, required)
        validate_remote_completion(run, root=root)
        return adapted_full(run, required)

    return verify, {"payload": payload_AST, "whole_FULL": full_AST}


def workflow_evidence(plan=None, state=None):
    if plan is None and state is None:
        return {"status": "not_inferred", "mutated": False}
    if plan is None or state is None:
        raise ValueError("Both_readonly_queue_and_original_state_or_neither_required")
    jobs = [j for j in plan["jobs"] if j["id"] == NAME]
    record = state.get("jobs", {}).get(NAME, {})
    if len(jobs) != 1 or record.get("fingerprint") != full.fingerprint(jobs[0]):
        raise ValueError("Exact_original_owned_job_fingerprint_required")
    return {**{k: record.get(k) for k in ("status", "error", "fingerprint", "run_dir")},
            "mutated": False, "success_not_inferred_from_workflow": True}


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not Path(run_dir).is_absolute():
        run = (root / run_dir).resolve()
    recovery = validate_remote_completion(run, root=root)
    verify, ast_proof = recovered_verifier(root=root)
    proxy = SimpleNamespace(**{**vars(frozen.frozen), "verify_full_bundle": verify})
    original = frozen.science.clone(frozen.audit_run, {**vars(frozen), "frozen": proxy})
    proof = original(run, root=root)
    values, hashes, receipt = verify(run, frozen.REQUIRED)
    recovery.update(
        original_workflow=workflow_evidence(plan, state),
        original_cat_audit_same_code_object=(original.__code__ is frozen.audit_run.__code__),
        original_native_numerical_gates_unchanged=True,
        historical_parent_original_CLI_verifier_unchanged=True,
        FULL_all_member_sha256=hashes,
        archive_sha256=receipt["archive_sha256"],
        transport_AST_changes=ast_proof,
        recovery_auditor_source_sha256=frozen.digest((root / SCRIPT_PATH).read_bytes()),
        source_zip_sha256=frozen.digest((run / "source.zip").read_bytes()),
        original_source_pins=dict(PINS),
    )
    if (run / "exec_status.json").exists():
        raise ValueError("Original_missing_CLI_scope_changed_during_audit")
    return {**proof, "missing_original_CLI_transport_recovery": recovery,
            "FULL_receipt_not_original_CLI_receipt": True,
            "original_workflow_not_promoted_to_success": True}


def read_actual(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = Path(run_dir).resolve() if Path(run_dir).is_absolute() else (root / run_dir).resolve()
    proof = audit_run(run, root=root, plan=plan, state=state)
    verify, _ = recovered_verifier(root=root)
    values, _, _ = verify(run, frozen.REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = frozen.load_inputs(config, root=root)
    result = exporter.presentation_data(
        "pair", proof, asset, values["response_ledger.json"], values["attempt_ledger.json"]
    )
    result.update(model_id=config["model"]["id"], dtype=config["model"]["dtype"])
    result["missing_original_CLI_transport_recovery"] = proof[
        "missing_original_CLI_transport_recovery"]
    result["original_workflow_not_promoted_to_success"] = True
    return proof, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    proof, data = read_actual(
        args.run_dir,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    files = exporter.save(data) if args.save else []
    if args.save:
        run = args.run_dir.resolve()
        frozen.save_fixed(
            run / "analysis_missing_original_CLI_recovery.json", frozen.encoded(proof)
        )
    print(json.dumps({"files": files, "counts": data["counts"],
                      "recovery_id": RECOVERY_ID, "original_CLI_completion": "unavailable"}))


if __name__ == "__main__":
    main()
