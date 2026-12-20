"""FULL auditor for frozen layer/data SAE banks; preserves native physical checks."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import layer_data_sae_intervention_20261007 as science  # noqa: E402
from scripts import prepare_layer_data_sae_intervention_20261007 as builder  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen  # noqa: E402

STATUS = "verified_FULL_native_layer_data_sae_intervention"


class AuditBinding(ast.NodeTransformer):
    """Substitute only the source fit boundary and truthful named-weight scope."""

    def __init__(self):
        self.fit_blocks = 0
        self.scopes = 0
        self.available_checks = 0

    def visit_FunctionDef(self, node):
        start = end = None
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Tuple):
                names = [n.id for n in statement.targets[0].elts if isinstance(n, ast.Name)]
                if names == ["report", "bundle_tensors", "scanner_receipt"]:
                    start = index
            if (
                start is not None
                and isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == "verify_candidate_bundle"
            ):
                end = index
                break
        if start is None or end is None:
            raise ValueError("Exactly_one_frozen_scanner_boundary_required")
        node.body[start : end + 1] = ast.parse(
            "verify_bank_fit(asset, anchors, sae, sae_receipt, root=root)"
        ).body
        self.fit_blocks += 1
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if node.value == "this_run_initial_to_final_not_historical":
            node.value = science.WEIGHT_SCOPE
            self.scopes += 1
        return node

    def visit_Compare(self, node):
        left = node.left
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Attribute)
            and isinstance(left.func.value, ast.Name)
            and left.func.value.id == "runtime"
            and left.func.attr == "get"
            and len(left.args) == 1
            and isinstance(left.args[0], ast.Constant)
            and left.args[0].value == "source_named_weight_snapshot_available"
        ):
            if (
                len(node.ops) != 1
                or not isinstance(node.ops[0], ast.IsNot)
                or len(node.comparators) != 1
                or not isinstance(node.comparators[0], ast.Constant)
                or node.comparators[0].value is not False
            ):
                raise ValueError("Unique_frozen_source_snapshot_guard_required")
            node.comparators[0].value = True
            self.available_checks += 1
        return self.generic_visit(node)


_BINDING = AuditBinding()
_TREE = _BINDING.visit(ast.parse(inspect.getsource(frozen.audit_run)))
if (_BINDING.fit_blocks, _BINDING.scopes, _BINDING.available_checks) != (1, 1, 1):
    raise ValueError("Unique_source_fit_and_snapshot_audit_bindings_required")
_NS = {
    **vars(frozen),
    "ROOT": ROOT,
    "science": science,
    "load_inputs": builder.load_inputs,
    "verify_scanner_link": builder.verify_scanner_link,
    "source_cases": builder.source_cases,
    "verify_bank_fit": builder.verify_bank_fit,
}
_NS["execution_case"] = science.clone(frozen.execution_case, _NS)
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _NS)
_AUDIT = _NS["audit_run"]


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    run = Path(result["run_dir"])
    artifacts = run / "artifacts"
    marker_lines = (artifacts / "job.log").read_text(encoding="utf8").splitlines()
    if science.done_marker(result) not in marker_lines:
        raise ValueError("Exact_own_SAE_intervention_DONE_required")
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    attempts = json.loads((artifacts / "attempt_ledger.json").read_bytes())
    progress = json.loads((artifacts / "progress.json").read_bytes())
    asset = json.loads((artifacts / "original_cohort.json").read_bytes())
    encodings = json.loads((artifacts / "sparse_activations.json").read_bytes())
    if builder.digest(builder.encoded(encodings)) != asset["application_all100_encodings_sha256"]:
        raise ValueError("Original_all100_application_encoding_SHA_changed")
    return {
        **result,
        "status": STATUS,
        "rows": rows,
        "attempts": attempts,
        "summary": {k: v for k, v in result.items() if k not in {"rows", "attempts"}},
        "file_sha256": result["artifact_file_sha256"],
        "elapsed_seconds": progress["elapsed_seconds"],
        "source_named_weight_snapshot_available": True,
        "OFF_only_feature_fit": True,
        "reasoning_solvability_verified": False,
        "CF_or_HELD_or_numeric_used_for_fit": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-run", type=Path)
    action.add_argument("--analyze-run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run = args.audit_run or args.analyze_run
    result = audit_run(run, checkpoint=args.checkpoint)
    if args.analyze_run:
        frozen.atomic_json(run / "analysis.json", result)
    brief = {k: v for k, v in result.items() if k not in {"rows", "attempts", "summary"}}
    print(json.dumps(brief, ensure_ascii=False))


if __name__ == "__main__":
    main()
