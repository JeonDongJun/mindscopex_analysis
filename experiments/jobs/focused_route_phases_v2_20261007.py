"""Prospective all12 fixed-bank comparison with first-token-capable intervention."""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_route_family_decode_transfer as old  # noqa: E402

JOB = "focused_route_phases_v2_20261007"
PREFIX = "research_20261007_focused_route_phases_"
ROLE = "prospective_same_route_family_fixed_bank_first_token_capable_timing_diagnostic"
PHASES = ("decode_only", "prefill_and_decode")
LAYER, ALPHA, SEEDS = old.LAYER, old.ALPHA, old.SEEDS
LIMIT = (
    "All12 known route-family recipients, no wrong-only selection. Same frozen L55/K24 "
    "alpha1.25 and native OFF64 once per arm. Compare decode-only with prefill-and-decode; "
    "the latter can change the first generated token. Timing choices are conditioned on "
    "previous first-digit errors, hence exploratory, not an independent final test. "
    "Original decode-only authority and results remain unchanged. No feature or strength "
    "retuning, gold-dependent trigger or copied cross-layer IDs. RD3 matches each "
    "control trajectory's own hypothetical K24 physical norm. Preserve all wrong, "
    "truncated, invalid, inactive, clean and CF outcomes and every actual generation."
)
base, own = old.base, old.own
DynamicNormUnavailable = old.DynamicNormUnavailable


def execution_namespace():
    frozen = old.support.frozen
    namespace = {
        **vars(frozen),
        "ROOT": ROOT,
        "JOB": JOB,
        "PREFIX": PREFIX,
        "ROLE": ROLE,
        "PHASES": PHASES,
        "LIMIT": LIMIT,
    }
    for name, function in vars(frozen).items():
        if isinstance(function, FunctionType) and function.__module__ == frozen.__name__:
            if name == "trajectory_hook":
                namespace[name] = contextmanager(
                    old.support._clone(function.__wrapped__, namespace)
                )
            else:
                namespace[name] = old.support._clone(function, namespace)
    namespace["evaluate"] = old.support._clone(old.evaluate, namespace)
    tree = old.support._CountRecipe().visit(ast.parse(inspect.getsource(frozen.run)))
    imports = prints = weights = prefills = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                    alias.name = "prepare_focused_route_phases_v2_20261007"
                    imports += 1
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            node.args = ast.parse(
                "[f'DONE focused route phases: {len(rows)}/{len(attempts)} actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"]",
                mode="eval",
            ).body.elts
            prints += 1
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "weights" for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            node.value = ast.parse(
                "builder.verify_model_continuity(proof, asset)", mode="eval"
            ).body
            weights += 1
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "attempt"
        ):
            for index, statement in enumerate(node.body):
                if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "key"
                    for target in statement.targets
                ):
                    node.body[index:index] = ast.parse(
                        "if label=='identity' or label.startswith('decode_only:'):\n"
                        "    baseline=next(r for r in rows if r['case_id']==cid "
                        "and r['arm']=='baseline')\n"
                        "    builder.verify_unmodified_prefill(row,events,tensors,baseline,"
                        "ledgers[baseline['condition_key']],states[baseline['condition_key']])"
                    ).body
                    prefills += 1
                    break
    if (imports, prints, weights, prefills) != (1, 1, 1, 1):
        raise ValueError("Exact_frozen_run_recipe_bindings_required")
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace


_BOUND = execution_namespace()
run = _BOUND["run"]
planned_attempts = _BOUND["planned_attempts"]
step_post = _BOUND["step_post"]
generate_temporal = _BOUND["generate_temporal"]
evaluate = _BOUND["evaluate"]
validate_trajectory_tokens = _BOUND["validate_trajectory_tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
