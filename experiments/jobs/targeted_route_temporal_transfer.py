"""Fresh fixed decode-only K24 transfer; immutable numerical/native support."""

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

from experiments.jobs import targeted_route_temporal_causal as frozen  # noqa: E402

JOB = "targeted_route_temporal_transfer"
PREFIX = "research_20261007_route_decode_transfer_"
ROLE = "posthoc_DISC_fixed_L55_K24_decode_only_HELD_and_normal_diagnostic"
PHASES = ("decode_only",)
ALPHA, LAYER, SEEDS = frozen.ALPHA, frozen.LAYER, frozen.SEEDS
LIMIT = (
    "A new explicit posthoc diagnostic permission, only after the actual FULL decode-only "
    "DISC trap rescue and DISC clean preservation. The original source's transfer flag "
    "remains False and is not treated as permission. Fixed own L55 K24/alpha1.25, "
    "OFF64 greedy42; no feature, strength, layer or recipient-outcome selection. "
    "All24 whole-family internal development HELD recipients plus six known arithmetic "
    "controls, separate strata; neither is a new independent final benchmark. "
    "Every decode step uses current recipient signed TopK50 positive coefficients only. "
    "RD3 match each RD trajectory's hypothetical current K24 norm, not the main path. "
    "Baseline/identity/raw tokens/h0/head/whole named weights must match. Inactive, wrong, "
    "invalid, EOS and truncated outputs remain in the denominator. No transfer success "
    "from merely preserving already-correct inactive inputs."
)


def planned_attempts(cases):
    arms = ("baseline", "identity", "decode_only:K24",
            *("decode_only:RD_" + str(seed) for seed in SEEDS))
    return [{"case_id": case["case_id"], "arm": arm, "status": "not_run"}
            for case in cases for arm in arms]


def _clone(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def bound_native_namespace():
    """Private role/site binding, never change any frozen module's globals."""
    namespace = {**vars(frozen), "ROOT": ROOT, "JOB": JOB, "PREFIX": PREFIX, "ROLE": ROLE,
                 "PHASES": PHASES, "LIMIT": LIMIT, "planned_attempts": planned_attempts}
    for name, value in vars(frozen).items():
        if isinstance(value, FunctionType) and value.__module__ == frozen.__name__:
            if name == "trajectory_hook":
                namespace[name] = contextmanager(_clone(value.__wrapped__, namespace))
            else:
                namespace[name] = _clone(value, namespace)
    namespace["planned_attempts"] = planned_attempts
    return namespace


_BOUND = bound_native_namespace()
base, own, DynamicNormUnavailable = frozen.base, frozen.own, frozen.DynamicNormUnavailable
generate_temporal = _BOUND["generate_temporal"]
step_post = _BOUND["step_post"]
validate_trajectory_tokens = frozen.validate_trajectory_tokens


class _CountRecipe(ast.NodeTransformer):
    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 30:
            return ast.copy_location(ast.parse("len(attempts)", mode="eval").body, node)
        return node


def _bind_evaluate():
    tree = ast.parse(inspect.getsource(frozen.evaluate))
    tree = _CountRecipe().visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for index, key in enumerate(node.keys):
                if isinstance(key, ast.Constant) and key.value == "n_unique_inputs":
                    node.values[index] = ast.parse(
                        "len({a['case_id'] for a in attempts})", mode="eval").body
    namespace = dict(_BOUND)
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["evaluate"]


evaluate = _bind_evaluate()
_BOUND["evaluate"] = evaluate


def _bind_run():
    tree = _CountRecipe().visit(ast.parse(inspect.getsource(frozen.run)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                    alias.name = "prepare_targeted_route_temporal_transfer_20261007"
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "print"):
            node.args = ast.parse(
                "[f'DONE route decode transfer: {len(rows)}/{len(attempts)} actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"]", mode="eval").body.elts
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "weights" for t in node.targets):
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                node.value = ast.parse(
                    "builder.verify_model_continuity(proof, asset)", mode="eval").body
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.target.id == "attempt":
                for index, statement in enumerate(node.body):
                    if isinstance(statement, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == "key"
                            for target in statement.targets):
                        node.body[index:index] = ast.parse(
                            "if label != 'baseline':\n"
                            "    baseline = next(r for r in rows if r['case_id']==cid "
                            "and r['arm']=='baseline')\n"
                            "    builder.verify_unmodified_prefill(row, events, tensors, baseline, "
                            "ledgers[baseline['condition_key']], "
                            "states[baseline['condition_key']])").body
                        break
    namespace = dict(_BOUND)
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["run"]


run = _bind_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
