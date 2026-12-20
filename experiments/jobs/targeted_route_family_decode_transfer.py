"""All12 known-family route recipients; frozen own K24 decode-only numerical recipe."""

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

from experiments.jobs import targeted_route_temporal_transfer as support  # noqa: E402

JOB = "targeted_route_family_decode_transfer"
PREFIX = "research_20261007_route_family_decode_"
ROLE = "posthoc_same_known_route_family_fixed_L55_K24_decode_only_all12_replication"
PHASES = ("decode_only",)
LAYER, ALPHA, SEEDS = support.LAYER, support.ALPHA, support.SEEDS
LIMIT = (
    "All12 prespecified route-factorial recipients, including four trap/clean/CF groups. "
    "One already known resource-constrained route lineage, posthoc numerical/premise/target "
    "replication, NOT independent heldout/generalization. Frozen L55 own K24 alpha1.25; "
    "no recipient wrong-only, ON-rescue, CF, feature, strength or timing selection. "
    "Current recipient canonical signed TopK50 positive coefficients only, preserving SAE "
    "bias/error/negative values. Decode-only leaves prefill/first output token unchanged. "
    "RD3 match hypothetical current K24 norm on their OWN trajectories. Every72 actual "
    "condition, invalid/truncated/noop/clean or CF harm preserved; no archive aliases."
)
planned_attempts = support.planned_attempts
base, own, DynamicNormUnavailable = support.base, support.own, support.DynamicNormUnavailable

_BOUND = {**vars(support.frozen), "ROOT": ROOT, "JOB": JOB, "PREFIX": PREFIX, "ROLE": ROLE,
          "PHASES": PHASES, "LIMIT": LIMIT, "planned_attempts": planned_attempts}
for _name, _function in vars(support.frozen).items():
    if isinstance(_function, FunctionType) and _function.__module__ == support.frozen.__name__:
        if _name == "trajectory_hook":
            _BOUND[_name] = contextmanager(support._clone(_function.__wrapped__, _BOUND))
        else:
            _BOUND[_name] = support._clone(_function, _BOUND)
_BOUND["planned_attempts"] = planned_attempts
_BOUND["evaluate"] = support._clone(support.evaluate, _BOUND)
generate_temporal, step_post = _BOUND["generate_temporal"], _BOUND["step_post"]
validate_trajectory_tokens, evaluate = _BOUND["validate_trajectory_tokens"], _BOUND["evaluate"]


def bind_run():
    tree = support._CountRecipe().visit(ast.parse(inspect.getsource(support.frozen.run)))
    imports, weights, prefills = 0, 0, 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                    alias.name = "prepare_targeted_route_family_decode_transfer_20261007"
                    imports += 1
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "print"):
            node.args = ast.parse(
                "[f'DONE route family decode: {len(rows)}/{len(attempts)} actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"]", mode="eval").body.elts
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "weights" for target in node.targets):
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                node.value = ast.parse(
                    "builder.verify_model_continuity(proof, asset)", mode="eval").body
                weights += 1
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
                        prefills += 1
                        break
    if (imports, weights, prefills) != (1, 1, 1):
        raise ValueError("Exactly_one_runtime_import_weight_and_untouched_prefill_binding_required")
    namespace = dict(_BOUND)
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["run"]


run = bind_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
