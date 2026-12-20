"""Fixed p01 bank on original p02; one actual first-decode forward only."""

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

from experiments.jobs import targeted_route_decode_position_causal as position  # noqa: E402
from experiments.jobs import targeted_route_temporal_transfer as support  # noqa: E402

JOB = "targeted_route_p02_first_decode"
PREFIX = "research_20261007_route_p02_first_"
ROLE = "known_DISC_p02_fixed_p01_L55_K24_first_decode_numeral_bias_safety"
PHASES = ("first_decode_only",)
LAYER, ALPHA, SEEDS = support.LAYER, support.ALPHA, support.SEEDS
base, own, DynamicNormUnavailable = support.base, support.own, support.DynamicNormUnavailable
step_post = position.step_post
LIMIT = (
    "Original already-known p02 trap/clean gold11 and CF gold5, all three unchanged inputs. "
    "Fixed p01 own L55 K24 alpha1.25; native forward ordinal1 only, never token-value "
    "or correct-prefix triggered. This tests second-digit0 bias and known-family safety, "
    "not new generalization or a new feature fit. Baseline-correct p02 offers damage "
    "testing, not a rescue opportunity. CF5 may expose EOS/completion harm. "
    "Every eighteen native conditions include baseline/actual identity/K24/RD3; "
    "RD3 each match its own hypothetical current selected-positive K24 BF16 norm. "
    "Prefill/first output token/first-decode input remain exact; SAE bias/error/negative "
    "coefficients stay. Whole named weights/native BF16 head/restoration/source FULL "
    "must match. Original metadata recovery and workflow failures remain explicit."
)


def clone(function, namespace):
    result = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return result


def planned_attempts(cases):
    arms = (
        "baseline",
        "identity",
        "first_decode_only:K24",
        *("first_decode_only:RD_" + str(seed) for seed in SEEDS),
    )
    return [
        {"case_id": case["case_id"], "arm": arm, "status": "not_run"}
        for case in cases
        for arm in arms
    ]


_BOUND = {
    **vars(support.frozen),
    "ROOT": ROOT,
    "JOB": JOB,
    "PREFIX": PREFIX,
    "ROLE": ROLE,
    "PHASES": PHASES,
    "LIMIT": LIMIT,
    "step_post": step_post,
    "planned_attempts": planned_attempts,
}
for _name in ("generate_temporal", "validate_trajectory_tokens"):
    _BOUND[_name] = clone(getattr(support.frozen, _name), _BOUND)
_BOUND["trajectory_hook"] = contextmanager(
    clone(support.frozen.trajectory_hook.__wrapped__, _BOUND)
)
_BOUND["evaluate"] = clone(support.evaluate, _BOUND)
generate_temporal = _BOUND["generate_temporal"]
validate_trajectory_tokens, evaluate = _BOUND["validate_trajectory_tokens"], _BOUND["evaluate"]


def bind_run():
    tree = support._CountRecipe().visit(ast.parse(inspect.getsource(support.frozen.run)))
    imports = weights = prefills = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                    alias.name = "prepare_targeted_route_p02_first_decode_20261007"
                    imports += 1
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            node.args = ast.parse(
                "[f'DONE route p02 first-decode: {len(rows)}/{len(attempts)} actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"]",
                mode="eval",
            ).body.elts
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "weights" for t in node.targets
        ):
            if isinstance(node.value, ast.Constant) and node.value.value is True:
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
                    isinstance(t, ast.Name) and t.id == "key" for t in statement.targets
                ):
                    node.body[index:index] = ast.parse(
                        "if label!='baseline':\n"
                        "    baseline=next(r for r in rows if r['case_id']==cid "
                        "and r['arm']=='baseline')\n"
                        "    builder.verify_unmodified_prefill(row,events,tensors,baseline,"
                        "ledgers[baseline['condition_key']],states[baseline['condition_key']])"
                    ).body
                    prefills += 1
                    break
    if (imports, weights, prefills) != (1, 1, 1):
        raise ValueError("Exact_import_model_and_untouched_prefill_boundaries_required")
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
