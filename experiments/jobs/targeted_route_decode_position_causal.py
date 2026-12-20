"""Separate first-versus-later native decode positions; frozen bank and strength."""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
import textwrap
import types
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_route_temporal_causal as frozen  # noqa: E402

JOB = "targeted_route_decode_position_causal"
PREFIX = "research_20261007_route_decode_position_"
ROLE = "one_DISC_route_L55_fixed_K24_first_vs_later_actual_decode_diagnostic"
LAYER, ALPHA, SEEDS = frozen.LAYER, frozen.ALPHA, frozen.SEEDS
PHASES = ("first_decode_only", "later_decode_only")
LIMIT = (
    "One previously observed DISC route pair and one same-lineage safety CF. "
    "Frozen own L55 K24 and alpha1.25. FIRST means native forward ordinal1 after "
    "prefill0, LATER means ordinal>=2; no token value, correct prefix or answer "
    "is used to trigger an edit. Every edited step uses its own current canonical "
    "signed TopK50 positive selected activations and its own realized BF16 RD3 "
    "norm. The earlier all-decode FULL is zero-replay reference only. Later edits "
    "cannot retract already emitted numeric tokens; EOS-only changes diagnose "
    "format/completion, not a semantic correction of that existing prefix. "
    "No minimal feature set, best layer/strength, J-Lens proof, type-wide intuition "
    "or independent generalization claim. Invalid/truncated/noop cases retained."
)
base, own = frozen.base, frozen.own
DynamicNormUnavailable = frozen.DynamicNormUnavailable


def step_post(h0, *, phase, arm, step, sae, bank, directions, random_directions):
    if type(step) is not int or not 0 <= step < 64:
        raise ValueError("Bounded_actual_forward_index_required")
    if phase not in ("baseline", "identity", *PHASES):
        raise ValueError("Prespecified_first_or_later_decode_rule_required")
    edit = (phase == "first_decode_only" and step == 1) or (
        phase == "later_decode_only" and step >= 2
    )
    post, receipt = frozen.step_post(
        h0,
        phase="prefill_and_decode" if edit else "baseline",
        arm=arm,
        step=step,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=random_directions,
    )
    return post, {**receipt, "position_rule": phase}


def clone(function, namespace):
    """Same frozen code object in private globals, never patch its original globals."""
    result = types.FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


_BOUND = dict(vars(frozen))
_BOUND.update(
    ROOT=ROOT, JOB=JOB, PREFIX=PREFIX, ROLE=ROLE, LAYER=LAYER, ALPHA=ALPHA,
    SEEDS=SEEDS, PHASES=PHASES, LIMIT=LIMIT, step_post=step_post,
)
for _name in ("planned_attempts", "validate_trajectory_tokens",
              "generate_temporal", "evaluate"):
    _BOUND[_name] = clone(getattr(frozen, _name), _BOUND)
_BOUND["trajectory_hook"] = contextmanager(clone(frozen.trajectory_hook.__wrapped__, _BOUND))
planned_attempts = _BOUND["planned_attempts"]
trajectory_hook = _BOUND["trajectory_hook"]
validate_trajectory_tokens = _BOUND["validate_trajectory_tokens"]
generate_temporal = _BOUND["generate_temporal"]
evaluate = _BOUND["evaluate"]


class _RuntimeBinding(ast.NodeTransformer):
    changed = 0

    def visit_ImportFrom(self, node):
        if node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                    alias.name = "prepare_targeted_route_decode_position_causal_20261007"
                    self.changed += 1
        return node


_TREE = ast.parse(textwrap.dedent(inspect.getsource(frozen.run)))
_REWRITE = _RuntimeBinding()
_TREE = _REWRITE.visit(_TREE)
if _REWRITE.changed != 1:
    raise ValueError("Exactly_one_frozen_runtime_builder_import_binding_required")
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _BOUND)
run = _BOUND["run"]
RUNTIME_BODY_IMPORT_ONLY_REBOUND = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
