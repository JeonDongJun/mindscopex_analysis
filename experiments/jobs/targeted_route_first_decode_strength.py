"""Prespecified first-decode contribution-subtraction curve, not strength fitting."""

from __future__ import annotations

import argparse
import ast
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_route_decode_position_causal as position  # noqa: E402

frozen = position.frozen
JOB = "targeted_route_first_decode_strength"
PREFIX = "research_20261007_route_first_dose_"
ROLE = "one_DISC_route_fixed_L55_K24_first_decode_prespecified_strength_diagnostic"
LAYER, ALPHA, SEEDS = position.LAYER, position.ALPHA, position.SEEDS
GRID = (0.5, 1.0, 1.25, 1.5)
NEW_ALPHAS = (0.5, 1.0, 1.5)
PHASE_ALPHA = {"first_decode_a050": 0.5, "first_decode_a100": 1.0, "first_decode_a150": 1.5}
PHASES = tuple(PHASE_ALPHA)
LIMIT = (
    "One known DISC route pair and its same-lineage safety CF. Fixed own L55 K24; "
    "prespecified contribution subtraction 50%, 100%, 125%, 150%, not optimal-alpha "
    "fitting. Alpha1 means subtracting 100% of selected positive SAE decoder "
    "contribution, NOT guaranteed zero re-encoded feature activation in an "
    "overcomplete nonorthogonal dictionary. Alpha1.25 subtracts 125% of that "
    "contribution, not 125% of thought. Source first-decode alpha1.25 12 conditions "
    "are fresh FULL-audited zero-replay references. New alpha.5/1/1.5 each use "
    "native forward ordinal1 only, own current signed TopK50 and own BF16 RD3 "
    "norm. No token-value/answer trigger, feature refit, independent validation, "
    "best-dose/minimum-feature/semantic-intuition/J-Lens claim. CF EOS-only changes "
    "are completion safety, not correction of its already emitted answer."
)
base, own = frozen.base, frozen.own
DynamicNormUnavailable = frozen.DynamicNormUnavailable
clone = position.clone


def bind_body(module, name, namespace, *, counts=False, helper_import=False):
    """Read source bytes, not cross-platform co_filename/inspect caches."""
    module_tree = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
    body = next(n for n in module_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)

    class Rewrite(ast.NodeTransformer):
        changes = 0

        def visit_ImportFrom(self, node):
            if helper_import and node.module == "scripts":
                for alias in node.names:
                    if alias.name == "prepare_targeted_route_temporal_causal_20261007":
                        alias.name = "prepare_targeted_route_first_decode_strength_20261007"
                        self.changes += 1
            return node

        def visit_Constant(self, node):
            if not counts:
                return node
            if type(node.value) is int and node.value in (30, 27):
                return ast.copy_location(ast.Constant({30: 42, 27: 39}[node.value]), node)
            if isinstance(node.value, str):
                value = node.value.replace("30/30", "42/42").replace("/30 actual", "/42 actual")
                return ast.copy_location(ast.Constant(value), node)
            return node

    rewrite = Rewrite()
    tree = rewrite.visit(ast.Module(body=[body], type_ignores=[]))
    if helper_import and rewrite.changes != 1:
        raise ValueError("Exactly_one_runtime_helper_import_required")
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace[name]


_DOSE_STEPS = {alpha: clone(frozen.step_post, {**vars(frozen), "ALPHA": alpha}) for alpha in GRID}


def step_post(h0, *, phase, arm, step, sae, bank, directions, random_directions):
    if type(step) is not int or not 0 <= step < 64:
        raise ValueError("Bounded_actual_forward_index_required")
    if phase not in ("baseline", "identity", *PHASES):
        raise ValueError("Prespecified_first_decode_alpha_only")
    alpha = PHASE_ALPHA.get(phase, ALPHA)
    post, receipt = _DOSE_STEPS[alpha](
        h0,
        phase="prefill_and_decode" if phase in PHASES and step == 1 else "baseline",
        arm=arm,
        step=step,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=random_directions,
    )
    receipt = {**receipt, "position_rule": phase}
    if phase in PHASES and step == 1:
        reference, _ = reference_step(
            h0,
            arm=arm,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=random_directions,
        )
        if reference is None:
            raise DynamicNormUnavailable("Archived_alpha125_physical_bridge_unavailable")
        receipt["zero_generation_alpha125_post_sha256"] = frozen.tensor_digest(reference)
    return post, receipt


def reference_step(h0, *, arm, sae, bank, directions, random_directions):
    """Physical alpha1.25 source reference, not an extra generated response."""
    post, receipt = _DOSE_STEPS[1.25](
        h0,
        phase="prefill_and_decode",
        arm=arm,
        step=1,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=random_directions,
    )
    return post, {**receipt, "position_rule": "first_decode_only"}


_BOUND = {
    **vars(frozen),
    "ROOT": ROOT,
    "JOB": JOB,
    "PREFIX": PREFIX,
    "ROLE": ROLE,
    "PHASES": PHASES,
    "LIMIT": LIMIT,
    "step_post": step_post,
}
for _name in ("planned_attempts", "validate_trajectory_tokens", "generate_temporal"):
    _BOUND[_name] = clone(getattr(frozen, _name), _BOUND)
_BOUND["trajectory_hook"] = contextmanager(clone(frozen.trajectory_hook.__wrapped__, _BOUND))
planned_attempts = _BOUND["planned_attempts"]
validate_trajectory_tokens = _BOUND["validate_trajectory_tokens"]
generate_temporal = _BOUND["generate_temporal"]
trajectory_hook = _BOUND["trajectory_hook"]
evaluate = bind_body(frozen, "evaluate", _BOUND, counts=True)
run = bind_body(frozen, "run", _BOUND, counts=True, helper_import=True)
FROZEN_RUN_CHANGES = "one helper import and condition denominator30->42 only"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
