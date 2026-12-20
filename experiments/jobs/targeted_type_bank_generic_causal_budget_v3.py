"""Separate budget-extended DISC authority; unchanged native causal execution."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_type_bank_generic_causal_v2 as frozen  # noqa: E402

JOB = "targeted_type_bank_generic_causal_budget_v3"
PREFIX = "research_20261007_targeted_type_bank_generic_causal_budget_v3_"
ROLE = "separate_ON8192_authorized_original_OFF_DISC_native_BF16_causal_v3"
FAMILY_PROTOCOL = frozen.FAMILY_PROTOCOL
ALPHA, SEEDS = frozen.ALPHA, frozen.SEEDS
LAYER = 55
PAIR_ID = "key_bound_shortest_route__p01"
FROZEN_JOB_PATH = "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
FROZEN_JOB_SHA = "4b344b5d43c481305ba5ebe7847ddf1b226f8052c1d52ef3d324e6b56ce84a4e"
BUILDER_MODULE = "scripts.prepare_targeted_type_bank_generic_causal_budget_v3_20261007"
LIMIT = (
    frozen.LIMIT + " Separate outcome-conditioned ON8192 discovery regime. Original "
    "ON4096 rows and original eligibility=None remain unchanged. Fitting uses only "
    "the original native OFF trap/clean states, never ON8192 hidden states. Initial "
    "scope is one known resource-constrained-path family and its fixed CF, not a "
    "type-common feature, independent benchmark or final transfer. No first-token "
    "J selection: actual wrong13 and gold10 share the first token. Fixed alpha1.25, "
    "K8/K24/identity/RD3; no strength search or heldout selection."
)
base, native_layer = frozen.base, frozen.native_layer


def verify_frozen_execution(root=ROOT):
    if hashlib.sha256((Path(root) / FROZEN_JOB_PATH).read_bytes()).hexdigest() != FROZEN_JOB_SHA:
        raise ValueError("Frozen_native_execution_recipe_changed")
    return True


def checked_layer(layer):
    if type(layer) is not int or layer != LAYER:
        raise ValueError("Budget_composite_first_stage_L55_only")
    return layer


def _clone(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def bound_execution_namespace():
    """Private bindings; no original globals or numerical function are patched."""
    verify_frozen_execution()
    namespace = {**vars(frozen), "JOB": JOB, "PREFIX": PREFIX, "ROLE": ROLE, "ROOT": ROOT,
                 "LIMIT": LIMIT, "checked_layer": checked_layer}
    for name in ("generate_native", "evaluate", "emit_verified_done"):
        namespace[name] = _clone(getattr(frozen, name), namespace)
    tree = ast.parse(inspect.getsource(frozen.run))
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               and node.module == "scripts"
               and any(alias.name == "prepare_targeted_type_bank_generic_causal_v2_20261007"
                       and alias.asname == "builder" for alias in node.names)]
    if len(imports) != 1 or len(imports[0].names) != 1:
        raise ValueError("Exactly_one_frozen_builder_dependency_binding_required")
    imports[0].names[0].name = BUILDER_MODULE.rsplit(".", 1)[1]
    exec(compile(tree, str(ROOT / FROZEN_JOB_PATH), "exec"), namespace)
    return namespace


_EXECUTION = bound_execution_namespace()
_native_generate = _EXECUTION["generate_native"]


def generate_native(model, processor, case, *, layer, arm, replacement=None):
    checked_layer(layer)
    return _native_generate(model, processor, case, layer=layer, arm=arm,
                            replacement=replacement)


_EXECUTION["generate_native"] = generate_native
_native_evaluate = _EXECUTION["evaluate"]


def evaluate(rows, attempts, asset, **gates):
    result = _native_evaluate(rows, attempts, asset, **gates)
    result.update(original_ON4096_eligibility_preserved=True,
                  original_OFF_fit_only=True, source_reasoning_budget_authority=8192,
                  causal_generation_budget=64, first_token_J_used_for_selection=False,
                  budget_composite_authority_sha256=asset["budget_composite_authority"][
                      "authority_sha256"])
    return result


_EXECUTION["evaluate"] = evaluate
emit_verified_done = _EXECUTION["emit_verified_done"]


def run(config_path, output_root):
    return _EXECUTION["run"](config_path, output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
