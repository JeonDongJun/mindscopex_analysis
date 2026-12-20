"""Warranty72 import transport v2; immutable scientific V1 body unchanged."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_warranty_fixed_bank_causal as original  # noqa: E402

JOB = "targeted_warranty_fixed_bank_causal_v2"
PREFIX = "research_20261007_warranty_L63_K8_v2_"
ROLE, SCOPE, SCOPES, LIMIT = original.ROLE, original.SCOPE, original.SCOPES, original.LIMIT


def namespace(*, root=ROOT):
    original.frozen.binding.verify_frozen(root)
    ns = {**original._BOUND, "ROOT": Path(root), "JOB": JOB, "PREFIX": PREFIX}
    old_name = "prepare_targeted_warranty_fixed_bank_causal_20261007"
    old_fromlist = ("prepare_targeted_fixed_bank_transfer_l63_v2_20261007",)
    new_name = "prepare_targeted_warranty_fixed_bank_causal_v2_20261007"
    for key, function in original._BOUND.items():
        if not isinstance(function, FunctionType) or function.__globals__ is not original._BOUND:
            continue
        code = function.__code__
        if key == "run":
            if code.co_names.count(old_name) != 1 or code.co_consts.count(old_fromlist) != 1:
                raise ValueError("Exact_original_cold_import_name_and_fromlist_boundary_required")
            code = code.replace(
                co_names=tuple(new_name if name == old_name else name for name in code.co_names),
                co_consts=tuple(
                    (new_name,) if value == old_fromlist else value for value in code.co_consts
                ),
            )
        clone = FunctionType(
            code, ns, function.__name__, function.__defaults__, function.__closure__
        )
        clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
        ns[key] = clone
    return ns


_BOUND = namespace()
for _key in (
    "base",
    "native_layer",
    "own",
    "SEEDS",
    "ARMS",
    "FAMILY_PROTOCOL",
    "checked_layer",
    "checked_alpha",
    "generate_native",
    "planned_attempts",
    "make_posts",
    "evaluate",
    "emit_verified_done",
    "run",
):
    globals()[_key] = _BOUND[_key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    _BOUND["run"](args.config, args.output_root)
