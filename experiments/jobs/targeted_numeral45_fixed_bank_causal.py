"""Fixed L63K8 safety on all normal8: original physical aliases remain explicit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_warranty_fixed_bank_causal_v2 as original  # noqa: E402

JOB = "targeted_numeral45_fixed_bank_causal"
PREFIX = "research_20261007_numeral45_L63_K8_"
ROLE = "fixed_source_L63_K8_normal_addition_first_digit4_vs5_posthoc_safety"
SCOPE = "normal_addition_digit45_all8_posthoc_safety_not_feature_fit"
SCOPES = (SCOPE,)
LIMIT = (
    "One posthoc normal-addition family: all eight prespecified inputs, not traps, clean "
    "repairs, CRT or independent mechanisms. Existing warranty-source L63K8 and alpha1.25 "
    "remain fixed; no new feature, layer, width, strength or recipient-outcome selection. "
    "L63 is the last/readout block. Only the last actual first-prefill prompt token is "
    "edited; decode/cache-history stays native. This tests answer-first-digit4/5 safety, "
    "not a semantic intuition-feature claim. Right operands and answer values also change, "
    "so this is not a pure digit-only causal contrast. Actual token IDs must be inspected. "
    "Each recipient supplies its own positive retained signedTopK50 coefficients; negative "
    "coefficients, decoder bias and reconstruction error stay unchanged. Actual identity "
    "and recipient-specific physical-norm RD3 controls, BF16 native head/weight continuity "
    "and restoration retain the frozen protocol. Forty-eight planned logical conditions "
    "are separate from actual generations, same-input exact-physical aliases and unavailable "
    "conditions; aliases are not independent interventions. All wrong/correct/invalid/"
    "truncated/inactive/harmed outcomes remain. Actual 27B source FULL must precede proposal; "
    "sealed runtime needs no historical run directories, while native SCI reaudits source "
    "FULL. Original math6 scope, source rows, bank and scientific authority stay unchanged."
)


def namespace(*, root=ROOT):
    original.original.frozen.binding.verify_frozen(root)
    source_ns = original._BOUND
    ns = {
        **source_ns,
        "__name__": __name__,
        "ROOT": Path(root),
        "JOB": JOB,
        "PREFIX": PREFIX,
        "ROLE": ROLE,
        "SCOPE": SCOPE,
        "SCOPES": (SCOPE,),
        "LIMIT": LIMIT,
    }
    old_name = "prepare_targeted_warranty_fixed_bank_causal_v2_20261007"
    new_name = "prepare_targeted_numeral45_fixed_bank_causal_20261007"
    for key, function in source_ns.items():
        if not isinstance(function, FunctionType) or function.__globals__ is not source_ns:
            continue
        code = function.__code__
        if key == "run":
            if code.co_names.count(old_name) != 1 or code.co_consts.count((old_name,)) != 1:
                raise ValueError("Exact_frozen_corrected_cold_import_boundary_required")
            code = code.replace(
                co_names=tuple(new_name if item == old_name else item for item in code.co_names),
                co_consts=tuple(
                    (new_name,) if item == (old_name,) else item for item in code.co_consts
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
