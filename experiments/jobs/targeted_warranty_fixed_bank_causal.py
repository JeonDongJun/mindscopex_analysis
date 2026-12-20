"""Prespecified warranty12, fixed source L63 K8, recipient-own native interventions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_fixed_bank_transfer_l63_v2 as frozen  # noqa: E402

JOB = "targeted_warranty_fixed_bank_causal"
PREFIX = "research_20261007_warranty_L63_K8_"
ROLE = "fixed_source_L63_K8_known_warranty_family_posthoc_factorial"
SCOPE = "same_known_warranty_family_posthoc_factorial"
LIMIT = (
    "Fixed existing source warranty L63 K8 at alpha1.25, no new feature/strength selection. "
    "Twelve posthoc inputs are one already-known semantic family, not twelve independent "
    "mechanisms or heldout validation. All four reordered pairs and four changed-target "
    "counterfactuals, including baseline-correct inputs, remain in the denominator. "
    "D7 exclusion covered/not-covered both have gold7, so that CF cannot distinguish "
    "target obedience. Other gold14/10/4/0 controls can expose a general answer-digit bias. "
    "L63 is the final block/readout site, not evidence of an earlier intuition circuit. "
    "Own positive retained signed TopK50 coefficients only; SAE bias/error/negative "
    "coefficients preserved. Last-prefill-token only, no decode/cache-history edit. "
    "Identity is an actual call; RD3 match each recipient's actual K8 BF16 physical norm. "
    "Aliases, unavailable, invalid, truncated and harmed baseline-correct answers are "
    "reported. Recipient FULL must precede proposal; runtime reads sealed code/assets "
    "only, while native completion reaudits source FULL. No source rows/gates rewritten."
)


def namespace(*, root=ROOT):
    frozen.binding.verify_frozen(root)
    ns = {
        **vars(frozen),
        "ROOT": Path(root),
        "JOB": JOB,
        "PREFIX": PREFIX,
        "ROLE": ROLE,
        "LIMIT": LIMIT,
        "SCOPES": (SCOPE,),
    }
    for key, function in vars(frozen).items():
        if isinstance(function, FunctionType) and function.__module__ == frozen.__name__:
            code = function.__code__
            if key == "run":
                old = "prepare_targeted_fixed_bank_transfer_l63_v2_20261007"
                if code.co_names.count(old) != 1:
                    raise ValueError("One_frozen_L63_runtime_builder_boundary_required")
                code = code.replace(
                    co_names=tuple(
                        "prepare_targeted_warranty_fixed_bank_causal_20261007" if n == old else n
                        for n in code.co_names
                    )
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
    "SCOPES",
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
