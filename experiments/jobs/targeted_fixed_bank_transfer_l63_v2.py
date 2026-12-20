"""Sealed warranty L63 bank: held-family and normal-arithmetic transfer only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_fixed_bank_transfer as frozen  # noqa: E402
from experiments.jobs import targeted_l63_transfer_binding as binding  # noqa: E402

binding.verify_frozen(ROOT)
JOB = "targeted_fixed_bank_transfer_l63_v2"
PREFIX = "research_20261007_l63_bank_transfer_v2_"
ROLE = "sealed_DISC_L63_K8_fixed_transfer_development"
LIMIT = (
    frozen.LIMIT.replace("L55", "L63")
    + " L63 is the final transformer block, not an earlier-circuit localization. "
    "Source warranty DISC K8 corrected wrong4 to gold7 and preserved clean7 and CF12. "
    "Source RD3 matched K24, NOT K8; this new transfer matches the actual sealed "
    "K8 norm separately in each recipient. Source positive is hypothesis selection, "
    "not transfer proof. Transfer has four already-fixed unseen source families "
    "and six arithmetic controls, with every wrong, invalid, inactive and damaged "
    "answer reported. A general digit bias remains an alternative explanation. "
    "No dose authority or new feature/width/strength selection is accepted."
)

_OVERRIDES = {
    "ROOT": ROOT, "JOB": JOB, "PREFIX": PREFIX, "ROLE": ROLE, "LIMIT": LIMIT,
}
globals().update({k: v for k, v in vars(frozen).items() if not k.startswith("__")})
globals().update(_OVERRIDES)
_NAMESPACE = globals()
binding.bind_functions(frozen, _NAMESPACE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    _NAMESPACE["run"](args.config, args.output_root)
