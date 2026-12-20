"""Strict L63-only adapter; frozen DISC selection and transfer gates retained."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_fixed_bank_transfer_l63_v2 as science  # noqa: E402
from experiments.jobs import targeted_l63_transfer_binding as binding  # noqa: E402
from scripts import prepare_targeted_fixed_bank_transfer_20261007 as frozen  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_fixed_bank_transfer_l63_v2.py"
SCRIPT_PATH = "scripts/prepare_targeted_fixed_bank_transfer_l63_v2_20261007.py"
BINDING_PATH = "experiments/jobs/targeted_l63_transfer_binding.py"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, BINDING_PATH, *frozen.SOURCE_CLOSURE)))

_OVERRIDES = {
    "ROOT": ROOT,
    "science": science, "JOB_PATH": JOB_PATH, "SCRIPT_PATH": SCRIPT_PATH,
    "SOURCE_CLOSURE": SOURCE_CLOSURE,
}
globals().update({k: v for k, v in vars(frozen).items() if not k.startswith("__")})
globals().update(_OVERRIDES)
_NAMESPACE = globals()
binding.bind_functions(frozen, _NAMESPACE)
_VERIFY, _CONFIG = _NAMESPACE["verify_frozen_support"], _NAMESPACE["config_for"]
_BUILD, _AUTHORITIES = _NAMESPACE["build_inputs"], _NAMESPACE["generic_authorities"]
_VALIDATE = _NAMESPACE["validate_asset_anchors"]


def verify_frozen_support(root=ROOT):
    binding.verify_frozen(root)
    _VERIFY(root)


def dose_authority(*args, **kwargs):
    raise ValueError("L63_transfer_has_no_L55_dose_authority")


def generic_authorities(*args, **kwargs):
    values = _AUTHORITIES(*args, **kwargs)
    for authority, _ in values:
        if (authority["layer_zero_based"] != 63 or authority["receipt"]["arm"] != "K8"
                or authority["selected_alpha"] != 1.25
                or authority["fit_pair_ids"] != ["warranty_exclusion_precedence__p01"]):
            raise ValueError("Only_actual_sealed_warranty_L63_K8_at_alpha1_25")
    return values


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = _CONFIG(asset, asset_path, raw, anchor_path, anchor_raw)
    config["probe"]["layer_zero_based"] = 63
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    _VALIDATE(asset, anchors, root=root)
    authority = asset["bank_authority"]
    if (authority["kind"] != "FULL_all_generic_DISC_bank_chunks"
            or authority["receipt"]["arm"] != "K8"
            or authority["fit_pair_ids"] != ["warranty_exclusion_precedence__p01"]
            or asset["alpha"] != 1.25):
        raise ValueError("Only_sealed_warranty_L63_K8_authority_is_accepted")
    return asset, anchors


def build_inputs(*, dose_run=None, **kwargs):
    if dose_run is not None:
        raise ValueError("No_dose_search_authority_in_L63_transfer")
    verify_frozen_support(kwargs.get("root", ROOT))
    files, jobs, status = _BUILD(dose_run=None, **kwargs)
    status.update(layer_zero_based=63, source_RD_matches_K24_not_K8=True,
                  recipient_RD_matches_actual_fixed_K8_norm=True)
    return files, jobs, status


if __name__ == "__main__":
    _NAMESPACE["main"]()
