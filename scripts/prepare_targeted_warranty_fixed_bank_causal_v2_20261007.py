"""New cold-import binding; unchanged all12 warranty K8 native scientific protocol."""

from __future__ import annotations

import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_warranty_fixed_bank_causal_v2 as science  # noqa: E402
from scripts import prepare_targeted_warranty_fixed_bank_causal_20261007 as original  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_warranty_fixed_bank_causal_v2.py"
SCRIPT_PATH = "scripts/prepare_targeted_warranty_fixed_bank_causal_v2_20261007.py"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *original.SOURCE_CLOSURE)))
PINS = {
    **original.PINS,
    original.JOB_PATH: "3a46a4ce312394371d3cd5189dad8a5e2820143d3e3cef323ebc9535cd196710",
    original.SCRIPT_PATH: "9612aa0b06c4157d95b6e0d175260da156c0a7f824904b90718af426dfea122a",
}


def namespace():
    ns = {
        **vars(original),
        "ROOT": ROOT,
        "science": science,
        "JOB_PATH": JOB_PATH,
        "SCRIPT_PATH": SCRIPT_PATH,
        "SOURCE_CLOSURE": SOURCE_CLOSURE,
        "PINS": PINS,
    }
    for key, function in vars(original).items():
        if isinstance(function, FunctionType) and function.__module__ == original.__name__:
            clone = FunctionType(
                function.__code__,
                ns,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
            clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
            ns[key] = clone
    inherited = ns["private_namespace"]()
    ns.update(
        _BOUND=inherited,
        _VERIFY=inherited["verify_frozen_support"],
        _VALIDATE=inherited["validate_asset_anchors"],
    )
    inherited.update(
        verify_frozen_support=ns["verify_frozen_support"],
        validate_asset_anchors=ns["validate_asset_anchors"],
        recipients=ns["recipients"],
        recheck_recipient_source=ns["recheck_recipient_source"],
    )
    ns.update(
        {
            key: inherited[key]
            for key in ("load_inputs", "config_for", "verify_model_continuity", "audit_run")
        }
    )
    return ns


_NAMESPACE = namespace()
for _key, _value in _NAMESPACE.items():
    if not _key.startswith("__"):
        globals()[_key] = _value


if __name__ == "__main__":
    _NAMESPACE["main"]()
