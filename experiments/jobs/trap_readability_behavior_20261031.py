"""Versioned OFF64/ON512 behavior pilot, preserving the frozen native job.

This is a behavior-only screening job: no SAE, steering or identity/whole-weight
continuity claim. Original loading, exact input and one-generate-per-mode code
are retained; the ON budget and its configuration contract change together.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
JOB = "trap_readability_behavior_20261031"
FROZEN_SOURCES = {
    "experiments/jobs/targeted_multimodel_behavior_v2.py": (
        "d241af1538a1ee69db075b2ad19d6fa8556a3093beaa068e2c1d57178ca3704c"
    ),
    "experiments/jobs/greedy_counterfactual_behavior.py": (
        "98c25106d45a01a86e78f0395b0fb20b204ee7b775852ee8782af057700d72eb"
    ),
}


def load_private_behavior():
    for relative, expected in FROZEN_SOURCES.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen_behavior_pilot_source_changed")
    path = ROOT / "experiments/jobs/targeted_multimodel_behavior_v2.py"
    source = path.read_text(encoding="utf-8")
    for old, new in (
        ('JOB = "targeted_multimodel_behavior_v2"', f'JOB = "{JOB}"'),
        ('"thinking_max_new_tokens": 4096,', '"thinking_max_new_tokens": 512,'),
        (
            "Exact_shared_OFF64_ON4096_greedy_policy_required",
            "Exact_pilot_OFF64_ON512_greedy_policy_required",
        ),
    ):
        if source.count(old) != 1:
            raise ValueError("Exact_budget_adapter_anchor_required")
        source = source.replace(old, new)
    module = ModuleType("_readability_behavior_private")
    module.__file__ = __file__
    exec(compile(source, str(path), "exec"), module.__dict__)
    original_native = module.native

    def policy(thinking):
        return {**original_native.policy(thinking), "max_new_tokens": 512 if thinking else 64}

    module.native = SimpleNamespace(**vars(original_native))
    module.native.policy = policy
    original_load = module.load_model

    def load_model(config, manifest):
        model, processor, proof = original_load(config, manifest)
        if proof.get("CPU_or_disk_offload") is not False or any(
            not name.startswith("cuda:") for name in proof.get("parameter_devices", {})
        ):
            raise ValueError("Whole_GPU_BF16_pilot_no_silent_CPU_offload")
        return model, processor, proof

    module.load_model = load_model
    return module


private = load_private_behavior()
config_contract = private.config_contract
cases_from_asset = private.cases_from_asset
chunk_cases = private.chunk_cases
generate_case = private.generate_case
behavior_summary = private.behavior_summary
SYSTEM, SUFFIX = private.SYSTEM, private.SUFFIX


def run(config_path, output_root):
    config = private.load_toml(config_path)
    if config.get("provenance", {}).get("indirect_worker_sources") != FROZEN_SOURCES:
        raise ValueError("Exact_frozen_pilot_behavior_and_policy_sources_required")
    return private.run(config_path, output_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
