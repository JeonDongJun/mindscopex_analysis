"""Startup revision: preserve the frozen science, repair cloned-function defaults."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import jlens_generalization_20261010 as original  # noqa: E402

JOB = "jlens_generalization_v2_20261010"
SCIENCE_SHA = "6a4e4f48c93efbfa3aecff063456c3843acb0b8bd2b5d38ead57efee7906c224"


def native_generate(model, processor, case, model_id, *, thinking=False, budget=1024):
    behavior = original.behavior
    if not thinking:
        return behavior.generate_case(model, processor, case, False, model_id)
    native = behavior.native
    policy = {**native.policy(True), "max_new_tokens": budget}
    facade = SimpleNamespace(**vars(native))
    facade.policy = lambda _thinking: dict(policy)
    namespace = {**behavior.generate_case.__globals__, "native": facade}
    fn = FunctionType(
        behavior.generate_case.__code__, namespace, argdefs=behavior.generate_case.__defaults__
    )
    return fn(model, processor, case, True, model_id)


def run(config_path, output_root):
    if original.sha(original.__file__) != SCIENCE_SHA:
        raise ValueError("Frozen_original_scientific_recipe_changed")
    namespace = {
        **original.run.__globals__,
        "native_generate": native_generate,
        "__file__": __file__,
        "JOB": JOB,
    }
    fn = FunctionType(original.run.__code__, namespace, argdefs=original.run.__defaults__)
    return fn(config_path, output_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
