"""Materialize frozen normal8 inputs only; never dispatch or modify queue/state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_targeted_numeral45_control_20261007 as builder  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402


def prepare(*, root=ROOT, write=False):
    if type(write) is not bool:
        raise ValueError("Strict_boolean_prepare_flag_required")
    root = Path(root)
    files, jobs = builder.build_inputs(root=root)
    proposal = {
        "version": 1,
        "new_jobs": jobs,
        "case_count": 8,
        "control_pair_groups": 4,
        "semantic_lineages": 1,
        "source_scope": builder.ROLE,
        "feature_selection_allowed": False,
        "feature_fit_allowed": False,
        "normal_control_not_reasoning_lure": True,
        "planned_actual_generations": 64,
        "future_SAE48_executed": False,
        "future_SAE48_authority_before_actual27_FULL": False,
        "asset_sha256": builder.digest(files[builder.ASSET_PATH]),
        "builder_source_sha256": builder.digest((root / builder.SCRIPT_PATH).read_bytes()),
        "queue_writes": 0,
        "state_writes": 0,
        "GPU_calls": 0,
    }
    path = (
        "experiments/plans/targeted_20261007_numeral45control8_"
        + proposal["asset_sha256"][:12]
        + ".json"
    )
    if write:
        for name, raw in files.items():
            save_fixed(root / name, raw)
        save_fixed(root / path, builder.encoded(proposal))
    return {
        "prepared": write,
        "proposal_path": path,
        "proposal_sha256": builder.digest(builder.encoded(proposal)),
        "jobs": [job["id"] for job in jobs],
        "proposed_files": {
            name: {"sha256": builder.digest(raw), "bytes": len(raw)} for name, raw in files.items()
        },
        "queue_writes": 0,
        "state_writes": 0,
        "GPU_calls": 0,
        "planned_actual_generations": 64,
        "future_SAE48_executed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(write=args.prepare), ensure_ascii=False))


if __name__ == "__main__":
    main()
