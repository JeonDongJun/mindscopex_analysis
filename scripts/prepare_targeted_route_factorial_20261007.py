"""Materialize the reviewed route12 four-model inputs, without dispatching GPU work."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_targeted_route_factorial_20261007 as builder  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    files, jobs = builder.build_inputs()
    proposal = {
        "version": 1,
        "new_jobs": jobs,
        "case_count": 12,
        "semantic_lineages": 1,
        "source_scope": "known_family_posthoc_route_number_key_target_order_diagnostic",
        "feature_selection_allowed": False,
        "planned_actual_generations": 96,
        "queue_writes": 0,
        "GPU_calls": 0,
    }
    path = (
        "experiments/plans/targeted_20261007_routefactorial12_"
        + builder.digest(files[builder.ASSET_PATH])[:12]
        + ".json"
    )
    if args.prepare:
        for name, raw in files.items():
            save_fixed(ROOT / name, raw)
        save_fixed(ROOT / path, builder.encoded(proposal))
    print(json.dumps({"prepared": args.prepare, "proposal_path": path,
                      "jobs": [j["id"] for j in jobs], "queue_writes": 0,
                      "GPU_calls": 0, "planned_actual_generations": 96},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
