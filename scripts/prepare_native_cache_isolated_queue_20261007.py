"""Create a prospective audit-transport revision, without changing science config."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

NATIVE_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
CACHE = "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/cpu_pycache"


def isolate(proposal):
    result = copy.deepcopy(proposal)
    keys = [k for k in ("jobs", "new_jobs") if k in result]
    if len(keys) != 1 or not result[keys[0]]:
        raise ValueError("One_nonempty_prospective_job_list_required")
    for job in result[keys[0]]:
        commands = job.get("analysis")
        if not commands:
            raise ValueError("Existing_native_analysis_recipe_required")
        original = copy.deepcopy(commands)
        for command in commands:
            argv = command.get("argv")
            if (not isinstance(argv, list) or len(argv) < 3
                    or argv[0] != NATIVE_PYTHON or "-X" in argv
                    or "--analyze-run" not in argv):
                raise ValueError("Only_unmodified_native_scientific_analysis_argv_allowed")
            command["argv"] = [argv[0], "-X", "pycache_prefix=" + CACHE, *argv[1:]]
        job["native_analysis_cache_isolation"] = {
            "original_analysis": original,
            "reason": "Shared Windows pyc co_filename must not affect Linux inspect/source lookup",
            "model_recipe_and_scientific_conditions_changed": False,
            "prospective_only_no_running_or_old_job_rewrite": True,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = isolate(json.loads(args.proposal.read_bytes()))
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    save_fixed(args.output, raw)
    print(json.dumps({"prepared": True, "output": str(args.output),
                      "GPU_calls": 0, "queue_writes": 0,
                      "scientific_config_changed": False}))


if __name__ == "__main__":
    main()
