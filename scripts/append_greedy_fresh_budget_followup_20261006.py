"""Append conditional fresh-cohort ON8192 retries without repeating completed answers."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    COHORT_PATH,
    FROZEN,
    PREFIX,
    QUEUE_PATH,
    append_only,
    frozen_cohort,
    save_new_config,
)
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402

ROLE = "fresh_synthetic_transfer_budget_followup"


def build_jobs(root=ROOT):
    root = Path(root)
    _, cohort_sha = frozen_cohort(root)
    jobs = []
    for size in ("27b", "9b"):
        source = f"{PREFIX}_behavior_{size}_4096"
        config_path = root / "experiments/configs" / (source + ".toml")
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        if (
            config["run"]["job"] != "cohort_reasoning_behavior"
            or config["model"]["id"] != "Qwen/Qwen3.5-" + size.upper()
            or config["generation"]["system_prompt"] != SYSTEM
            or config["generation"]["do_sample"] is not False
            or config["generation"]["num_beams"] != 1
            or config["generation"]["seeds"] != [SEED]
            or config["generation"]["enable_thinking"] != [False, True]
            or config["generation"]["thinking_max_new_tokens"] != 4096
            or config["probe"]["cohort_path"] != COHORT_PATH
            or config.get("provenance", {}).get("cohort_sha256") != cohort_sha
        ):
            raise ValueError("Fresh retry must use the exact frozen main-policy source")
        name = source.replace("_4096", "_8192_retry")
        config["run"]["name"] = name
        config["generation"].update(
            enable_thinking=True, max_new_tokens=8192, thinking_max_new_tokens=8192
        )
        config["probe"].update(
            case_selection_path=(
                f"experiments/assets/overnight_generated/{source}_truncated_cases.json"
            ),
            evaluation_role=ROLE,
        )
        config["provenance"].update(
            evaluation_role=ROLE,
            source_job=source,
            conditional_on_truncation_only=True,
            independent_generalization=False,
        )
        entry = job(
            name,
            save_new_config(root, name, config),
            "Repeat only exact incomplete fresh ON4096 attempts at ON8192; "
            "same frozen cases/prompt/greedy seed. Keep the original 24-case "
            "denominator and both budgets separate; no new feature selection.",
            when={
                "job": source,
                "relative_path": "analysis.json",
                "json_key": "signals.reasoning_truncated_cases",
                "op": ">",
                "value": 0,
            },
        )
        entry.update(
            evaluation_role=ROLE,
            provenance=copy.deepcopy(config["provenance"]),
            source_job=source,
            original_pair_cases=24,
            feature_selection_allowed=False,
            independent_generalization=False,
            completion_retry_only=True,
            freeze_status=FROZEN,
        )
        jobs.append(entry)
    return jobs


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root), Path(queue_path)
    original_bytes = queue_path.read_bytes()
    original = json.loads(original_bytes)
    additions = build_jobs(root)
    existing = {entry["id"] for entry in original["jobs"]}
    if any(entry["source_job"] not in existing for entry in additions):
        raise ValueError("Fresh main jobs must already be queued")
    updated = validate_plan(append_only(original, additions), root)
    if queue_path.read_bytes() != original_bytes:
        raise ValueError("Queue changed during preparation; retry against the latest queue")
    if apply:
        atomic_json(queue_path, updated)
    return {
        "applied": apply,
        "previous_jobs": len(original["jobs"]),
        "resulting_jobs": len(updated["jobs"]),
        "conditional_job_ids": [entry["id"] for entry in additions],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, apply=args.apply), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
