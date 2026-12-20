"""Freeze one SAE validation run matching the main behavior's exact prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import COHORT, SYSTEM, job  # noqa: E402


def prepare(root=ROOT):
    root = Path(root)
    name = "research_20261006_greedy_l55_matched_main_anchor"
    source = root / "experiments/configs/research_20261006_greedy_l55_anchor.toml"
    config = tomllib.loads(source.read_text(encoding="utf-8"))
    config["run"]["name"] = name
    config["generation"]["system_prompt"] = SYSTEM
    config["sae"]["operation"] = "suppress"
    config["probe"]["cohort_path"] = COHORT
    config["probe"]["evaluation_role"] = "development_matched_prompt_validation"
    bank = config["sae"]["feature_bank_path"]
    selection = config["probe"]["case_selection_path"]
    config["provenance"] = {
        "cohort_path": COHORT,
        "cohort_sha256": hashlib.sha256((root / COHORT).read_bytes()).hexdigest(),
        "feature_bank_path": bank,
        "feature_bank_sha256": hashlib.sha256((root / bank).read_bytes()).hexdigest(),
        "case_selection_path": selection,
        "case_selection_sha256": hashlib.sha256((root / selection).read_bytes()).hexdigest(),
        "feature_selection_allowed": False,
        "behavior_source_run_name": "research_20261006_greedy_behavior_27b_common_c01_4096",
        "same_behavior_system_prompt": True,
        "independent_generalization": False,
    }
    validate_provenance_assets(config, root)
    parts = ["# Existing DEV anchor, exact main behavior system/cohort; no refitting.\n"]
    for section, values in config.items():
        parts.append("[" + section + "]\n")
        parts.extend(k + " = " + json.dumps(v, ensure_ascii=False) + "\n"
                     for k, v in values.items())
        parts.append("\n")
    content = "".join(parts)
    assert tomllib.loads(content) == config
    target = Path("experiments/configs") / (name + ".toml")
    path = root / target
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Refusing to change an existing matched experiment")
    if not path.exists():
        path.write_text(content, encoding="utf-8")
    entry = job(name, target.as_posix(),
                "Existing cat anchor: exact system and latest cohort matching main OFF/ON; "
                "frozen 24/43 sets, all prespecified doses and random/premise controls.",
                timeout=7200)
    entry["evaluation_role"] = config["probe"]["evaluation_role"]
    entry["provenance"] = config["provenance"]
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    path = ROOT / "experiments/queues/greedy_20261006.json"
    original = path.read_bytes()
    plan = json.loads(original)
    entry = prepare()
    updated = validate_plan(append_only(plan, [entry]), ROOT)
    if path.read_bytes() != original:
        raise ValueError("Queue changed during preparation")
    if args.apply:
        atomic_json(path, updated)
    print(json.dumps({"applied": args.apply, "jobs": len(updated["jobs"]), "job": entry["id"]}))


if __name__ == "__main__":
    main()
