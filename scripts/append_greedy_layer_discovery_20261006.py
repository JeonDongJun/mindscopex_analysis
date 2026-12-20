"""Prepare three prespecified DEV discovery jobs; only --apply appends the queue.

These use existing official per-layer SAE dictionaries, not new SAE training.
Support-one features are associated-family hypotheses, not a universal trap
mechanism or an optimal-layer finding. Fresh cases and their outcomes are never
read here. A subsequent transfer requires verified source collection and a
separately frozen feature bank, including empty type selections.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tomllib
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402

LAYERS = (31, 39, 63)
MODEL = "Qwen/Qwen3.5-27B"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
COHORT_PATH = "experiments/assets/research_20261006_common_dev_cohort.json"
COHORT_SHA256 = "303a1bbb275448d83779fb68faf8e6ae8f13c9fda5b030446a9f57c9b0a86f46"
QUEUE_PATH = "experiments/queues/greedy_20261006.json"
ROLE = "development"
PHASE = "exploratory_associated_family_layer_discovery"
LIMITATION = (
    "Prespecified DEVELOPMENT layer comparison using separately pretrained SAE dictionaries. "
    "Behavior-gated contrasts can have support from just one semantic family. "
    "Neither a universal type mechanism nor an optimal layer is established. "
    "Empty types and failed behavior gates remain visible. Fresh transfer cases and outcomes "
    "are not read for selection; every usable source bank must later be frozen and verified "
    "before a separate all-case transfer. Layers are not selected by transfer outcomes."
)


def frozen_cohort(root):
    """Require the exact current DEV inventory, not a silently revised dataset."""
    path = Path(root) / COHORT_PATH
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != COHORT_SHA256:
        raise ValueError("Frozen common DEV cohort SHA256 mismatch")
    cohort = json.loads(content)
    pairs = cohort.get("pairs")
    if (cohort.get("evaluation_role") != ROLE or not isinstance(pairs, list)
            or len(pairs) != 30):
        raise ValueError("Expected the 30-pair development cohort")
    pair_ids, case_ids, splits = set(), set(), defaultdict(set)
    for pair in pairs:
        identifier = pair["pair_id"]
        if identifier in pair_ids or pair.get("evaluation_role") != ROLE:
            raise ValueError("Duplicate pair or non-development cohort member")
        pair_ids.add(identifier)
        split = pair["split"]
        if split not in {"discovery", "heldout"}:
            raise ValueError("Unknown development semantic split")
        splits[pair["semantic_group"]].add(split)
        correct_values = []
        for condition in ("trap", "clean"):
            case = pair[condition]
            correct, lure = (Decimal(case[key]) for key in ("correct_answer", "lure_answer"))
            if (not correct.is_finite() or not lure.is_finite() or correct == lure
                    or case["case_id"] in case_ids
                    or case.get("evaluation_role") != ROLE
                    or case.get("condition") != condition
                    or not case["prompt"].endswith("\nAnswer:")):
                raise ValueError("Invalid numeric development case")
            case_ids.add(case["case_id"])
            correct_values.append(correct)
        if correct_values[0] != correct_values[1]:
            raise ValueError("DEV trap and clean must have the same answer")
    if (len(case_ids) != 60 or len(splits) != 28
            or any(len(values) != 1 for values in splits.values())
            or Counter(pair["split"] for pair in pairs) != {"discovery": 20, "heldout": 10}
            or {pair["primary_type"] for pair in pairs}
            != {"relation", "premise", "role", "familiar"}):
        raise ValueError("Frozen DEV family inventory/splits changed")
    if path.read_bytes() != content:
        raise ValueError("Common DEV cohort changed during preparation")
    return cohort


def render_toml(config):
    lines = ["# Prespecified DEV layer discovery; not an optimal or universal-type claim.\n"]
    for section, values in config.items():
        lines.append("[" + section + "]\n")
        for key, value in values.items():
            if value is None or isinstance(value, dict):
                raise ValueError("Only flat non-null TOML settings are supported")
            lines.append(key + " = " + json.dumps(value, ensure_ascii=False) + "\n")
        lines.append("\n")
    content = "".join(lines)
    if tomllib.loads(content) != config:
        raise ValueError("Generated discovery TOML does not round-trip")
    return content


def build_inputs(root=ROOT):
    """Pure proposal: read only the frozen common cohort, never outcomes/queue."""
    root = Path(root).resolve()
    frozen_cohort(root)
    files, jobs = {}, []
    for layer in LAYERS:
        name = f"research_20261006_greedy_new_types_l{layer}_discovery"
        provenance = {
            "cohort_path": COHORT_PATH, "cohort_sha256": COHORT_SHA256,
            "evaluation_role": ROLE, "research_phase": PHASE,
            "prespecified_layers": list(LAYERS), "feature_selection_allowed": True,
            "feature_selection_split": "discovery",
            "fresh_outcomes_read_for_selection": False,
            "layer_selection_by_transfer_outcome": False,
            "type_universal_claim": False, "layer_optimum_claim": False,
            "independent_final_test": False,
            "same_system_prompt_all_conditions": True,
            "interpretation_limit": LIMITATION,
        }
        config = {
            "run": {"name": name, "job": "sae_type_intervention"},
            "model": {"id": MODEL, "layer": layer, "dtype": "auto", "device_map": "auto"},
            "sae": {"repo_id": SAE_REPO, "operation": "suppress", "top_n_per_type": 6,
                    "min_group_support": 1, "encode_batch_size": 32,
                    "fractions": [0.5, 1.0], "random_seeds": [19101, 19102, 19103],
                    "random_match_attempts": 64},
            "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                           "max_new_tokens": 64, "system_prompt": SYSTEM},
            "probe": {"cohort_path": COHORT_PATH, "include_numeric_controls": True,
                      "include_transfer_probes": False, "evaluate_discovery": False,
                      "discovery_requires_behavior": True, "min_trap_lure": 1,
                      "min_clean_correct": 1, "token_site": "last", "evaluation_role": ROLE},
            "discovery_design": {
                "research_phase": PHASE, "prespecified_layers": list(LAYERS),
                "sae_dictionary_training": "existing_official_per_layer_pretrained",
                "independence_unit": "semantic_group",
                "behavior_gate": "trap_designated_lure_and_clean_correct_at_greedy_seed42",
                "minimum_positive_semantic_group_support": 1,
                "all_types_including_empty_retained": True,
                "type_universal_claim": False, "layer_optimum_claim": False,
                "fresh_outcomes_read_for_selection": False,
                "later_transfer_requires_verified_frozen_bank": True,
                "interpretation_limit": LIMITATION,
            },
            "provenance": provenance,
            "colab": {"gpu": "G4"},
            "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                       "output_root": "/content/mindscopex_artifacts"},
        }
        validate_provenance_assets(config, root)
        path = "experiments/configs/" + name + ".toml"
        files[path] = render_toml(config)
        entry = job(
            name, path,
            "Prespecified DEV L31/L39/L63 associated-family SAE discovery using identical "
            "greedy behavior gates and common cases; no universal-type/optimal-layer claim "
            "or fresh-outcome layer selection.", timeout=1800,
        )
        entry.update(
            evaluation_role=ROLE, research_phase=PHASE, provenance=copy.deepcopy(provenance),
            expected_pair_cases=60, expected_arithmetic_cases=6, expected_total_cases=66,
            expected_baseline_responses=66, feature_selection_allowed=True,
            feature_selection_split="discovery", prespecified_layers=list(LAYERS),
            type_universal_claim=False, layer_optimum_claim=False,
            fresh_outcomes_read_for_selection=False,
        )
        jobs.append(entry)
    return files, jobs


def save_new_inputs(root, files):
    """Never overwrite a changed same-name config, even during a dry preparation."""
    for relative, text in files.items():
        target = Path(root) / relative
        content = text.encode("utf-8")
        if target.exists():
            if target.read_bytes() != content:
                raise ValueError("Changed frozen discovery config: " + relative)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(content)


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root)
    save_new_inputs(root, files)
    updated = validate_plan(append_only(plan, additions), root)
    frozen_cohort(root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during preparation; retry the latest snapshot")
    if apply:
        atomic_json(queue_path, updated)
    return {
        "applied": apply, "queue_path": str(queue_path), "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(updated["jobs"]),
        "added_job_ids": [entry["id"] for entry in additions], "new_jobs": additions,
        "cohort_sha256": COHORT_SHA256, "prespecified_layers": list(LAYERS),
        "research_phase": PHASE, "interpretation_limit": LIMITATION,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--apply", action="store_true", help="Explicitly append the three DEV jobs")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, apply=args.apply), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
