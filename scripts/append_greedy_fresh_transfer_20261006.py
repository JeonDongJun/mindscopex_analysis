"""Prepare four frozen fresh-transfer jobs; append the live queue only with --apply."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tomllib
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402

COHORT_PATH = "experiments/assets/greedy_20261006_fresh_transfer_cohort.json"
QUEUE_PATH = "experiments/queues/greedy_20261006.json"
ROLE = "fresh_synthetic_transfer"
PREFIX = "research_20261006_greedy_fresh"
FROZEN = "frozen_after_independent_label_review_before_model_execution"
TEMPLATES = {
    47: "experiments/configs/research_20261006_greedy_l47_type_matrix.toml",
    55: "experiments/configs/research_20261006_greedy_l55_type_matrix.toml",
}


def frozen_cohort(root):
    path = root / COHORT_PATH
    content = path.read_bytes()
    cohort = json.loads(content)
    if (cohort.get("freeze_status") != FROZEN
            or cohort.get("feature_selection_allowed") is not False
            or cohort.get("evaluation_role") != ROLE):
        raise ValueError("Fresh cohort must be frozen, nonselectable, and fresh-labelled")
    pairs, controls = cohort.get("pairs", []), cohort.get("cases", [])
    if (len(pairs) != 12 or len(controls) != 12
            or Counter(p["primary_type"] for p in pairs)
            != {"relation": 3, "premise": 3, "role": 3, "familiar": 3}):
        raise ValueError("Expected 12 pairs, three per type, plus 12 counterfactuals")
    ids, groups, by_pair = set(), set(), {}
    for pair in pairs:
        if (pair.get("split") != "heldout" or pair.get("known_development") is not False
                or pair.get("evaluation_role") != ROLE):
            raise ValueError("Fresh pair must remain heldout and explicitly fresh, not development")
        if pair["pair_id"] in by_pair or pair["semantic_group"] in groups:
            raise ValueError("Fresh semantic families/pair IDs must be unique")
        by_pair[pair["pair_id"]] = pair
        groups.add(pair["semantic_group"])
        trap, clean = pair["trap"], pair["clean"]
        for condition, row in (("trap", trap), ("clean", clean)):
            if row.get("condition") != condition or row["case_id"] in ids:
                raise ValueError("Unique correctly conditioned paired cases required")
            if not row.get("prompt", "").strip():
                raise ValueError("Case has no prompt")
            correct, lure = Decimal(row["correct_answer"]), Decimal(row["lure_answer"])
            if not correct.is_finite() or not lure.is_finite() or correct == lure:
                raise ValueError("Distinct finite numeric labels required")
            ids.add(row["case_id"])
        if any(Decimal(trap[k]) != Decimal(clean[k])
               for k in ("correct_answer", "lure_answer")):
            raise ValueError("Trap/clean must keep correct and designated lure labels")
    references = set()
    for row in controls:
        pair = by_pair.get(row.get("pair_reference"))
        if (pair is None or row["pair_reference"] in references or row["case_id"] in ids
                or row.get("condition") != "counterfactual"
                or not row.get("prompt", "").strip()
                or row.get("known_development") is not False
                or row.get("semantic_group") != pair["semantic_group"]
                or row.get("primary_type") != pair["primary_type"]):
            raise ValueError("One new counterfactual per fresh semantic family required")
        if (Decimal(row["correct_answer"]) != Decimal(pair["trap"]["lure_answer"])
                or Decimal(row["lure_answer"]) != Decimal(pair["trap"]["correct_answer"])):
            raise ValueError("Fresh counterfactuals must preserve the frozen answer cross-swap")
        ids.add(row["case_id"])
        references.add(row["pair_reference"])
    if path.read_bytes() != content:
        raise ValueError("Fresh cohort changed during provenance capture")
    return cohort, hashlib.sha256(content).hexdigest()


def render_toml(config):
    """Templates use only flat TOML tables with scalar/list values."""
    chunks = ["# Frozen fresh synthetic transfer; no feature selection from these cases.\n"]
    for name, values in config.items():
        if not isinstance(values, dict):
            raise ValueError("Only flat TOML tables supported")
        chunks.append("[" + name + "]\n")
        for key, value in values.items():
            if value is None or isinstance(value, dict):
                raise ValueError("Nested/null TOML values unsupported")
            chunks.append(key + " = " + json.dumps(value, ensure_ascii=False) + "\n")
        chunks.append("\n")
    return "".join(chunks)


def save_new_config(root, name, config):
    path = root / "experiments/configs" / (name + ".toml")
    rendered = render_toml(config)
    # Decode before writing so generated text cannot be malformed TOML.
    if tomllib.loads(rendered) != config:
        raise ValueError("Generated TOML differs from requested experiment settings")
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise ValueError("Refusing same job name with changed cohort/bank SHA or settings")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    return path.relative_to(root).as_posix()


def remote_config():
    return {
        "colab": {"gpu": "G4"},
        "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                   "output_root": "/content/mindscopex_artifacts"},
    }


def build_jobs(root=ROOT):
    root = Path(root)
    _, cohort_sha = frozen_cohort(root)
    provenance = {"cohort_path": COHORT_PATH, "cohort_sha256": cohort_sha,
                  "freeze_status": FROZEN, "feature_selection_allowed": False,
                  "evaluation_role": ROLE, "same_system_prompt_all_conditions": True}
    jobs = []
    for size in ("27b", "9b"):
        name = f"{PREFIX}_behavior_{size}_4096"
        config = {
            "run": {"name": name, "job": "cohort_reasoning_behavior", "resume": True},
            "model": {"id": "Qwen/Qwen3.5-" + size.upper(), "dtype": "auto",
                      "device_map": "auto"},
            "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                           "enable_thinking": [False, True], "max_new_tokens": 4096,
                           "non_thinking_max_new_tokens": 64, "thinking_max_new_tokens": 4096,
                           "system_prompt": SYSTEM},
            "probe": {"cohort_path": COHORT_PATH, "include_numeric_controls": False,
                      "evaluation_role": ROLE},
            "provenance": copy.deepcopy(provenance),
            **remote_config(),
        }
        entry = job(name, save_new_config(root, name, config),
                    "All frozen fresh 12 pairs, both OFF64/ON4096; never behavior-select cases.")
        entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                     expected_pair_cases=24, expected_response_count=48,
                     feature_selection_allowed=False)
        jobs.append(entry)
    for layer, template in TEMPLATES.items():
        config = tomllib.loads((root / template).read_text(encoding="utf-8"))
        name = f"{PREFIX}_l{layer}_transfer"
        config["run"] = {"name": name, "job": "sae_type_intervention"}
        config["generation"] = {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                                "system_prompt": SYSTEM, "max_new_tokens": 64}
        config["probe"] = {
            "cohort_path": COHORT_PATH, "additional_cases_path": COHORT_PATH,
            "include_numeric_controls": True, "include_transfer_probes": False,
            "evaluate_discovery": False, "discovery_requires_behavior": False,
            "token_site": "last", "evaluation_role": ROLE,
        }
        config["sae"].update(fractions=[0.25, 0.5, 1.0],
                             random_seeds=[19101, 19102, 19103])
        for key in ("top_n_per_type", "min_group_support", "external_features_path"):
            config["sae"].pop(key, None)
        bank_path = config["sae"].get("feature_bank_path")
        if not bank_path:
            raise ValueError("Fresh transfer requires an existing frozen bank; no refit/rerank")
        bank_content = (root / bank_path).read_bytes()
        bank = json.loads(bank_content)
        if (bank.get("model_id") != config["model"]["id"] or bank.get("layer") != layer
                or config["model"]["layer"] != layer
                or bank.get("sae_repo_id") != config["sae"]["repo_id"]):
            raise ValueError("Frozen bank/model/SAE layer coordinates disagree")
        source = {**provenance, "feature_bank_path": bank_path,
                  "feature_bank_sha256": hashlib.sha256(bank_content).hexdigest()}
        config["provenance"] = source
        entry = job(name, save_new_config(root, name, config),
                    "Frozen IDs on all fresh 24 paired +12 counterfactual +6 arithmetic cases; "
                    "own current positive activations, matched random controls, "
                    "no fresh selection.",
                    timeout=7200)
        entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(source),
                     expected_pair_cases=24, expected_counterfactual_cases=12,
                     expected_arithmetic_cases=6, expected_total_cases=42,
                     feature_selection_allowed=False)
        jobs.append(entry)
    return jobs


def append_only(plan, additions):
    """Preserve every existing job and plan field; make an exact append idempotent."""
    updated = copy.deepcopy(plan)
    by_id = {entry["id"]: entry for entry in updated["jobs"]}
    if len(by_id) != len(updated["jobs"]):
        raise ValueError("Existing queue contains duplicate job IDs")
    for entry in additions:
        previous = by_id.get(entry["id"])
        if previous is not None:
            if previous != entry:
                raise ValueError("Existing job definition differs; no live mutation allowed")
        else:
            updated["jobs"].append(copy.deepcopy(entry))
            by_id[entry["id"]] = entry
    if updated["jobs"][:len(plan["jobs"])] != plan["jobs"]:
        raise AssertionError("Existing queue prefix changed")
    return updated


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root), Path(queue_path)
    original_bytes = queue_path.read_bytes()
    original = json.loads(original_bytes)
    additions = build_jobs(root)
    updated = validate_plan(append_only(original, additions), root)
    if queue_path.read_bytes() != original_bytes:
        raise ValueError("Queue changed during preparation; retry against the latest queue")
    if apply:
        atomic_json(queue_path, updated)
    return {"applied": apply, "queue_path": str(queue_path),
            "previous_jobs": len(original["jobs"]), "resulting_jobs": len(updated["jobs"]),
            "added_job_ids": [entry["id"] for entry in additions],
            "cohort_sha256": additions[0]["provenance"]["cohort_sha256"],
            "new_jobs": additions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--apply", action="store_true",
                        help="Explicitly append; default creates new configs/proposal only")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, apply=args.apply), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
