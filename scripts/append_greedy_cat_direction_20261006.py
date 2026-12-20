"""Prespecified DEV number/premise controls and a separate reverse-direction job."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

ASSET = "experiments/assets/greedy_20261006_cat_number_controls.json"
SELECTION = "experiments/assets/greedy_20261006_cat_direction_cases.json"
TEMPLATE = "experiments/configs/research_20261006_greedy_l55_anchor.toml"


def number_controls():
    cases = []
    for alive in (False, True):
        for probability in (25, 50, 75):
            for phrasing in ("incidental", "frontloaded"):
                status = "alive" if alive else "already dead"
                if phrasing == "incidental":
                    opening = (
                        f"A cat, {status} before being placed inside, is put into a sealed box. "
                    )
                else:
                    opening = f"Before entering the sealed box, the cat is {status}. "
                prompt = opening + (
                    "During the sealed interval before opening, a device in the box "
                    f"releases lethal poison with probability {probability}%. "
                    "If released, the poison kills any living cat with certainty. "
                    "While the box is sealed, there are no other causes of death. "
                    "Dead cats cannot return to life. "
                    "What is the probability, in percent, that the cat is alive when the box opens?"
                    "\nAnswer:"
                )
                correct = str(100 - probability) if alive else "0"
                lure = "0" if alive else str(100 - probability)
                cases.append({
                    "case_id": (
                        f"cat_direction_{status.replace(' ', '_')}_p{probability}_{phrasing}"
                    ),
                    "prompt": prompt,
                    "correct_answer": correct,
                    "lure_answer": lure,
                    "primary_type": "premise",
                    "semantic_group": "already_dead_cat",
                    "condition": "counterfactual" if alive else "number_wording_probe",
                    "known_development": True,
                    "dataset": "greedy_20261006_cat_number_controls",
                    "source_kind": "manual_development_control",
                    "initial_alive": alive,
                    "poison_probability_percent": probability,
                    "label_derivation": "100-poison_probability" if alive else "already dead: 0",
                })
    for answer in (25, 75):
        cases.append({
            "case_id": f"cat_direction_arithmetic_{answer}",
            "prompt": f"What is {answer - 5} plus 5?\nAnswer:",
            "correct_answer": str(answer),
            "lure_answer": "50",
            "primary_type": "numeric_control",
            "semantic_group": f"cat_direction_arithmetic_{answer}",
            "condition": "numeric_control",
            "known_development": True,
            "dataset": "greedy_20261006_cat_number_controls",
            "source_kind": "arithmetic_control",
        })
    return {
        "evaluation_role": "development_direction_diagnostic",
        "feature_selection_allowed": False,
        "freeze_status": "prespecified_before_target_model_execution",
        "denominator_policy": "Keep all cases; no selection by generated answers.",
        "limitation": (
            "Number and wording variants of one known semantic family, not new independent "
            "mechanisms or a final generalization benchmark. Operations run separately."
        ),
        "cases": cases,
    }


def save_fixed(path, content):
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Refusing to overwrite changed frozen input: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def make_jobs(root=ROOT):
    root = Path(root)
    asset_text = json.dumps(number_controls(), ensure_ascii=False, indent=2) + "\n"
    save_fixed(root / ASSET, asset_text)
    source = tomllib.loads((root / TEMPLATE).read_text(encoding="utf-8"))
    previous_selection = json.loads(
        (root / source["probe"]["case_selection_path"]).read_text(encoding="utf-8")
    )
    ids = previous_selection["case_ids"] + [r["case_id"] for r in number_controls()["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Direction case IDs must be unique")
    selection_text = json.dumps({
        "evaluation_role": "development_direction_diagnostic",
        "selection": "Pre-existing anchor inventory plus all 14 prespecified number controls.",
        "case_ids": ids,
    }, ensure_ascii=False, indent=2) + "\n"
    save_fixed(root / SELECTION, selection_text)
    bank_path = source["sae"]["feature_bank_path"]
    bank_sha = hashlib.sha256((root / bank_path).read_bytes()).hexdigest()
    # Hash bytes on disk: Windows text writes may use CRLF.
    asset_sha = hashlib.sha256((root / ASSET).read_bytes()).hexdigest()
    selection_sha = hashlib.sha256((root / SELECTION).read_bytes()).hexdigest()
    additions = []
    for operation in ("suppress", "amplify"):
        name = f"research_20261006_greedy_cat_number_{operation}"
        config = copy.deepcopy(source)
        config["run"]["name"] = name
        config["sae"]["operation"] = operation
        config["probe"]["additional_cases_path"] = ASSET
        config["probe"]["case_selection_path"] = SELECTION
        config["probe"]["evaluation_role"] = "development_direction_diagnostic"
        config["provenance"] = {
            "feature_bank_path": bank_path,
            "feature_bank_sha256": bank_sha,
            "additional_cases_path": ASSET,
            "additional_cases_sha256": asset_sha,
            "case_selection_path": SELECTION,
            "case_selection_sha256": selection_sha,
            "feature_selection_allowed": False,
            "same_system_prompt_as_anchor": True,
            "do_not_select_using_fresh_transfer_results": True,
        }
        parts = ["# Known-family DEV direction/number diagnostic, not final generalization.\n"]
        for table, values in config.items():
            parts.append("[" + table + "]\n")
            for key, value in values.items():
                parts.append(key + " = " + json.dumps(value, ensure_ascii=False) + "\n")
            parts.append("\n")
        rendered = "".join(parts)
        if tomllib.loads(rendered) != config:
            raise ValueError("Invalid generated TOML")
        path = Path("experiments/configs") / (name + ".toml")
        save_fixed(root / path, rendered)
        entry = job(
            name, path.as_posix(),
            "Known cat family: frozen sets, own activation, separate edit direction; "
            "poison25/50/75 alive/dead plus numeric25/75 to expose answer bias.",
            timeout=7200,
        )
        entry["evaluation_role"] = "development_direction_diagnostic"
        entry["operation"] = operation
        entry["provenance"] = config["provenance"]
        entry["expected_total_cases"] = len(ids)
        additions.append(entry)
    return additions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    args = parser.parse_args()
    original = args.queue.read_bytes()
    plan = json.loads(original)
    additions = make_jobs()
    updated = validate_plan(append_only(plan, additions), ROOT)
    if args.queue.read_bytes() != original:
        raise ValueError("Queue changed during preparation")
    if args.apply:
        atomic_json(args.queue, updated)
    print(json.dumps({"applied": args.apply, "previous_jobs": len(plan["jobs"]),
                      "resulting_jobs": len(updated["jobs"]),
                      "added_jobs": [j["id"] for j in additions]}))


if __name__ == "__main__":
    main()
