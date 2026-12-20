"""Rotate all 192 frozen English choices once; never inspect model outcomes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/all.json"
SOURCE_PILOT = ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/pilot.json"
SOURCE_SHA256 = "90a2b125f6ad353748917693a9a316cd75e1c95aaa9f2866c76dc0844f7a9cbc"
PILOT_SHA256 = "fb3b30b8dbadfd2977ccbe41a3a8bcc2a02367031523a4a4b56df62055cf0f45"
DATASET_ID = "cognitive_traps_2b_option_rotation_20261102"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
LABELS = "ABCD"
ROTATION = {"A": "D", "B": "A", "C": "B", "D": "C"}
CONDITIONS = {"trap", "clean", "counterfactual", "counterfactual_clean"}
CHANGED = {
    "case_id",
    "scenario_id",
    "pair_id",
    "options",
    "correct_answer",
    "lure_answer",
    "shortcut_answer",
}
ADDED = {"parent_english_case_id", "original_scenario_id", "option_rotation_map"}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def load_frozen(path: Path, expected_sha256: str) -> list[dict]:
    raw = path.read_bytes()
    if sha(raw) != expected_sha256:
        raise ValueError("Registered source dataset bytes changed")
    return json.loads(raw)["cases"]


def rotate_cases(originals: list[dict]) -> list[dict]:
    rotated = []
    for original in originals:
        row = copy.deepcopy(original)
        for key in ("case_id", "scenario_id", "pair_id"):
            row[key] = original[key] + "__rot1"
        row["options"] = {
            new: original["options"][old] for new, old in zip(LABELS, "BCDA", strict=True)
        }
        for key in ("correct_answer", "lure_answer", "shortcut_answer"):
            row[key] = ROTATION[original[key]]
        row.update(
            parent_english_case_id=original["case_id"],
            original_scenario_id=original["scenario_id"],
            option_rotation_map=copy.deepcopy(ROTATION),
        )
        rotated.append(row)
    validate_cases(originals, rotated)
    return rotated


def validate_cases(originals: list[dict], rotated: list[dict]) -> None:
    by_id = {r["case_id"]: r for r in originals}
    if len(originals) != len(by_id) or len(originals) != len(rotated):
        raise ValueError("One-to-one original/rotated case coverage is required")
    if len({r["case_id"] for r in rotated}) != len(rotated):
        raise ValueError("Duplicate rotated case ID")
    if {r["parent_english_case_id"] for r in rotated} != set(by_id):
        raise ValueError("Rotated parent coverage differs")
    worlds = defaultdict(dict)
    for row in rotated:
        original = by_id[row["parent_english_case_id"]]
        if set(row) != set(original) | ADDED:
            raise ValueError("Unexpected rotated row schema")
        for key, value in original.items():
            if key not in CHANGED and row[key] != value:
                raise ValueError(f"Original stimulus or semantic metadata changed: {key}")
        if any(
            row[key] != original[key] + "__rot1" for key in ("case_id", "scenario_id", "pair_id")
        ):
            raise ValueError("Rotated IDs must have the registered suffix")
        if (
            row["original_scenario_id"] != original["scenario_id"]
            or row["option_rotation_map"] != ROTATION
        ):
            raise ValueError("Original world or rotation mapping changed")
        expected = {new: original["options"][old] for new, old in zip(LABELS, "BCDA", strict=True)}
        if row["options"] != expected:
            raise ValueError("Options must be exactly the one-position left rotation")
        for key in ("correct_answer", "lure_answer", "shortcut_answer"):
            if (
                row[key] != ROTATION[original[key]]
                or row["options"][row[key]] != original["options"][original[key]]
            ):
                raise ValueError("Answer label mapping changed its semantic value")
        world = worlds[row["scenario_id"]]
        if row["condition"] in world:
            raise ValueError("Duplicate condition within rotated world")
        world[row["condition"]] = row
    if any(set(group) != CONDITIONS for group in worlds.values()):
        raise ValueError("Complete four-condition worlds are required")
    if len(originals) == 192:
        if len(worlds) != 48 or len({r["family"] for r in rotated}) != 12:
            raise ValueError("Registered full 48-world/12-family set required")
        if Counter(r["correct_answer"] for r in rotated) != dict.fromkeys(LABELS, 48):
            raise ValueError("Full gold labels must remain balanced at 48 each")
        for condition in CONDITIONS:
            if Counter(
                r["correct_answer"] for r in rotated if r["condition"] == condition
            ) != dict.fromkeys(LABELS, 12):
                raise ValueError("Each condition must retain twelve gold labels each")


def build_artifacts(source=SOURCE, pilot=SOURCE_PILOT) -> dict[str, bytes]:
    originals = load_frozen(Path(source), SOURCE_SHA256)
    pilot_cases = load_frozen(Path(pilot), PILOT_SHA256)
    if len(originals) != 192 or len(pilot_cases) != 48:
        raise ValueError("Registered full192 and pilot48 inputs required")
    by_id = {r["case_id"]: r for r in originals}
    if any(by_id.get(r["case_id"]) != r for r in pilot_cases):
        raise ValueError("Pilot dictionaries differ from registered full input")
    rotated = rotate_cases(originals)
    rotated_by_id = {r["parent_english_case_id"]: r for r in rotated}
    common = {
        "dataset_id": DATASET_ID,
        "language": "en",
        "split_role": "development",
        "screening_status": "unvalidated_candidate",
        "source_dataset_sha256": SOURCE_SHA256,
        "selection_rule": "All 192 source cases; no behavioral outcome filtering.",
        "option_rotation_map": ROTATION,
        "rotation_rule": "new A/B/C/D display the former B/C/D/A values",
        "analysis_scope": (
            "Post-outcome exploratory single-order control, "
            "not a causal position-bias claim or independent holdout."
        ),
    }
    artifacts = {
        "all_rot1.json": json_bytes({**common, "n_cases": 192, "cases": rotated}),
        "pilot_rot1.json": json_bytes(
            {
                **common,
                "n_cases": 48,
                "source_pilot_sha256": PILOT_SHA256,
                "selection_rule": (
                    "The same prespecified original pilot48 IDs, "
                    "with the identical one-position rotation."
                ),
                "cases": [rotated_by_id[r["case_id"]] for r in pilot_cases],
            }
        ),
    }
    manifest = {
        **common,
        "n_cases": 192,
        "n_worlds": 48,
        "n_template_rule_groups": 12,
        "condition_counts": dict(Counter(r["condition"] for r in rotated)),
        "gold_label_counts": dict(Counter(r["correct_answer"] for r in rotated)),
        "pilot_cases": 48,
        "source_pilot_sha256": PILOT_SHA256,
        "original_case_dictionaries_modified": False,
        "files": {name: {"sha256": sha(raw), "bytes": len(raw)} for name, raw in artifacts.items()},
    }
    return {**artifacts, "manifest.json": json_bytes(manifest)}


def write_or_check(output=DEFAULT_OUTPUT, *, check=False) -> dict[str, bytes]:
    artifacts = build_artifacts()
    output = Path(output)
    for name, raw in artifacts.items():
        path = output / name
        if check:
            if not path.is_file() or path.read_bytes() != raw:
                raise ValueError(f"Generated artifact differs: {path}")
        else:
            output.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != raw:
                raise ValueError(f"Refusing to overwrite different frozen artifact: {path}")
            path.write_bytes(raw)
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    artifacts = write_or_check(args.output, check=args.check)
    print(
        json.dumps(
            {
                "status": "checked" if args.check else "prepared_not_executed",
                "files": {name: sha(raw) for name, raw in artifacts.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
