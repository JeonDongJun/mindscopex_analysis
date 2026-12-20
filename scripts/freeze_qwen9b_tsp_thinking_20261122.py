"""Recover the 50 native Qwen TSPs and freeze inputs for a separate ON/OFF pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = Path("results/ct_or_clear_v041_9b_causal_20261115")
DATA = Path("experiments/assets/ct_or_clear_v042_20261115/dataset.json")
AUDIT = Path(
    "results/ct_or_clear_combined_audit_20261115/qwen_frozen/qwen_all219_native_joint_audit.json"
)
DEV = Path("_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json")
OUT = ROOT / "experiments/assets/qwen9b_tsp_thinking_20261122/cohort.json"
ROLES = ("control", "trap", "counterfactual", "paraphrase")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def freeze():
    audit = read(AUDIT)
    plan = read(OLD / "baseline_plan.json")
    receipt = read(OLD / "verified_remote/model_receipt_9b.json")
    require(audit["formal_dataset_sha256"] == sha(DATA), "Formal dataset changed")
    require(plan["dataset_sha256"] == sha(DEV), "Development inputs changed")
    require(
        plan["locked_evaluation_dataset_sha256"] == sha(OLD / "locked_evaluation_dataset.json"),
        "Evaluation inputs changed",
    )
    sources = [
        OLD / "verified_remote/run" / stage / "baseline.jsonl"
        for stage in ("baseline", "evaluation", "transfer")
    ]
    require(
        set(audit["baseline_sources"]) == {p.as_posix() for p in sources},
        "Unexpected baseline source",
    )
    rows = {}
    for path in sources:
        require(
            audit["baseline_sources"][path.as_posix()] == sha(path), f"Baseline changed: {path}"
        )
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["world_id"], row["role"])
            require(key not in rows, f"Duplicate baseline: {key}")
            rows[key] = row
    require(len(rows) == 876, "Expected 219 situations with four baseline roles")
    input_paths = [
        DEV,
        OLD / "locked_evaluation_dataset.json",
        OLD / "locked_additional_transfer_dataset.json",
    ]
    cases = {case["case_id"]: case for path in input_paths for case in read(path)["cases"]}
    formal = {world["world_id"]: world for world in read(DATA)["worlds"]}
    require(len(cases) == 876 and len(formal) == 219, "Unexpected input inventory")
    worlds = []
    for world_id, world in sorted(formal.items()):
        control, trap = (rows[world_id, role] for role in ROLES[:2])
        if not (
            control["valid"]
            and trap["valid"]
            and control["grade"]["outcome"] == "correct"
            and trap["grade"]["outcome"] == "lure"
        ):
            continue
        split = trap["analysis_split"]
        roles = {}
        for role in ROLES:
            row = rows[world_id, role]
            case = cases[row["case_id"]]
            require(
                (case["world_id"], case["role"], case["analysis_split"]) == (world_id, role, split),
                f"Input alignment mismatch: {row['case_id']}",
            )
            if role in ROLES[:2]:
                require(
                    all(case[key] == world[role][key] for key in ("question", "answer_spec")),
                    f"Formal C/T mismatch: {row['case_id']}",
                )
            roles[role] = {
                "case_id": case["case_id"],
                "question": case["question"],
                "answer_spec": case["answer_spec"],
                "reference_off": {
                    key: row[key] for key in ("generated_ids", "grade", "valid", "elapsed_seconds")
                },
            }
        meta = world["source_world"]
        worlds.append(
            {
                "world_id": world_id,
                "family": world["family"],
                "split": split,
                "context_group": meta["template_group_id"],
                "roles": roles,
            }
        )
    splits = Counter(w["split"] for w in worlds)
    expected = {"train": 14, "validation": 18, "evaluation": 6, "additional_transfer": 12}
    require(splits == expected, f"Unexpected TSP split: {splits}")
    require(
        {w["world_id"] for w in worlds}
        == {w["world_id"] for w in audit["world_pairs"] if w["TSP"]},
        "TSP IDs differ from the independent audit",
    )
    return {
        "name": "Qwen3.5-9B native TSP50 thinking pilot",
        "system": plan["system"],
        "model": receipt["model"],
        "runtime_reference": {key: receipt[key] for key in ("GPU", "torch", "transformers")},
        "source_hashes": {p.as_posix(): sha(p) for p in [AUDIT, DATA, *input_paths, *sources]},
        "split_counts": dict(sorted(splits.items())),
        "family_counts": dict(sorted(Counter(w["family"] for w in worlds).items())),
        "worlds": worlds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cohort = freeze()
    content = json.dumps(cohort, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if args.check or OUT.exists():
        require(
            OUT.read_bytes() == content, "Frozen cohort bytes differ from source reconstruction"
        )
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(content)
    print(
        json.dumps(
            {
                "cohort_sha256": hashlib.sha256(content).hexdigest(),
                "splits": cohort["split_counts"],
                "families": cohort["family_counts"],
            }
        )
    )


if __name__ == "__main__":
    main()
