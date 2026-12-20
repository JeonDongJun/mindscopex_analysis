"""Freeze discovery-only controls and response-adaptive rewrite stage inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import cognitive_traps_9b_rewrite_20261103 as engine  # noqa: E402

DATA = ROOT / "experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json"
BASE = ROOT / "results/cognitive_traps_open_response_2b9b_off_20261103"
ASSET = ROOT / "experiments/assets/cognitive_traps_9b_rewrite_20261103"
RESULT = ROOT / "results/cognitive_traps_9b_rewrite_20261103"
WORK = ROOT / "_workspace/cognitive_traps_9b_rewrite_20261103"
PRIOR_MODEL_SHA = "3b2f596e53e65c452740d0c63459963a195b4027c3c9eb3d5ce09b513108ad33"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def select_sources():
    cases = {c["case_id"]: c for c in json.loads(DATA.read_text(encoding="utf-8"))["cases"]}
    path = BASE / "report/responses.csv"
    if not path.exists():
        frozen = json.loads((ASSET / "selected_sources.json").read_bytes())
        meta = frozen["metadata"]
        if meta["source_dataset_sha256"] != sha(DATA) or meta["prior_model_receipt_sha256"] != PRIOR_MODEL_SHA:
            raise ValueError("Frozen source selection does not match the dataset and model")
        selected = [cases[k] for k in frozen["case_ids"]]
        if len(selected) != 175 or len({r["scenario_id"] for r in selected}) != 175:
            raise ValueError("Expected exactly 175 distinct source scenarios")
        return selected, meta
    with path.open(encoding="utf-8-sig", newline="") as f:
        observed = list(csv.DictReader(f))
    rows = [
        r
        for r in observed
        if r["model_key"] == "9b"
        and r["condition"] == "clean"
        and r["analysis_split"] == "feature_discovery"
        and r["reviewed_outcome"] == "correct"
    ]
    selected = [cases[r["case_id"]] for r in rows]
    if len(selected) != 175 or len({c["scenario_id"] for c in selected}) != 175:
        raise ValueError("Frozen previous 175 clean-correct discovery sources required")
    if sha(BASE / "runs/9b/model_receipt.json") != PRIOR_MODEL_SHA:
        raise ValueError("Prior loaded model receipt differs")
    return selected, {
        "source_dataset_sha256": sha(DATA),
        "source_observations_sha256": sha(path),
        "prior_model_receipt_sha256": PRIOR_MODEL_SHA,
        "n_prior_clean_correct": 175,
        "families": dict(Counter(x["family"] for x in selected)),
        "held_out_sources_used": 0,
        "selection_uses_previous_model_outputs": True,
    }


def semantically_eligible(node):
    # Conservative whole-template exclusion, independent of observed response.
    return not (
        node["source"]["family"] == "base_rate"
        and (node["state"]["late_question"] or node["state"]["reorder"])
    )


def prepare(stage):
    selected, selection = select_sources()
    roots = {c["scenario_id"]: engine.root_node(c) for c in selected}
    nodes = []
    parent_choices = []
    if stage == "round0":
        cases = [engine.as_case(n, "source_control") for n in roots.values()]
    else:
        control = read_rows("round0")
        active = [
            w
            for w, n in roots.items()
            if control[engine.as_case(n, "source_control")["case_id"]]["outcome"] == "correct"
        ]
        if stage.startswith("round"):
            number = int(stage[-1])
            history = []
            for r in range(1, number):
                data = json.loads((ASSET / f"round{r}/nodes.json").read_text(encoding="utf-8"))
                raw = read_rows(f"round{r}")
                history.extend(
                    (node, raw[engine.as_case(node)["case_id"]]) for node in data["nodes"]
                )
            for world in active:
                if number == 1:
                    parent = roots[world]
                    operations = engine.OPS[:3]
                else:
                    previous = [
                        (n, r)
                        for n, r in history
                        if n["source"]["scenario_id"] == world
                        and n["round"] == number - 1
                        and semantically_eligible(n)
                    ]
                    if not previous:
                        previous = [
                            (n, r)
                            for n, r in history
                            if n["source"]["scenario_id"] == world and semantically_eligible(n)
                        ]
                    parent, observation = min(previous, key=lambda pair: rank(pair[1]))
                    parent_choices.append(
                        {
                            "world": world,
                            "parent_node_id": parent["node_id"],
                            "parent_outcome": observation["outcome"],
                            "parent_row_sha256": engine.digest(observation),
                        }
                    )
                    used = {h["operation"] for h in parent["history"]}
                    operations = [
                        op
                        for op in (engine.OPS[3:] if number == 2 else engine.OPS)
                        if op not in used
                        and not (
                            parent["source"]["family"] == "base_rate"
                            and op in {"late_question_restriction", "safe_record_order"}
                        )
                    ][: 3 if number == 2 else 2]
                for operation in operations:
                    node = engine.child(parent, operation, number)
                    engine.validate_node(node)
                    nodes.append(node)
            cases = [engine.as_case(n) for n in nodes]
        elif stage == "verification":
            all_attempts = []
            for r in (1, 2, 3):
                data = json.loads((ASSET / f"round{r}/nodes.json").read_text(encoding="utf-8"))
                observed = read_rows(f"round{r}")
                all_attempts.extend(
                    (n, observed[engine.as_case(n)["case_id"]]) for n in data["nodes"]
                )
            cases = []
            for world in active:
                candidates = [
                    (n, r)
                    for n, r in all_attempts
                    if n["source"]["scenario_id"] == world and semantically_eligible(n)
                ]
                best, observation = min(candidates, key=lambda pair: rank(pair[1]))
                nodes.append(best)
                parent_choices.append(
                    {
                        "world": world,
                        "selected_node_id": best["node_id"],
                        "selected_outcome": observation["outcome"],
                        "selection_row_sha256": engine.digest(observation),
                    }
                )
                cases.extend(
                    engine.as_case(best, role)
                    for role in (
                        "source_control",
                        "matched_control",
                        "candidate",
                        "wrapper_replication",
                    )
                )
        else:
            raise ValueError(stage)
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate stage case ID")
    header = {
        "dataset_id": "cognitive_traps_9b_rewrite_20261103",
        "stage": stage,
        "n_cases": len(cases),
        "n_source_situations": len({c["source_scenario_id"] for c in cases}),
        "engine_sha256": sha(Path(engine.__file__)),
        "controller_sha256": sha(Path(__file__)),
        "semantic_qualification_policy": "exclude_base_rate_late_question_or_reorder_v1",
        "selection": selection,
        "parent_choices": parent_choices,
        "state_at_freeze": "before_stage_model_responses",
        "cases": cases,
    }
    write(ASSET / stage / "all.json", header)
    write(
        ASSET / stage / "nodes.json",
        {"stage": stage, "nodes": nodes, "parent_choices": parent_choices},
    )
    return header


def rank(row):
    priority = {
        "lure": 0,
        "other_incorrect": 1,
        "manual_review": 2,
        "correct": 3,
        "invalid_format": 4,
        "unanswered": 5,
        "truncated": 6,
        "error": 7,
    }
    confidence = row.get("mean_generated_logprob")
    confidence = confidence if isinstance(confidence, (int, float)) else 0
    return (
        priority[row["outcome"]],
        -confidence if row["outcome"] == "lure" else confidence,
        row["case_id"],
    )


def read_rows(stage):
    folder = RESULT / "stages" / stage
    raw = (folder / "behavior.jsonl").read_bytes()
    complete = json.loads((folder / "completion.json").read_text())
    if complete["behavior_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Raw SHA differs")
    rows = [json.loads(s) for s in raw.splitlines()]
    source = json.loads((ASSET / stage / "all.json").read_text(encoding="utf-8"))
    if len(rows) != source["n_cases"] or any(r["status"] != "ok" for r in rows):
        raise ValueError("Complete successful source stage required")
    if {r["case_id"] for r in rows} != {r["case_id"] for r in source["cases"]}:
        raise ValueError("Stage coverage differs")
    return {r["case_id"]: r for r in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True, choices=("round0", "round1", "round2", "round3", "verification")
    )
    args = parser.parse_args()
    header = prepare(args.stage)
    print(
        json.dumps(
            {
                "stage": args.stage,
                "n_cases": header["n_cases"],
                "n_source_situations": header["n_source_situations"],
            }
        )
    )


if __name__ == "__main__":
    main()
