"""Freeze a model-independent transfer panel from the completed 9B discovery study."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/cognitive_traps_9b_rewrite_20261103"
ASSET = ROOT / "experiments/assets/cognitive_traps_four_model_transfer_20261103"
SYSTEM = (
    "Answer the question. Give only your final answer as a short phrase or number, "
    "with the appropriate unit when applicable. Do not include an explanation."
)


def build_dataset():
    selected = json.loads((PREVIOUS / "report/selected_all_cases.json").read_text())["cases"]
    extra = json.loads((PREVIOUS / "position_ablation/all.json").read_text())["cases"]
    source_path = (
        ROOT / "experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json"
    )
    original = json.loads(source_path.read_text())["cases"]
    traps = {c["scenario_id"]: c for c in original if c["condition"] == "trap"}
    grouped = defaultdict(list)
    for case in selected:
        grouped[case["source_scenario_id"]].append(copy.deepcopy(case))
    ablation = defaultdict(list)
    for case in extra:
        ablation[case["source_scenario_id"]].append(copy.deepcopy(case))
    cases = []
    for world, quartet in grouped.items():
        assert len(quartet) == 4
        for case in quartet:
            case["prior_9b_selection_result"] = case.pop("evaluation_result")
        trap = copy.deepcopy(traps[world])
        assert trap["oracle"] == quartet[0]["oracle"]
        assert trap["answer_spec"]["gold"] == quartet[0]["answer_spec"]["gold"]
        trap.update(
            case_id="transfer_original__" + trap["case_id"],
            source_scenario_id=world,
            source_original_case_id=traps[world]["case_id"],
            rewrite_role="original_trap",
        )
        for case in [*quartet, trap, *ablation.get(world, [])]:
            case["evaluation_status"] = "not_run_fixed_four_model_transfer"
            case["transfer_dataset_id"] = "CT-OR-9B-RW-Transfer-v1"
            assert case["analysis_design"]["analysis_split"] == "feature_discovery"
            assert "options" not in case
            cases.append(case)
    assert len(cases) == len({c["case_id"] for c in cases}) == 962
    summary = json.loads((PREVIOUS / "report/summary.json").read_text())
    strict = sorted(
        {
            c["source_scenario_id"]
            for c in json.loads((PREVIOUS / "report/confirmed_pairs.json").read_text())["cases"]
        }
    )
    robust = summary["position_ablation"]["question_position_robust_worlds"]
    assert len(grouped) == 175 and len(strict) == 29 and len(robust) == 4
    return {
        "dataset_id": "CT-OR-9B-RW-Transfer-v1",
        "n_cases": 962,
        "n_source_situations": 175,
        "role_counts": dict(Counter(c["rewrite_role"] for c in cases)),
        "fixed_prior_9b_strict_worlds": strict,
        "fixed_prior_9b_position_robust_worlds": robust,
        "original_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "selection": (
            "Fixed prior9B discovery-selected panel; no model-specific tuning/reselection."
        ),
        "cases": cases,
    }


def public_inputs(data):
    return [
        {
            "case_id": c["case_id"],
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": c["question"]},
            ],
        }
        for c in data["cases"]
    ]


def main():
    data = build_dataset()
    ASSET.mkdir(parents=True)
    (ASSET / "all.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    (ASSET / "inputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in public_inputs(data))
    )
    print(json.dumps({k: v for k, v in data.items() if k != "cases"}))


if __name__ == "__main__":
    main()
