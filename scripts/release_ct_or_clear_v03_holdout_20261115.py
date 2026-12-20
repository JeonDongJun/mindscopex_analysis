"""Seal reviewed local Qwen policies before either campaign reads final worlds.

No model/API calls. Running this writes the root release; do so only after the
discovery artifacts have been recovered and independently reviewed.
"""
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = "07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def seal(qroot, output):
    qroot = qroot.resolve()
    assert not (output / "holdout_release.json").exists(), "Release already exists; preserve its original freeze"
    for path in (ROOT / "results/ct_or_clear_v03_frontier_20261115/stage_holdout/requests.jsonl",):
        assert not path.exists() or path.stat().st_size == 0, "Frontier final test already started"
    assert not any(p.stat().st_size for p in (qroot / "holdout").glob("*/baseline.jsonl")), "Native final test already started"
    bank_path = ROOT / "experiments/assets/ct_or_clear_v03_20261115/dataset.json"
    assert sha(bank_path) == DATA_SHA
    bank = read(bank_path)
    source_cases = {c["case_id"]: c for c in bank["cases"]}
    plan_path = qroot / "baseline_plan.json"
    plan = read(plan_path)
    assert plan["source_dataset_sha256"] == DATA_SHA
    data_path = qroot / "dataset.json"
    assert sha(data_path) == plan["dataset_sha256"]
    data = read(data_path)
    worlds = {w["world_id"]: w for w in data["worlds"]}
    assert len(worlds) == 480 and all(w["partition"] == "new_discovery" for w in worlds.values())
    assert all(source_cases[c["case_id"]] == c for c in data["cases"])
    assert collections.Counter(plan["world_splits"].values()) == {"train": 360, "validation": 120}
    expected = {c["case_id"] for c in data["cases"] if c["variant"] == 0 and c["role"] in ("control", "trap")}
    assert len(expected) == 960
    joint_path = qroot / "causal/joint_frozen_policy.json"
    joint = read(joint_path)
    assert joint["all_selection_complete"] is True and joint["uses_holdout"] is False
    assert joint["holdout_generation_authorized"] is False
    assert joint["strict_baseline_plan_sha256"] == sha(plan_path)
    assert set(joint["policies"]) == set(plan["model_order"]) == {"27b", "9b"}
    checked_artifacts = {}

    def check_artifacts(value, folder):
        if isinstance(value, list):
            for item in value:
                check_artifacts(item, folder)
        elif isinstance(value, dict):
            for key, filename in value.items():
                pair = key.removesuffix("_file") + "_sha256" if key.endswith("_file") else "sha256" if key == "file" else None
                if pair and pair in value and isinstance(filename, str):
                    p = (folder / filename).resolve()
                    assert p.is_relative_to(qroot), "Artifact path leaves recovered experiment"
                    assert sha(p) == value[pair], "Sealed intervention artifact changed"
                    checked_artifacts[str(p.relative_to(qroot))] = value[pair]
                if isinstance(filename, (list, dict)):
                    check_artifacts(filename, folder)

    summaries = {}
    for key in plan["model_order"]:
        baseline_path = qroot / "run" / key / "baseline.jsonl"
        completion = read(baseline_path.parent / "baseline_complete.json")
        baseline = rows(baseline_path)
        assert len(baseline) == 960 and {r["case_id"] for r in baseline} == expected
        assert completion["baseline_sha256"] == sha(baseline_path)
        assert completion["holdout_used"] is False and completion["states"] == 960
        assert completion["layers_captured"] == plan["models"][key]["num_hidden_layers"]
        pairs = collections.defaultdict(dict)
        for row in baseline:
            assert row["partition"] == "new_discovery" and row["model"] == key
            assert row["analysis_split"] == plan["world_splits"][row["world_id"]]
            assert row["state_shape"] == [completion["layers_captured"], 2, plan["models"][key]["hidden_size"]]
            pairs[row["world_id"]][row["role"]] = row
        def correct(r):
            return r["valid"] and r["grade"]["outcome"] == "correct"
        tsp = [w for w, pair in pairs.items() if correct(pair["control"]) and pair["trap"]["valid"] and pair["trap"]["grade"]["outcome"] == "lure"]
        assert set(tsp) == set(completion["TSP_worlds"])
        policy_path = qroot / "causal" / key / "frozen_policy.json"
        assert sha(policy_path) == joint["model_policy_hashes"][key]
        policy = read(policy_path)
        assert policy == joint["policies"][key]
        assert policy["uses_holdout"] is False and policy["pilot_used"] is False
        assert policy["baseline_sha256"] == sha(baseline_path)
        assert policy["identity"] == (len(policy["selected"]) == 0)
        selected_families = set()
        for cfg in policy["selected"]:
            family = cfg["family"]
            assert family not in selected_families
            selected_families.add(family)
            train = [w for w in tsp if worlds[w]["family"] == family and plan["world_splits"][w] == "train"]
            validation = [w for w in tsp if worlds[w]["family"] == family and plan["world_splits"][w] == "validation"]
            assert len(train) >= 3 and len(validation) >= 2
            assert len({worlds[w]["context_family_id"] for w in train}) >= 2
            v = cfg["stats"]["validation"]
            assert cfg["passes"] and v.get("TSP_corrected", 0) > 0
            assert v.get("control_damaged", 0) == v.get("counterfactual_damaged", 0) == 0
            assert v["correct_net"] >= 0 and v["counterfactual_correct_baseline"] >= 2
            vector = np.load(policy_path.parent / cfg["frozen_vector_file"])
            assert vector.shape == (plan["models"][key]["hidden_size"],) and np.isfinite(vector).all()
        check_artifacts(policy, policy_path.parent)
        summaries[key] = {"discovery_TSP": len(tsp), "identity": policy["identity"],
                          "selected_families": sorted(selected_families),
                          "policy_sha256": sha(policy_path), "baseline_sha256": sha(baseline_path)}
    output.mkdir(parents=True, exist_ok=True)
    frozen_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = {"dataset_sha256": DATA_SHA, "frozen_utc": frozen_utc,
                "native_joint_policy_sha256": sha(joint_path), "native_joint_policy": joint,
                "strict_baseline_plan_sha256": sha(plan_path), "root_checked_models": summaries,
                "sealed_artifact_hashes": checked_artifacts,
                "selection_uses_frontier_outcomes": False, "selection_uses_240_final_worlds": False}
    policy_file = output / "combined_frozen_policy.json"
    policy_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt = {"released": True, "dataset_sha256": DATA_SHA,
               "policy_file": str(policy_file.resolve()), "policy_sha256": sha(policy_file),
               "frozen_utc": frozen_utc, "native_joint_policy_sha256": sha(joint_path),
               "strict_baseline_plan_sha256": sha(plan_path)}
    (output / "holdout_release.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ct_or_clear_v03_integrated_20261115")
    args = parser.parse_args()
    print(json.dumps(seal(args.qwen_root, args.output), ensure_ascii=False))
