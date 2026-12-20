from __future__ import annotations

import copy
import json
import shutil
import tomllib
import zipfile

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_discovered_source_check_20261006 as builder
from scripts.append_greedy_discovered_transfer_20261006 import fingerprint


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(builder.json_bytes(payload))


def collect(run, payloads):
    for name, payload in payloads.items():
        write_json(run / "artifacts" / name, payload)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as bundle:
        for name in payloads:
            bundle.write(run / "artifacts" / name, name)
    archive = (run / "artifacts.zip").read_bytes()
    archive_sha = builder.sha256(archive)
    receipt = {
        "transport": "fixture", "scope": "full", "archive_sha256": archive_sha,
        "archive_bytes": len(archive), "baseline_rows": len(payloads["baselines.json"]),
        "intervention_rows": len(payloads["responses.json"]),
        "json_files": {
            name: {"size": len((run / "artifacts" / name).read_bytes()),
                   "sha256": builder.sha256((run / "artifacts" / name).read_bytes())}
            for name in payloads
        },
    }
    write_json(run / "collection_receipt.json", receipt)
    write_json(run / "exec_status.json", {
        "returncode": 0, "done_marker_seen": True, "failure_codes": [],
        "archive_sha256": archive_sha,
    })
    write_json(run / "collection_status.json", {
        "status": "collected", "compute_status": "validated_complete",
    })


@pytest.fixture
def workspace(tmp_path):
    live = json.loads((builder.ROOT / builder.QUEUE_PATH).read_bytes())
    plan = {key: copy.deepcopy(value) for key, value in live.items() if key != "jobs"}
    plan["jobs"] = [entry for entry in live["jobs"] if entry["id"] in builder.SOURCE_IDS.values()]
    state = {"deadline": plan["deadline"], "jobs": {}}
    runs, data = {}, {}
    for layer, identifier in builder.SOURCE_IDS.items():
        entry = next(entry for entry in plan["jobs"] if entry["id"] == identifier)
        source_config = builder.ROOT / entry["config"]
        (tmp_path / entry["config"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_config, tmp_path / entry["config"])
        config = tomllib.loads(source_config.read_text(encoding="utf-8"))
        cohort = json.loads((builder.ROOT / config["probe"]["cohort_path"]).read_bytes())
        write_json(tmp_path / config["probe"]["cohort_path"], cohort)
        run = tmp_path / "results/runs" / ("fixture_" + identifier)
        run.mkdir(parents=True)
        shutil.copyfile(source_config, run / "config.toml")
        policy = {"do_sample": False, "num_beams": 1, "generation_seeds": [42],
                  "model_training": False}
        selections = {
            primary: {"source_type": primary, "discovery_groups": [group],
                      "n_discovery_groups": 1, "n_discovery_pairs": 1, "require_behavior": True,
                      "members": [{"feature_id": layer * 10 + i} for i in range(6)]}
            for primary, group in builder.EXPECTED_SUPPORT.items()
        }
        selections.update({name: {"source_type": name, "members": []}
                           for name in ("familiar", "relation")})
        baselines, inventory = [], []
        for pair in cohort["pairs"]:
            eligible = pair["pair_id"] in builder.PAIR_IDS
            inventory.append({
                "pair_id": pair["pair_id"], "primary_type": pair["primary_type"],
                "semantic_group": pair["semantic_group"], "split": pair["split"],
                "trap_n": 1, "trap_lure": int(eligible), "clean_n": 1, "clean_correct": 1,
                "behavior_eligible": eligible,
            })
            for condition in ("trap", "clean"):
                case = pair[condition]
                baselines.append({
                    "case_id": case["case_id"], "prompt": case["prompt"],
                    "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
                    "evaluation_label": "lure" if eligible and condition == "trap" else "correct",
                    "valid_complete_answer": True, "seed": 42, "enable_thinking": False,
                    "model_id": config["model"]["id"],
                })
        for identifier_control in builder.NUMERIC_IDS:
            baselines.append({
                "case_id": identifier_control, "evaluation_label": "correct", "seed": 42,
                "enable_thinking": False, "valid_complete_answer": True,
                "model_id": config["model"]["id"],
            })
        n = len(baselines)
        summary = {
            "n_baselines": n, "n_interventions": n, "identity_mismatches": 0,
            "selection_mode": "discovery", "selections": selections,
            "effective_generation_policy": policy,
        }
        payloads = {
            "config_snapshot.json": {**config, "effective_generation_policy": policy,
                                     "sae_operation": "suppress"},
            "selected_features.json": selections, "summary.json": summary,
            "runtime.json": {"model_id": config["model"]["id"], "layer_zero_based": layer,
                             "effective_generation_policy": policy, "sae_operation": "suppress"},
            "baselines.json": baselines, "responses.json": copy.deepcopy(baselines),
            "identity_audit.json": {"n": n, "mismatches": 0, "all_cases_all_seeds": True},
            "original_cohort.json": cohort, "behavior_inventory.json": inventory,
        }
        collect(run, payloads)
        write_json(run / "analysis.json", {
            "run_name": identifier, "job": "sae_type_intervention", "layer": layer,
            "run_dir": str(run), "feature_sets": selections,
            "feature_bank_sha256": builder.sha256(json.dumps(selections, sort_keys=True).encode()),
            "counts": {"baselines": n, "interventions": n},
        })
        write_json(tmp_path / ("experiments/assets/overnight_generated/" + identifier
                               + "_feature_bank.json"), {
            "model_id": config["model"]["id"], "layer": layer,
            "sae_repo_id": config["sae"]["repo_id"], "selections": selections,
            "source_run": str(run),
        })
        state["jobs"][identifier] = {
            "status": "succeeded", "fingerprint": fingerprint(entry), "run_dir": str(run),
        }
        runs[layer], data[layer] = run, payloads
    queue = tmp_path / builder.QUEUE_PATH
    state_path = tmp_path / builder.STATE_PATH
    write_json(queue, plan)
    write_json(state_path, state)
    return tmp_path, queue, state_path, plan, state, runs, data


def test_prepare_freezes_exact_source_support_and_legacy_prompt_without_queue_write(workspace):
    root, queue, state_path, _, _, _, _ = workspace
    before, state_before = queue.read_bytes(), state_path.read_bytes()
    result = builder.prepare(queue, root=root)
    assert result["applied"] is False and result["skipped"] == []
    assert len(result["new_jobs"]) == 2
    assert queue.read_bytes() == before and state_path.read_bytes() == state_before
    for layer, entry in zip((47, 55), result["new_jobs"], strict=True):
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        original = tomllib.loads((root / ("experiments/configs/" + builder.SOURCE_IDS[layer]
                                         + ".toml")).read_text(encoding="utf-8"))
        assert config["generation"] == original["generation"]
        assert config["model"] == original["model"]
        assert config["generation"]["seeds"] == [42]
        assert config["generation"]["do_sample"] is False
        assert config["probe"]["evaluate_discovery"] is True
        assert config["probe"]["include_numeric_controls"] is True
        assert config["probe"]["include_transfer_probes"] is False
        assert config["probe"]["evaluation_role"] == builder.ROLE
        assert "additional_cases_path" not in config["probe"]
        assert "top_n_per_type" not in config["sae"]
        assert config["sae"]["fractions"] == [0.25, 0.5, 1.0]
        assert config["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert config["sae"]["operation"] == "suppress"
        selection = json.loads((root / config["probe"]["case_selection_path"]).read_bytes())
        cohort = json.loads((root / config["probe"]["cohort_path"]).read_bytes())
        pairs = [pair for pair in cohort["pairs"] if pair["pair_id"] in builder.PAIR_IDS]
        expected_ids = {pair[condition]["case_id"] for pair in pairs
                        for condition in ("trap", "clean")} | set(builder.NUMERIC_IDS)
        assert len(selection["case_ids"]) == 10
        assert set(selection["case_ids"]) == expected_ids
        assert set(selection["pair_ids"]) == set(builder.PAIR_IDS)
        assert entry["depends_on"] == [builder.SOURCE_IDS[layer]]
        assert entry["expected_main_case_arms"] == 60
        assert entry["expected_total_cases"] == 10
        assert entry["independent_generalization"] is False
        assert config["provenance"]["fresh_outcomes_read_for_selection"] is False
        assert config["provenance"]["source_target_prompt_transfer"] is False
        assert config["provenance"] == entry["provenance"]
        validated = validate_provenance_assets(config, root)
        assert set(validated) == {"cohort", "feature_bank", "case_selection"}


def test_apply_append_only_idempotent_preserving_original_jobs_and_state(workspace):
    root, queue, state_path, plan, _, _, _ = workspace
    state_before = state_path.read_bytes()
    builder.prepare(queue, root=root, apply=True)
    result = json.loads(queue.read_bytes())
    assert result["jobs"][:2] == plan["jobs"]
    assert len(result["jobs"]) == 4
    builder.prepare(queue, root=root, apply=True)
    assert json.loads(queue.read_bytes()) == result
    assert state_path.read_bytes() == state_before


@pytest.mark.parametrize("kind", ["eligible_pair", "heldout_pair", "wrong_support", "wrong_count",
                                 "prompt", "label", "invalid", "arithmetic", "duplicate_baseline"])
def test_changed_source_support_or_prompt_fails_closed_even_with_valid_archive(workspace, kind):
    root, queue, _, _, _, runs, data = workspace
    payloads = data[47]
    chosen = next(row for row in payloads["behavior_inventory.json"]
                  if row["pair_id"] == builder.PAIR_IDS[0])
    case = next(pair for pair in payloads["original_cohort.json"]["pairs"]
                if pair["pair_id"] == builder.PAIR_IDS[0])["trap"]
    baseline = next(row for row in payloads["baselines.json"] if row["case_id"] == case["case_id"])
    if kind == "eligible_pair":
        chosen["behavior_eligible"] = False
    elif kind == "heldout_pair":
        chosen["split"] = "heldout"
    elif kind == "wrong_support":
        chosen["semantic_group"] = "unrelated"
    elif kind == "wrong_count":
        chosen["trap_n"] = 2
    elif kind == "prompt":
        baseline["prompt"] += " changed"
    elif kind == "label":
        baseline["evaluation_label"] = "other"
    elif kind == "invalid":
        baseline["valid_complete_answer"] = False
    elif kind == "arithmetic":
        next(row for row in payloads["baselines.json"]
             if row["case_id"] == builder.NUMERIC_IDS[0])["evaluation_label"] = "lure"
    else:
        payloads["baselines.json"].append(copy.deepcopy(baseline))
    collect(runs[47], payloads)
    before = queue.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


def test_unverified_zip_and_inventory_tampering_are_rejected(workspace):
    root, queue, _, _, _, runs, _ = workspace
    path = runs[47] / "artifacts/behavior_inventory.json"
    write_json(path, [])
    with pytest.raises(ValueError, match="verified receipt"):
        builder.prepare(queue, root=root)


def test_pending_source_is_skipped_without_inventing_targets(workspace):
    root, queue, state_path, _, state, _, _ = workspace
    state["jobs"][builder.SOURCE_IDS[47]]["status"] = "running"
    write_json(state_path, state)
    result = builder.prepare(queue, root=root)
    assert len(result["new_jobs"]) == 1
    assert result["skipped"] == [{"source_job_id": builder.SOURCE_IDS[47],
                                 "reason": "source_job_not_succeeded"}]


def test_same_job_name_refuses_source_support_hash_changes(workspace):
    root, queue, _, _, _, runs, data = workspace
    builder.prepare(queue, root=root)
    data[47]["behavior_inventory.json"][0]["new_annotation"] = "changed"
    collect(runs[47], data[47])
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="same job name"):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before
