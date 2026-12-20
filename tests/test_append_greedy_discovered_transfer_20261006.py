from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tomllib

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_discovered_transfer_20261006 as builder


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def source_artifacts(root, layer, config, selections=None):
    identifier = builder.SOURCE_IDS[layer]
    run_dir = root / "results/runs" / ("20261006-100000_" + identifier)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    policy = {"do_sample": False, "num_beams": 1, "generation_seeds": [42],
              "model_training": False}
    selections = selections if selections is not None else {
        "premise": {"source_type": "premise", "min_group_support": 1,
                    "members": [{"feature_id": 44, "positive_group_support": 1},
                                {"feature_id": 7, "positive_group_support": 2}]},
        "relation": {"source_type": "relation", "members": [{"feature_id": 80}]},
        "role": {"source_type": "role", "members": []},
        "familiar": {"source_type": "familiar", "members": []},
    }
    summary = {
        "n_baselines": 66, "n_interventions": 66, "identity_mismatches": 0,
        "selection_mode": "discovery", "selections": selections,
        "effective_generation_policy": policy,
    }
    contents = {
        "config_snapshot.json": {**config, "effective_generation_policy": policy,
                                 "sae_operation": "suppress"},
        "selected_features.json": selections,
        "summary.json": summary,
        "runtime.json": {"model_id": config["model"]["id"], "layer_zero_based": layer,
                         "effective_generation_policy": policy, "sae_operation": "suppress"},
        "baselines.json": [{"case_id": f"case_{i}"} for i in range(66)],
        "responses.json": [{"case_id": f"case_{i}"} for i in range(66)],
        "identity_audit.json": {"n": 66, "mismatches": 0, "all_cases_all_seeds": True},
        "original_cohort.json": json.loads((root / config["probe"]["cohort_path"]).read_text()),
    }
    for name, value in contents.items():
        write_json(artifacts / name, value)
    shutil.copyfile(root / f"experiments/configs/{identifier}.toml", run_dir / "config.toml")
    receipt = {
        "transport": "contents_api", "scope": "full", "archive_sha256": "a" * 64,
        "archive_bytes": 1000, "baseline_rows": 66, "intervention_rows": 66,
        "json_files": {}, "remote_file_manifest_available": True,
    }
    for name in contents:
        data = (artifacts / name).read_bytes()
        receipt["json_files"][name] = {"sha256": hashlib.sha256(data).hexdigest(),
                                       "size": len(data)}
    write_json(run_dir / "collection_receipt.json", receipt)
    analysis = {
        "run_name": identifier, "job": "sae_type_intervention", "layer": layer,
        "run_dir": "/mnt/d/dev/colab/results/runs/" + run_dir.name,
        "feature_sets": selections,
        "feature_bank_sha256": builder.sha256(json.dumps(selections, sort_keys=True).encode()),
        "counts": {"baselines": 66, "interventions": 66},
    }
    write_json(run_dir / "analysis.json", analysis)
    bank = {
        "model_id": config["model"]["id"], "layer": layer,
        "sae_repo_id": config["sae"]["repo_id"], "selections": selections,
        "source_run": "/mnt/d/dev/colab/results/runs/" + run_dir.name,
        "selection_note": "Freeze feature IDs before reading confirmation outputs.",
    }
    write_json(root / ("experiments/assets/overnight_generated/" + identifier
                       + "_feature_bank.json"), bank)
    return run_dir


@pytest.fixture
def workspace(tmp_path):
    source = builder.ROOT
    live = json.loads((source / builder.QUEUE_PATH).read_text(encoding="utf-8"))
    queue = {key: copy.deepcopy(value) for key, value in live.items() if key != "jobs"}
    queue["jobs"] = [entry for entry in live["jobs"]
                     if entry["id"] in builder.SOURCE_IDS.values()]
    relatives = [builder.COHORT_PATH, *builder.TEMPLATES.values()]
    relatives += [entry["config"] for entry in queue["jobs"]]
    relatives += ["experiments/assets/research_20261006_common_dev_cohort.json"]
    for relative in relatives:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    state = {"deadline": queue["deadline"], "jobs": {}}
    runs = {}
    for layer, identifier in builder.SOURCE_IDS.items():
        entry = next(entry for entry in queue["jobs"] if entry["id"] == identifier)
        config = tomllib.loads((tmp_path / entry["config"]).read_text())
        runs[layer] = source_artifacts(tmp_path, layer, config)
        state["jobs"][identifier] = {
            "status": "succeeded", "fingerprint": builder.fingerprint(entry),
            "run_dir": "/mnt/d/dev/colab/results/runs/" + runs[layer].name,
        }
    path = tmp_path / builder.QUEUE_PATH
    state_path = tmp_path / builder.STATE_PATH
    write_json(path, queue)
    write_json(state_path, state)
    return tmp_path, path, state_path, queue, state, runs


def test_default_prepares_only_verified_discovered_configs_without_live_queue_write(workspace):
    root, path, state_path, original, _, runs = workspace
    before, state_before = path.read_bytes(), state_path.read_bytes()
    result = builder.prepare(path, root=root)
    assert result["applied"] is False and result["skipped"] == []
    assert result["previous_jobs"] == 2 and result["resulting_jobs"] == 4
    assert path.read_bytes() == before and state_path.read_bytes() == state_before
    assert json.loads(path.read_text()) == original
    for entry, layer in zip(result["new_jobs"], (47, 55), strict=True):
        config = tomllib.loads((root / entry["config"]).read_text())
        assert entry["id"] == f"research_20261006_greedy_discovered_l{layer}_fresh_transfer"
        assert entry["depends_on"] == [builder.SOURCE_IDS[layer]]
        assert config["provenance"] == entry["provenance"]
        assert entry["evaluation_role"] == config["probe"]["evaluation_role"] == builder.ROLE
        assert config["generation"] == {
            "do_sample": False, "num_beams": 1, "seeds": [42],
            "system_prompt": builder.SYSTEM, "max_new_tokens": 64,
        }
        assert config["sae"]["fractions"] == [0.25, 0.5, 1.0]
        assert config["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert config["sae"]["operation"] == "suppress"
        assert "top_n_per_type" not in config["sae"]
        assert "min_group_support" not in config["sae"]
        assert "case_selection_path" not in config["probe"]
        assert config["probe"]["evaluate_discovery"] is False
        assert config["probe"]["discovery_requires_behavior"] is False
        assert config["probe"]["additional_cases_path"] == builder.COHORT_PATH
        assert config["probe"]["include_numeric_controls"] is True
        assert config["probe"]["include_transfer_probes"] is False
        assert entry["expected_total_cases"] == 42
        assert config["provenance"]["source_target_system_prompt_identical"] is False
        assert config["provenance"]["source_min_group_support"] == 1
        assert config["provenance"]["fresh_outcomes_read_for_selection"] is False
        assert config["provenance"]["source_analysis_sha256"] == builder.sha256(
            (runs[layer] / "analysis.json").read_bytes())
        validated = validate_provenance_assets(config, root)
        assert set(validated) == {"cohort", "feature_bank", "additional_cases"}
        bank = json.loads((root / config["sae"]["feature_bank_path"]).read_text())
        selected = json.loads((runs[layer] / "artifacts/selected_features.json").read_text())
        assert bank["selections"] == selected
        assert [member["feature_id"] for member in selected["premise"]["members"]] == [44, 7]


def test_apply_is_append_only_and_idempotent_preserving_all_existing_definitions(workspace):
    root, path, _, original, _, _ = workspace
    builder.prepare(path, root=root, apply=True)
    appended = json.loads(path.read_text())
    assert appended["jobs"][:2] == original["jobs"]
    assert {key: value for key, value in appended.items() if key != "jobs"} == {
        key: value for key, value in original.items() if key != "jobs"
    }
    builder.prepare(path, root=root, apply=True)
    assert json.loads(path.read_text()) == appended


@pytest.mark.parametrize("kind", ["pending", "missing_bank", "missing_receipt", "empty_bank"])
def test_unavailable_or_empty_source_is_skipped_explicitly_without_invented_bank(workspace, kind):
    root, path, state_path, _, state, runs = workspace
    identifier = builder.SOURCE_IDS[47]
    if kind == "pending":
        state["jobs"][identifier]["status"] = "running"
        write_json(state_path, state)
    elif kind == "missing_bank":
        (root / ("experiments/assets/overnight_generated/" + identifier
                 + "_feature_bank.json")).unlink()
    elif kind == "missing_receipt":
        (runs[47] / "collection_receipt.json").unlink()
    else:
        config = tomllib.loads((runs[47] / "config.toml").read_text())
        source_artifacts(root, 47, config, {"role": {"members": []}})
    before = path.read_bytes()
    result = builder.prepare(path, root=root)
    assert len(result["new_jobs"]) == 1
    assert result["skipped"][0]["source_job_id"] == identifier
    assert result["skipped"][0]["reason"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["receipt_sha", "features", "bank", "runtime", "count",
                                 "fingerprint", "source_name", "outside_run"])
def test_corrupt_or_mismatched_source_fails_closed_before_queue_changes(workspace, kind):
    root, path, state_path, _, state, runs = workspace
    run = runs[47]
    if kind in {"receipt_sha", "runtime", "count"}:
        target = run / "collection_receipt.json"
        data = json.loads(target.read_text())
        if kind == "receipt_sha":
            data["json_files"]["selected_features.json"]["sha256"] = "b" * 64
        elif kind == "runtime":
            target = run / "artifacts/runtime.json"
            data = json.loads(target.read_text())
            data["effective_generation_policy"]["do_sample"] = True
        else:
            data["baseline_rows"] = 0
    elif kind in {"features", "source_name"}:
        target = run / "analysis.json"
        data = json.loads(target.read_text())
        if kind == "features":
            data["feature_sets"] = {}
        else:
            data["run_name"] = "another_source"
    elif kind == "bank":
        target = root / ("experiments/assets/overnight_generated/" + builder.SOURCE_IDS[47]
                         + "_feature_bank.json")
        data = json.loads(target.read_text())
        data["layer"] = 55
    else:
        target, data = state_path, state
        if kind == "fingerprint":
            data["jobs"][builder.SOURCE_IDS[47]]["fingerprint"] = "b" * 64
        else:
            data["jobs"][builder.SOURCE_IDS[47]]["run_dir"] = str(root)
    write_json(target, data)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(path, root=root, apply=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["feature_id", "duplicate", "source_type"])
def test_source_selection_validation_rejects_unsafe_feature_members(workspace, kind):
    root, path, _, _, _, runs = workspace
    config = tomllib.loads((runs[47] / "config.toml").read_text())
    selection = {"role": {"source_type": "role", "members": [{"feature_id": 9}]}}
    if kind == "feature_id":
        selection["role"]["members"][0]["feature_id"] = True
    elif kind == "duplicate":
        selection["role"]["members"] *= 2
    else:
        selection["role"]["source_type"] = "premise"
    source_artifacts(root, 47, config, selection)
    with pytest.raises(ValueError):
        builder.prepare(path, root=root)


def test_same_job_name_refuses_changed_but_consistently_rebuilt_source_bank(workspace):
    root, path, _, _, _, runs = workspace
    builder.prepare(path, root=root)
    config = tomllib.loads((runs[47] / "config.toml").read_text())
    source_artifacts(root, 47, config,
                     {"relation": {"source_type": "relation", "members": [{"feature_id": 99}]}})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="same job name"):
        builder.prepare(path, root=root, apply=True)
    assert path.read_bytes() == before


def test_missing_state_never_creates_configs_or_changes_queue(workspace):
    root, path, state_path, _, _, _ = workspace
    state_path.unlink()
    before = path.read_bytes()
    result = builder.prepare(path, root=root, apply=True)
    assert result["applied"] is False and result["new_jobs"] == []
    assert result["skipped"] == [{"reason": "source_state_missing"}]
    assert path.read_bytes() == before
