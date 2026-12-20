from __future__ import annotations

import copy
import json
import tomllib
import zipfile
from collections import Counter
from unittest import mock

import pytest

from experiments.jobs.sae_type_intervention import (
    generation_execution_policy,
    validated_feature_bank,
)
from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_layer_transfer_20261006 as builder


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def publish_source(root, layer, *, all_empty=False, mutate=None, scope="full"):
    identifier = builder.SOURCE_IDS[layer]
    path = root / "experiments/configs" / (identifier + ".toml")
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    run = root / "results/runs" / ("20261006-120000_" + identifier)
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_bytes(path.read_bytes())
    common = json.loads((root / builder.discovery.COHORT_PATH).read_bytes())
    policy = generation_execution_policy(config["generation"])
    policy["model_training"] = False
    eligible = {}
    if not all_empty:
        for pair in common["pairs"]:
            if pair["split"] == "discovery" and pair["primary_type"] in {"premise", "role"}:
                eligible.setdefault(pair["primary_type"], pair["pair_id"])
    baselines, inventory = [], []
    for pair in common["pairs"]:
        gate = pair["pair_id"] in eligible.values()
        inventory.append({
            "pair_id": pair["pair_id"], "primary_type": pair["primary_type"],
            "semantic_group": pair["semantic_group"], "split": pair["split"],
            "trap_n": 1, "clean_n": 1, "trap_correct": 0 if gate else 1,
            "trap_lure": int(gate), "clean_correct": 1, "behavior_eligible": gate,
        })
        for condition in ("trap", "clean"):
            case = pair[condition]
            baselines.append({
                "case_id": case["case_id"], "model_id": builder.discovery.MODEL,
                "seed": 42, "enable_thinking": False, "condition": condition,
                "split": pair["split"], "answer_label": "lure" if gate and condition == "trap"
                else "correct", "effective_generation_policy": copy.deepcopy(policy),
            })
    for i in range(6):
        baselines.append({
            "case_id": "numeric_fixture_" + str(i), "model_id": builder.discovery.MODEL,
            "seed": 42, "enable_thinking": False, "condition": "numeric_control",
            "split": "control", "answer_label": "correct",
            "effective_generation_policy": copy.deepcopy(policy),
        })
    selections = {}
    for kind in sorted(builder.TYPES):
        groups = sorted({r["semantic_group"] for r in inventory
                         if r["primary_type"] == kind and r["behavior_eligible"]})
        members = []
        if groups:
            members = [{
                "feature_id": feature, "positive_group_support": 1,
                "n_discovery_groups": len(groups), "mean_group_contrast": 2.0,
                "decoder_norm": 1.0, "selection_score": 2.0,
            } for feature in (44, 7)]
        selections[kind] = {
            "source_type": kind, "min_group_support": 1, "top_n": 6,
            "require_behavior": True, "discovery_groups": groups,
            "n_discovery_groups": len(groups), "n_discovery_pairs": len(groups),
            "n_eligible_features": len(members), "members": members,
        }
    responses = [{**r, "source_type": "identity", "arm": "identity", "fraction": 0.0}
                 for r in baselines]
    targets = [r for r in baselines if r["split"] != "discovery"]
    for kind, selection in selections.items():
        if selection["members"]:
            for r in targets:
                for dose in (0.5, 1.0):
                    responses.append({**r, "source_type": kind, "arm": "suppress",
                                      "fraction": dose, "answer_label": "other"})
    total = len(responses) - len(baselines)
    values = {
        "config_snapshot.json": {**config, "effective_generation_policy": policy,
                                 "sae_operation": "suppress"},
        "selected_features.json": selections,
        "summary.json": {
            "layer": layer, "n_cases": 66, "n_baselines": 66,
            "n_interventions": len(responses), "identity_mismatches": 0,
            "selection_mode": "discovery", "selections": selections,
            "effective_generation_policy": policy, "sae_operation": "suppress",
            "evaluation_role": "development", "behavior_inventory": inventory,
        },
        "runtime.json": {"model_id": builder.discovery.MODEL, "layer_zero_based": layer,
                         "effective_generation_policy": policy, "sae_operation": "suppress"},
        "baselines.json": baselines, "responses.json": responses,
        "identity_audit.json": {"n": 66, "mismatches": 0, "all_cases_all_seeds": True},
        "original_cohort.json": common,
        "progress.json": {"stage": "complete", "completed": total, "total": total,
                          "n_baselines": 66, "n_responses": len(responses)},
        "provenance_validation.json": {"cohort": {
            "path": "/content/mindscopex_analysis/" + builder.discovery.COHORT_PATH,
            "sha256": builder.discovery.COHORT_SHA256,
            "size_bytes": (root / builder.discovery.COHORT_PATH).stat().st_size,
        }},
        "behavior_inventory.json": inventory,
    }
    if mutate:
        mutate(values)
    for name, value in values.items():
        write_json(artifacts / name, value)
    manifest = {"job_returncode": 0, "files": [
        {"name": name, "size": (artifacts / name).stat().st_size,
         "sha256": builder.sha256((artifacts / name).read_bytes())} for name in values
    ]}
    write_json(artifacts / "artifact_manifest.json", manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in artifacts.glob("*.json"):
            archive.write(path, path.name)
    archive_bytes = (run / "artifacts.zip").read_bytes()
    receipt = {
        "transport": "contents_api" if scope == "full" else "kernel_chunked",
        "scope": scope, "archive_sha256": builder.sha256(archive_bytes),
        "archive_bytes": len(archive_bytes), "baseline_rows": len(baselines),
        "intervention_rows": len(responses), "json_files": {
            p.name: {"sha256": builder.sha256(p.read_bytes()), "size": p.stat().st_size}
            for p in artifacts.glob("*.json")
        },
    }
    write_json(run / "collection_receipt.json", receipt)
    write_json(run / "collection_status.json", {
        "status": "collected", "compute_status": "validated_complete"
    })
    write_json(run / "exec_status.json", {
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"] if scope == "full" else "b" * 64,
    })
    selections = values["selected_features.json"]
    write_json(run / "analysis.json", {
        "run_name": identifier, "job": "sae_type_intervention", "layer": layer,
        "run_dir": "/mnt/d/dev/colab/results/runs/" + run.name,
        "feature_sets": selections,
        "feature_bank_sha256": builder.sha256(json.dumps(selections, sort_keys=True).encode()),
        "counts": {"baselines": 66, "interventions": len(responses)},
        "signals": {"improved_case_arms": 0, "harmed_case_arms": 1000},
    })
    generated = root / (
        "experiments/assets/overnight_generated/" + identifier + "_feature_bank.json"
    )
    write_json(generated, {
        "model_id": builder.discovery.MODEL, "layer": layer,
        "sae_repo_id": builder.discovery.SAE_REPO, "selections": selections,
        "source_run": "/mnt/d/dev/colab/results/runs/" + run.name,
    })
    return run


@pytest.fixture
def workspace(tmp_path):
    for relative in (builder.discovery.COHORT_PATH, builder.COHORT_PATH):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((builder.ROOT / relative).read_bytes())
    files, jobs = builder.discovery.build_inputs(tmp_path)
    builder.discovery.save_new_inputs(tmp_path, files)
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "layer-transfer",
        "sessions": ["layer-transfer-a", "layer-transfer-b", "layer-transfer-c"], "jobs": jobs,
    }
    state = {"deadline": plan["deadline"], "jobs": {}}
    runs = {}
    for layer, entry in zip(builder.LAYERS, jobs, strict=True):
        runs[layer] = publish_source(tmp_path, layer)
        state["jobs"][entry["id"]] = {
            "status": "succeeded", "fingerprint": builder.fingerprint(entry),
            "run_dir": "/mnt/d/dev/colab/results/runs/" + runs[layer].name,
        }
    queue, state_path = tmp_path / builder.QUEUE_PATH, tmp_path / builder.STATE_PATH
    write_json(queue, plan)
    write_json(state_path, state)
    return tmp_path, queue, state_path, plan, state, runs


def test_pure_proposal_freezes_all_banks_empty_types_and_all_three_layers(workspace):
    root, _, _, plan, state, runs = workspace
    files, jobs, skipped = builder.build_inputs(root, plan, state)
    assert len(files) == 6 and len(jobs) == 3 and skipped == []
    assert [tomllib.loads(files[j["config"]])["model"]["layer"] for j in jobs] == [31, 39, 63]
    for layer, entry in zip(builder.LAYERS, jobs, strict=True):
        cfg = tomllib.loads(files[entry["config"]])
        bank = json.loads(files[cfg["sae"]["feature_bank_path"]])
        original = json.loads((runs[layer] / "artifacts/selected_features.json").read_bytes())
        assert bank["selections"] == original
        assert set(bank["selections"]) == builder.TYPES
        assert Counter(bool(s["members"]) for s in original.values()) == {True: 2, False: 2}
        assert bank["selections"]["role"]["members"][0]["feature_id"] == 44
        assert bank["selections"]["role"]["min_group_support"] == 1
        assert bank["all_empty_types_retained"] is True
        assert entry["expected_total_cases"] == 42
        assert entry["expected_pair_cases"] == 24
        assert entry["expected_counterfactual_cases"] == 12
        assert entry["expected_arithmetic_cases"] == 6
        assert entry["depends_on"] == [builder.SOURCE_IDS[layer]]
        assert "when" not in entry  # Negative DEV intervention signals do not suppress transfer.
        assert cfg["generation"] == {
            "do_sample": False, "num_beams": 1, "seeds": [42],
            "system_prompt": builder.SYSTEM, "max_new_tokens": 64,
        }
        assert cfg["sae"]["fractions"] == [0.25, 0.5, 1.0]
        assert cfg["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert cfg["sae"]["random_match_attempts"] == 64
        assert cfg["sae"]["operation"] == "suppress"
        assert "top_n_per_type" not in cfg["sae"] and "min_group_support" not in cfg["sae"]
        assert cfg["probe"]["cohort_path"] == cfg["probe"]["additional_cases_path"] == (
            builder.COHORT_PATH
        )
        assert "case_selection_path" not in cfg["probe"]
        assert cfg["probe"]["evaluation_role"] == builder.ROLE
        assert cfg["probe"]["discovery_requires_behavior"] is False
        assert cfg["provenance"]["source_target_system_prompt_identical"] is True
        assert cfg["provenance"]["evaluation_is_reused_benchmark"] is True
        assert cfg["provenance"]["independent_final_test"] is False
        for key in ("feature_selection_allowed", "feature_reranking_allowed",
                    "fresh_outcomes_read_for_selection", "outcome_based_bank_selection_allowed",
                    "outcome_based_layer_selection_allowed",
                    "outcome_based_dose_selection_allowed"):
            assert cfg["provenance"][key] is False
        assert not (root / entry["config"]).exists()


def test_prepare_and_explicit_apply_are_readonly_by_default_and_append_idempotent(workspace):
    root, queue, state_path, original, _, _ = workspace
    before, state_before = queue.read_bytes(), state_path.read_bytes()
    result = builder.prepare(queue, root=root)
    assert result["applied"] is False and result["resulting_jobs"] == 6
    assert queue.read_bytes() == before and state_path.read_bytes() == state_before
    for entry in result["new_jobs"]:
        cfg = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        assert set(validate_provenance_assets(cfg, root)) == {
            "cohort", "additional_cases", "feature_bank"
        }
        bank = json.loads((root / cfg["sae"]["feature_bank_path"]).read_bytes())
        assert validated_feature_bank(
            bank, layer=cfg["model"]["layer"], model_id=cfg["model"]["id"],
            sae_repo_id=cfg["sae"]["repo_id"], width=81920) == (
            bank["selections"]
        )
    builder.prepare(queue, root=root, apply=True)
    appended = json.loads(queue.read_bytes())
    assert appended["jobs"][:3] == original["jobs"]
    assert {k: appended[k] for k in original if k != "jobs"} == {
        k: original[k] for k in original if k != "jobs"
    }
    builder.prepare(queue, root=root, apply=True)
    assert json.loads(queue.read_bytes()) == appended


@pytest.mark.parametrize("kind", ["pending", "missing_receipt", "missing_bank", "empty"])
def test_unavailable_source_is_explicitly_skipped_never_replaced_or_reranked(workspace, kind):
    root, queue, state_path, _, state, runs = workspace
    source = builder.SOURCE_IDS[31]
    if kind == "pending":
        state["jobs"][source]["status"] = "running"
        write_json(state_path, state)
    elif kind == "missing_receipt":
        (runs[31] / "collection_receipt.json").unlink()
    elif kind == "missing_bank":
        generated = root / (
            "experiments/assets/overnight_generated/" + source + "_feature_bank.json"
        )
        generated.unlink()
    else:
        publish_source(root, 31, all_empty=True)
    before = queue.read_bytes()
    result = builder.prepare(queue, root=root)
    assert len(result["new_jobs"]) == 2 and result["skipped"][0]["source_job_id"] == source
    assert result["skipped"][0]["reason"]
    assert queue.read_bytes() == before
    frozen = root / "experiments/assets/greedy_20261006_verified_layer_l31_feature_bank.json"
    assert not frozen.exists()


@pytest.mark.parametrize("kind", ["runtime", "identity", "count", "baseline_seed", "operation",
                                 "inventory", "progress", "source_provenance", "gate_labels"])
def test_consistently_archived_but_invalid_source_fails_closed(workspace, kind):
    root, queue, _, _, _, _ = workspace

    def corrupt(values):
        if kind == "runtime":
            values["runtime.json"]["layer_zero_based"] = 39
        elif kind == "identity":
            values["identity_audit.json"]["mismatches"] = 1
        elif kind == "count":
            values["summary.json"]["n_interventions"] = 0
        elif kind == "baseline_seed":
            values["baselines.json"][0]["seed"] = 43
        elif kind == "operation":
            values["runtime.json"]["sae_operation"] = "amplify"
        elif kind == "inventory":
            values["behavior_inventory.json"] = []
        elif kind == "progress":
            values["progress.json"]["stage"] = "intervention"
        elif kind == "gate_labels":
            eligible = next(r for r in values["behavior_inventory.json"] if r["behavior_eligible"])
            pair = next(p for p in values["original_cohort.json"]["pairs"]
                        if p["pair_id"] == eligible["pair_id"])
            row = next(r for r in values["baselines.json"]
                       if r["case_id"] == pair["trap"]["case_id"])
            row["answer_label"] = "other"
        else:
            values["provenance_validation.json"]["cohort"]["sha256"] = "b" * 64

    publish_source(root, 31, mutate=corrupt)
    before = queue.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


@pytest.mark.parametrize("kind", ["receipt", "zip", "submitted", "current", "fingerprint", "bank"])
def test_mutated_provenance_bytes_are_rejected(workspace, kind):
    root, queue, state_path, _, state, runs = workspace
    run = runs[31]
    if kind == "receipt":
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["json_files"]["selected_features.json"]["sha256"] = "b" * 64
        write_json(path, receipt)
    elif kind == "zip":
        path = run / "artifacts.zip"
        path.write_bytes(path.read_bytes() + b"tampered")
    elif kind in {"current", "submitted"}:
        path = (run / "config.toml") if kind == "submitted" else (
            root / "experiments/configs" / (builder.SOURCE_IDS[31] + ".toml")
        )
        path.write_bytes(path.read_bytes() + b"# changed\n")
    elif kind == "fingerprint":
        state["jobs"][builder.SOURCE_IDS[31]]["fingerprint"] = "b" * 64
        write_json(state_path, state)
    else:
        path = root / ("experiments/assets/overnight_generated/" + builder.SOURCE_IDS[31]
                       + "_feature_bank.json")
        bank = json.loads(path.read_bytes())
        bank["layer"] = 63
        write_json(path, bank)
    before = queue.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


@pytest.mark.parametrize("kind", ["feature_id", "duplicate", "heldout", "support", "missing_type"])
def test_selection_integrity_keeps_support_metadata_and_never_uses_heldout_groups(workspace, kind):
    root, queue, _, _, _, _ = workspace

    def corrupt(values):
        selection = values["selected_features.json"]["role"]
        if kind == "feature_id":
            selection["members"][0]["feature_id"] = True
        elif kind == "duplicate":
            selection["members"].append(copy.deepcopy(selection["members"][0]))
        elif kind == "heldout":
            selection["discovery_groups"] = ["apples_possessor"]
        elif kind == "support":
            selection["members"][0]["positive_group_support"] = 2
        else:
            values["selected_features.json"].pop("familiar")

    publish_source(root, 31, mutate=corrupt)
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root)


def test_verified_critical_json_collection_uses_its_own_archive_digest(workspace):
    root, _, _, plan, state, _ = workspace
    publish_source(root, 31, scope="critical_json")
    files, jobs, skipped = builder.build_inputs(root, plan, state, layers=[31])
    assert len(jobs) == 1 and skipped == []
    cfg = tomllib.loads(files[jobs[0]["config"]])
    assert cfg["provenance"]["source_collection_scope"] == "critical_json"


def test_changed_frozen_bank_never_overwrites_existing_inputs(workspace):
    root, queue, _, _, _, _ = workspace
    result = builder.prepare(queue, root=root)
    cfg = tomllib.loads((root / result["new_jobs"][0]["config"]).read_text())
    bank = root / cfg["sae"]["feature_bank_path"]
    bank.write_bytes(bank.read_bytes() + b" ")
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="Changed frozen layer transfer input"):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


def test_missing_state_and_concurrent_state_change_do_not_apply(workspace):
    root, queue, state_path, _, state, _ = workspace
    state_path.unlink()
    before = queue.read_bytes()
    result = builder.prepare(queue, root=root, apply=True)
    assert result["applied"] is False and result["new_jobs"] == []
    assert result["skipped"] == [{"reason": "source_state_missing"}]
    assert queue.read_bytes() == before
    write_json(state_path, state)
    original = builder.save_fixed_inputs

    def changed_state(parent, files):
        original(parent, files)
        state_path.write_bytes(state_path.read_bytes() + b" ")

    with mock.patch.object(builder, "save_fixed_inputs", side_effect=changed_state):
        with pytest.raises(ValueError, match="Queue/state changed"):
            builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


def test_operational_subsets_are_bounded_and_canonical_not_new_layer_search(workspace):
    root, _, _, plan, state, _ = workspace
    _, jobs, skipped = builder.build_inputs(root, plan, state, layers=[63, 31])
    assert skipped == []
    assert [j["id"] for j in jobs] == [
        "research_20261006_greedy_discovered_l31_reused_transfer",
        "research_20261006_greedy_discovered_l63_reused_transfer",
    ]
    assert all(j["prespecified_layers"] == [31, 39, 63] for j in jobs)
    for layers in ([], [31, 31], [23], [True]):
        with pytest.raises(ValueError, match="prespecified layers"):
            builder.build_inputs(root, plan, state, layers=layers)
