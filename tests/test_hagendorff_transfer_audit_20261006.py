"""Semantic audit tests use local fixtures; transport crypto is separately tested."""

from __future__ import annotations

import copy
import json
import shutil
import tomllib
import zipfile

import pytest

from scripts import append_greedy_hagendorff_transfer_20261006 as builder


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(builder.json_bytes(value))


def policy():
    return {"mode": "greedy", "do_sample": False, "num_beams": 1,
            "generation_seeds": [42], "model_training": False,
            "sampling_parameters_applied": False}


@pytest.fixture
def target(tmp_path, monkeypatch):
    root = tmp_path
    dataset = root / builder.DATASET_PATH
    dataset.parent.mkdir(parents=True)
    shutil.copyfile(builder.ROOT / builder.DATASET_PATH, dataset)
    original = {"schema_version": 1, "model_id": builder.MODEL, "layer": 55,
                "sae_repo_id": builder.SAE_REPO,
                "selections": {"cat24": {"source_type": "cat24", "members": [
                    {"feature_id": index} for index in range(24)]}}}
    write_json(root / builder.BANK55, original)
    monkeypatch.setattr(builder, "BANK55_SHA", builder.sha256((root / builder.BANK55).read_bytes()))
    source_run = root / "results/runs/source_fixture"
    source_run.mkdir(parents=True)
    source_config = {
        "run": {"name": builder.SOURCE55, "job": "sae_type_intervention"},
        "model": {"id": builder.MODEL, "layer": 55},
        "sae": {"repo_id": builder.SAE_REPO, "feature_bank_path": builder.BANK55,
                "operation": "suppress"},
        "generation": {"system_prompt": builder.SYSTEM, "do_sample": False,
                       "num_beams": 1, "seeds": [42]},
    }
    (source_run / "config.toml").write_text(builder.render_toml(source_config), encoding="utf-8")
    origin = {"source_job_id": builder.SOURCE55,
              "source_run_directory": "results/runs/source_fixture",
              "source_archive_sha256": "a" * 64, "source_bank_sha256": builder.BANK55_SHA,
              "source_config_sha256": builder.sha256((source_run / "config.toml").read_bytes())}
    bank = {key: original[key] for key in ("model_id", "layer", "sae_repo_id")}
    bank.update(schema_version=1, evaluation_role=builder.ROLE, selections=original["selections"],
                source_provenance=origin, selection_note=builder.LIMITATION)
    monkeypatch.setattr(builder, "banks", lambda *args: [(55, "cat24", bank, origin)])
    files, jobs = builder.build_inputs(root, {}, {})
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    run = root / "results/runs/target_fixture"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[jobs[0]["config"]])
    asset = json.loads(files[config["probe"]["cohort_path"]])

    source_base = {"case_id": "source_case", "model_id": builder.MODEL, "seed": 42,
                   "raw_text": "0", "enable_thinking": False, "sae_operation": "suppress"}
    source_edit = {**source_base, "arm": "self", "source_type": "identity", "fraction": 0.0,
                   "baseline_raw_text": "0", "layer": 55}
    source_payload = {
        "config_snapshot.json": {**copy.deepcopy(source_config),
                                 "effective_generation_policy": policy(),
                                 "sae_operation": "suppress"},
        "runtime.json": {"model_id": builder.MODEL, "layer_zero_based": 55, "token_site": "last",
                         "generation_seeds": [42], "sae_operation": "suppress",
                         "effective_generation_policy": policy()},
        "summary.json": {"sae_operation": "suppress", "layer": 55, "n_baselines": 1,
                         "n_interventions": 1, "n_generated_interventions": 1, "n_noop_reused": 0,
                         "identity_mismatches": 0, "effective_generation_policy": policy()},
        "identity_audit.json": {"n": 1, "mismatches": 0, "all_cases_all_seeds": True},
        "baselines.json": [source_base], "responses.json": [source_edit],
        "selected_features.json": original["selections"],
        "feature_bank_source.json": {"bank": original}, "original_cohort.json": {},
        "artifact_manifest.json": {"run_name": builder.SOURCE55, "job": "sae_type_intervention",
                                   "job_returncode": 0},
        "progress.json": {"stage": "complete", "completed": 1, "total": 1,
                          "n_baselines": 1, "n_responses": 1},
    }
    bases, rows, audits, sparse, tokens = [], [], [], {}, {}
    for case in asset["cases"]:
        case_id = case["case_id"]
        base = {**case, "model_id": builder.MODEL, "seed": 42, "enable_thinking": False,
                "mode": "non_thinking", "sae_operation": "suppress",
                "effective_generation_policy": policy(), "family": case["primary_type"],
                "target_type": case["primary_type"], "split": "control",
                "evaluation_role": builder.ROLE, "raw_text": case["correct_answer"],
                "answer_label": "correct", "reasoning_tokens": 0, "output_tokens": 1,
                "generation_attempts": 1, "input_tokens": 1}
        bases.append(base)
        sparse[case_id], tokens[case_id] = {"0": 1.0, "100": 1.0}, [1]
        edit = {**base, "layer": 55, "baseline_label": "correct",
                "baseline_raw_text": base["raw_text"], "prefill_patch_count": 1,
                "generation_reused_noop": False, "control_metadata": {}}
        rows.append({**edit, "arm": "self", "source_type": "identity", "fraction": 0.0,
                     "edit_l2": 0.0, "active_feature_count": 0, "active_features": []})
        rows.append({**edit, "arm": "suppress", "source_type": "cat24", "fraction": 1.0,
                     "edit_l2": 1.0, "active_feature_count": 1,
                     "active_features": [{"feature_id": 0, "activation": 1.0, "removed": 1.0}]})
        for seed in (19101, 19102, 19103):
            rows.append({**edit, "arm": f"random_direction_{seed}", "source_type": "cat24",
                         "fraction": 1.0, "edit_l2": 1.0,
                         "active_feature_count": 0, "active_features": []})
            audits.append({"case_id": case_id, "source_type": "cat24", "fraction": 1.0,
                           "seed": seed, "sae_operation": "suppress", "matched": False,
                           "reason": "bounded_other_active_set_cannot_match_norm"})
    payload = {
        "config_snapshot.json": {**copy.deepcopy(config), "effective_generation_policy": policy(),
                                 "sae_operation": "suppress"},
        "runtime.json": {"model_id": builder.MODEL, "layer_zero_based": 55, "token_site": "last",
                         "generation_seeds": [42], "effective_generation_policy": policy(),
                         "sae_operation": "suppress"},
        "summary.json": {"layer": 55, "sae_operation": "suppress", "n_cases": 50,
                         "n_baselines": 50, "n_interventions": len(rows),
                         "n_generated_interventions": len(rows), "n_noop_reused": 0,
                         "identity_mismatches": 0, "effective_generation_policy": policy(),
                         "selection_mode": "frozen_confirmation", "selections": bank["selections"]},
        "identity_audit.json": {"n": 50, "mismatches": 0, "all_cases_all_seeds": True},
        "baselines.json": bases, "responses.json": rows,
        "selected_features.json": bank["selections"],
        "feature_bank_source.json": {"path": config["sae"]["feature_bank_path"], "bank": bank},
        "original_cohort.json": asset, "sparse_activations.json": sparse,
        "prompt_token_ids.json": tokens, "random_active_audit.json": audits,
        "progress.json": {"stage": "complete", "completed": 50, "total": 50,
                          "n_baselines": 50, "n_responses": len(rows)},
        "artifact_manifest.json": {"run_name": config["run"]["name"],
                                   "job": "sae_type_intervention", "job_returncode": 0},
    }
    def verified(path, required):
        data = source_payload if path == source_run else payload
        return data, {}, {"archive_sha256": "a" * 64, "baseline_rows": len(data["baselines.json"]),
                          "intervention_rows": len(data["responses.json"])}
    monkeypatch.setattr(builder, "verified_payloads", verified)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative in (builder.DATASET_PATH, config["probe"]["cohort_path"],
                         config["sae"]["feature_bank_path"]):
            archive.write(root / relative, relative)
    return root, run, config, payload, source_payload


def test_complete_original50_has_self0_and_main1_not_clean(target):
    root, run, _, _, _ = target
    result = builder.audit_run(run, root=root)
    assert result["status"] == "passed"
    assert result["main_case_arms"] == result["identity_case_arms"] == 50
    assert result["random_direction_case_arms"] == 150
    assert result["random_active_unavailable"] == 150
    assert result["original_total_cases"] == 150
    assert result["original_semantic_families"] == 3
    assert result["new_generations"] == 250


@pytest.mark.parametrize("mutation", [
    "model", "layer", "operation", "policy", "counts", "progress", "remote_failure",
    "selected_ids", "archived_bank", "response_model", "response_prompt", "response_label",
    "response_seed", "response_layer", "duplicate", "missing_direction", "self_wrong_dose",
    "identity_output", "own_activation", "missing_active", "source_amplitude", "bad_sparse",
    "bad_noop", "source_identity", "source_progress", "source_remote_failure",
    "wrong_random_receipt", "input_token_count", "reasoning_tokens", "too_many_tokens",
])
def test_corrupt_semantic_evidence_never_reaches_scoring(target, mutation):
    root, run, _, data, source = target
    edited = data["responses.json"][1]
    if mutation in {"model", "layer", "operation", "policy"}:
        field = {"model": "model_id", "layer": "layer_zero_based", "operation": "sae_operation"}
        if mutation == "policy":
            data["runtime.json"]["effective_generation_policy"]["do_sample"] = True
        else:
            data["runtime.json"][field[mutation]] = "wrong"
    elif mutation == "counts":
        data["summary.json"]["n_interventions"] = 249
    elif mutation == "progress":
        data["progress.json"]["stage"] = "identity"
    elif mutation == "remote_failure":
        data["artifact_manifest.json"]["job_returncode"] = 1
    elif mutation in {"selected_ids", "archived_bank"}:
        container = (data["selected_features.json"] if mutation == "selected_ids"
                     else data["feature_bank_source.json"]["bank"]["selections"])
        container["cat24"]["members"] = [{"feature_id": 70000}]
    elif mutation.startswith("response_"):
        field = mutation.removeprefix("response_")
        field = {"model": "model_id", "label": "correct_answer"}.get(field, field)
        edited[field] = "wrong"
    elif mutation == "duplicate":
        data["responses.json"][2] = copy.deepcopy(edited)
    elif mutation == "missing_direction":
        data["responses.json"][2]["arm"] = "random_direction_999"
    elif mutation == "self_wrong_dose":
        data["responses.json"][0]["fraction"] = 1.0
    elif mutation == "identity_output":
        data["responses.json"][0]["raw_text"] = "999"
    elif mutation == "own_activation":
        edited["active_features"][0]["activation"] = 2.0
    elif mutation == "missing_active":
        edited["active_features"] = []
        edited["active_feature_count"] = 0
    elif mutation == "source_amplitude":
        edited["active_features"][0]["removed"] = 0.5
    elif mutation == "bad_sparse":
        data["sparse_activations.json"][edited["case_id"]]["0"] = False
    elif mutation == "bad_noop":
        edited["generation_reused_noop"] = True
    elif mutation == "source_identity":
        source["responses.json"][0]["raw_text"] = "999"
    elif mutation == "source_progress":
        source["progress.json"]["stage"] = "intervention"
    elif mutation == "source_remote_failure":
        source["artifact_manifest.json"]["job_returncode"] = 1
    elif mutation == "wrong_random_receipt":
        data["random_active_audit.json"][0]["matched"] = True
    else:
        edited[{"input_token_count": "input_tokens", "reasoning_tokens": "reasoning_tokens",
                "too_many_tokens": "output_tokens"}[mutation]] = 65
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_root_config_plus_snapshot_and_runtime_model_edit_is_still_rejected(target):
    root, run, config, data, _ = target
    config["model"]["id"] = "Qwen/Qwen3.5-9B"
    (run / "config.toml").write_text(builder.render_toml(config), encoding="utf-8")
    data["config_snapshot.json"]["model"]["id"] = "Qwen/Qwen3.5-9B"
    data["runtime.json"]["model_id"] = "Qwen/Qwen3.5-9B"
    with pytest.raises(ValueError, match="fixed recipe"):
        builder.audit_run(run, root=root)


def test_source_archive_corpus_drift_is_rejected_even_with_matching_current_metadata(target):
    root, run, config, _, _ = target
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(builder.DATASET_PATH, b"wrong corpus")
        for relative in (config["probe"]["cohort_path"], config["sae"]["feature_bank_path"]):
            archive.write(root / relative, relative)
    with pytest.raises(ValueError, match="Uploaded source"):
        builder.audit_run(run, root=root)


def add_matched_active(data):
    """One actual own-coefficient control and its matching attempt receipt."""
    main = data["responses.json"][1]
    features = [{"feature_id": 100, "activation": 1.0, "removed": 1.0}]
    metadata = {"sae_operation": "suppress", "matched": True, "edit_l2": 1.0,
                "active_features": features}
    data["random_active_audit.json"][0] = {
        "case_id": main["case_id"], "source_type": "cat24", "fraction": 1.0,
        "seed": 19101, **metadata,
    }
    row = {**copy.deepcopy(main), "arm": "random_active_19101", "active_features": features,
           "control_metadata": copy.deepcopy(metadata)}
    data["responses.json"].append(row)
    data["summary.json"]["n_interventions"] += 1
    data["summary.json"]["n_generated_interventions"] += 1
    data["progress.json"]["n_responses"] += 1
    return row


def test_actual_count_norm_matched_random_control_is_retained(target):
    root, run, _, data, _ = target
    add_matched_active(data)
    result = builder.audit_run(run, root=root)
    assert result["random_active_matched"] == 1
    assert result["random_active_unavailable"] == 149
    assert result["new_generations"] == 251


@pytest.mark.parametrize("mutation", ["norm", "count", "main_id", "receipt_metadata"])
def test_false_matched_control_is_rejected(target, mutation):
    root, run, _, data, _ = target
    row = add_matched_active(data)
    if mutation == "norm":
        row["edit_l2"] = 1.04
        row["control_metadata"]["edit_l2"] = 1.04
        data["random_active_audit.json"][0]["edit_l2"] = 1.04
    elif mutation == "count":
        row["active_features"].append({"feature_id": 101, "activation": 1.0, "removed": 1.0})
        row["active_feature_count"] = 2
        data["sparse_activations.json"][row["case_id"]]["101"] = 1.0
        row["control_metadata"]["active_features"] = copy.deepcopy(row["active_features"])
    elif mutation == "main_id":
        row["active_features"][0]["feature_id"] = 0
        row["control_metadata"]["active_features"] = copy.deepcopy(row["active_features"])
    else:
        row["control_metadata"]["reason"] = "unrecorded_receipt_change"
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)
