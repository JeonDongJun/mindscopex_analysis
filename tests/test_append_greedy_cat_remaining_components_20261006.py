from __future__ import annotations

import copy
import json
import tomllib
import zipfile

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_cat_remaining_components_20261006 as builder

IDS = [74064, 80014, 638, 24971, 32872, 67640, 25264, 24433] + list(range(100, 116))


def collect(run, payloads):
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, payload in payloads.items():
        data = builder.json_bytes(payload)
        (artifacts / name).write_bytes(data)
        files[name] = {"size": len(data), "sha256": builder.sha256(data)}
    archive = run / "artifacts.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name in payloads:
            output.write(artifacts / name, name)
    digest = builder.sha256(archive.read_bytes())
    (run / "collection_receipt.json").write_bytes(builder.json_bytes({
        "scope": "full", "archive_sha256": digest, "archive_bytes": archive.stat().st_size,
        "json_files": files, "baseline_rows": len(payloads["baselines.json"]),
        "intervention_rows": len(payloads["responses.json"]),
    }))
    (run / "collection_status.json").write_bytes(builder.json_bytes({
        "status": "collected", "compute_status": "validated_complete",
    }))
    (run / "exec_status.json").write_bytes(builder.json_bytes({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": digest,
    }))


@pytest.fixture
def source(tmp_path):
    root = tmp_path
    run = root / "results/runs/source_decompose"
    config = {
        "run": {"name": "source_decompose", "job": "sae_type_intervention"},
        "model": {"id": "Qwen/Qwen3.5-27B", "layer": 55},
        "sae": {"feature_bank_path": "experiments/assets/source_bank.json",
                "repo_id": builder.SAE_REPO, "fractions": [0.5, 1.0],
                "random_seeds": [19101, 19102, 19103]},
        "generation": {"seeds": [42], "do_sample": False, "num_beams": 1,
                       "system_prompt": "Exact archived development prompt.", "max_new_tokens": 64},
        "probe": {"case_selection_path": "experiments/assets/selection.json",
                  "include_numeric_controls": True, "include_transfer_probes": True},
        "colab": {"gpu": "G4"}, "remote": {"source": "archive"},
    }
    selections = {"cat24": {"source_type": "cat24", "parent_type": "premise",
                             "members": [{"feature_id": fid} for fid in IDS]}}
    for fid in IDS[:8]:
        for kind in ("single", "leave_out"):
            name = f"cat24__{kind}_{fid}"
            members = [fid] if kind == "single" else [other for other in IDS if other != fid]
            selections[name] = {"source_type": name, "parent_type": "premise",
                                "members": [{"feature_id": other} for other in members]}
    bank = {"model_id": config["model"]["id"], "layer": 55,
            "sae_repo_id": builder.SAE_REPO, "selections": selections}
    bank_path = root / config["sae"]["feature_bank_path"]
    bank_path.parent.mkdir(parents=True)
    bank_path.write_bytes(builder.json_bytes(bank))
    case_ids = ["fixture_cat__trap", "fixture_cat__clean"] + [f"control_{i}" for i in range(9)]
    baselines = [{"case_id": case_id, "seed": 42, "enable_thinking": False,
                  "valid_complete_answer": True} for case_id in case_ids]
    rows = [{"case_id": case_id, "source_type": name, "arm": "suppress",
             "fraction": fraction, "seed": 42}
            for case_id in case_ids for name in selections for fraction in (0.5, 1.0)]
    policy = {"do_sample": False, "num_beams": 1,
              "generation_seeds": [42], "model_training": False}
    payloads = {
        "baselines.json": baselines, "responses.json": rows,
        "summary.json": {"n_baselines": 11, "n_interventions": len(rows),
                         "identity_mismatches": 0},
        "group_summary.json": {"per_case": []},
        "config_snapshot.json": {**config, "effective_generation_policy": policy,
                                 "sae_operation": "suppress"},
        "runtime.json": {"model_id": config["model"]["id"], "layer_zero_based": 55,
                         "effective_generation_policy": policy},
        "identity_audit.json": {"n": 11, "mismatches": 0, "all_cases_all_seeds": True},
        "feature_bank_source.json": {"path": config["sae"]["feature_bank_path"], "bank": bank},
        "selected_features.json": selections,
        "original_cohort.json": {"pairs": [], "evaluation_role": "development"},
        "case_selection.json": {"selection": {"case_ids": case_ids},
                                "selected_case_ids": case_ids},
        "prompt_token_ids.json": {case_id: [1, 2] for case_id in case_ids},
    }
    collect(run, payloads)
    (run / "config.toml").write_bytes(builder.render_toml(config))
    path = root / "queue.json"
    queue = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "fixture",
             "sessions": ["fixture-a"], "jobs": [
                 {"id": "source_decompose", "config": "results/runs/source_decompose/config.toml",
                  "timeout_seconds": 3600, "max_attempts": 1, "analysis": []},
             ]}
    path.write_bytes(builder.json_bytes(queue))
    return root, run, config, payloads, path, queue


def test_two_chunks_cover_all_remaining16_once_without_full24_or_first8_redo(source):
    root, run, source_config, _, _, _ = source
    jobs = builder.make_jobs(root, run)
    assert len(jobs) == 2
    all_ids, all_names = [], []
    for index, entry in enumerate(jobs, 1):
        assert entry["id"] == f"research_20261006_greedy_cat_remaining_chunk{index:02d}"
        assert entry["depends_on"] == ["source_decompose"]
        config = tomllib.loads((root / entry["config"]).read_text())
        assert config["generation"] == source_config["generation"]
        assert config["sae"]["fractions"] == [1.0]
        assert config["sae"]["random_seeds"] == source_config["sae"]["random_seeds"]
        assert entry["expected_total_cases"] == 11 and entry["independent_target_cases"] == 1
        assert entry["expected_feature_components"] == 8 and entry["expected_selections"] == 16
        assert entry["minimum_set_claim_allowed"] is False
        assert config["provenance"]["norm_confounded_comparisons"] is True
        assert config["provenance"]["fresh_outcomes_read_for_selection"] is False
        assert config["probe"]["evaluation_role"] == builder.ROLE
        assert config["probe"]["evaluate_discovery"] is True
        assert set(validate_provenance_assets(config, root)) == {
            "cohort", "case_selection", "feature_bank"
        }
        bank = json.loads((root / config["sae"]["feature_bank_path"]).read_bytes())
        assert len(bank["selections"]) == 16 and "cat24" not in bank["selections"]
        all_names += list(bank["selections"])
        for name, selection in bank["selections"].items():
            fid = selection["target_feature_id"]
            assert fid not in IDS[:8]
            member_ids = [member["feature_id"] for member in selection["members"]]
            if selection["refinement_kind"] == "single":
                all_ids.append(fid)
                assert name == f"cat24__single_{fid}" and member_ids == [fid]
            else:
                assert name == f"cat24__leave_out_{fid}"
                assert member_ids == [other for other in IDS if other != fid]
    assert all_ids == IDS[8:] and len(set(all_names)) == 32
    audit = json.loads((root / (builder.ASSET_PREFIX + "_source_audit.json")).read_bytes())
    assert audit["already_tested_feature_ids"] == IDS[:8]
    assert audit["remaining_feature_ids"] == IDS[8:]
    assert audit["new_feature_components"] == 16 and audit["new_main_conditions"] == 32
    assert builder.make_jobs(root, run) == jobs


def test_default_no_queue_write_explicit_apply_appendonly_and_idempotent(source):
    root, run, _, _, path, original = source
    before = path.read_bytes()
    result = builder.prepare(path, root=root, source_run=run)
    assert result["applied"] is False and result["resulting_jobs"] == 3
    assert path.read_bytes() == before
    builder.prepare(path, root=root, source_run=run, apply=True)
    appended = json.loads(path.read_bytes())
    assert appended["jobs"][:1] == original["jobs"]
    assert {key: value for key, value in appended.items() if key != "jobs"} == {
        key: value for key, value in original.items() if key != "jobs"
    }
    builder.prepare(path, root=root, source_run=run, apply=True)
    assert json.loads(path.read_bytes()) == appended


@pytest.mark.parametrize("problem", ["zip", "receipt", "snapshot", "missing_first8",
                                    "missing_matrix", "duplicate_matrix", "counts", "identity"])
def test_unverified_or_incomplete_source_never_appends(source, problem):
    root, run, _, payloads, path, _ = source
    if problem == "zip":
        with (run / "artifacts.zip").open("ab") as handle:
            handle.write(b"changed")
    elif problem == "receipt":
        (run / "collection_receipt.json").unlink()
    else:
        if problem == "snapshot":
            payloads["config_snapshot.json"]["generation"]["system_prompt"] = "changed"
        elif problem == "missing_first8":
            bank = payloads["feature_bank_source.json"]["bank"]
            del bank["selections"][f"cat24__single_{IDS[0]}"]
            (root / "experiments/assets/source_bank.json").write_bytes(builder.json_bytes(bank))
        elif problem == "missing_matrix":
            payloads["responses.json"].pop()
            payloads["summary.json"]["n_interventions"] -= 1
        elif problem == "duplicate_matrix":
            payloads["responses.json"].append(copy.deepcopy(payloads["responses.json"][0]))
            payloads["summary.json"]["n_interventions"] += 1
        elif problem == "counts":
            payloads["summary.json"]["n_baselines"] = 10
        else:
            payloads["identity_audit.json"]["mismatches"] = 1
        collect(run, payloads)
    before = path.read_bytes()
    with pytest.raises((ValueError, FileNotFoundError)):
        builder.prepare(path, root=root, source_run=run, apply=True)
    assert path.read_bytes() == before


def test_changed_source_sha_cannot_overwrite_same_prepared_job_assets(source):
    root, run, _, payloads, _, _ = source
    builder.make_jobs(root, run)
    payloads["summary.json"]["audit_revision"] = "revised"
    collect(run, payloads)
    with pytest.raises(ValueError, match="overwrite"):
        builder.make_jobs(root, run)
