"""Synthetic offline transport fixtures and full-cohort aggregation checks."""

# Literal question fixtures intentionally preserve exact display text.
# ruff: noqa: E501

from __future__ import annotations

import copy
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/summarize_opus_behavior_20261007.py"
SPEC = importlib.util.spec_from_file_location("opus_behavior_report_tests", PATH)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def asset(families=11):
    cases = []
    for index in range(families):
        kind = report.TYPES[index % 4]
        for condition in report.CONDITIONS:
            cf = condition == "counterfactual"
            cases.append(
                {
                    "case_id": f"family_{index:02}__{condition}",
                    "pair_id": f"family_{index:02}",
                    "template_id": f"template_{index:02}",
                    "semantic_group": f"semantic_{index:02}",
                    "primary_type": kind,
                    "condition": condition,
                    "split": "safety_only" if cf else "discovery",
                    "question": f"Offline fixture {index} for the {condition} condition. What is the requested result?",
                    "correct_answer": "9" if cf else "7",
                    "lure_answer": "7" if cf else "9",
                    "clean_type": "entailed_nonnumeric_restatement",
                }
            )
    return {"dataset_id": "opus_type_expansion_20261007_v2", "cases": cases, "n_cases": len(cases)}


def row(case, mode, label="correct"):
    truncated, invalid = label == "truncated", label == "invalid"
    return {
        **case,
        "prompt": case["question"] + "\nAnswer:",
        "enable_thinking": mode,
        "behavior_label": label,
        "hit_max_tokens": truncated,
        "valid_complete_answer": not (truncated or invalid),
        "scoring_status": "truncated"
        if truncated
        else "invalid_format"
        if invalid
        else "completed",
        "strict_numeric_output": not (truncated or invalid),
        "elapsed_seconds": 2.0 if mode else 0.5,
        "output_tokens": 4096 if truncated else 4,
        "answer": case["correct_answer"] if label == "correct" else "9",
        "raw_text": "<script>alert('not executable')</script> & example",
    }


def runs_for(data, labels=None):
    labels = labels or {}
    return [
        {
            "model": model,
            "revision": "1" * 40,
            "rows": [
                row(case, mode, labels.get((model, case["case_id"], mode), "correct"))
                for case in data["cases"]
                for mode in (False, True)
            ],
            "evidence": {"offline_test_fixture": True},
        }
        for model in report.MODELS
    ]


def test_five_labels_keep_invalid_and_truncated_separate():
    data = asset(2)
    rows = [row(data["cases"][index], False, label) for index, label in enumerate(report.LABELS)]
    actual = report.tally(rows, 6)
    assert all(actual[label] == 1 for label in report.LABELS)
    assert actual["unobserved_inputs"] == 1
    assert actual["accuracy_whole_dataset_pct"] is None
    assert actual["accuracy_observed_subset_pct"] == 20


def test_complete_four_model_denominator_and_no_pooling():
    data = asset()
    result = report.aggregate(data, "frozen_sha", runs_for(data))
    assert result["status"] == "complete_four_model_cohort"
    assert result["expected_actual_generations_all_models"] == 33 * 2 * 4
    assert result["observed_verified_generations"] == 264
    assert len(result["pair_gates"]) == 44
    assert all(model["OFF"]["correct"] == 33 for model in result["models"])
    assert result["native_tensor_audit_recomputed"] is False


def test_pair_crosses_32_row_boundary_wait_then_full_join():
    data = asset()
    labels = {("27B", "family_10__trap", False): "hypothesized_foil"}
    full = runs_for(data, labels)
    chunk1 = {**full[2], "rows": full[2]["rows"][:64]}
    chunk2 = {**full[2], "rows": full[2]["rows"][64:]}
    partial = report.aggregate(data, "sha", [chunk1])
    target = next(
        pair
        for pair in partial["pair_gates"]
        if pair["model"] == "27B" and pair["pair_id"] == "family_10"
    )
    assert target["basic_track"] == "A_designated_foil"
    assert target["complete_six_condition_modes"] is False
    assert target["missing_condition_modes"] == "counterfactual_OFF,counterfactual_ON"
    assert target["conservative_all_controls_correct"] is False
    result = report.aggregate(data, "sha", [chunk2, chunk1])
    joined = next(
        pair
        for pair in result["pair_gates"]
        if pair["model"] == "27B" and pair["pair_id"] == "family_10"
    )
    assert joined["complete_six_condition_modes"] is True
    assert joined["conservative_all_controls_correct"] is True
    assert joined["discovery_conservative_candidate"] is True
    assert result["status"] == "incomplete_four_model_cohort"  # Other models not invented.


def test_other_numeric_loose_gate_but_invalid_not_eligible():
    data = asset(1)
    labels = {
        ("2B", "family_00__trap", False): "other",
        ("9B", "family_00__trap", False): "invalid",
    }
    result = report.aggregate(data, "sha", runs_for(data, labels))
    mapping = {pair["model"]: pair for pair in result["pair_gates"]}
    assert mapping["2B"]["basic_track"] == "B_OTHER_numeric_wrong"
    assert mapping["9B"]["basic_gate_eligible"] is False


def test_cf_damage_retained_separately_from_basic_gate():
    data = asset(1)
    labels = {
        ("27B", "family_00__trap", False): "hypothesized_foil",
        ("27B", "family_00__counterfactual", False): "other",
    }
    result = report.aggregate(data, "sha", runs_for(data, labels))
    target = next(pair for pair in result["pair_gates"] if pair["model"] == "27B")
    assert target["basic_gate_eligible"] is True
    assert target["CF_OFF_correct"] is False
    assert target["conservative_all_controls_correct"] is False


@pytest.mark.parametrize("change", ["duplicate", "revision", "model_prompt"])
def test_overlapping_chunks_changed_revision_or_prompt_rejected(change):
    data, runs = asset(1), runs_for(asset(1))
    if change == "duplicate":
        runs.append(copy.deepcopy(runs[0]))
    elif change == "revision":
        second = copy.deepcopy(runs[0])
        second["revision"] = "2" * 40
        second["rows"] = []
        runs.append(second)
    else:
        runs[1]["rows"][0]["prompt"] += "CHANGED"
    with pytest.raises(ValueError):
        report.aggregate(data, "sha", runs)


def test_other_cohort_or_incomplete_frozen_triplets_rejected():
    data = asset(1)
    data["dataset_id"] = "targeted_type_expansion_20261007_v2"
    with pytest.raises(ValueError, match="Only_separate"):
        report.inventory(data)
    data = asset(1)
    data["cases"].pop()
    data["n_cases"] -= 1
    with pytest.raises(ValueError, match="Complete_frozen"):
        report.inventory(data)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(report.json_bytes(value))


def transport_fixture(tmp_path):
    """Fake archived bytes exercise integrity checks, never actual model success."""
    run = tmp_path / "run"
    extracted = run / "artifacts"
    extracted.mkdir(parents=True)
    files = {
        name: report.json_bytes({"offline_fixture_not_actual_model_output": True})
        for name in report.REQUIRED
        if name != "artifact_manifest.json"
    }
    files["job.log"] = b"DONE offline test fixture only\n"
    files["prefill_states.pt"] = b"NOT_A_TENSOR_NOT_SCIENTIFIC_RESULT"
    manifest = {
        "job_returncode": 0,
        "files": [
            {"name": name, "size": len(raw), "sha256": report.digest(raw)}
            for name, raw in files.items()
        ],
    }
    files["artifact_manifest.json"] = report.json_bytes(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as bundle:
        for name, raw in files.items():
            bundle.writestr(name, raw)
            (extracted / name).write_bytes(raw)
    sha = report.file_sha(run / "artifacts.zip")
    receipt = {
        "scope": "full",
        "archive_sha256": sha,
        "archive_bytes": (run / "artifacts.zip").stat().st_size,
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "json_files": {
            name: {"sha256": report.digest(files[name]), "size": len(files[name])}
            for name in report.REQUIRED
        },
    }
    analysis = {
        "status": "verified_complete_multimodel_behavior",
        "archive_sha256": sha,
        "file_sha256": {name: report.digest(files[name]) for name in report.REQUIRED},
    }
    write_json(run / "collection_receipt.json", receipt)
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete"},
    )
    write_json(
        run / "exec_status.json", {"returncode": 0, "done_marker_seen": True, "archive_sha256": sha}
    )
    write_json(run / "analysis.json", analysis)
    return run


def test_full_transport_rehash_preserves_native_audit_without_tensor_loading(tmp_path):
    run = transport_fixture(tmp_path)
    before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    values, analysis, evidence = report.full_evidence(run)
    assert set(values) == set(report.REQUIRED)
    assert len(evidence["file_sha256"]) == len(report.REQUIRED) + 2
    assert evidence["scientific_tensor_audit"] == "preserved_prior_native_audit_not_recomputed"
    assert {path: path.read_bytes() for path in before} == before
    assert analysis["status"] == "verified_complete_multimodel_behavior"


@pytest.mark.parametrize(
    "change", ["extracted", "receipt_sha", "scientific_member_proof", "partial", "cli_return"]
)
def test_full_transport_fails_closed(change, tmp_path):
    run = transport_fixture(tmp_path)
    if change == "extracted":
        (run / "artifacts/baselines.json").write_text("[]", encoding="utf-8")
    elif change == "receipt_sha":
        value = report.load(run / "collection_receipt.json")
        value["archive_sha256"] = "0" * 64
        write_json(run / "collection_receipt.json", value)
    elif change == "scientific_member_proof":
        value = report.load(run / "analysis.json")
        value["file_sha256"]["baselines.json"] = "0" * 64
        write_json(run / "analysis.json", value)
    elif change == "partial":
        value = report.load(run / "collection_status.json")
        value["compute_status"] = "partial"
        write_json(run / "collection_status.json", value)
    else:
        value = report.load(run / "exec_status.json")
        value["returncode"] = 1
        write_json(run / "exec_status.json", value)
    with pytest.raises(ValueError):
        report.full_evidence(run)


def test_no_runs_report_is_explicitly_incomplete_and_save_exports_only_results(tmp_path):
    root = tmp_path / "repo"
    path = "experiments/assets/opus.json"
    write_json(root / path, asset(1))
    result = report.collect(root, path)
    assert result["status"] == "incomplete_four_model_cohort"
    assert result["observed_verified_generations"] == 0
    assert all(model["OFF"]["accuracy_whole_dataset_pct"] is None for model in result["models"])
    output = root / "results/analysis/opus_type_behavior_20261007"
    marker = output / "state.json"
    write_json(marker, {"unchanged": True})
    before = marker.read_bytes()
    manifest = report.save(result, output)
    assert marker.read_bytes() == before
    assert (output / "report.html").exists()
    assert not list(output.glob("*.md"))
    assert manifest["input_run_files_modified"] is False
    assert all(
        report.file_sha(output / name) == proof["sha256"]
        for name, proof in manifest["files"].items()
    )


def test_absolute_dataset_path_normalizes_to_native_relative_identity(tmp_path, monkeypatch):
    root, run, path, data, sha = verified_fixture(tmp_path)
    queue_path = "experiments/queues/opus_type_behavior_20261007.json"
    state_path = "results/analysis/opus_type_behavior_20261007/state.json"
    name = "targeted_20261007_opus_type_v1_2b_c01"
    write_json(
        root / queue_path,
        {"jobs": [{"id": name, "model_id": "Qwen/Qwen3.5-2B", "dataset_sha256": sha}]},
    )
    write_json(
        root / state_path,
        {"jobs": {name: {"status": "succeeded", "run_dir": run.relative_to(root).as_posix()}}},
    )
    original = report.read_run

    def record_read_run(run_dir, dataset_path, *args, **kwargs):
        assert dataset_path == path
        return original(run_dir, dataset_path, *args, **kwargs)

    monkeypatch.setattr(report, "read_run", record_read_run)
    result = report.collect(root, str(root / path), queue_path, state_path)
    assert result["observed_verified_generations"] == 6
    assert result["source_snapshot"]["dataset_path"] == path


def test_example_html_escapes_model_output_and_includes_limits():
    data = asset(1)
    rendered = report.report_html(report.aggregate(data, "sha", runs_for(data)))
    assert "<script>alert" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "독립 모델 검증" in rendered
    assert "풀이 출력 없음" in rendered


def verified_fixture(tmp_path):
    root = tmp_path / "repo"
    dataset_path = "experiments/assets/opus.json"
    data = asset(1)
    write_json(root / dataset_path, data)
    sha = report.file_sha(root / dataset_path)
    model, revision, name = "Qwen/Qwen3.5-2B", "1" * 40, "targeted_20261007_opus_type_v1_2b_c01"
    model_manifest_path = "experiments/assets/model_manifest.json"
    model_manifest = {"id": model, "revision": revision, "config_sha256": "a" * 64, "shards": []}
    write_json(root / model_manifest_path, {"models": {model: model_manifest}})
    sources = {
        "job_source": "experiments/jobs/targeted_multimodel_behavior_v2.py",
        "builder_source": "scripts/append_targeted_multimodel_behavior_v2_20261007.py",
    }
    for path in sources.values():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# OFFLINE test source only, not a model execution\n", encoding="utf-8")
    config = {
        "run": {"name": name, "job": report.JOB},
        "model": {
            "id": model,
            "revision": revision,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": "Offline fixture system",
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": dataset_path,
            "runtime_suffix": "\nAnswer:",
            "chunk": 1,
            "global_case_count": 3,
            "chunk_case_count": 3,
        },
        "provenance": {
            "cohort_path": dataset_path,
            "cohort_sha256": sha,
            "model_revision": revision,
            "feature_selection_allowed": False,
            "independent_final_test": False,
            "model_manifest_path": model_manifest_path,
            "model_manifest_sha256": report.file_sha(root / model_manifest_path),
            **{field + "_path": path for field, path in sources.items()},
            **{field + "_sha256": report.file_sha(root / path) for field, path in sources.items()},
        },
    }
    cases = [{**case, "prompt": case["question"] + "\nAnswer:"} for case in data["cases"]]
    rows = []
    for case in cases:
        for mode in (False, True):
            own = row(case, mode)
            own.update(
                {
                    "model_id": model,
                    "generation_calls": 1,
                    "generation_reused_noop": False,
                    "legacy_textual_thinking_fallback_used": False,
                    "effective_generation_policy": {
                        "mode": "greedy",
                        "do_sample": False,
                        "num_beams": 1,
                        "seed": 42,
                        "max_new_tokens": 4096 if mode else 64,
                        "enable_thinking": mode,
                        "use_cache": True,
                        "max_retries": 0,
                        "sampling_parameters_applied": False,
                        "head_dtype": "torch.bfloat16",
                    },
                }
            )
            rows.append(own)
    summary = {
        "n_cases": 3,
        "n_baselines": 6,
        "n_responses": 0,
        "all_conditions_complete": True,
        "groups": [
            {
                "enable_thinking": mode,
                "n": 3,
                "labels": {"correct": 3},
                "generation_seconds": 6.0 if mode else 1.5,
            }
            for mode in (False, True)
        ],
    }
    proof = {
        "model_id": model,
        "requested_revision": revision,
        "config_sha256": "a" * 64,
        "verified_snapshot_shards": [],
        "head_dtype": "torch.bfloat16",
        "SAE_loaded": False,
        "quantization_applied": False,
        "model_eval": True,
        "parameters_frozen": True,
        "native_consumed_files_attested": False,
    }
    run = transport_fixture(root / "results/runs")
    for artifact_name, value in {
        "config_snapshot.json": config,
        "cohort.json": data,
        "case_metadata.json": cases,
        "model_manifest.json": model_manifest,
        "model_proof.json": proof,
        "baselines.json": rows,
        "summary.json": summary,
        "responses.json": [],
        "progress.json": {
            "complete": True,
            "failed": False,
            "stage": "complete",
            "completed": 6,
            "total": 6,
        },
    }.items():
        write_json(run / "artifacts" / artifact_name, value)
    (run / "artifacts/job.log").write_bytes(
        b"DONE targeted multimodel behavior: 6 actual generations\n"
    )
    files = {
        path.name: path.read_bytes()
        for path in (run / "artifacts").iterdir()
        if path.name != "artifact_manifest.json"
    }
    manifest = {
        "job_returncode": 0,
        "run_name": name,
        "job": report.JOB,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {"name": key, "size": len(raw), "sha256": report.digest(raw)}
            for key, raw in files.items()
        ],
    }
    write_json(run / "artifacts/artifact_manifest.json", manifest)
    files["artifact_manifest.json"] = (run / "artifacts/artifact_manifest.json").read_bytes()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for key, raw in files.items():
            archive.writestr(key, raw)
    archive_sha = report.file_sha(run / "artifacts.zip")
    receipt = report.load(run / "collection_receipt.json")
    receipt.update(
        {
            "archive_sha256": archive_sha,
            "archive_bytes": (run / "artifacts.zip").stat().st_size,
            "json_files": {
                key: {"sha256": report.digest(files[key]), "size": len(files[key])}
                for key in report.REQUIRED
            },
        }
    )
    write_json(run / "collection_receipt.json", receipt)
    write_json(
        run / "exec_status.json",
        {"returncode": 0, "done_marker_seen": True, "archive_sha256": archive_sha},
    )
    write_json(
        run / "analysis.json",
        {
            "status": "verified_complete_multimodel_behavior",
            "archive_sha256": archive_sha,
            "file_sha256": {key: report.digest(files[key]) for key in report.REQUIRED},
            "run_name": name,
            "model_id": model,
            "model_revision": revision,
            "dataset_sha256": sha,
            "summary": summary,
        },
    )
    raw_config = "".join(
        f"[{section}]\n"
        + "".join(f"{key} = {json.dumps(value)}\n" for key, value in fields.items())
        + "\n"
        for section, fields in config.items()
    ).encode()
    (run / "config.toml").write_bytes(raw_config)
    with zipfile.ZipFile(run / "source.zip", "w") as uploaded:
        uploaded.writestr(f"experiments/configs/{name}.toml", raw_config)
        for path in [dataset_path, model_manifest_path, *sources.values()]:
            uploaded.writestr(path, (root / path).read_bytes())
    return root, run, dataset_path, data, sha


def test_read_run_binds_config_model_revision_asset_and_uploaded_source(tmp_path):
    root, run, path, data, sha = verified_fixture(tmp_path)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    actual = report.read_run(run, path, data, sha, root=root)
    assert actual["model"] == "2B" and actual["revision"] == "1" * 40
    assert len(actual["rows"]) == 6
    assert actual["evidence"]["native_consumed_files_attested"] is False
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize(
    "change", ["dataset_sha", "source_file", "uploaded_source", "sampling", "revision"]
)
def test_read_run_source_protocol_and_revision_fail_closed(tmp_path, change):
    root, run, path, data, sha = verified_fixture(tmp_path)
    if change == "dataset_sha":
        sha = "0" * 64
    elif change == "source_file":
        (root / "experiments/jobs/targeted_multimodel_behavior_v2.py").write_text(
            "CHANGED", encoding="utf-8"
        )
    elif change == "uploaded_source":
        with zipfile.ZipFile(run / "source.zip", "w") as uploaded:
            uploaded.writestr("unrelated.txt", "WRONG")
    else:
        raw = (run / "config.toml").read_text(encoding="utf-8")
        raw = (
            raw.replace("do_sample = false", "do_sample = true")
            if change == "sampling"
            else raw.replace('revision = "' + "1" * 40, 'revision = "' + "2" * 40)
        )
        (run / "config.toml").write_text(raw, encoding="utf-8")
    with pytest.raises((ValueError, KeyError)):
        report.read_run(run, path, data, sha, root=root)
