from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_fixed_direction_type_transfer import fixture_inputs, install_run

from experiments.jobs import fixed_direction_type_transfer as transfer
from scripts import append_greedy_fixed_direction_type_transfer_20261006 as builder


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read_json(path):
    return json.loads(path.read_bytes())


def freeze_bundle(run):
    artifacts = run / "artifacts"
    name = read_json(artifacts / "config_snapshot.json")["run"]["name"]
    manifest = {
        "run_name": name,
        "job": transfer.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {
                "name": p.name,
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in sorted(artifacts.iterdir())
            if p.name != "artifact_manifest.json"
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(artifacts.iterdir()):
            archive.write(path, path.name)
    raw = (run / "artifacts.zip").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": digest,
            "archive_bytes": len(raw),
            "baseline_rows": len(read_json(artifacts / "baselines.json")),
            "intervention_rows": len(read_json(artifacts / "responses.json")),
            "json_files": {
                p.name: {
                    "size": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for p in artifacts.glob("*.json")
            },
        },
    )
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete"},
    )
    write_json(
        run / "exec_status.json",
        {"returncode": 0, "failure_codes": [], "done_marker_seen": True, "archive_sha256": digest},
    )


@pytest.fixture(scope="module")
def complete_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixed_direction_full")
    cached_json, cached_pt = {}, {}
    original_save = torch.save
    with pytest.MonkeyPatch.context() as patch:
        path, asset, anchors, model, files = install_run(root, patch)

        def batched_json(path, value):
            cached_json[path] = value

        def batched_pt(value, path):
            cached_pt[path.with_suffix("")] = value
            path.touch()

        patch.setattr(transfer, "atomic_json", batched_json)
        patch.setattr(transfer.torch, "save", batched_pt)
        out = transfer.run(path, root / "results/runs")
    for path, value in cached_json.items():
        write_json(path, value)
    for path, value in cached_pt.items():
        original_save(value, path)
    artifacts = out / "artifacts"
    artifacts.mkdir()
    for path in list(out.iterdir()):
        if path.is_file():
            path.replace(artifacts / path.name)
    (out / "config.toml").write_bytes(files[path_relative(files, "familiar")])
    with zipfile.ZipFile(out / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, content in files.items():
            archive.writestr(relative, content)
        archive.writestr(builder.RAW_PATH, (root / builder.RAW_PATH).read_bytes())
        archive.writestr(builder.JOB_PATH, (builder.ROOT / builder.JOB_PATH).read_bytes())
    summary = read_json(artifacts / "summary.json")
    (artifacts / "job.log").write_text(
        f"DONE fixed direction transfer: {summary['status']}; "
        "588/588 generated/planned conditions\n",
        encoding="utf8",
    )
    freeze_bundle(out)
    return root, out, asset, anchors, files


def path_relative(files, kind):
    return next(p for p in files if p.endswith(transfer.PREFIX + kind + ".toml"))


@pytest.fixture
def audited_fixture(tmp_path, monkeypatch, complete_fixture):
    original_root, original_run, asset, anchors, files = complete_fixture
    root = tmp_path / "repository"
    root.mkdir()
    for relative, raw in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw = (original_root / builder.RAW_PATH).read_bytes()
    path = root / builder.RAW_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    run = root / "results/runs" / original_run.name
    shutil.copytree(original_run, run)
    blob = files[builder.ANCHOR_PATH]
    monkeypatch.setattr(builder, "source_inputs", lambda *_: (copy.deepcopy(asset), blob, raw))
    return root, run


def audit(root, run):
    return builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


def test_complete_full_matrix_independently_audited(audited_fixture):
    root, run = audited_fixture
    proof = audit(root, run)
    assert proof["scientific_protocol_gate"] is True
    assert proof["completed_free_generation_attempts"] == 588
    assert proof["n_cases"] == 16 and proof["shared_numeric_controls"] == 2
    assert proof["n_baselines"] == 36 and proof["n_interventions"] == 552
    assert proof["other"] > 0 and proof["complete_valid_output_gate"] is True
    assert not (run / "analysis.json").exists()


def test_analysis_separates_strata_and_invalid_denominators(audited_fixture):
    root, run = audited_fixture
    builder.analyze_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
    result = read_json(run / "analysis.json")
    groups = result["fixed_direction_transfer_stratified_groups"]
    assert any(g["primary_type"] == "shared_numeric_control" for g in groups)
    assert any(
        g["split"] == "safety_only" and g["primary_type"] != "shared_numeric_control"
        for g in groups
    )
    assert any(g["split"] == "internal_heldout_development" for g in groups)
    assert all(
        g["n_planned_case_conditions"] == g["n_actual_generated_case_conditions"] for g in groups
    )
    assert len(result["fixed_direction_transfer_groups"]) == 34
    assert result["counts"]["invalid_or_truncated"] == result["counts"]["invalid_numeric"]


def test_analysis_keeps_all_unavailable_stratum_in_planned_denominator(
    audited_fixture, monkeypatch
):
    root, run = audited_fixture
    proof = audit(root, run)
    monkeypatch.setattr(builder, "audit_run", lambda *_a, **_k: proof)
    rows_path = run / "artifacts/response_ledger.json"
    rows = read_json(rows_path)
    candidates = [
        r
        for r in rows
        if r["random_seed"] == 101
        and r["phase"] == "bf16_initial"
        and r["fraction"] == 1.0
        and r["primary_type"] == "shared_numeric_control"
    ]
    keys = {transfer.condition_key(r) for r in candidates}
    write_json(rows_path, [r for r in rows if transfer.condition_key(r) not in keys])
    attempt_path = run / "artifacts/attempt_ledger.json"
    attempts = read_json(attempt_path)
    for attempt in attempts:
        if transfer.condition_key(attempt) in keys:
            attempt["status"] = "unavailable"
    write_json(attempt_path, attempts)
    builder.analyze_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
    groups = read_json(run / "analysis.json")["fixed_direction_transfer_stratified_groups"]
    exact = next(
        g
        for g in groups
        if g["arm"] == transfer.random_arm(1.0, 101)
        and g["phase"] == "bf16_initial"
        and g["primary_type"] == "shared_numeric_control"
    )
    assert exact["n_planned_case_conditions"] == 2
    assert exact["n_actual_generated_case_conditions"] == 0
    assert exact["unavailable_random_conditions"] == 2


@pytest.mark.parametrize(
    "filename,key,value",
    [
        ("summary.json", "scientific_protocol_gate", 1),
        ("summary.json", "completed_free_generation_attempts", 587),
        ("summary.json", "technical_completed", 1),
        ("runtime.json", "source_weight_identity_passed", 1),
        ("runtime.json", "model_training", True),
        ("runtime.json", "model_id", "Qwen/Qwen3.5-9B"),
        ("runtime.json", "no_SAE_loaded", False),
        ("progress.json", "completed", True),
        ("progress.json", "actual_generated", 587),
        ("progress.json", "total", 587),
        ("progress.json", "stage", "running"),
    ],
)
def test_resigned_typed_completion_identity_mutations_rejected(
    audited_fixture, filename, key, value
):
    root, run = audited_fixture
    path = run / "artifacts" / filename
    changed = read_json(path)
    changed[key] = value
    write_json(path, changed)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        audit(root, run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("fraction", 1.05),
        ("seed", 42.0),
        ("enable_thinking", True),
        ("known_development", 1),
        ("reasoning_tokens", False),
        ("output_tokens", 3),
        ("evaluation_label", "foreign"),
        ("physical_state_bit_exact", 1),
        ("source_transfer_delta_sha256", "0" * 64),
        ("observed_actual_delta_sha256", "0" * 64),
        ("head_dtype", "torch.float64"),
        ("prefill_capture_count", True),
        ("primary_type", "relation"),
    ],
)
def test_response_semantic_tamper_even_resigned_rejected(audited_fixture, field, value):
    root, run = audited_fixture
    path = run / "artifacts/response_ledger.json"
    rows = read_json(path)
    rows[0][field] = value
    write_json(path, rows)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        audit(root, run)


@pytest.mark.parametrize("kind", ["duplicate", "missing", "foreign", "unavailable_nonrandom"])
def test_planned_conditions_cannot_be_filtered_or_duplicated(audited_fixture, kind):
    root, run = audited_fixture
    if kind == "unavailable_nonrandom":
        path = run / "artifacts/attempt_ledger.json"
        rows = read_json(path)
        rows[0]["status"] = "unavailable"
    else:
        path = run / "artifacts/response_ledger.json"
        rows = read_json(path)
        if kind == "duplicate":
            rows.append(copy.deepcopy(rows[0]))
        elif kind == "missing":
            rows.pop()
        else:
            rows[0]["case_id"] = "foreign"
    write_json(path, rows)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        audit(root, run)


@pytest.mark.parametrize(
    "kind", ["post_direction", "pre_state", "post_dtype", "norm_scale", "random_available"]
)
def test_physical_tensors_and_random_match_are_replayed(audited_fixture, kind):
    root, run = audited_fixture
    if kind.startswith("norm") or kind == "random_available":
        path = run / "artifacts/norm_matches.json"
        values = read_json(path)
        key = next(iter(values))
        values[key]["scale" if kind == "norm_scale" else "available"] = (
            0.0 if kind == "norm_scale" else False
        )
        write_json(path, values)
    else:
        name = "captured_states.pt" if kind == "pre_state" else "applied_states.pt"
        path = run / "artifacts" / name
        values = torch.load(path, weights_only=True)
        key = next(k for k in values if "fixed_alpha" in k)
        if kind == "post_dtype":
            values[key] = values[key].float()
        elif kind == "pre_state":
            values[key][0] = 1
        else:
            values[key] = torch.roll(values[key], 1)
        torch.save(values, path)
    freeze_bundle(run)
    with pytest.raises((ValueError, TypeError)):
        audit(root, run)


@pytest.mark.parametrize(
    "kind",
    ["receipt", "crc", "source_config", "source_job", "manifest_return", "remote_job_failed"],
)
def test_transport_and_code_identity_fail_closed(audited_fixture, kind):
    root, run = audited_fixture
    if kind == "receipt":
        path = run / "collection_receipt.json"
        value = read_json(path)
        value["archive_sha256"] = "0" * 64
        write_json(path, value)
    elif kind == "crc":
        raw = (run / "artifacts.zip").read_bytes()
        (run / "artifacts.zip").write_bytes(raw[:-10])
    elif kind.startswith("source"):
        with zipfile.ZipFile(run / "source.zip") as source:
            members = {name: source.read(name) for name in source.namelist()}
        target = (
            builder.JOB_PATH
            if kind == "source_job"
            else next(p for p in members if p.endswith("familiar.toml"))
        )
        members[target] += b"\n# edited\n"
        with zipfile.ZipFile(run / "source.zip", "w") as source:
            for name, raw in members.items():
                source.writestr(name, raw)
    elif kind == "manifest_return":
        manifest = read_json(run / "artifacts/artifact_manifest.json")
        manifest["job_returncode"] = True
        write_json(run / "artifacts/artifact_manifest.json", manifest)
    else:
        (run / "artifacts/job.log").write_text("JOB_FAILED\n", encoding="utf8")
        freeze_bundle(run)
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        audit(root, run)


def test_pure_source_only_builder_defaults_no_writes_four_jobs(tmp_path, monkeypatch):
    asset, anchors, _model, blob, raw = fixture_inputs()
    monkeypatch.setattr(builder, "source_inputs", lambda *_: (asset, blob, raw))
    files, jobs = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    assert len(files) == 6 and len(jobs) == 4 and not list(tmp_path.iterdir())
    assert sum(j["maximum_free_generation_attempts"] for j in jobs) == 2784
    assert sum(j["expected_cases"] for j in jobs) == 76
    for j in jobs:
        config = tomllib.loads(files[j["config"]].decode())
        assert config["transfer"]["automatic_amplitude_selection"] is False
        assert config["transfer"]["SAE_reencoding"] is False
        assert config["generation"]["do_sample"] is False
        assert j["depends_on"] == [builder.SOURCE_ID] and j["max_attempts"] == 1
        transfer.validate_inputs(config, asset, anchors, json.loads(raw))


def test_prepare_readonly_and_idempotent_immutable_apply(tmp_path, monkeypatch):
    asset, _anchors, _model, blob, raw = fixture_inputs()
    monkeypatch.setattr(builder, "source_inputs", lambda *_: (asset, blob, raw))
    queue = tmp_path / "queue.json"
    state = tmp_path / "state.json"
    write_json(queue, {"deadline": "2030-01-01T00:00:00+00:00", "jobs": []})
    write_json(
        state,
        {
            "deadline": "2030-01-01T00:00:00+00:00",
            "jobs": {
                builder.SOURCE_ID: {
                    "status": "succeeded",
                    "fingerprint": "frozen",
                    "config": "source.toml",
                    "run_dir": "source",
                }
            },
        },
    )
    before = queue.read_bytes()
    result = builder.prepare(queue, root=tmp_path, state_path=state)
    assert result["applied"] is False and queue.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["queue.json", "state.json"]
    monkeypatch.setattr(builder, "validate_plan", lambda *_: None)
    monkeypatch.setattr(builder, "validate_provenance_assets", lambda *_: None)
    result = builder.prepare(queue, root=tmp_path, state_path=state, apply=True)
    assert result["resulting_jobs"] == 4
    assert (
        builder.prepare(queue, root=tmp_path, state_path=state, apply=True)["resulting_jobs"] == 4
    )
    (tmp_path / builder.ASSET_PATH).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        builder.prepare(queue, root=tmp_path, state_path=state, apply=True)


def test_source_outcome_selection_flags_and_raw_cohort_unchanged(tmp_path, monkeypatch):
    asset, _anchors, _model, blob, raw = fixture_inputs()
    original = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(builder, "source_inputs", lambda *_: (asset, blob, raw))
    builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    assert original == transfer.ASSET_SHA and hashlib.sha256(raw).hexdigest() == original
    assert "Designated numeric foils" in transfer.LIMIT
    assert "none is selected as optimal" in transfer.LIMIT
