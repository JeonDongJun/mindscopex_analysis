from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tomllib
import zipfile

import pytest
from test_sae_strength_precision_curve import fixture_inputs, install_run

from experiments.jobs import sae_strength_precision_curve as curve
from scripts import append_greedy_strength_precision_curve_20261006 as builder


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read_json(path):
    return json.loads(path.read_bytes())


def freeze_bundle(run):
    artifacts = run / "artifacts"
    manifest = {
        "run_name": curve.NAME,
        "job": "sae_strength_precision_curve",
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + curve.NAME,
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
    root = tmp_path_factory.mktemp("strength_precision_source")
    _config, asset, _anchors, model, raw = fixture_inputs()
    asset["source_provenance"] = {"source_archive_sha256": builder.SOURCE_ARCHIVE_SHA256}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), raw))
        files, jobs = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
        for relative, content in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        config = tomllib.loads(files[builder.CONFIG_PATH].decode())
        path, _, _, _ = install_run(
            root, patch, config=config, asset=asset, model=model, raw_anchor=raw
        )
        for relative, content in files.items():
            (root / relative).write_bytes(content)
        output = curve.run(path, root / "results/runs")
    artifacts = root / "results/runs" / curve.NAME / "artifacts"
    artifacts.mkdir()
    for source in output.iterdir():
        if source.is_file():
            source.replace(artifacts / source.name)
    run = artifacts.parent
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, content in files.items():
            archive.writestr(relative, content)
    summary = read_json(artifacts / "summary.json")
    (artifacts / "job.log").write_text(
        f"DONE strength precision curve: {summary['status']}; 100/100 attempts\n", encoding="utf8"
    )
    freeze_bundle(run)
    return root, run, asset, raw, files, jobs


@pytest.fixture
def audit_fixture(tmp_path, monkeypatch, complete_fixture):
    base_root, base_run, asset, raw, files, jobs = complete_fixture
    shutil.copytree(base_root, tmp_path, dirs_exist_ok=True)
    run = tmp_path / base_run.relative_to(base_root)
    monkeypatch.setattr(builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), raw))
    return tmp_path, run, copy.deepcopy(asset), raw, files, jobs


def test_source_only_pure3files1job_exact100(monkeypatch, tmp_path):
    _, asset, _, _, raw = fixture_inputs()
    asset["source_provenance"] = {"source_archive_sha256": builder.SOURCE_ARCHIVE_SHA256}
    monkeypatch.setattr(builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), raw))
    first, jobs = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    second, again = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    assert first == second and jobs == again and len(first) == 3 and len(jobs) == 1
    assert first[builder.ANCHOR_PATH] == raw
    assert not list(tmp_path.iterdir())
    config = tomllib.loads(first[builder.CONFIG_PATH].decode())
    assert config["strength_precision"]["amplitudes"] == list(curve.AMPLITUDES)
    assert jobs[0]["depends_on"] == [builder.SOURCE_ID]
    assert jobs[0]["expected_free_generation_attempts"] == 100
    assert jobs[0]["expected_baselines"] == 12 and jobs[0]["expected_interventions"] == 88
    assert jobs[0]["min_remaining_seconds"] == 600 and jobs[0]["timeout_seconds"] == 1800
    assert jobs[0]["max_attempts"] == 1 and jobs[0]["independent_generalization"] is False


def test_semantically_equal_old_key_order_preserves_registered_bytes(tmp_path, monkeypatch):
    _, asset, _, _, raw = fixture_inputs()
    asset["source_provenance"] = {"source_archive_sha256": builder.SOURCE_ARCHIVE_SHA256}
    monkeypatch.setattr(builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), raw))
    path = tmp_path / builder.ASSET_PATH
    path.parent.mkdir(parents=True)
    old = json.dumps(dict(reversed(list(asset.items()))), indent=4).encode()
    path.write_bytes(old)
    files, _ = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    assert files[builder.ASSET_PATH] == old and path.read_bytes() == old
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    assert config["provenance"]["cohort_sha256"] == hashlib.sha256(old).hexdigest()
    changed = read_json(path)
    changed["independent_generalization"] = True
    write_json(path, changed)
    with pytest.raises(ValueError, match="changed semantically"):
        builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})


def test_default_prepare_writes0_apply_append_idempotent(audit_fixture):
    root, _, _, _, _, _ = audit_fixture
    queue, state = root / "queue.json", root / "state.json"
    write_json(
        queue,
        {
            "deadline": "2026-10-06T23:00:00+09:00",
            "jobs": [],
            "sessions": ["test-a"],
            "session_prefix": "test",
        },
    )
    write_json(state, {"deadline": "2026-10-06T23:00:00+09:00", "jobs": {}})
    before = queue.read_bytes()
    result = builder.prepare(queue, root=root, state_path=state)
    assert result["applied"] is False and queue.read_bytes() == before


def test_full100_independent_audit_and_readonly(audit_fixture):
    root, run, _, _, _, _ = audit_fixture
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
    assert proof["strength_precision_gate"] is True
    assert proof["completed_free_generation_attempts"] == 100
    after = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after and not (run / "analysis.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("fraction", 0.8),
        ("fraction", True),
        ("seed", 42.0),
        ("known_development", False),
        ("model_id", "Qwen/Qwen3.5-9B"),
        ("reasoning_tokens", False),
        ("output_tokens", -1),
        ("elapsed_seconds", float("nan")),
        ("source_h0_bit_exact", False),
        ("applied_state_bit_exact", False),
        ("actual_delta_sha256", "0" * 64),
        ("replacement_sha256", "0" * 64),
        ("evaluation_label", "other"),
        ("prefill_capture_count", True),
        ("observed_edit_l2", 99.0),
        ("requested_delta_l2", 9.0),
    ],
)
def test_resigned_row_semantic_tamper_rejected(audit_fixture, field, value):
    root, run, _, _, _, _ = audit_fixture
    path = run / "artifacts/response_ledger.json"
    rows = read_json(path)
    rows[0][field] = value
    write_json(path, rows)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


@pytest.mark.parametrize(
    "field,value",
    [
        ("lure_minus_correct_first_logit", 7.0),
        ("capture_count", True),
        ("global_argmax_tie_count", 0),
        ("global_argmax_token_id", True),
        ("global_max_logit", -99.0),
        ("target_first_tokens_tied", True),
        ("correct_first_token_id", 7),
        ("head_logits_dtype", "torch.float32"),
    ],
)
def test_resigned_first_head_ledger_tamper_rejected(audit_fixture, field, value):
    root, run, _, _, _, _ = audit_fixture
    path = run / "artifacts/response_ledger.json"
    rows = read_json(path)
    rows[0]["first_token_logits"][field] = value
    write_json(path, rows)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "missing",
        "new_arm",
        "tokens",
        "weight",
        "restore",
        "summary",
        "progress",
        "manifest",
        "done",
        "remote_failed",
    ],
)
def test_resigned_whole_matrix_tamper_rejected(audit_fixture, kind):
    root, run, _, _, _, _ = audit_fixture
    artifacts = run / "artifacts"
    if kind in {"duplicate", "missing", "new_arm"}:
        rows = read_json(artifacts / "response_ledger.json")
        if kind == "duplicate":
            rows.append(rows[0])
        elif kind == "missing":
            rows.pop()
        else:
            rows[0]["arm"] = "outcome_selected_alpha"
        write_json(artifacts / "response_ledger.json", rows)
    elif kind == "tokens":
        value = read_json(artifacts / "prompt_token_ids.json")
        value[next(iter(value))] = [2]
        write_json(artifacts / "prompt_token_ids.json", value)
    elif kind == "weight":
        value = read_json(artifacts / "phase_weight_snapshots.json")
        value[1]["non_head_weights_sha256"] = "0" * 64
        write_json(artifacts / "phase_weight_snapshots.json", value)
    elif kind == "restore":
        value = read_json(artifacts / "runtime.json")
        value["restoration"]["snapshot"]["head_weight_sha256"] = "0" * 64
        write_json(artifacts / "runtime.json", value)
    elif kind in {"summary", "progress"}:
        path = artifacts / (kind + ".json")
        value = read_json(path)
        value["strength_precision_gate" if kind == "summary" else "total"] = (
            1 if kind == "summary" else True
        )
        write_json(path, value)
    elif kind == "manifest":
        # Actual full receipt is then resigned, without relaxing the exact remote run gate.
        freeze_bundle(run)
        path = artifacts / "artifact_manifest.json"
        value = read_json(path)
        value["job_returncode"] = True
        write_json(path, value)
        with zipfile.ZipFile(run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in artifacts.iterdir():
                z.write(p, p.name)
        receipt = read_json(run / "collection_receipt.json")
        raw = (run / "artifacts.zip").read_bytes()
        receipt["archive_bytes"], receipt["archive_sha256"] = (
            len(raw),
            hashlib.sha256(raw).hexdigest(),
        )
        receipt["json_files"][path.name] = {
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        write_json(run / "collection_receipt.json", receipt)
        execution = read_json(run / "exec_status.json")
        execution["archive_sha256"] = receipt["archive_sha256"]
        write_json(run / "exec_status.json", execution)
    else:
        (artifacts / "job.log").write_text(
            "no remote DONE\n"
            if kind == "done"
            else "JOB_FAILED returncode=1\nDONE strength precision curve: "
            "completed_protocol_matched_strength_precision_diagnostic; 100/100 attempts\n"
        )
    if kind != "manifest":
        freeze_bundle(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


@pytest.mark.parametrize("name", ["captured_states.pt", "applied_states.pt"])
def test_same_norm_wrong_direction_tensor_rejected(audit_fixture, name):
    import torch

    root, run, _, _, _, _ = audit_fixture
    path = run / "artifacts" / name
    values = torch.load(path, weights_only=True, map_location="cpu")
    key = next(iter(values))
    values[key] = -values[key]
    torch.save(values, path)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


def test_missing_full_receipt_cannot_promote(audit_fixture):
    root, run, _, _, _, _ = audit_fixture
    receipt = read_json(run / "collection_receipt.json")
    receipt["scope"] = "critical_json"
    write_json(run / "collection_receipt.json", receipt)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
