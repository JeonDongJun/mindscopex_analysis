"""Synthetic FULL receipts and metadata only; no scientific auditor is invoked."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from scripts import publish_verified_route_decode_transfer_20261007 as publish
from tests.test_export_targeted_route_decode_transfer_20261007 import (
    fixture as presentation_fixture,
)


def encoded(value):
    return publish.presentation.encoded(value)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def full(run, payloads, name, job):
    run.mkdir(parents=True, exist_ok=True)
    records = [{"name": member, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
               for member, raw in payloads.items()]
    payloads = {**payloads, "artifact_manifest.json": encoded({
        "run_name": name, "job": job, "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name, "files": records})}
    (run / "artifacts").mkdir(exist_ok=True)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for member, raw in payloads.items():
            archive.writestr(member, raw)
            (run / "artifacts" / member).write_bytes(raw)
    digest = publish.file_sha(run / "artifacts.zip")
    write_json(run / "collection_receipt.json", {
        "scope": "full", "archive_sha256": digest,
        "archive_bytes": (run / "artifacts.zip").stat().st_size,
        "remote_file_manifest_available": True, "not_collected_from_full_manifest": [],
        "json_files": {name: {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                       for name, raw in payloads.items() if name.endswith(".json")}})
    return digest, {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()}


def complete_fixture(tmp_path):
    proof, asset, original_rows, original_attempts, original_trajectories = presentation_fixture()
    asset["cases"], rows, attempts, trajectories = [], [], [], {}
    original_cases = presentation_fixture()[1]["cases"]
    for repetition in range(2):
        for case in original_cases:
            case = copy.deepcopy(case)
            old, case["case_id"] = case["case_id"], case["case_id"] + str(repetition)
            asset["cases"].append(case)
            for row, attempt in zip(original_rows, original_attempts, strict=True):
                if row["case_id"] != old:
                    continue
                row, attempt = copy.deepcopy(row), copy.deepcopy(attempt)
                previous = row["condition_key"]
                row["case_id"] = attempt["case_id"] = case["case_id"]
                row["condition_key"] = case["case_id"] + ":" + row["arm"]
                rows.append(row)
                attempts.append(attempt)
                trajectories[row["condition_key"]] = copy.deepcopy(original_trajectories[previous])
    asset.update(recipient_scope="normal_math", source_code_sha256=publish.presentation.PINS.copy())
    source = tmp_path / "results/runs/prior_source"
    digest, members = full(source, {"evidence.json": encoded({"existing_source": True})},
                           "prior_source", "prior_job")
    asset["source_run"] = {"run_directory": "results/runs/prior_source",
                           "archive_sha256": digest, "artifact_file_sha256": members}
    name = publish.PREFIX + "math"
    config_path = "experiments/configs/" + name + ".toml"
    cohort_path, anchor_path = "experiments/assets/cohort.json", "experiments/assets/anchors.pt"
    write_json(tmp_path / cohort_path, asset)
    (tmp_path / anchor_path).write_bytes(b"opaque previously audited tensor bytes")
    for path, pin in publish.presentation.PINS.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(publish.ROOT / path, target)
        assert publish.file_sha(target) == pin
    exporter = "scripts/export_targeted_route_decode_transfer_20261007.py"
    shutil.copyfile(publish.ROOT / exporter, tmp_path / exporter)
    config = {"run": {"name": name, "job": publish.presentation.JOB},
              "probe": {"cohort_path": cohort_path},
              "provenance": {"cohort_path": cohort_path,
                             "cohort_sha256": publish.file_sha(tmp_path / cohort_path),
                             "anchor_path": anchor_path,
                             "anchor_sha256": publish.file_sha(tmp_path / anchor_path)},
              "remote": {"output_root": "/content/mindscopex_artifacts"}}
    raw = (f'[run]\nname="{name}"\njob="{publish.presentation.JOB}"\n'
           f'[probe]\ncohort_path="{cohort_path}"\n[provenance]\n'
           + "\n".join(f'{key}="{value}"' for key, value in config["provenance"].items())
           + '\n[remote]\noutput_root="/content/mindscopex_artifacts"\n').encode()
    (tmp_path / config_path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / config_path).write_bytes(raw)
    run = tmp_path / "results/runs/completed_math"
    payloads = {"original_cohort.json": encoded(asset), "response_ledger.json": encoded(rows),
                "attempt_ledger.json": encoded(attempts), "trajectory_ledger.json":
                    encoded(trajectories), "progress.json": encoded(
                        {"stage": "complete", "total": 36, "completed": 36}),
                "config_snapshot.json": encoded(config), "states.pt": b"opaque tensor",
                "job.log": b"DONE previously completed science\n"}
    digest, members = full(run, payloads, name, publish.presentation.JOB)
    proof.update(run_name=name, run_dir=str(run), archive_sha256=digest,
                 artifact_file_sha256=members, n_unique_inputs=6, n_planned_conditions=36,
                 n_completed_generations=36, posthoc_bank_authority=asset["bank_authority"])
    write_json(run / "analysis.json", proof)
    (run / "config.toml").write_bytes(raw)
    source_paths = [config_path, cohort_path, anchor_path, *publish.presentation.PINS]
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in source_paths:
            archive.writestr(path, (tmp_path / path).read_bytes())
    source_sha = publish.file_sha(run / "source.zip")
    session = "targeted1007-a"
    for filename, document in {
        "launcher_manifest.json": {"config": str(tmp_path / config_path), "session": session,
            "payload": {"source": "archive", "run_name": name, "job": publish.presentation.JOB,
                        "remote_source_archive": "/content/source.zip"}},
        "collection_status.json": {"status": "collected", "compute_status": "validated_complete",
            "session": session, "remote_run_dir": "/content/mindscopex_artifacts/" + name},
        "exec_status.json": {"returncode": 0, "done_marker_seen": True, "failure_codes": [],
                             "archive_sha256": digest},
        "source_upload_receipt.json": {"status": "verified_complete_source_upload",
            "source_sha256": source_sha, "source_size_bytes": (run / "source.zip").stat().st_size,
            "session": session, "remote": "/content/source.zip", "original_source_bytes_changed":
                False}}.items():
        write_json(run / filename, document)
    log = tmp_path / "state_logs" / (name + "_attempt1_analysis0.log")
    write_json(log, proof)
    job = {"id": name, "config": config_path, "analysis": [{"argv": ["python",
           "scripts/prepare_targeted_route_temporal_transfer_20261007.py", "--analyze-run",
           "{run_dir}"], "timeout_seconds": 900}]}
    state = {"jobs": {name: {"status": "succeeded", "attempts": 1, "session": session,
              "config": config_path, "run_dir": str(run), "log": str(log), "history": [
                  {"phase": "analysis", "log": str(log)}], "fingerprint": hashlib.sha256(
                      json.dumps(job, sort_keys=True).encode()).hexdigest()}}}
    return run, {"jobs": [job]}, state


def test_reuses_actual_saved_proof_with_no_science_recompute(tmp_path, monkeypatch):
    run, plan, state = complete_fixture(tmp_path)
    monkeypatch.setattr(publish.presentation, "read_actual",
                        lambda *args, **kwargs: pytest.fail("fresh expensive audit"))
    before = {path: publish.file_sha(path) for path in run.rglob("*") if path.is_file()}
    item = publish.read_verified(run, root=tmp_path, plan=plan, state=state)
    assert item["authority_scope"] == publish.SCOPE
    assert item["fresh_tensor_recompute"] is item["fresh_scientific_audit_performed"] is False
    assert item["previous_controller_scientific_audit_reused"] is True
    assert item["actual_generations"] == 36 and item["new_model_generation_calls"] == 0
    assert {path: publish.file_sha(path) for path in before} == before


@pytest.mark.parametrize("mutation", [
    "pending", "failed", "fingerprint", "attempt_bool", "wrong_run", "wrong_log",
    "stdout_drift", "analysis_drift", "missing_source", "config", "asset", "anchor",
    "driver", "helper", "presentation", "artifact", "archive", "source_archive",
    "source_proof_archive", "source_proof_member", "metadata_float", "upload_sha",
    "upload_status", "execution_bool", "execution_failed", "missing_done", "partial_receipt",
    "receipt_float", "foreign_session", "wrong_remote", "wrong_analysis_command",
])
def test_changed_or_insufficient_evidence_is_not_published(tmp_path, mutation):
    run, plan, state = complete_fixture(tmp_path)
    job = plan["jobs"][0]
    record = state["jobs"][job["id"]]
    if mutation in {"pending", "failed"}:
        record["status"] = mutation
    elif mutation == "fingerprint":
        record["fingerprint"] = "0" * 64
    elif mutation == "attempt_bool":
        record["attempts"] = True
    elif mutation == "wrong_run":
        record["run_dir"] = str(tmp_path / "results/runs/prior_source")
    elif mutation == "wrong_log":
        record["log"] = str(tmp_path / "foreign.log")
    elif mutation in {"stdout_drift", "analysis_drift"}:
        path = Path(record["log"]) if mutation == "stdout_drift" else run / "analysis.json"
        value = json.loads(path.read_bytes())
        value["n_completed_generations"] = 0
        write_json(path, value)
    elif mutation == "missing_source":
        (run / "source.zip").unlink()
    elif mutation in {"config", "asset", "anchor", "driver", "helper", "presentation",
                      "artifact", "archive", "source_archive", "source_proof_archive",
                      "source_proof_member"}:
        paths = {"config": run / "config.toml",
                 "asset": tmp_path / "experiments/assets/cohort.json",
                 "anchor": tmp_path / "experiments/assets/anchors.pt",
                 "driver": tmp_path / next(iter(publish.presentation.PINS)),
                 "helper": tmp_path / (
                     "scripts/prepare_targeted_route_temporal_transfer_20261007.py"),
                 "presentation": tmp_path / (
                     "scripts/export_targeted_route_decode_transfer_20261007.py"),
                 "artifact": run / "artifacts/states.pt", "archive": run / "artifacts.zip",
                 "source_archive": run / "source.zip",
                 "source_proof_archive": tmp_path / "results/runs/prior_source/artifacts.zip",
                 "source_proof_member": tmp_path / (
                     "results/runs/prior_source/artifacts/evidence.json")}
        path = paths[mutation]
        path.write_bytes(path.read_bytes() + b"changed")
    elif mutation == "metadata_float":
        value = json.loads((run / "artifacts/progress.json").read_bytes())
        value["completed"] = 36.0
        write_json(run / "artifacts/progress.json", value)
    elif mutation == "wrong_analysis_command":
        job["analysis"][0]["argv"][-2] = "--prepare"
        record["fingerprint"] = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    else:
        filename, key, value = {
            "upload_sha": ("source_upload_receipt.json", "source_sha256", "0" * 64),
            "upload_status": ("source_upload_receipt.json", "status", "unchecked"),
            "execution_bool": ("exec_status.json", "returncode", False),
            "execution_failed": ("exec_status.json", "returncode", 1),
            "missing_done": ("exec_status.json", "done_marker_seen", False),
            "partial_receipt": ("collection_receipt.json", "scope", "critical"),
            "receipt_float": ("collection_receipt.json", "archive_bytes", 1.0),
            "foreign_session": ("launcher_manifest.json", "session", "foreign"),
            "wrong_remote": ("collection_status.json", "remote_run_dir", "foreign")}[mutation]
        document = json.loads((run / filename).read_bytes())
        document[key] = value
        write_json(run / filename, document)
    with pytest.raises((ValueError, OSError, KeyError, zipfile.BadZipFile)):
        publish.read_verified(run, root=tmp_path, plan=plan, state=state)


def test_publication_scope_and_csv_are_explicit_and_source_files_unchanged(tmp_path):
    run, plan, state = complete_fixture(tmp_path)
    item = publish.read_verified(run, root=tmp_path, plan=plan, state=state)
    before = publish.file_sha(run / "analysis.json")
    paths = publish.save_export([item], root=tmp_path)
    directory = tmp_path / publish.OUTPUT
    assert len(paths) == 6
    readme = (directory / "README.md").read_text(encoding="utf8")
    assert publish.NOTE in readme and "frozen audit_run으로 실제 FULL 재감사" not in readme
    assert publish.NOTE in (directory / "report.html").read_text(encoding="utf8")
    assert "baseline_first_token_matches_correct" in (
        directory / "conditions.csv").read_text(encoding="utf-8-sig")
    assert publish.file_sha(run / "analysis.json") == before
    assert publish.save_export([item], root=tmp_path) == paths


def test_wrong_output_scope_and_fresh_recompute_claim_refused(tmp_path):
    run, plan, state = complete_fixture(tmp_path)
    item = publish.read_verified(run, root=tmp_path, plan=plan, state=state)
    with pytest.raises(ValueError, match="Presentation_output"):
        publish.save_export([item], root=tmp_path, output="results/runs/new")
    item["fresh_tensor_recompute"] = True
    with pytest.raises(ValueError, match="reuse_scope"):
        publish.save_export([item], root=tmp_path)
