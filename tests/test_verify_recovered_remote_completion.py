from __future__ import annotations

import hashlib
import json
import zipfile

import pytest

from scripts import verify_recovered_remote_completion as verifier


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def repack(run, payloads):
    """Build only temporary synthetic artifacts, without contacting any service."""
    artifacts = run / "artifacts"
    artifacts.mkdir(exist_ok=True)
    for name, value in payloads.items():
        if name.endswith(".json"):
            write_json(artifacts / name, value)
        else:
            (artifacts / name).write_text(value, encoding="utf-8")
    manifest = {
        "run_name": "fixture_run", "job": "sae_type_intervention",
        "remote_run_dir": "/content/mindscopex_artifacts/fixture_run", "job_returncode": 0,
        "files": [
            {"name": name, "size": len((artifacts / name).read_bytes()),
             "sha256": digest((artifacts / name).read_bytes())}
            for name in payloads
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_STORED) as bundle:
        for name in [*payloads, "artifact_manifest.json"]:
            bundle.write(artifacts / name, name)
    raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "transport": "contents_api", "scope": "full", "archive_sha256": digest(raw),
        "archive_bytes": len(raw), "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [], "baseline_rows": 1, "intervention_rows": 1,
        "json_files": {
            name: {"sha256": digest((artifacts / name).read_bytes()),
                   "size": len((artifacts / name).read_bytes())}
            for name in [*payloads, "artifact_manifest.json"] if name.endswith(".json")
        },
    }
    write_json(run / "collection_receipt.json", receipt)
    execution = json.loads((run / "exec_status.json").read_text())
    execution["archive_sha256"] = receipt["archive_sha256"]
    write_json(run / "exec_status.json", execution)


@pytest.fixture
def completed_run(tmp_path):
    run = tmp_path / "fixture_run"
    run.mkdir()
    config = {
        "run": {"name": "fixture_run", "job": "sae_type_intervention"},
        "model": {"id": "fixture/model", "layer": 55},
        "generation": {"seeds": [42], "do_sample": False, "num_beams": 1},
    }
    (run / "config.toml").write_text(
        '[run]\nname="fixture_run"\njob="sae_type_intervention"\n'
        '[model]\nid="fixture/model"\nlayer=55\n'
        '[generation]\nseeds=[42]\ndo_sample=false\nnum_beams=1\n', encoding="utf-8"
    )
    write_json(run / "launcher_manifest.json", {
        "session": "fixture-session", "config": "experiments/configs/fixture.toml",
        "payload": {"run_name": "fixture_run", "job": "sae_type_intervention",
                    "remote_output_root": "/content/mindscopex_artifacts", "source": "archive"},
    })
    write_json(run / "exec_status.json", {"returncode": -15, "failure_codes": []})
    write_json(run / "collection_status.json", {
        "status": "collected", "session": "fixture-session",
        "remote_run_dir": "/content/mindscopex_artifacts/fixture_run",
    })
    with zipfile.ZipFile(run / "source.zip", "w") as bundle:
        bundle.writestr("fixture.py", "# no execution\n")
    row = {"case_id": "fixture_case", "seed": 42, "enable_thinking": False,
           "model_id": "fixture/model"}
    payloads = {
        "config_snapshot.json": {**config, "effective_generation_policy": {},
                                 "sae_operation": "suppress"},
        "runtime.json": {"model_id": "fixture/model", "layer_zero_based": 55,
                         "generation_seeds": [42]},
        "summary.json": {"layer": 55, "n_cases": 1, "n_baselines": 1, "n_interventions": 1,
                         "n_generated_interventions": 1, "n_noop_reused": 0,
                         "identity_mismatches": 0},
        "progress.json": {"stage": "complete", "completed": 1, "total": 1,
                          "n_baselines": 1, "n_responses": 1},
        "baselines.json": [dict(row)], "responses.json": [dict(row)],
        "identity_audit.json": {"n": 1, "mismatches": 0, "all_cases_all_seeds": True},
        "job.log": "DONE L55: 1 intervention rows\n",
    }
    repack(run, payloads)
    return run, payloads


def record(run, *, apply=True):
    return verifier.record_disconnect_journal(
        run, cli_pid=100, launcher_pid=101, original_cli_returncode=-15, apply=apply
    )


def verify(run):
    return verifier.verify_recovered_remote_completion(run, allow_transport_disconnect=True)


def test_record_default_is_read_only_and_explicit_apply_is_idempotent(completed_run):
    run, _ = completed_run
    before = {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()}
    journal = record(run, apply=False)
    assert not (run / "transport_disconnect.json").exists()
    assert {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()} == before
    assert journal["original_cli_returncode"] == -15
    first = record(run)
    saved = (run / "transport_disconnect.json").read_bytes()
    assert record(run) == first
    assert (run / "transport_disconnect.json").read_bytes() == saved


def test_recovery_requires_opt_in_and_never_rewrites_original_returncode(completed_run):
    run, _ = completed_run
    original = (run / "exec_status.json").read_bytes()
    record(run)
    with pytest.raises(verifier.RecoveryEvidenceError, match="explicit_transport"):
        verifier.verify_recovered_remote_completion(run)
    result = verify(run)
    assert result["status"] == "recovered_remote_complete"
    assert result["original_cli_returncode"] == -15
    assert result["remote_job_returncode"] == 0
    assert result["normal_cli_success"] is False
    assert result["local_transport_status"] == "failed"
    assert result["baseline_rows"] == result["intervention_rows"] == 1
    assert (run / "exec_status.json").read_bytes() == original


@pytest.mark.parametrize("kind", ["remote_log", "job_log", "failure_codes", "manifest"])
def test_explicit_remote_failure_is_never_recovered(completed_run, kind):
    run, payloads = completed_run
    if kind == "remote_log":
        (run / "remote_exec.log").write_text("JOB_FAILED returncode=1\n", encoding="utf-8")
    elif kind == "job_log":
        payloads["job.log"] += "JOB_FAILED returncode=1\n"
        repack(run, payloads)
    elif kind == "failure_codes":
        value = json.loads((run / "exec_status.json").read_text())
        value["failure_codes"] = [1]
        write_json(run / "exec_status.json", value)
    else:
        path = run / "artifacts/artifact_manifest.json"
        value = json.loads(path.read_text())
        value["job_returncode"] = 1
        write_json(path, value)
    with pytest.raises(verifier.RecoveryEvidenceError):
        record(run)
    assert not (run / "transport_disconnect.json").exists()


@pytest.mark.parametrize("kind", ["archive_missing", "archive_sha", "archive_crc", "critical_scope",
                                 "member_missing", "source_missing", "unpacked_changed"])
def test_incomplete_or_changed_collection_is_refused(completed_run, kind):
    run, payloads = completed_run
    if kind == "archive_missing":
        (run / "artifacts.zip").unlink()
    elif kind == "archive_sha":
        with (run / "artifacts.zip").open("ab") as stream:
            stream.write(b"changed")
    elif kind == "archive_crc":
        archive = bytearray((run / "artifacts.zip").read_bytes())
        archive[archive.index(b"fixture/model")] ^= 1
        (run / "artifacts.zip").write_bytes(archive)
        receipt = json.loads((run / "collection_receipt.json").read_text())
        receipt["archive_sha256"] = digest(archive)
        write_json(run / "collection_receipt.json", receipt)
        execution = json.loads((run / "exec_status.json").read_text())
        execution["archive_sha256"] = receipt["archive_sha256"]
        write_json(run / "exec_status.json", execution)
    elif kind == "critical_scope":
        receipt = json.loads((run / "collection_receipt.json").read_text())
        receipt["scope"] = "critical_json"
        write_json(run / "collection_receipt.json", receipt)
    elif kind == "member_missing":
        payloads.pop("progress.json")
        repack(run, payloads)
    elif kind == "source_missing":
        (run / "source.zip").unlink()
    else:
        write_json(run / "artifacts/runtime.json", {"changed": True})
    with pytest.raises(verifier.RecoveryEvidenceError):
        record(run)


@pytest.mark.parametrize("kind", ["counts", "progress", "identity", "config", "run", "seed",
                                 "model", "layer", "thinking", "done", "generation_counts"])
def test_self_consistent_archive_still_requires_genuine_complete_job(completed_run, kind):
    run, payloads = completed_run
    if kind == "counts":
        payloads["summary.json"]["n_baselines"] = 2
    elif kind == "progress":
        payloads["progress.json"]["stage"] = "running"
    elif kind == "identity":
        payloads["identity_audit.json"]["mismatches"] = 1
    elif kind == "config":
        payloads["config_snapshot.json"]["generation"]["do_sample"] = True
    elif kind == "run":
        payloads["config_snapshot.json"]["run"]["name"] = "other_run"
    elif kind == "seed":
        payloads["responses.json"][0]["seed"] = 43
    elif kind == "model":
        payloads["baselines.json"][0]["model_id"] = "other/model"
    elif kind == "layer":
        payloads["runtime.json"]["layer_zero_based"] = 47
    elif kind == "thinking":
        payloads["responses.json"][0]["enable_thinking"] = True
    elif kind == "done":
        payloads["job.log"] = "still running\n"
    else:
        payloads["summary.json"]["n_noop_reused"] = 1
    repack(run, payloads)
    with pytest.raises(verifier.RecoveryEvidenceError):
        record(run)


@pytest.mark.parametrize("kind", ["same_pid", "invalid_pid", "other_run", "wrong_rc", "fingerprint",
                                 "source_changed", "remote_log_changed", "zero_rc"])
def test_journal_process_identity_and_fingerprints_fail_closed(completed_run, kind):
    run, _ = completed_run
    record(run)
    path = run / "transport_disconnect.json"
    journal = json.loads(path.read_text())
    if kind == "same_pid":
        journal["original_launcher_pid"] = journal["original_cli_pid"]
    elif kind == "invalid_pid":
        journal["original_cli_pid"] = 0
    elif kind == "other_run":
        journal["run_name"] = "other_run"
    elif kind == "wrong_rc":
        journal["original_cli_returncode"] = -9
    elif kind == "fingerprint":
        journal["source_fingerprints"]["source.zip"] = "0" * 64
    elif kind == "source_changed":
        with (run / "source.zip").open("ab") as stream:
            stream.write(b"changed")
    elif kind == "remote_log_changed":
        (run / "remote_exec.log").write_text("changed transport output\n", encoding="utf-8")
    else:
        execution = json.loads((run / "exec_status.json").read_text())
        execution["returncode"] = 0
        write_json(run / "exec_status.json", execution)
    write_json(path, journal)
    with pytest.raises(verifier.RecoveryEvidenceError):
        verify(run)


def test_existing_journal_refuses_different_observed_process_or_signal(completed_run):
    run, _ = completed_run
    record(run)
    before = (run / "transport_disconnect.json").read_bytes()
    with pytest.raises(verifier.RecoveryEvidenceError, match="changed_disconnect"):
        verifier.record_disconnect_journal(
            run, cli_pid=200, launcher_pid=201, original_cli_returncode=-15, apply=True
        )
    with pytest.raises(verifier.RecoveryEvidenceError, match="returncode_mismatch"):
        verifier.record_disconnect_journal(
            run, cli_pid=100, launcher_pid=101, original_cli_returncode=-9, apply=True
        )
    assert (run / "transport_disconnect.json").read_bytes() == before


@pytest.mark.parametrize("filename,value", [
    ("summary.json", []), ("summary.json", None), ("runtime.json", []),
    ("progress.json", None), ("identity_audit.json", []), ("config_snapshot.json", None),
    ("responses.json", [None]), ("baselines.json", [False]),
])
def test_wrong_json_shapes_fail_with_safe_reason_code_not_raw_traceback(
    completed_run, filename, value
):
    run, payloads = completed_run
    payloads[filename] = value
    repack(run, payloads)
    with pytest.raises(verifier.RecoveryEvidenceError) as captured:
        record(run)
    assert isinstance(captured.value.reason_code, str)
    assert "fixture/model" not in str(captured.value)
    assert not (run / "transport_disconnect.json").exists()


@pytest.mark.parametrize("filename,key,value", [
    ("summary.json", "n_baselines", None), ("summary.json", "n_baselines", True),
    ("summary.json", "identity_mismatches", False), ("summary.json", "n_noop_reused", False),
    ("summary.json", "n_generated_interventions", None),
    ("progress.json", "completed", True), ("identity_audit.json", "mismatches", False),
])
def test_bool_and_none_are_not_accepted_as_verified_numeric_counts(
    completed_run, filename, key, value
):
    run, payloads = completed_run
    payloads[filename][key] = value
    repack(run, payloads)
    with pytest.raises(verifier.RecoveryEvidenceError):
        record(run)


@pytest.mark.parametrize("kind", ["missing_case", "foreign_response", "duplicate_baseline"])
def test_ledgers_require_real_baseline_cases_and_no_duplicates(completed_run, kind):
    run, payloads = completed_run
    if kind == "missing_case":
        payloads["baselines.json"][0].pop("case_id")
    elif kind == "foreign_response":
        payloads["responses.json"][0]["case_id"] = "different_case"
    else:
        payloads["baselines.json"].append(dict(payloads["baselines.json"][0]))
        payloads["summary.json"]["n_baselines"] = 2
        payloads["progress.json"]["n_baselines"] = 2
        payloads["identity_audit.json"]["n"] = 2
    repack(run, payloads)
    with pytest.raises(verifier.RecoveryEvidenceError):
        record(run)


@pytest.mark.parametrize("marker", ["JOB_FAILED returncode=0", "JOB_FAILED", "JOB_FAILED ???"])
def test_any_explicit_remote_failed_marker_refuses_recovery(completed_run, marker):
    run, payloads = completed_run
    payloads["job.log"] += marker + "\n"
    repack(run, payloads)
    with pytest.raises(verifier.RecoveryEvidenceError, match="explicit_remote_job_failure"):
        record(run)
