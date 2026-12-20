import copy
import hashlib
import json

import pytest

from scripts import render_overnight_report as report


def fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    members, hashes = [], {}
    for name in ("frozen_source", "selection", "baselines", "identity", "responses"):
        raw = json.dumps({"name": name}).encode()
        path = artifacts / (name + ".json")
        path.write_bytes(raw)
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        members.append({"name": path.name, "size": len(raw), "sha256": hashes[path.name]})
    binary = b"immutable cached vectors"
    (artifacts / "source_states.pt").write_bytes(binary)
    members.append({"name": "source_states.pt", "size": len(binary),
                    "sha256": hashlib.sha256(binary).hexdigest()})
    manifest = {"run_name": "causal", "job": "sae_cached_type_causal",
                "job_returncode": 0, "files": members}
    raw = json.dumps(manifest).encode()
    (artifacts / "artifact_manifest.json").write_bytes(raw)
    hashes["artifact_manifest.json"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "artifacts.zip").write_bytes(b"archived upstream FULL")
    return {"run_name": "causal", "job": "sae_cached_type_causal",
            "technical_audit": "passed", "file_sha256": hashes,
            "archive_sha256": hashlib.sha256(b"archived upstream FULL").hexdigest()}


def test_immutable_complete_artifact_evidence_is_attached_without_mutation(tmp_path):
    run = fixture(tmp_path)
    before = copy.deepcopy(run)
    attached = report.attach_cached_causal_evidence(run, tmp_path)
    assert run == before
    assert set(attached["cached_type_causal_evidence"]) == {
        "frozen_source", "selection", "baselines", "identity", "responses"
    }


@pytest.mark.parametrize("name", ["responses.json", "source_states.pt", "artifact_manifest.json"])
def test_modified_json_binary_or_manifest_blocks_attaching_evidence(tmp_path, name):
    run = fixture(tmp_path)
    run["cached_type_causal_evidence"] = {"forged": True}
    (tmp_path / "artifacts" / name).write_bytes(b"changed")
    assert "cached_type_causal_evidence" not in report.attach_cached_causal_evidence(run, tmp_path)


def test_modified_whole_archive_blocks_attaching_evidence(tmp_path):
    run = fixture(tmp_path)
    (tmp_path / "artifacts.zip").write_bytes(b"changed")
    assert "cached_type_causal_evidence" not in report.attach_cached_causal_evidence(run, tmp_path)


@pytest.mark.parametrize("mutation", ["outside", "duplicate", "boolean_returncode"])
def test_resigned_invalid_manifest_never_reads_outside_or_accepts_duplicates(tmp_path, mutation):
    run = fixture(tmp_path)
    path = tmp_path / "artifacts/artifact_manifest.json"
    manifest = json.loads(path.read_bytes())
    if mutation == "outside":
        manifest["files"][0]["name"] = "../analysis.json"
    elif mutation == "duplicate":
        manifest["files"].append(manifest["files"][0])
    else:
        manifest["job_returncode"] = False
    raw = json.dumps(manifest).encode()
    path.write_bytes(raw)
    run["file_sha256"]["artifact_manifest.json"] = hashlib.sha256(raw).hexdigest()
    assert "cached_type_causal_evidence" not in report.attach_cached_causal_evidence(run, tmp_path)


def test_cpu_recovery_banner_does_not_rename_native_failure_as_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "local_run_dir", lambda value: None)
    run = {"run_name": "cpu", "job": "fixed_direction_type_transfer",
           "summary": {}, "cpu_audit_recovery": {"original_status": "failed"}}
    state = {"jobs": {"cpu": {"status": "failed", "error": "analysis returned 1"}}}
    document = report.render({"runs": [run]}, state)
    assert "로컬 분석 실패 기록은 그대로 보존" in document
    assert "동일한 감사 기준" in document
    assert "모델 재실행·원자료 수정·수치 기준 완화는 없었습니다" in document
    assert "원격 완료 · 연결 회수" not in document
    assert state["jobs"]["cpu"]["status"] == "failed"


def test_write_report_merges_cpu_recovery_separately(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(report, "merge_verified_recoveries", lambda index, registry: index)
    monkeypatch.setattr(report, "merge_verified_cpu_audit_recoveries",
                        lambda index, registry, **kw: calls.append((registry, kw)) or index)
    monkeypatch.setattr(report, "render", lambda index, state: "verified HTML")
    state = {"jobs": {}}
    report.write_report({"runs": []}, state, tmp_path / "report.html")
    assert calls == [(tmp_path / "cpu_audit_recovered_runs.json",
                      {"root": report.ROOT, "state": state})]
    assert (tmp_path / "report.html").read_text() == "verified HTML"
