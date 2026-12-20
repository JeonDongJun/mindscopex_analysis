from __future__ import annotations

import base64
import contextlib
import copy
import io
import json
import os
import zipfile
from pathlib import Path

import pytest

from scripts import retire_targeted_lost_runtime_20261007 as helper


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def fixture(tmp_path):
    root = tmp_path.resolve()
    cid = helper.JOB_ID
    job = {"id": cid, "config": f"experiments/configs/{cid}.toml"}
    config = f'[run]\nname="{cid}"\njob="targeted_route_temporal_transfer"\n'.encode()
    config_path = root / job["config"]
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(config)
    driver = "experiments/jobs/targeted_route_temporal_transfer.py"
    (root / driver).parent.mkdir(parents=True)
    (root / driver).write_bytes(b"frozen-native-driver")
    run = root / "results/runs" / ("20261007-063200_" + cid)
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(config)
    remote = "/content/mindscopex_artifacts/" + cid
    source_remote = "/content/" + cid + "_source.zip"
    save(
        run / "launcher_manifest.json",
        {
            "session": helper.SESSION,
            "config": config_path.as_posix(),
            "payload": {
                "run_name": cid,
                "job": "targeted_route_temporal_transfer",
                "job_path": driver,
                "remote_output_root": "/content/mindscopex_artifacts",
                "remote_source_archive": source_remote,
            },
        },
    )
    payloads = {
        "progress.json": encoded({"stage": "complete", "completed": 48, "total": 48}),
        "config_snapshot.json": encoded(
            {"run": {"name": cid, "job": "targeted_route_temporal_transfer"}}
        ),
        "job.log": b"DONE route decode transfer: 48/48 actual generations; 144 native forwards\n",
        "states.pt": b"actual-opaque-tensor-byte-proof",
    }
    manifest = {
        "schema_version": 1,
        "run_name": cid,
        "job": "targeted_route_temporal_transfer",
        "job_returncode": 0,
        "remote_run_dir": remote,
        "files": [
            {"name": name, "size": len(raw), "sha256": helper.sha(raw)}
            for name, raw in payloads.items()
        ],
    }
    payloads["artifact_manifest.json"] = encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, raw in payloads.items():
            archive.writestr(name, raw)
            path = run / "artifacts" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    digest = helper.file_sha(run / "artifacts.zip")
    save(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": digest,
            "archive_bytes": (run / "artifacts.zip").stat().st_size,
            "remote_file_manifest_available": True,
            "not_collected_from_full_manifest": [],
            "json_files": {
                name: {"sha256": helper.sha(raw), "size": len(raw)}
                for name, raw in payloads.items()
                if name.endswith(".json")
            },
        },
    )
    save(
        run / "collection_status.json",
        {
            "status": "collected",
            "compute_status": "validated_complete",
            "session": helper.SESSION,
            "run_dir": str(run),
            "remote_run_dir": remote,
        },
    )
    save(
        run / "exec_status.json",
        {
            "returncode": 0,
            "done_marker_seen": True,
            "failure_codes": [],
            "archive_sha256": digest,
        },
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(job["config"], config)
        archive.writestr(driver, (root / driver).read_bytes())
    save(
        run / "source_upload_receipt.json",
        {
            "status": "verified_complete_source_upload",
            "session": helper.SESSION,
            "source_sha256": helper.file_sha(run / "source.zip"),
            "source_size_bytes": (run / "source.zip").stat().st_size,
            "original_source_bytes_changed": False,
            "remote": source_remote,
        },
    )
    record = {
        "status": "analyzing",
        "session": helper.SESSION,
        "config": job["config"],
        "fingerprint": helper.fingerprint(job),
        "run_dir": str(run),
        "pid": 156153,
    }
    plan = {
        "session_prefix": helper.PREFIX,
        "sessions": list(helper.OWNED),
        "adopt_sessions": [],
        "jobs": [job],
    }
    state = {
        "session_prefix": helper.PREFIX,
        "owned_sessions": list(helper.OWNED),
        "jobs": {cid: record},
    }
    return root, job, record, run, plan, state


def test_full_transport_never_promotes_science_and_never_mutates(tmp_path):
    root, job, record, run, _, _ = fixture(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = helper.check_collected_full(root, job, record, helper.SESSION)
    assert result["transport_verified"] is True
    assert result["scientific_checked"] is result["full_verified_success"] is False
    assert result["original_scientific_status"] == "analyzing"
    assert result["job_fingerprint"] == helper.fingerprint(job)
    assert "states.pt" in result["full_member_sha256"]
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_null_run_resolves_only_unique_exact_launcher(tmp_path):
    root, job, record, run, _, _ = fixture(tmp_path)
    record["run_dir"] = None
    result = helper.check_collected_full(root, job, record, helper.SESSION)
    assert result["run_directory"] == str(run)
    assert result["run_directory_resolved_from_unique_launcher"] is True
    other = run.parent / "20261007-070000_same"
    other.mkdir()
    (other / "launcher_manifest.json").write_bytes((run / "launcher_manifest.json").read_bytes())
    with pytest.raises(helper.RecoveryRefused, match="unique_exact_launcher"):
        helper.check_collected_full(root, job, record, helper.SESSION)


@pytest.mark.parametrize(
    "field,value", [("session", "foreign"), ("config", "other.toml"), ("fingerprint", "0" * 64)]
)
def test_wrong_state_binding_fails(tmp_path, field, value):
    root, job, record, _, _, _ = fixture(tmp_path)
    record[field] = value
    with pytest.raises(helper.RecoveryRefused):
        helper.check_collected_full(root, job, record, helper.SESSION)


@pytest.mark.parametrize(
    "file,field,value",
    [
        ("exec_status.json", "returncode", True),
        ("exec_status.json", "done_marker_seen", False),
        ("exec_status.json", "failure_codes", ["missing"]),
        ("collection_receipt.json", "scope", "critical"),
        ("collection_receipt.json", "archive_sha256", "0" * 64),
        ("collection_receipt.json", "not_collected_from_full_manifest", ["states.pt"]),
        ("source_upload_receipt.json", "source_sha256", "0" * 64),
        ("source_upload_receipt.json", "original_source_bytes_changed", True),
    ],
)
def test_required_transport_proofs_fail_closed(tmp_path, file, field, value):
    root, job, record, run, _, _ = fixture(tmp_path)
    raw = helper.object_json(run / file)
    raw[field] = value
    save(run / file, raw)
    with pytest.raises(helper.RecoveryRefused):
        helper.check_collected_full(root, job, record, helper.SESSION)


@pytest.mark.parametrize(
    "path", ["artifacts/states.pt", "artifacts/progress.json", "config.toml", "source.zip"]
)
def test_actual_bytes_tampering_fails_closed(tmp_path, path):
    root, job, record, run, _, _ = fixture(tmp_path)
    target = run / path
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises((helper.RecoveryRefused, ValueError)):
        helper.check_collected_full(root, job, record, helper.SESSION)


def test_context_preserves_analyzing_and_requires_all_definition_fingerprints(tmp_path):
    root, _, _, _, plan, state = fixture(tmp_path)
    queue, source = root / "queue.json", root / "state.json"
    save(queue, plan)
    save(source, state)
    job, record = helper.checked_context(root, queue, source)
    assert record["status"] == "analyzing"
    state["jobs"][job["id"]]["fingerprint"] = "wrong"
    save(source, state)
    with pytest.raises(helper.RecoveryRefused, match="fingerprint"):
        helper.checked_context(root, queue, source)


@pytest.mark.parametrize("name", sorted(helper.BLOCKED_SCRIPTS))
def test_controller_and_watcher_presence_refused(monkeypatch, tmp_path, name):
    monkeypatch.setattr(helper.os, "name", "posix")
    process = tmp_path / "123456"
    process.mkdir()
    (process / "cmdline").write_bytes(b"python\0" + name.encode() + b"\0--state\0state.json")
    with pytest.raises(helper.RecoveryRefused, match="process_present"):
        helper.no_active_owners(proc_root=tmp_path)


def test_dryrun_owns_both_locks_but_never_retire_or_write_state(monkeypatch, tmp_path):
    root, _, _, _, plan, state = fixture(tmp_path)
    queue, source = root / "queue.json", root / "state.json"
    save(queue, plan)
    save(source, state)
    script = root / helper.SCRIPT
    script.parent.mkdir(parents=True)
    script.write_bytes(b"frozen-utility")
    monkeypatch.setattr(helper, "no_active_owners", lambda: {"checked": True})
    locks = []

    class Lock:
        def __init__(self, path):
            locks.append(Path(path).suffix)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(helper, "StateLock", Lock)
    monkeypatch.setattr(
        helper.subprocess, "run", lambda *a, **k: pytest.fail("dryrun executed CLI")
    )
    before = source.read_bytes(), queue.read_bytes()
    result = helper.run(root, queue, source)
    assert result["status"] == "transport_verified_no_registration_write"
    assert result["checkpoint"]["scientific_checked"] is False
    assert "receipt_path" not in result
    assert before == (source.read_bytes(), queue.read_bytes())
    assert len(locks) == 2


def test_wrong_batch_or_foreign_sessions_refused(tmp_path):
    root, _, _, _, plan, state = fixture(tmp_path)
    queue, source = root / "queue.json", root / "state.json"
    save(source, state)
    for field, value in (
        ("session_prefix", "foreign"),
        ("sessions", ["other-c"]),
        ("adopt_sessions", [helper.SESSION]),
    ):
        changed = copy.deepcopy(plan)
        changed[field] = value
        save(queue, changed)
        with pytest.raises(helper.RecoveryRefused):
            helper.checked_context(root, queue, source)


def test_module_import_does_not_need_cli_or_remote_calls():
    assert helper.SESSION == "targeted1007-c"
    assert helper.JOB_ID.endswith("_h02")
    assert helper.SCRIPT.endswith(".py")
    assert os.name in {"nt", "posix"}


def fake_store():
    body = base64.urlsafe_b64encode(encoded({"exp": 2000})).decode().rstrip("=")
    records = {
        helper.SESSION: {
            "name": helper.SESSION,
            "endpoint": "lost-endpoint",
            "kernel_id": "kernel-C",
            "token": "header." + body + ".signature",
            "url": "https://credential.invalid",
        },
        "unrelated": {"opaque": [1, 2]},
    }

    class Store:
        def __init__(self):
            self.stream, self.writes = io.StringIO(json.dumps(records)), 0

        @contextlib.contextmanager
        def _lock_exclusive(self):
            yield self.stream

        def _write_data(self, stream, content):
            self.writes += 1
            stream.seek(0)
            stream.truncate()
            stream.write(content)

    return Store()


@pytest.mark.parametrize("late_change", [False, True])
def test_worker_reuses_original_retire_two_GET_404_CAS_without_state_changes(
    monkeypatch, tmp_path, late_change
):
    from experiments.runners import lost_runtime_recovery as old

    root, job, record, _, plan, state = fixture(tmp_path)
    queue, source = root / "queue.json", root / "state.json"
    save(queue, plan)
    save(source, state)
    request = {
        "root": str(root),
        "queue": str(queue),
        "state": str(source),
        "queue_sha256": helper.file_sha(queue),
        "state_sha256": helper.file_sha(source),
        "job": job,
        "job_state": record,
    }
    monkeypatch.setattr(helper, "no_active_owners", lambda: {"checked": True})
    store, calls = fake_store(), []
    original = old.retire_lost_registration

    def fetch():
        calls.append("GET")
        if late_change and len(calls) == 3:
            queue.write_bytes(queue.read_bytes() + b" ")
        return [{"endpoint": "remaining-endpoint"}]

    def probe(_):
        calls.append("kernel404")
        return {"http_status": 404}

    def injected(*args, **kwargs):
        return original(
            *args, **kwargs, store=store, fetch_assignments=fetch, probe=probe, now=1000
        )

    monkeypatch.setattr(old, "retire_lost_registration", injected)
    before_state = source.read_bytes()
    result = helper.worker(request)
    assert calls == ["GET", "kernel404", "GET"]
    assert source.read_bytes() == before_state
    assert json.loads(source.read_bytes())["jobs"][helper.JOB_ID]["status"] == "analyzing"
    if late_change:
        assert result["status"] == "preserved"
        assert result["reason_code"] == "owned_context_CAS_changed"
        assert store.writes == 0
    else:
        assert result["status"] == "retired_stale_local_registration"
        assert result["checkpoint"]["scientific_checked"] is False
        assert result["remote_runtime_deleted"] is False
        assert store.writes == 1
        store.stream.seek(0)
        assert json.load(store.stream) == {"unrelated": {"opaque": [1, 2]}}
    assert "credential.invalid" not in json.dumps(result)
