from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from experiments.runners.artifact_transport import (
    CRITICAL_JSON_NAMES,
    ArtifactCollector,
    CollectionPolicy,
    KernelRecoveryBlocked,
    json_collection_receipt,
    parse_kernel_response,
    probe_existing_kernel,
    render_kernel_health_probe,
    render_kernel_reader,
    verify_archive,
)


def test_true_output_sensitivity_jsons_are_optional_critical_collection_members():
    expected = {"attributions.json", "answer_scores.json", "finite_differences.json",
                "path_audit.json", "gradient_status.json", "residual_gradients.json"}
    assert expected <= set(CRITICAL_JSON_NAMES)
    assert len(CRITICAL_JSON_NAMES) == len(set(CRITICAL_JSON_NAMES))


@pytest.mark.parametrize("include_sensitivity", [False, True])
def test_critical_reader_keeps_other_jobs_valid_when_sensitivity_files_are_absent(
    tmp_path, include_sensitivity,
):
    import contextlib
    from unittest.mock import patch

    output = tmp_path / "out"
    output.mkdir()
    (output / "summary.json").write_text('{"n_cases":1}', encoding="utf-8")
    sensitivity_files = {"attributions.json", "answer_scores.json", "finite_differences.json",
                         "path_audit.json", "gradient_status.json", "residual_gradients.json"}
    if include_sensitivity:
        for name in sensitivity_files:
            (output / name).write_text("[]", encoding="utf-8")
    archive = tmp_path / "out.critical.zip"
    request = {
        "operation": "critical", "request_id": "optional-members", "run_dir": str(output),
        "path": str(archive), "allowed_paths": [str(archive)],
        "critical_names": list(CRITICAL_JSON_NAMES),
        "max_unpacked_bytes": 4096, "max_archive_bytes": 4096,
    }
    with patch.object(Path, "is_relative_to", return_value=True):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(render_kernel_reader(request), {})
    with zipfile.ZipFile(archive) as zipped:
        assert set(zipped.namelist()) == {"summary.json"} | (
            sensitivity_files if include_sensitivity else set())
        assert zipped.testzip() is None


def archive_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", json.dumps({"n_cases": 1, "n_baselines": 2}))
        archive.writestr("baselines.json", json.dumps([{"case_id": "x", "correct": True}]))
        archive.writestr("progress.json", json.dumps({"stage": "complete"}))
    return buffer.getvalue()


def collector(tmp_path: Path, **policy) -> ArtifactCollector:
    return ArtifactCollector(
        run_dir=tmp_path,
        session="owned-a",
        remote_run_dir="/content/results/example",
        remote_archives=("/content/results/example.zip", "/content/example_artifacts.zip"),
        policy=CollectionPolicy(attempts=1, retry_delay=0, **policy),
    )


def test_contents_success_is_checksum_and_crc_verified(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    data = archive_bytes()
    instance.expected_sha256 = hashlib.sha256(data).hexdigest()

    def command(argv):
        assert argv[1] == "download"
        Path(argv[-1]).write_bytes(data)
        return subprocess.CompletedProcess(argv, 0, stdout="Downloaded")

    monkeypatch.setattr(instance, "command", command)
    result = instance.collect()
    assert result["transport"] == "contents_api"
    assert result["scope"] == "full"
    assert result["sha256"] == instance.expected_sha256
    assert "baselines.json" in result["members"]


def test_kernel_fallback_collects_critical_json_after_both_paths_fail(
    tmp_path, monkeypatch, capsys
):
    instance = collector(tmp_path, chunk_bytes=64)
    data = archive_bytes()
    transfers = []
    requests = []

    def command(argv):
        transfers.append(argv)
        if argv[1] == "download":
            return subprocess.CompletedProcess(argv, 1, stderr="404 secret_signed_url_never_log")
        assert argv[1] == "-c"
        return subprocess.CompletedProcess(argv, 0, stdout='{"health_code":"remote_idle"}')

    def request(operation, path, **kwargs):
        requests.append((operation, kwargs))
        if operation == "critical":
            return {
                "kind": "metadata",
                "path": path,
                "size": len(data),
                "mtime_ns": 1,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        block = data[kwargs["offset"] : kwargs["offset"] + kwargs["length"]]
        return {
            "kind": "chunk",
            "offset": kwargs["offset"],
            "sha256": hashlib.sha256(block).hexdigest(),
            "data": base64.b64encode(block).decode(),
        }

    monkeypatch.setattr(instance, "command", command)
    monkeypatch.setattr(instance, "kernel_request", request)
    result = instance.collect()
    assert len([cmd for cmd in transfers if cmd[1] == "download"]) == 2
    assert result["transport"] == "kernel_chunks"
    assert result["scope"] == "critical_json"
    assert (tmp_path / "artifacts.candidate.zip").read_bytes() == data
    assert requests[0][0] == "critical"
    assert all(kwargs.get("length", 0) <= 64 for _, kwargs in requests)
    assert "secret_signed_url" not in capsys.readouterr().out
    assert "secret_signed_url" not in json.dumps(instance.events)


def test_kernel_helper_never_executes_on_busy_session(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    commands = []

    def command(argv):
        commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout='{"health_code":"remote_busy"}')

    monkeypatch.setattr(instance, "command", command)
    with pytest.raises(RuntimeError, match="IDLE"):
        instance.kernel_request("describe", instance.remote_archives[0])
    assert all(command[1] == "-c" for command in commands)
    assert not (tmp_path / "collection_helper.py").exists()


def test_kernel_response_payload_never_tee_or_printed(tmp_path, monkeypatch, capsys):
    import ast

    instance = collector(tmp_path)
    secret_payload = "private_base64_payload"

    def command(argv):
        if argv[1] == "-c":
            return subprocess.CompletedProcess(argv, 0, stdout='{"health_code":"remote_idle"}')
        assert argv[1] == "exec"
        code = ast.parse((tmp_path / "collection_helper.py").read_text())
        assignment = next(
            node
            for node in code.body
            if isinstance(node, ast.Assign) and node.targets[0].id == "_artifact_request"
        )
        request = json.loads(assignment.value.args[0].value)
        reply = {"request_id": request["request_id"], "kind": "chunk", "data": secret_payload}
        return subprocess.CompletedProcess(
            argv, 0, stdout="MINDSCOPEX_ARTIFACT " + json.dumps(reply)
        )

    monkeypatch.setattr(instance, "command", command)
    reply = instance.kernel_request("chunk", instance.remote_archives[0])
    assert reply["data"] == secret_payload
    assert secret_payload not in capsys.readouterr().out


def test_kernel_partial_resume_uses_existing_bytes_without_recomputing_model(tmp_path, monkeypatch):
    data = archive_bytes()
    first = collector(tmp_path, chunk_bytes=64)

    def status(argv):
        return subprocess.CompletedProcess(argv, 0, stdout='{"health_code":"remote_idle"}')

    offsets = []
    metadata = {
        "kind": "metadata",
        "path": "/content/results/example.critical.zip",
        "size": len(data),
        "mtime_ns": 1,
        "sha256": hashlib.sha256(data).hexdigest(),
    }

    def first_request(operation, path, **kwargs):
        if operation == "critical":
            return metadata
        offset = kwargs["offset"]
        if offset:
            raise RuntimeError("temporary transfer failure")
        block = data[: kwargs["length"]]
        return {
            "kind": "chunk",
            "offset": offset,
            "sha256": hashlib.sha256(block).hexdigest(),
            "data": base64.b64encode(block).decode(),
        }

    monkeypatch.setattr(first, "command", status)
    monkeypatch.setattr(first, "kernel_request", first_request)
    with pytest.raises(RuntimeError):
        first._kernel(metadata["path"], tmp_path / "artifacts.zip", critical=True)
    assert (tmp_path / "artifacts.partial").stat().st_size == 64

    second = collector(tmp_path, chunk_bytes=64)

    def second_request(operation, path, **kwargs):
        if operation == "critical":
            return metadata
        offset = kwargs["offset"]
        offsets.append(offset)
        block = data[offset : offset + kwargs["length"]]
        return {
            "kind": "chunk",
            "offset": offset,
            "sha256": hashlib.sha256(block).hexdigest(),
            "data": base64.b64encode(block).decode(),
        }

    monkeypatch.setattr(second, "command", status)
    monkeypatch.setattr(second, "kernel_request", second_request)
    second._kernel(metadata["path"], tmp_path / "artifacts.zip", critical=True)
    assert offsets[0] == 64
    assert (tmp_path / "artifacts.zip").read_bytes() == data


def test_bad_kernel_chunk_is_not_written(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    data = archive_bytes()
    monkeypatch.setattr(
        instance,
        "command",
        lambda argv: subprocess.CompletedProcess(argv, 0, stdout='{"health_code":"remote_idle"}'),
    )

    def request(operation, path, **kwargs):
        if operation == "critical":
            return {
                "kind": "metadata",
                "path": path,
                "size": len(data),
                "mtime_ns": 1,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        return {
            "kind": "chunk",
            "offset": 0,
            "sha256": "0" * 64,
            "data": base64.b64encode(data).decode(),
        }

    monkeypatch.setattr(instance, "kernel_request", request)
    with pytest.raises(ValueError, match="chunk checksum"):
        instance._kernel(
            "/content/results/example.critical.zip", tmp_path / "artifacts.zip", critical=True
        )
    assert (tmp_path / "artifacts.partial").stat().st_size == 0


def test_archive_rejects_wrong_checksum_and_unsafe_paths(tmp_path):
    archive = tmp_path / "artifacts.zip"
    archive.write_bytes(archive_bytes())
    with pytest.raises(ValueError, match="checksum"):
        verify_archive(archive, expected_sha256="0" * 64, policy=CollectionPolicy())
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escaped.json", "{}")
    with pytest.raises(ValueError, match="unsafe"):
        verify_archive(archive, expected_sha256=None, policy=CollectionPolicy())


def test_collection_command_timeout_is_bounded_by_remaining_time(tmp_path, monkeypatch):
    instance = collector(tmp_path, command_timeout=10, total_timeout=0.5)
    captured = []

    def run(argv, **kwargs):
        captured.append(kwargs)
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr("experiments.runners.artifact_transport.subprocess.run", run)
    instance.command(["colab", "download"])
    assert 0 < captured[0]["timeout"] <= 0.5
    assert captured[0]["capture_output"] is True


def test_protocol_rejects_mismatched_request_and_oversized_output():
    with pytest.raises(ValueError, match="protocol"):
        parse_kernel_response(
            'MINDSCOPEX_ARTIFACT {"request_id":"other","kind":"chunk"}',
            "expected",
            max_characters=200,
        )
    with pytest.raises(ValueError, match="output limit"):
        parse_kernel_response("x" * 201, "expected", max_characters=200)


def test_reader_is_self_contained_and_bounded():
    code = render_kernel_reader({"operation": "chunk", "request_id": "id"})
    compile(code, "reader", "exec")
    assert "262144" in code
    assert "subprocess" not in code
    assert "model" not in code


def test_unapproved_remote_path_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="under /content"):
        ArtifactCollector(
            run_dir=tmp_path,
            session="owned-a",
            remote_run_dir="/etc/private",
            remote_archives=("/content/ok.zip", "/content/fallback.zip"),
            policy=CollectionPolicy(),
        )


def test_kernel_only_does_not_use_contents_api(tmp_path, monkeypatch):
    instance = collector(tmp_path, kernel_only=True)
    monkeypatch.setattr(instance, "_contents", lambda *args: pytest.fail("forced kernel only"))
    monkeypatch.setattr(
        instance,
        "_kernel",
        lambda *args, **kwargs: {
            "size": 3,
            "sha256": "a" * 64,
            "members": ["summary.json"],
        },
    )
    result = instance.collect()
    assert result["transport"] == "kernel_chunks"
    assert result["scope"] == "critical_json"


def test_json_receipt_verifies_manifest_counts_and_missing_tensors(tmp_path):
    rows = [{"case_id": "a", "semantic_group": "family", "seed": seed} for seed in (1, 2)]
    (tmp_path / "baselines.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps({"n_baselines": 2}), encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "baselines.json").read_bytes()).hexdigest()
    manifest = {
        "files": [
            {
                "name": "baselines.json",
                "size": (tmp_path / "baselines.json").stat().st_size,
                "sha256": digest,
            },
            {"name": "states.pt", "size": 100, "sha256": "0" * 64},
        ]
    }
    (tmp_path / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    names = ["baselines.json", "summary.json", "artifact_manifest.json"]
    receipt = json_collection_receipt(tmp_path, names)
    assert receipt["baseline_rows"] == 2
    assert receipt["json_files"]["baselines.json"]["unique_case_ids"] == 1
    assert receipt["json_files"]["baselines.json"]["unique_semantic_groups"] == 1
    assert receipt["not_collected_from_full_manifest"] == ["states.pt"]
    (tmp_path / "summary.json").write_text(json.dumps({"n_baselines": 4}), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline count"):
        json_collection_receipt(tmp_path, names)


def test_failed_contents_download_never_overwrites_previous_verified_archive(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    original = archive_bytes()
    (tmp_path / "artifacts.zip").write_bytes(original)

    def command(argv):
        if argv[1] == "download":
            assert Path(argv[-1]).name == "artifacts.candidate.zip"
            Path(argv[-1]).write_bytes(b"broken downloaded data")
            return subprocess.CompletedProcess(argv, 1, stderr="404 private_signed_url")
        return subprocess.CompletedProcess(
            argv, 0, stdout='{"health_code":"local_session_missing"}'
        )

    monkeypatch.setattr(instance, "command", command)
    with pytest.raises(KernelRecoveryBlocked, match="local_session_missing"):
        instance.collect()
    assert (tmp_path / "artifacts.zip").read_bytes() == original
    assert "private_signed_url" not in json.dumps(instance.events)


@pytest.mark.parametrize(
    "health_code",
    [
        "remote_busy",
        "local_session_missing",
        "remote_auth_rejected",
        "remote_kernel_missing",
        "probe_unavailable",
    ],
)
def test_unverified_remote_state_never_executes_helper(tmp_path, monkeypatch, health_code):
    instance = collector(tmp_path)
    monkeypatch.setattr(instance, "probe_kernel_state", lambda: {"health_code": health_code})
    monkeypatch.setattr(instance, "command", lambda *args: pytest.fail("must not execute"))
    with pytest.raises(KernelRecoveryBlocked) as error:
        instance.kernel_request("describe", instance.remote_archives[0])
    assert error.value.health_code == health_code
    assert instance.events[-1]["health_code"] == health_code


def test_remote_idle_can_override_stale_local_busy_without_pruning(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    monkeypatch.setattr(
        instance,
        "probe_kernel_state",
        lambda: {"health_code": "remote_idle", "local_running": True, "execution_state": "idle"},
    )
    instance.ensure_kernel_idle()
    assert instance.events[-1]["local_running"] is True


def test_health_probe_is_read_only_and_does_not_print_secrets():
    code = render_kernel_health_probe("owned-a", 2.0)
    compile(code, "health", "exec")
    assert "sync_sessions" not in code
    assert "execute_code" not in code
    assert "prune_session" not in code
    assert "print(json.dumps(result" in code
    assert '"execution_state"' in code


def test_health_probe_only_persists_allowlisted_metadata(tmp_path, monkeypatch):
    instance = collector(tmp_path)
    monkeypatch.setattr(
        instance,
        "command",
        lambda argv: subprocess.CompletedProcess(
            argv,
            0,
            stdout=json.dumps(
                {
                    "health_code": "remote_idle",
                    "token": "secret",
                    "url": "secret",
                    "source": "jupyter_rest",
                }
            ),
        ),
    )
    instance.ensure_kernel_idle()
    assert "secret" not in json.dumps(instance.events)


def test_critical_reader_reuses_snapshot_when_source_hashes_are_unchanged(tmp_path, monkeypatch):
    # Exercise the remote helper locally with an isolated /content equivalent.
    import contextlib
    from unittest.mock import patch

    output = tmp_path / "out"
    output.mkdir()
    (output / "summary.json").write_text('{"n_cases":1}', encoding="utf-8")
    archive = tmp_path / "out.critical.zip"
    request = {
        "operation": "critical",
        "request_id": "stable",
        "run_dir": str(output),
        "path": str(archive),
        "allowed_paths": [str(archive)],
        "critical_names": ["summary.json"],
        "max_unpacked_bytes": 1024,
        "max_archive_bytes": 1024,
    }
    # No network/GPU calls; relax only the fixed /content guard in this test.
    code = render_kernel_reader(request)
    # Path.is_relative_to accepts the actual temporary parent without changing source code.
    with patch.object(Path, "is_relative_to", return_value=True):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, {})
        first = (archive.stat().st_mtime_ns, archive.read_bytes())
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, {})
    assert (archive.stat().st_mtime_ns, archive.read_bytes()) == first
    assert archive.with_name(archive.name + ".sources.json").is_file()


def test_public_kernel_probe_has_bounded_timeout_and_private_output(monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=json.dumps(
                {
                    "health_code": "remote_busy",
                    "execution_state": "busy",
                    "token": "must_not_expose",
                    "url": "must_not_expose",
                }
            ),
        )

    monkeypatch.setattr("experiments.runners.artifact_transport.subprocess.run", run)
    health = probe_existing_kernel("owned-a", timeout=0.25)
    assert health == {"health_code": "remote_busy", "execution_state": "busy"}
    assert calls[0][1]["timeout"] == 0.25
    assert calls[0][1]["capture_output"] is True
    assert calls[0][0][1] == "-c"


def test_public_kernel_probe_timeout_fails_closed(monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr("experiments.runners.artifact_transport.subprocess.run", run)
    assert probe_existing_kernel("owned-a", timeout=0.1)["health_code"] == "probe_unavailable"


@pytest.mark.parametrize("state", ["idle", "busy"])
def test_health_helper_reads_actual_kernel_and_never_prints_credentials(monkeypatch, state):
    import contextlib
    import sys
    import types
    import urllib.request

    fake_store = types.ModuleType("colab_cli.state")
    connection = types.SimpleNamespace(
        name="owned-a",
        kernel_id="exact-kernel",
        running="stale local busy",
        token="private-token",
        url="https://runtime.invalid",
    )
    fake_store.StateStore = lambda: types.SimpleNamespace(get=lambda name: connection)
    monkeypatch.setitem(sys.modules, "colab_cli", types.ModuleType("colab_cli"))
    monkeypatch.setitem(sys.modules, "colab_cli.state", fake_store)

    def urlopen(request, *, timeout):
        assert timeout == 1.0
        assert "/api/kernels/exact-kernel?" in request.full_url
        assert "colab-runtime-proxy-token=" in request.full_url
        return io.BytesIO(json.dumps({"id": "exact-kernel", "execution_state": state}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        exec(render_kernel_health_probe("owned-a", 1.0), {})
    assert "private-token" not in captured.getvalue()
    assert "runtime.invalid" not in captured.getvalue()
    health = json.loads(captured.getvalue())
    assert health["health_code"] == "remote_" + state
    assert health["local_running"] is True
