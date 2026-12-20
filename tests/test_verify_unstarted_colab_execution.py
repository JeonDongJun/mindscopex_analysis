from __future__ import annotations

import copy
import datetime as dt
import hashlib
import io
import json
import sys
import types
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import pytest

from experiments.runners.remote_bootstrap import render_bootstrap
from scripts import verify_unstarted_colab_execution as verifier

CLI_SOURCE = '''def exec_command(runtime, codes):
    try:
        runtime.execute_code(
            "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')"
        )
    except Exception as e:
        raise e
    try:
        for code in codes:
            runtime.execute_code(code)
    except Exception as e:
        raise e
'''
NAME = "fixture_unstarted"
SESSION = "fixture-owned-a"
JOB = "sae_precision_bridge"
NOW = dt.datetime(2026, 10, 6, 14, 0, 0, tzinfo=dt.UTC)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def repack(case, members=None):
    if members is None:
        members = case["members"]
    with zipfile.ZipFile(case["run"] / "source.zip", "w", zipfile.ZIP_STORED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)


def repin(case):
    case["evidence"]["fingerprints"] = verifier.fingerprints(case["run"])
    case["evidence"]["cli_source_sha256"] = hashlib.sha256(case["cli"].read_bytes()).hexdigest()


@pytest.fixture
def case(tmp_path):
    run = tmp_path / "results/runs" / NAME
    run.mkdir(parents=True)
    config_path = tmp_path / "experiments/configs/fixture.toml"
    config = ('[run]\nname="fixture_unstarted"\njob="sae_precision_bridge"\n'
              '[model]\nid="fixture/model"\nlayer=55\n')
    payload = {"run_name": NAME, "job": JOB, "job_path": f"experiments/jobs/{JOB}.py",
               "source": "archive", "remote_repo_dir": "/content/mindscopex_analysis",
               "remote_output_root": "/content/mindscopex_artifacts",
               "remote_config_path": f"/content/{NAME}_config.toml",
               "remote_source_archive": f"/content/{NAME}_source.zip",
               "repo_url": "https://example.invalid/research", "repo_ref": "fixture"}
    launch = {"session": SESSION, "config": str(config_path), "keep_session": True,
              "payload": payload}
    (run / "config.toml").write_text(config, encoding="utf8")
    write_json(run / "launcher_manifest.json", launch)
    (run / "remote_bootstrap.py").write_text(render_bootstrap(payload), encoding="utf8")
    log = ('/installed/colab_cli/commands/execution.py:3 in exec_command\n'
           'runtime.execute_code("import os; os.makedirs(\'/content\', exist_ok=True); '
           'os.chdir(\'/content\')")\nRuntimeError: Connection was lost.\n')
    (run / "remote_exec.log").write_text(log, encoding="utf8")
    write_json(run / "exec_status.json", {"returncode": 1, "failure_codes": [],
               "done_marker_seen": False, "archive_sha256": None})
    cli = tmp_path / "cli/lib/python3.12/site-packages/colab_cli/commands/execution.py"
    cli.parent.mkdir(parents=True)
    cli.write_text(CLI_SOURCE, encoding="utf8")
    members = {"experiments/configs/fixture.toml": (run / "config.toml").read_bytes(),
               payload["job_path"]: b"# frozen job, never executed in this test\n",
               "experiments/runners/remote_bootstrap.py": Path(
                   "experiments/runners/remote_bootstrap.py").read_bytes()}
    value = {"run": run, "cli": cli, "members": members, "launch": launch}
    repack(value)
    process = {"cli_pid": 201, "launcher_pid": 200, "cli_parent_pid": 200,
               "cli_start_ticks": 2010, "launcher_start_ticks": 2000,
               "cli_argv": [str(tmp_path / "cli/bin/python").replace("\\", "/"),
                            str(tmp_path / "cli/bin/colab").replace("\\", "/"),
                            "exec", "-s", SESSION,
                            "--timeout", "1260.0", "-f", str(run / "remote_bootstrap.py")],
               "launcher_argv": ["/env/bin/python3", str(tmp_path /
                                    "experiments/runners/launch_colab.py"), str(config_path),
                                 "--session", SESSION, "--keep", "--exec-timeout", "1260.0"]}
    observations = [{"checked_at_utc": (NOW - dt.timedelta(seconds=10 - 2 * i)).isoformat(),
                     "session": SESSION, "run_name": NAME,
                     "kernel_id_sha256": hashlib.sha256(b"one-exact-kernel").hexdigest(),
                     "request_id": str(i + 1) * 32,
                     "health": {"kernel_matches": True, "execution_state": "idle",
                                "local_running": False},
                     "contents": {name: {"http_status": 404}
                                  for name in verifier.REQUIRED_ABSENT}}
                    for i in range(2)]
    value["evidence"] = {"schema_version": 1, "run_name": NAME, "job": JOB,
                         "session": SESSION, "process": process, "observations": observations}
    repin(value)
    return value


def verify(case, **kwargs):
    return verifier.verify_unstarted_execution(case["run"], case["cli"], case["evidence"],
                                               now=NOW, expected_session=SESSION, **kwargs)


def snapshot(case):
    return {str(path.relative_to(case["run"].parents[2])): path.read_bytes()
            for path in case["run"].parents[2].rglob("*") if path.is_file()}


def test_positive_requires_full_combination_but_never_authorizes_retry_or_changes_inputs(case):
    before, evidence = snapshot(case), copy.deepcopy(case["evidence"])
    result = verify(case)
    assert result["status"] == "verified_pre_bootstrap_websocket_failure"
    assert result["model_bootstrap_reached"] is False
    assert result["ready_for_retry"] is False and result["retry_authorized"] is False
    assert result["original_failure_preserved"] is True
    assert result["original_cli_returncode"] == 1
    assert result["remote_reads_only"] is True and result["remote_observations"] == 2
    assert result["recorded_remote_evidence_signed"] is False
    assert snapshot(case) == before and case["evidence"] == evidence
    assert str(case["run"]) not in json.dumps(result)
    assert "missing_artifacts_or_bootstrap_404_alone_are_not_proof" in result["limitations"]


@pytest.mark.parametrize("changed", verifier.FINGERPRINT_FILES)
def test_original_fingerprints_changed_after_probe_are_not_unstarted_proof(case, changed):
    with (case["run"] / changed).open("ab") as target:
        target.write(b"\n ")
    with pytest.raises(verifier.UnstartedEvidenceError, match="original_fingerprint_mismatch"):
        verify(case)


@pytest.mark.parametrize("mutation", [
    lambda e: e.update(session="somebody-elses-session"),
    lambda e: e.update(run_name="another-run"),
    lambda e: e.update(job="another-job"),
    lambda e: e.update(schema_version=True),
    lambda e: e.update(cli_source_sha256="0" * 64),
    lambda e: e.update(observations=[]),
    lambda e: e.update(observations=e["observations"][:1]),
    lambda e: e["observations"].append(copy.deepcopy(e["observations"][0])),
    lambda e: e["observations"][1].update(session="other"),
    lambda e: e["observations"][1].update(run_name="other"),
    lambda e: e["observations"][1].update(kernel_id_sha256="f" * 64),
    lambda e: e["observations"][1].update(kernel_id_sha256="not-a-hash"),
    lambda e: e["observations"][1].update(request_id=e["observations"][0]["request_id"]),
    lambda e: e["observations"][1].update(checked_at_utc=e["observations"][0]["checked_at_utc"]),
    lambda e: e["observations"][1].update(checked_at_utc=NOW.isoformat().removesuffix("+00:00")),
    lambda e: e["observations"][1].update(checked_at_utc="2026-10-06T14:00:02+00:00"),
    lambda e: e["observations"][0].update(checked_at_utc="2026-10-06T13:00:00+00:00"),
    lambda e: e["observations"][1]["health"].update(execution_state="busy"),
    lambda e: e["observations"][1]["health"].update(kernel_matches=False),
    lambda e: e["observations"][1]["health"].update(kernel_matches=1),
    lambda e: e["observations"][1]["health"].update(local_running=True),
    lambda e: e["observations"][1]["health"].update(local_running=0),
    lambda e: e["observations"][1].update(contents={"bootstrap": {"http_status": 404}}),
    lambda e: e["observations"][1]["contents"].pop("summary"),
    lambda e: e["observations"][1]["contents"]["run_dir"].update(http_status=200),
    lambda e: e["observations"][1]["contents"]["progress"].update(http_status="404"),
    lambda e: e["observations"][1]["contents"]["archive"].update(error_class="TimeoutError"),
])
def test_incomplete_or_wrong_identity_observations_never_pass(case, mutation):
    mutation(case["evidence"])
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("marker", [
    "DONE precision bridge: completed\n", "REMOTE_ARTIFACT_ZIP=/content/old.zip\n",
    "JOB_FAILED returncode=1\n", "[colab] Executing cell 1/1\n",
    "/installed/colab_cli/commands/execution.py:8 in exec_command\n",
])
def test_actual_bootstrap_submission_or_outputs_disconnect_not_classified_unstarted(case, marker):
    with (case["run"] / "remote_exec.log").open("a", encoding="utf8") as out:
        out.write(marker)
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("log", [
    "RuntimeError: Connection was lost.\n", "404: remote_bootstrap.py missing\n",
    "FileNotFoundError: cwd unavailable\nos.getcwd()\n",
    "model inference started\nRuntimeError: Connection was lost.\n",
    "/installed/colab_cli/commands/execution.py:8 in exec_command\n"
    "runtime.execute_code(code)\nRuntimeError: Connection was lost.\n",
])
def test_missing_artifacts_idle_or_other_error_alone_never_prove_not_started(case, log):
    (case["run"] / "remote_exec.log").write_text(log, encoding="utf8")
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("name", ["artifacts.zip", "collection_receipt.json",
                                  "artifacts/progress.json", "artifacts/job.log"])
def test_local_saved_remote_evidence_blocks_unstarted_even_with_two_404s(case, name):
    path = case["run"] / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"retained earlier output")
    with pytest.raises(verifier.UnstartedEvidenceError, match="local_remote_outputs_present"):
        verify(case)


@pytest.mark.parametrize("field,value", [
    ("returncode", 0), ("returncode", True), ("failure_codes", ["job_failed"]),
    ("done_marker_seen", True), ("done_marker_seen", 0), ("archive_sha256", "a" * 64),
])
def test_original_failure_must_be_preserved_transport_failure_not_success_or_compute_failure(
        case, field, value):
    status = json.loads((case["run"] / "exec_status.json").read_bytes())
    status[field] = value
    write_json(case["run"] / "exec_status.json", status)
    with pytest.raises(verifier.UnstartedEvidenceError,
                       match="original_exec_status_not_transport_only"):
        verify(case)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(cli_pid=True), lambda p: p.update(cli_pid=0),
    lambda p: p.update(launcher_pid=p["cli_pid"]),
    lambda p: p.update(cli_parent_pid=999), lambda p: p.update(cli_start_ticks=0),
    lambda p: p["cli_argv"].__setitem__(4, "other-session"),
    lambda p: p["cli_argv"].__setitem__(8, "/other/remote_bootstrap.py"),
    lambda p: p["cli_argv"].__setitem__(6, "nan"),
    lambda p: p["cli_argv"].append("--injected"),
    lambda p: p["launcher_argv"].__setitem__(4, "other-session"),
    lambda p: p["launcher_argv"].__setitem__(2, "another-config.toml"),
    lambda p: p["launcher_argv"].__setitem__(6, "--allocate-new"),
    lambda p: p["launcher_argv"].__setitem__(7, "inf"),
])
def test_wrong_session_pid_parent_or_argv_cannot_pass(case, mutation):
    mutation(case["evidence"]["process"])
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("source", [
    CLI_SOURCE.replace("raise e", "pass", 1),
    CLI_SOURCE.replace("import os; os.makedirs", "different; os.makedirs"),
    CLI_SOURCE.replace("runtime.execute_code(code)", "runtime.execute_code('bootstrap')"),
    CLI_SOURCE + "\ndef exec_command():\n    pass\n",
    "def other_function():\n    pass\n",
])
def test_cli_source_boundary_unverified_or_error_falls_through_to_bootstrap_refused(case, source):
    case["cli"].write_text(source, encoding="utf8")
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("mutation", ["missing_job", "missing_renderer", "config_bytes",
                                    "path_traversal", "duplicate"])
def test_archived_source_and_original_configuration_must_match_exactly(case, mutation):
    members = dict(case["members"])
    if mutation == "missing_job":
        members.pop(f"experiments/jobs/{JOB}.py")
    elif mutation == "missing_renderer":
        members.pop("experiments/runners/remote_bootstrap.py")
    elif mutation == "config_bytes":
        members["experiments/configs/fixture.toml"] += b"\n# changed frozen source"
    elif mutation == "path_traversal":
        members["../escape.py"] = b"# not extracted"
    repack(case, members)
    if mutation == "duplicate":
        with pytest.warns(UserWarning), zipfile.ZipFile(case["run"] / "source.zip", "a") as archive:
            archive.writestr("experiments/configs/fixture.toml", b"duplicate")
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


def test_actual_bootstrap_bytes_cannot_be_replaced_with_unrelated_code(case):
    (case["run"] / "remote_bootstrap.py").write_text("print('different')\n", encoding="utf8")
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError, match="original_bootstrap_source_mismatch"):
        verify(case)


def test_expected_owned_session_is_not_optional_if_operator_specifies_it(case):
    with pytest.raises(verifier.UnstartedEvidenceError, match="evidence_run_identity_mismatch"):
        verifier.verify_unstarted_execution(case["run"], case["cli"], case["evidence"],
                                             now=NOW, expected_session="other-owned-session")


@pytest.mark.parametrize("age", [0, -1, True, float("inf"), float("nan"), 3601])
def test_probe_age_bound_cannot_be_disabled_or_widened_arbitrarily(case, age):
    with pytest.raises(verifier.UnstartedEvidenceError, match="evidence_age_limit_invalid"):
        verify(case, max_age_seconds=age)


def test_malformed_source_errors_are_bounded_codes_without_path_or_exception_message(case):
    case["cli"].write_text("invalid python : super_secret_fake_message", encoding="utf8")
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError) as captured:
        verify(case)
    assert str(captured.value) == "evidence_unreadable_or_malformed"
    assert "super_secret_fake_message" not in str(captured.value)
    assert str(case["run"]) not in str(captured.value)


@pytest.mark.parametrize("section", ["process", "observation", "health", "contents", "record"])
def test_private_or_unknown_fields_in_observation_schema_are_refused(case, section):
    evidence = case["evidence"]
    target = {"process": evidence["process"], "observation": evidence["observations"][0],
              "health": evidence["observations"][0]["health"],
              "contents": evidence["observations"][0]["contents"],
              "record": evidence["observations"][0]["contents"]["progress"]}[section]
    target["authorization"] = "private-test-token"
    with pytest.raises(verifier.UnstartedEvidenceError) as caught:
        verify(case)
    assert "private-test-token" not in str(caught.value)


@pytest.mark.parametrize("bad", ["https://private.invalid/?token=secret", "python?secret",
                                "python\x00private"])
@pytest.mark.parametrize("key", ["cli_argv", "launcher_argv"])
def test_urls_queries_and_nul_in_process_argv_never_get_echoed_or_accepted(case, key, bad):
    case["evidence"]["process"][key][0] = bad
    with pytest.raises(verifier.UnstartedEvidenceError) as caught:
        verify(case)
    assert "secret" not in str(caught.value) and "private" not in str(caught.value)


def test_installed_cli_source_must_be_bound_to_the_actual_interpreter_environment(case):
    case["evidence"]["process"]["cli_argv"][0] = "/different/env/bin/python"
    with pytest.raises(verifier.UnstartedEvidenceError, match="cli_source_environment_unbound"):
        verify(case)


def test_explicit_optional_bootstrap_404_is_not_a_replacement_for_required_outputs(case):
    for item in case["evidence"]["observations"]:
        item["contents"]["bootstrap"] = {"http_status": 404}
    assert verify(case)["current_cli_bootstrap_submission_reached"] is False
    case["evidence"]["observations"][1]["contents"].pop("run_dir")
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.mark.parametrize("seconds", [0.5, -1])
def test_two_observations_require_a_forward_separate_probe(case, seconds):
    first = dt.datetime.fromisoformat(case["evidence"]["observations"][0]["checked_at_utc"])
    case["evidence"]["observations"][1]["checked_at_utc"] = (
        first + dt.timedelta(seconds=seconds)).isoformat()
    with pytest.raises(verifier.UnstartedEvidenceError,
                       match="observations_not_independent_or_same_kernel"):
        verify(case)


def test_original_negative_process_return_is_preserved_and_does_not_authorize_retry(case):
    status = json.loads((case["run"] / "exec_status.json").read_bytes())
    status["returncode"] = -15
    write_json(case["run"] / "exec_status.json", status)
    before = snapshot(case)
    result = verify(case)
    assert result["original_cli_returncode"] == -15
    assert result["ready_for_retry"] is False and result["retry_authorized"] is False
    assert snapshot(case) == before


def test_archive_renderer_is_parsed_without_running_untrusted_archive_code(case, tmp_path):
    sentinel = tmp_path / "must_not_exist"
    source = ("def render_bootstrap(payload):\n    serialized = 'not used'\n"
              f"    return f\"{{open({str(sentinel)!r}, 'w').write('unsafe')}}\"\n")
    members = dict(case["members"])
    members["experiments/runners/remote_bootstrap.py"] = source.encode()
    repack(case, members)
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError, match="source_renderer_unverified"):
        verify(case)
    assert not sentinel.exists()


def test_supplied_model_execution_job_path_cannot_disagree_with_the_advertised_job(case):
    payload = case["launch"]["payload"]
    payload["job_path"] = "experiments/jobs/other_job.py"
    write_json(case["run"] / "launcher_manifest.json", case["launch"])
    (case["run"] / "remote_bootstrap.py").write_text(render_bootstrap(payload), encoding="utf8")
    members = dict(case["members"])
    members[payload["job_path"]] = b"# different submitted model job\n"
    repack(case, members)
    repin(case)
    with pytest.raises(verifier.UnstartedEvidenceError):
        verify(case)


@pytest.fixture
def mocked_live(case, monkeypatch):
    """All process/cache/network observations are synthetic; no real Colab access."""
    calls = {"get": [], "requests": [], "process": [], "sleep": [], "read_limits": []}
    clock = {"now": NOW - dt.timedelta(seconds=10)}

    class Clock(dt.datetime):
        @classmethod
        def now(cls, timezone=None):
            assert timezone is dt.UTC
            return cls.fromisoformat(clock["now"].isoformat())

    monkeypatch.setattr(verifier, "dt", types.SimpleNamespace(
        datetime=Clock, timedelta=dt.timedelta, UTC=dt.UTC))

    def sleep(seconds):
        calls["sleep"].append(seconds)
        clock["now"] += dt.timedelta(seconds=seconds)

    monkeypatch.setattr(verifier.time, "sleep", sleep)
    state = types.SimpleNamespace(name=SESSION, kernel_id="exact-kernel-1", running=False,
                                  url="https://private.invalid/runtime", token="private-test-token")
    module = types.ModuleType("colab_cli.state")

    class Store:
        def get(self, session):
            calls["get"].append(session)
            return state

    module.StateStore = Store
    package = types.ModuleType("colab_cli")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "colab_cli", package)
    monkeypatch.setitem(sys.modules, "colab_cli.state", module)

    def process(cli_pid, launcher_pid):
        calls["process"].append((cli_pid, launcher_pid))
        return copy.deepcopy(case["evidence"]["process"])

    monkeypatch.setattr(verifier, "process_snapshot", process)
    options = {"contents_status": 404, "contents_body": {}, "contents_error": None,
               "kernel_body": {"id": state.kernel_id, "execution_state": "idle"},
               "raw_contents": None}

    class Response(io.BytesIO):
        status = 200

        def read(self, size=-1):
            calls["read_limits"].append(size)
            return super().read(size)

    def urlopen(request, timeout):
        calls["requests"].append((request, timeout))
        if "/api/kernels/" in urllib.parse.urlsplit(request.full_url).path:
            return Response(json.dumps(options["kernel_body"]).encode())
        if options["contents_error"] is not None:
            raise options["contents_error"]
        if options["contents_status"] != 200:
            raise urllib.error.HTTPError(request.full_url, options["contents_status"],
                                         "private-redacted-message", {}, None)
        raw = options["raw_contents"]
        return Response(json.dumps(options["contents_body"]).encode() if raw is None else raw)

    monkeypatch.setattr(verifier.urllib.request, "urlopen", urlopen)

    def capture():
        return verifier.capture_readonly_evidence(case["run"], case["cli"],
                                                 cli_pid=201, launcher_pid=200)

    def check(evidence):
        return verifier.verify_unstarted_execution(
            case["run"], case["cli"], evidence, expected_session=SESSION,
            now=Clock.fromisoformat(NOW.isoformat()))

    return types.SimpleNamespace(calls=calls, state=state, options=options,
                                 capture=capture, check=check)


def test_optional_live_collector_uses_only_two_exact_cache_reads_and_bounded_gets(
        case, mocked_live, capsys):
    before = snapshot(case)
    evidence = mocked_live.capture()
    result = mocked_live.check(evidence)
    assert result["ready_for_retry"] is False and result["retry_authorized"] is False
    assert mocked_live.calls["get"] == [SESSION, SESSION]
    assert mocked_live.calls["process"] == [(201, 200), (201, 200)]
    assert mocked_live.calls["sleep"] == [2]
    assert len(mocked_live.calls["requests"]) == 14
    for request, timeout in mocked_live.calls["requests"]:
        assert request.get_method() == "GET" and request.data is None
        assert 0 < timeout <= 10
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        assert query["content"] == ["0"]
    assert mocked_live.calls["read_limits"] == [65537, 65537]
    assert snapshot(case) == before
    assert capsys.readouterr().out == ""
    assert "private-test-token" not in json.dumps(evidence)
    assert "private.invalid" not in json.dumps(evidence)


@pytest.mark.parametrize("body", [{"http_status": 404}, [], None, {"name": "job.log"}])
def test_http_200_or_malformed_contents_body_is_not_http_404_absence(mocked_live, body):
    mocked_live.options.update(contents_status=200, contents_body=body)
    evidence = mocked_live.capture()
    with pytest.raises(verifier.UnstartedEvidenceError, match="remote_output_absence_unverified"):
        mocked_live.check(evidence)


@pytest.mark.parametrize("error", [TimeoutError("private-test-token"),
                                  OSError("https://private.invalid/secret")])
def test_live_timeout_and_transport_error_are_uncertain_not_absent(mocked_live, error):
    mocked_live.options["contents_error"] = error
    evidence = mocked_live.capture()
    with pytest.raises(verifier.UnstartedEvidenceError) as caught:
        mocked_live.check(evidence)
    assert "private" not in str(caught.value)
    assert "private" not in json.dumps(evidence)


@pytest.mark.parametrize("body", [[], None, {"id": "somebody-elses-kernel",
                                          "execution_state": "idle"},
                                 {"id": "exact-kernel-1", "execution_state": "busy"}])
def test_live_kernel_malformed_mismatch_or_busy_never_proves_prebootstrap_idle(mocked_live, body):
    mocked_live.options["kernel_body"] = body
    evidence = mocked_live.capture()
    with pytest.raises(verifier.UnstartedEvidenceError):
        mocked_live.check(evidence)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_non404_live_http_error_is_not_absence(mocked_live, status):
    mocked_live.options["contents_status"] = status
    evidence = mocked_live.capture()
    with pytest.raises(verifier.UnstartedEvidenceError):
        mocked_live.check(evidence)


def test_live_exact_cached_session_mismatch_rejected_before_any_request(mocked_live):
    mocked_live.state.name = "different-owned-or-unowned-session"
    with pytest.raises(verifier.UnstartedEvidenceError, match="live_exact_session_missing"):
        mocked_live.capture()
    assert mocked_live.calls["requests"] == []


def test_live_process_identity_change_between_probes_is_not_valid_evidence(
        case, mocked_live, monkeypatch):
    calls = []

    def changed(cli_pid, launcher_pid):
        result = copy.deepcopy(case["evidence"]["process"])
        calls.append((cli_pid, launcher_pid))
        if len(calls) > 1:
            result["cli_start_ticks"] += 1
        return result

    monkeypatch.setattr(verifier, "process_snapshot", changed)
    with pytest.raises(verifier.UnstartedEvidenceError, match="live_process_changed_during_probe"):
        mocked_live.capture()


@pytest.mark.parametrize("timeout,gap", [(0, 2), (True, 2), (11, 2), (8, 0), (8, 11), (8, True)])
def test_live_probe_bounds_rejected_before_cache_process_or_network_access(
        case, mocked_live, timeout, gap):
    with pytest.raises(verifier.UnstartedEvidenceError, match="live_probe_bounds_invalid"):
        verifier.capture_readonly_evidence(case["run"], case["cli"], cli_pid=201,
                                           launcher_pid=200, timeout=timeout, probe_gap_seconds=gap)
    assert mocked_live.calls["get"] == [] and mocked_live.calls["process"] == []
    assert mocked_live.calls["requests"] == []


def test_live_response_body_is_bounded_before_json_parsing(mocked_live):
    mocked_live.options.update(contents_status=200, raw_contents=b"x" * 65537)
    with pytest.raises(verifier.UnstartedEvidenceError, match="live_response_oversized"):
        mocked_live.capture()


def test_live_inputs_changing_during_probes_invalidate_collected_evidence(
        case, mocked_live, monkeypatch):
    original = verifier.fingerprints
    calls = []

    def changed(run):
        result = original(run)
        calls.append(run)
        if len(calls) > 1:
            result["config.toml"] = "0" * 64
        return result

    monkeypatch.setattr(verifier, "fingerprints", changed)
    with pytest.raises(verifier.UnstartedEvidenceError, match="live_inputs_changed_during_probe"):
        mocked_live.capture()


def test_live_current_local_running_flag_makes_diagnosis_unverified(mocked_live):
    mocked_live.state.running = True
    evidence = mocked_live.capture()
    with pytest.raises(verifier.UnstartedEvidenceError, match="exact_remote_idle_required"):
        mocked_live.check(evidence)


def test_missing_original_exec_status_is_not_recreated_or_marked_ready(case):
    # Fixture-only deletion; never delete or alter an actual experiment run.
    (case["run"] / "exec_status.json").unlink()
    before = snapshot(case)
    result = verify(case)
    assert result["original_cli_returncode"] is None
    assert result["ready_for_retry"] is False and result["retry_authorized"] is False
    assert snapshot(case) == before


def test_empty_artifact_directory_is_not_claimed_as_physical_remote_absence(case):
    (case["run"] / "artifacts").mkdir()
    result = verify(case)
    assert result["physical_remote_absence_proven"] is False
    limit = "no_claim_about_other_prior_callers_or_physical_filesystem_absence"
    assert limit in result["limitations"]


@pytest.mark.parametrize("include_evidence", [False, True])
def test_default_cli_is_local_only_readonly_and_does_not_echo_arbitrary_evidence_fields(
        case, monkeypatch, capsys, include_evidence):
    supplied = copy.deepcopy(case["evidence"])
    supplied["private_caller_field"] = "super-secret-fake-token"
    evidence_path = case["run"].parents[2] / "supplied_evidence.json"
    write_json(evidence_path, supplied)
    before = snapshot(case)
    original = verifier.verify_unstarted_execution

    def fixed_time(*args, **kwargs):
        return original(*args, now=NOW, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("local-only CLI must never contact or execute remote runtime")

    monkeypatch.setattr(verifier, "verify_unstarted_execution", fixed_time)
    monkeypatch.setattr(verifier, "capture_readonly_evidence", forbidden)
    monkeypatch.setattr(verifier.urllib.request, "urlopen", forbidden)
    argv = ["--run-dir", str(case["run"]), "--cli-source", str(case["cli"]),
            "--session", SESSION, "--evidence", str(evidence_path)]
    if include_evidence:
        argv.append("--include-evidence")
    assert verifier.main(argv) == 0
    output = capsys.readouterr()
    assert output.err == "" and "super-secret-fake-token" not in output.out
    result = json.loads(output.out)
    assert result["retry_authorized"] is False and result["ready_for_retry"] is False
    assert ("safe_evidence" in result) is include_evidence
    assert snapshot(case) == before


def test_cli_malformed_evidence_only_reports_a_bounded_reason_preserving_failure(
        case, capsys):
    evidence_path = case["run"].parents[2] / "private_bad_evidence.json"
    evidence_path.write_text("not JSON; private-test-token", encoding="utf8")
    before = snapshot(case)
    assert verifier.main(["--run-dir", str(case["run"]), "--cli-source", str(case["cli"]),
                          "--evidence", str(evidence_path)]) == 2
    output = capsys.readouterr()
    assert output.err == "" and "private-test-token" not in output.out
    assert str(evidence_path) not in output.out
    assert json.loads(output.out) == {"status": "unverified", "reason_code": "evidence_unreadable",
                                    "ready_for_retry": False, "retry_authorized": False}
    assert snapshot(case) == before


def test_cli_unverified_foreign_session_is_not_ready_and_retains_original_artifacts(
        case, capsys):
    evidence_path = case["run"].parents[2] / "supplied_evidence.json"
    write_json(evidence_path, case["evidence"])
    before = snapshot(case)
    assert verifier.main(["--run-dir", str(case["run"]), "--cli-source", str(case["cli"]),
                          "--session", "foreign-session", "--evidence", str(evidence_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["reason_code"] == "evidence_run_identity_mismatch"
    assert result["ready_for_retry"] is False and result["retry_authorized"] is False
    assert snapshot(case) == before
