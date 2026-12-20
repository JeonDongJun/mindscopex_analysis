"""Read-only evidence that a CLI websocket failed before bootstrap submission.

Missing files or an idle kernel alone never establish non-execution. This
requires the original traceback to point into a source-verified initialization
call whose exception path cannot reach the bootstrap loop. It verifies frozen
local inputs and two exact, healthy, read-only remote observations as well.

No state/queue writes, cell execution, process signals, allocation or retries.
Even a positive diagnosis does NOT authorize or declare readiness for retry.
Recorded observations are caller-supplied evidence, not signed server receipts.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
import re
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath

FINGERPRINT_FILES = (
    "config.toml", "launcher_manifest.json", "source.zip", "remote_bootstrap.py",
    "remote_exec.log",
)
REQUIRED_ABSENT = ("run_dir", "archive", "fallback_archive", "job_log", "progress", "summary")
INIT_CODE = "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')"
HEX = re.compile(r"[0-9a-f]{64}\Z")
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")


class UnstartedEvidenceError(ValueError):
    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


def require(condition, code):
    if not condition:
        raise UnstartedEvidenceError(code)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def fingerprints(run):
    return {name: sha256_bytes((run / name).read_bytes()) for name in FINGERPRINT_FILES}


def normalized_path(value):
    require(isinstance(value, str) and value and "\x00" not in value,
            "invalid_path_evidence")
    result = value.replace("\\", "/")
    match = re.match(r"/mnt/([a-zA-Z])/(.*)", result)
    if match:
        result = match[1].lower() + ":/" + match[2]
    elif re.match(r"[a-zA-Z]:/", result):
        result = result[0].lower() + result[1:]
    return result.rstrip("/")


def runtime_call(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "runtime"
            and node.func.attr == "execute_code")


def cli_execution_boundary(source):
    """Verify initialization precedes submission and its error exits unconditionally."""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "exec_command"]
    require(len(functions) == 1, "cli_exec_function_missing")
    function = functions[0]
    calls = sorted((n for n in ast.walk(function) if runtime_call(n)), key=lambda n: n.lineno)
    require(len(calls) == 2 and len(calls[0].args) == 1
            and isinstance(calls[0].args[0], ast.Constant)
            and calls[0].args[0].value == INIT_CODE
            and calls[1].args and isinstance(calls[1].args[0], ast.Name)
            and calls[1].args[0].id == "code", "cli_execution_boundary_unverified")
    initializers = [node for node in function.body if isinstance(node, ast.Try)
                    and any(child is calls[0] for part in node.body for child in ast.walk(part))]
    submissions = [node for node in function.body if isinstance(node, ast.Try)
                   and any(child is calls[1] for part in node.body for child in ast.walk(part))]
    require(len(initializers) == len(submissions) == 1, "cli_execution_boundary_unverified")
    init, submit = initializers[0], submissions[0]
    require(function.body.index(init) < function.body.index(submit)
            and init.end_lineno < submit.lineno and not init.orelse and not init.finalbody
            and len(init.handlers) == 1 and init.handlers[0].body
            and isinstance(init.handlers[0].body[-1], ast.Raise)
            and not any(runtime_call(n) for n in ast.walk(init.handlers[0]))
            and any(isinstance(n, ast.For) and any(child is calls[1] for child in ast.walk(n))
                    for n in ast.walk(submit)), "cli_init_error_can_reach_submission")
    return {"initialization_call_line": calls[0].lineno,
            "bootstrap_try_line": submit.lineno, "bootstrap_submission_line": calls[1].lineno}


def render_archived_bootstrap(source, payload):
    """Interpret only this renderer's constants/f-string; never execute archive code."""
    tree = ast.parse(source)
    values = {"serialized": json.dumps(payload, ensure_ascii=False, indent=2)}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in (
                "QWEN35_TRANSFORMERS_REVISION", "JLENS_REVISION",
            ):
                values[target.id] = ast.literal_eval(node.value)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "render_bootstrap"]
    require(len(functions) == 1 and len(functions[0].body) == 2
            and isinstance(functions[0].body[0], ast.Assign)
            and isinstance(functions[0].body[1], ast.Return), "source_renderer_unverified")
    assignment = functions[0].body[0]
    require(len(assignment.targets) == 1 and isinstance(assignment.targets[0], ast.Name)
            and assignment.targets[0].id == "serialized", "source_renderer_unverified")
    expected_assignment = ast.parse(
        "serialized = json.dumps(payload, ensure_ascii=False, indent=2)"
    ).body[0]
    require(ast.dump(assignment, include_attributes=False)
            == ast.dump(expected_assignment, include_attributes=False),
            "source_renderer_unverified")
    expression = functions[0].body[1].value
    require(isinstance(expression, ast.JoinedStr), "source_renderer_unverified")
    parts = []
    for part in expression.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            parts.append(part.value)
        elif (isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name)
              and part.value.id in values and part.conversion == -1 and part.format_spec is None):
            parts.append(str(values[part.value.id]))
        else:
            raise UnstartedEvidenceError("source_renderer_unverified")
    return "".join(parts)


def source_proof(run, launch, config):
    payload = launch["payload"]
    job_path = payload.get("job_path")
    require(isinstance(job_path, str) and job_path == f"experiments/jobs/{payload['job']}.py"
            and PurePosixPath(job_path).suffix == ".py" and ".." not in job_path.split("/"),
            "source_job_path_invalid")
    advertised_config = normalized_path(launch.get("config"))
    suffix = "experiments/configs/"
    require(suffix in advertised_config, "source_config_path_invalid")
    config_path = suffix + advertised_config.rsplit(suffix, 1)[1]
    with zipfile.ZipFile(run / "source.zip") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        require(len(names) == len(set(names)) and len(names) <= 20000,
                "source_archive_duplicate_or_oversized")
        require(sum(info.file_size for info in infos) <= 256 * 1024 * 1024,
                "source_archive_oversized")
        require(all(not PurePosixPath(name).is_absolute() and ".." not in name.split("/")
                    and "\\" not in name for name in names), "source_archive_path_invalid")
        required = {config_path, job_path, "experiments/runners/remote_bootstrap.py"}
        require(required.issubset(names), "source_archive_member_missing")
        require(archive.testzip() is None, "source_archive_crc_failed")
        require(archive.read(config_path) == (run / "config.toml").read_bytes(),
                "source_config_bytes_mismatch")
        renderer_bytes = archive.read("experiments/runners/remote_bootstrap.py")
        expected = render_archived_bootstrap(renderer_bytes.decode("utf-8"), payload)
        actual = (run / "remote_bootstrap.py").read_text(encoding="utf-8")
        require(actual == expected.replace("\r\n", "\n"), "original_bootstrap_source_mismatch")
        require(config["run"]["job"] == payload["job"], "source_job_identity_mismatch")
        return {"archived_job_sha256": sha256_bytes(archive.read(job_path)),
                "archived_renderer_sha256": sha256_bytes(renderer_bytes),
                "source_members_crc_verified": len(infos)}


def check_process(process, run, launch):
    require(isinstance(process, dict) and set(process) == {
        "cli_pid", "launcher_pid", "cli_parent_pid", "cli_start_ticks", "launcher_start_ticks",
        "cli_argv", "launcher_argv",
    }, "process_evidence_missing")
    for key in (
        "cli_pid", "launcher_pid", "cli_parent_pid", "cli_start_ticks", "launcher_start_ticks",
    ):
        require(integer(process.get(key), 1), "process_identity_invalid")
    require(process["cli_pid"] != process["launcher_pid"]
            and process["cli_parent_pid"] == process["launcher_pid"], "process_parent_mismatch")
    argv = process.get("cli_argv")
    require(isinstance(argv, list) and len(argv) == 9 and all(isinstance(v, str) for v in argv)
            and not any("://" in v or "\x00" in v or "?" in v for v in argv)
            and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", PurePosixPath(argv[0]).name)
            and PurePosixPath(argv[1]).name in ("colab", "colab.exe")
            and argv[2:5] == ["exec", "-s", launch["session"]]
            and argv[5] == "--timeout" and argv[7] == "-f"
            and normalized_path(argv[8]) == normalized_path(str(run / "remote_bootstrap.py")),
            "cli_argv_mismatch")
    try:
        timeout = float(argv[6])
    except (ValueError, TypeError):
        raise UnstartedEvidenceError("cli_timeout_invalid") from None
    require(math.isfinite(timeout) and timeout > 0, "cli_timeout_invalid")
    parent = process.get("launcher_argv")
    require(isinstance(parent, list) and len(parent) >= 6
            and all(isinstance(v, str) for v in parent)
            and not any("://" in v or "\x00" in v or "?" in v for v in parent)
            and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", PurePosixPath(parent[0]).name)
            and normalized_path(parent[1]).endswith("/experiments/runners/launch_colab.py")
            and normalized_path(parent[2]) == normalized_path(launch["config"])
            and parent[3:6] == ["--session", launch["session"], "--keep"],
            "launcher_argv_mismatch")
    allowed = {"--exec-timeout", "--collection-timeout", "--transfer-timeout",
               "--allocation-attempts", "--allocation-retry-delay"}
    extra = parent[6:]
    require(len(extra) % 2 == 0, "launcher_argv_unexpected")
    for flag, number in zip(extra[::2], extra[1::2], strict=True):
        require(flag in allowed, "launcher_argv_unexpected")
        try:
            numeric = float(number)
        except ValueError:
            raise UnstartedEvidenceError("launcher_argv_unexpected") from None
        require(math.isfinite(numeric) and numeric >= 0, "launcher_argv_unexpected")


def observation_time(value):
    require(isinstance(value, str), "observation_timestamp_invalid")
    parsed = dt.datetime.fromisoformat(value)
    require(parsed.tzinfo is not None and parsed.utcoffset() == dt.timedelta(0),
            "observation_timestamp_invalid")
    return parsed.astimezone(dt.UTC)


def check_cli_source_binding(cli_source_path, process):
    source = normalized_path(str(Path(cli_source_path).resolve()))
    interpreter = normalized_path(process["cli_argv"][0])
    require(source.endswith("/site-packages/colab_cli/commands/execution.py"),
            "cli_source_environment_unbound")
    parts = interpreter.rsplit("/", 2)
    require(len(parts) == 3 and parts[1] in ("bin", "Scripts"),
            "cli_source_environment_unbound")
    directories = ("/lib/", "/Lib/") if parts[1] == "Scripts" else ("/lib/",)
    require(any(source.startswith(parts[0] + directory) for directory in directories),
            "cli_source_environment_unbound")


def verify_unstarted_execution(run_dir, cli_source_path, evidence, *, expected_session=None,
                              now=None, max_age_seconds=300):
    """Local-only verification. Raises safe reason codes; never mutates evidence."""
    try:
        return _verify(run_dir, cli_source_path, evidence, expected_session=expected_session,
                       now=now, max_age_seconds=max_age_seconds)
    except UnstartedEvidenceError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile,
            SyntaxError, RuntimeError):
        raise UnstartedEvidenceError("evidence_unreadable_or_malformed") from None


def _verify(run_dir, cli_source_path, evidence, *, expected_session, now, max_age_seconds):
    run = Path(run_dir).resolve()
    require(isinstance(evidence, dict) and evidence.get("schema_version") == 1
            and type(evidence.get("schema_version")) is int, "evidence_schema_invalid")
    require(type(max_age_seconds) in (int, float) and math.isfinite(max_age_seconds)
            and 0 < max_age_seconds <= 3600, "evidence_age_limit_invalid")
    actual_fingerprints = fingerprints(run)
    require(evidence.get("fingerprints") == actual_fingerprints, "original_fingerprint_mismatch")
    launch = json.loads((run / "launcher_manifest.json").read_bytes())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    require(isinstance(launch, dict) and isinstance(launch.get("payload"), dict)
            and isinstance(config.get("run"), dict), "run_identity_invalid")
    payload = launch["payload"]
    name, job, session = payload.get("run_name"), payload.get("job"), launch.get("session")
    require(all(isinstance(v, str) and SAFE_NAME.fullmatch(v) for v in (name, job, session))
            and config["run"].get("name") == name and config["run"].get("job") == job
            and payload.get("source") == "archive" and launch.get("keep_session") is True,
            "run_identity_invalid")
    require(expected_session in (None, session) and evidence.get("session") == session
            and evidence.get("run_name") == name and evidence.get("job") == job,
            "evidence_run_identity_mismatch")
    require(payload.get("remote_output_root") == "/content/mindscopex_artifacts"
            and payload.get("remote_config_path") == f"/content/{name}_config.toml"
            and payload.get("remote_source_archive") == f"/content/{name}_source.zip",
            "remote_paths_unverified")
    check_process(evidence.get("process"), run, launch)
    check_cli_source_binding(cli_source_path, evidence["process"])
    source = Path(cli_source_path).read_bytes()
    require(evidence.get("cli_source_sha256") == sha256_bytes(source), "cli_source_sha_mismatch")
    boundary = cli_execution_boundary(source.decode("utf-8"))
    proof = source_proof(run, launch, config)
    log = (run / "remote_exec.log").read_text(encoding="utf-8")
    require(not re.search(r"\bJOB_FAILED\b|^DONE\b|^REMOTE_ARTIFACT_ZIP=|\[colab\] Executing cell",
                          log, re.MULTILINE), "remote_execution_evidence_present")
    require("RuntimeError: Connection was lost." in log
            and "runtime.execute_code(" in log and "os.makedirs('/content'" in log,
            "initialization_disconnect_trace_missing")
    frames = [int(v) for v in re.findall(
        r"colab_cli/commands/execution\.py:(\d+)\s+in\s+exec_command", log)]
    require(boundary["initialization_call_line"] in frames
            and all(v < boundary["bootstrap_try_line"] for v in frames),
            "trace_not_exclusive_to_initialization")
    for local in ("artifacts.zip", "collection_receipt.json"):
        require(not (run / local).exists(), "local_remote_outputs_present")
    artifacts = run / "artifacts"
    require(not artifacts.exists() or not any(artifacts.iterdir()), "local_remote_outputs_present")
    if (run / "exec_status.json").exists():
        status = json.loads((run / "exec_status.json").read_bytes())
        require(isinstance(status, dict) and integer(status.get("returncode"), -100000)
                and status["returncode"] != 0 and status.get("failure_codes") == []
                and status.get("done_marker_seen") is False
                and status.get("archive_sha256") is None, "original_exec_status_not_transport_only")
    observations = evidence.get("observations")
    require(isinstance(observations, list) and len(observations) == 2, "two_observations_required")
    observed_times, kernel_hashes, request_ids = [], [], []
    now = now or dt.datetime.now(dt.UTC)
    require(isinstance(now, dt.datetime) and now.tzinfo is not None, "verification_time_invalid")
    for item in observations:
        require(isinstance(item, dict) and set(item) == {
            "checked_at_utc", "session", "run_name", "kernel_id_sha256", "health", "contents",
            "request_id",
        } and item.get("session") == session
                and item.get("run_name") == name, "observation_identity_mismatch")
        timestamp = observation_time(item.get("checked_at_utc"))
        age = (now.astimezone(dt.UTC) - timestamp).total_seconds()
        require(0 <= age <= max_age_seconds, "observation_stale_or_future")
        observed_times.append(timestamp)
        kernel = item.get("kernel_id_sha256")
        require(isinstance(kernel, str) and HEX.fullmatch(kernel), "kernel_fingerprint_invalid")
        kernel_hashes.append(kernel)
        request_id = item.get("request_id")
        require(isinstance(request_id, str) and re.fullmatch(r"[0-9a-f]{32}", request_id),
                "observation_request_id_invalid")
        request_ids.append(request_id)
        health = item.get("health")
        require(isinstance(health, dict) and set(health) == {
            "kernel_matches", "execution_state", "local_running",
        } and health.get("kernel_matches") is True
                and health.get("execution_state") == "idle"
                and health.get("local_running") is False, "exact_remote_idle_required")
        contents = item.get("contents")
        require(isinstance(contents, dict) and set(contents) in (
            set(REQUIRED_ABSENT), set(REQUIRED_ABSENT) | {"bootstrap"},
        ), "remote_absence_evidence_missing")
        for key in contents:
            record = contents.get(key)
            require(isinstance(record, dict) and set(record) == {"http_status"}
                    and type(record.get("http_status")) is int
                    and record["http_status"] == 404, "remote_output_absence_unverified")
    require(kernel_hashes[0] == kernel_hashes[1] and request_ids[0] != request_ids[1]
            and (observed_times[1] - observed_times[0]).total_seconds() >= 1,
            "observations_not_independent_or_same_kernel")
    return {"status": "verified_pre_bootstrap_websocket_failure", "model_bootstrap_reached": False,
            "current_cli_bootstrap_submission_reached": False,
            "run_name": name, "job": job, "session": session,
            "ready_for_retry": False, "retry_authorized": False,
            "original_failure_preserved": True, "remote_reads_only": True,
            "original_cli_returncode": (status["returncode"]
                                        if (run / "exec_status.json").exists() else None),
            "cli_source_sha256": sha256_bytes(source), "cli_source_boundary": boundary,
            "evidence_fingerprints": actual_fingerprints, **proof,
            "remote_observations": 2, "recorded_remote_evidence_signed": False,
            "physical_remote_absence_proven": False, "cli_source_environment_bound": True,
            "limitations": ["caller_supplied_observations_are_not_signed_server_receipts",
                            "old_controller_terminal_state_and_process_exit_are_separate_gates",
                            "no_claim_about_other_prior_callers_or_physical_filesystem_absence",
                            "missing_artifacts_or_bootstrap_404_alone_are_not_proof"]}


def process_snapshot(cli_pid, launcher_pid):
    require(os.name == "posix" and integer(cli_pid, 1) and integer(launcher_pid, 1),
            "live_probe_requires_linux_exact_pids")
    result = {"cli_pid": cli_pid, "launcher_pid": launcher_pid}
    for role, pid in (("cli", cli_pid), ("launcher", launcher_pid)):
        base = Path("/proc") / str(pid)
        argv = base.joinpath("cmdline").read_bytes().split(b"\x00")
        result[role + "_argv"] = [v.decode("utf-8") for v in argv if v]
        fields = base.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        result[role + "_start_ticks"] = int(fields[19])
        if role == "cli":
            result["cli_parent_pid"] = int(fields[1])
    return result


def capture_readonly_evidence(run_dir, cli_source_path, *, cli_pid, launcher_pid, timeout=8,
                              probe_gap_seconds=2):
    """Exact cache read + two GET-only observations. No sync/status/execute calls."""
    require(type(timeout) in (int, float) and 0 < timeout <= 10
            and type(probe_gap_seconds) in (int, float) and 1 <= probe_gap_seconds <= 10,
            "live_probe_bounds_invalid")
    from colab_cli.state import StateStore

    run = Path(run_dir).resolve()
    launch = json.loads((run / "launcher_manifest.json").read_bytes())
    payload, session = launch["payload"], launch["session"]
    require(isinstance(payload, dict) and isinstance(session, str)
            and SAFE_NAME.fullmatch(session)
            and isinstance(payload.get("run_name"), str)
            and SAFE_NAME.fullmatch(payload["run_name"])
            and payload.get("remote_output_root") == "/content/mindscopex_artifacts",
            "live_run_identity_invalid")
    process = process_snapshot(cli_pid, launcher_pid)
    check_process(process, run, launch)
    evidence = {"schema_version": 1, "session": session, "run_name": payload["run_name"],
                "job": payload["job"], "fingerprints": fingerprints(run),
                "cli_source_sha256": sha256_bytes(Path(cli_source_path).read_bytes()),
                "process": process, "observations": []}
    remote_dir = payload["remote_output_root"].rstrip("/") + "/" + payload["run_name"]
    paths = {"run_dir": remote_dir, "archive": remote_dir + ".zip",
             "fallback_archive": "/content/" + payload["run_name"] + "_artifacts.zip",
             "job_log": remote_dir + "/job.log", "progress": remote_dir + "/progress.json",
             "summary": remote_dir + "/summary.json"}
    store = StateStore()
    for index in range(2):
        if index:
            time.sleep(probe_gap_seconds)
        state = store.get(session)
        require(state is not None and state.name == session and isinstance(state.kernel_id, str)
                and SAFE_NAME.fullmatch(state.kernel_id), "live_exact_session_missing")
        address = urllib.parse.urlsplit(state.url)
        require(address.scheme == "https" and address.netloc and state.token,
                "live_connection_metadata_invalid")
        headers = {"Authorization": "token " + state.token,
                   "X-Colab-Runtime-Proxy-Token": state.token,
                   "X-Colab-Client-Agent": "colab-cli"}

        def read(path):
            query = urllib.parse.urlencode({"authuser": "0", "content": "0",
                                            "colab-runtime-proxy-token": state.token})
            request = urllib.request.Request(state.url.rstrip("/") + path + "?" + query,
                                             headers=headers, method="GET")
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    http_status = response.status
                    body = response.read(65537)
                require(integer(http_status, 100) and http_status <= 599,
                        "live_response_status_invalid")
                require(len(body) <= 65536, "live_response_oversized")
                # A body-supplied `http_status` is not transport provenance.
                return {"http_status": http_status, "data": json.loads(body)}
            except urllib.error.HTTPError as error:
                return {"http_status": error.code}
            except UnstartedEvidenceError:
                raise
            except Exception as error:
                return {"error_class": type(error).__name__}

        kernel_response = read("/api/kernels/" + state.kernel_id)
        kernel = kernel_response.get("data", {})
        if not isinstance(kernel, dict):
            kernel = {}
        contents = {}
        for key, path in paths.items():
            data = read("/api/contents/" + path.lstrip("/"))
            contents[key] = ({"http_status": data["http_status"]}
                             if isinstance(data, dict) and "http_status" in data
                             else {"error_class": data.get("error_class", "remote_file_present")})
        evidence["observations"].append({
            "checked_at_utc": dt.datetime.now(dt.UTC).isoformat(), "session": session,
            "run_name": payload["run_name"], "request_id": uuid.uuid4().hex,
            "kernel_id_sha256": sha256_bytes(state.kernel_id.encode()),
            "health": {"kernel_matches": kernel.get("id") == state.kernel_id,
                       "execution_state": kernel.get("execution_state"),
                       "local_running": bool(state.running)}, "contents": contents,
        })
    require(process_snapshot(cli_pid, launcher_pid) == process, "live_process_changed_during_probe")
    require(fingerprints(run) == evidence["fingerprints"], "live_inputs_changed_during_probe")
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cli-source", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--evidence", type=Path)
    group.add_argument("--probe-live", action="store_true")
    parser.add_argument("--session")
    parser.add_argument("--cli-pid", type=int)
    parser.add_argument("--launcher-pid", type=int)
    parser.add_argument("--include-evidence", action="store_true",
                        help="Print safe GET/process evidence to stdout; no file writes.")
    args = parser.parse_args(argv)
    try:
        evidence = (capture_readonly_evidence(args.run_dir, args.cli_source,
                                             cli_pid=args.cli_pid, launcher_pid=args.launcher_pid)
                    if args.probe_live else json.loads(args.evidence.read_bytes()))
        result = verify_unstarted_execution(args.run_dir, args.cli_source, evidence,
                                            expected_session=args.session)
        if args.include_evidence:
            # Expose only our strict schema, never arbitrary fields from a supplied JSON.
            result["safe_evidence"] = {key: evidence[key] for key in (
                "schema_version", "session", "run_name", "job", "fingerprints",
                "cli_source_sha256", "process", "observations",
            )}
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (UnstartedEvidenceError, OSError, ValueError, KeyError, TypeError) as error:
        code = (error.reason_code if isinstance(error, UnstartedEvidenceError)
                else "evidence_unreadable")
        print(json.dumps({"status": "unverified", "reason_code": code,
                          "ready_for_retry": False, "retry_authorized": False}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
