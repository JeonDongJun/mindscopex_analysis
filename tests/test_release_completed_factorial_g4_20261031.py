"""All account reads, kernel probes, process inspection and stop calls are mocked."""

import copy
import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import release_completed_factorial_g4_20261031 as release

SESSION = "jfactor1031-b"
NOW = datetime(2026, 10, 31, 18, tzinfo=UTC)


class Processes:
    def __init__(self, paths):
        self.args = {
            100: [release.PYTHON, str(paths.controller), "--watch"],
            101: [release.PYTHON, str(paths.controller), "--launch"],
            102: [release.PYTHON, str(paths.controller), "--credential-watch"],
            500: [
                release.PYTHON,
                "-m",
                "colab_cli.cli",
                "--auth=oauth2",
                "--config",
                "/fixture/colab_sessions.json",
                "keep-alive",
                "fixture-endpoint",
                SESSION,
            ],
        }
        self.tree = {100: [101], 101: [102], 102: []}

    def argv(self, pid):
        return list(self.args[pid])

    def children(self, pid):
        return list(self.tree.get(pid, []))

    def identity(self, pid):
        return {"ppid": {100: 1, 101: 100, 102: 101}.get(pid, 101), "start_ticks": pid * 10}


class Store:
    def __init__(self):
        self.row = {
            "name": SESSION,
            "accelerator": "G4",
            "endpoint": "fixture-endpoint",
            "kernel_id": "fixture-kernel",
            "running": False,
            "url": "https://private.invalid",
            "token": "private-token",
            "keep_alive_pid": 500,
        }

    def get(self, name):
        assert name == SESSION
        return copy.deepcopy(self.row)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")


@pytest.fixture
def workspace(tmp_path):
    paths = release.Paths(root=tmp_path, native=tmp_path / "native", output=tmp_path / "sidecar")
    for name in release.SOURCE_PATHS:
        write_text(tmp_path / name, "# immutable fixture\n")
    worker = "experiments/jobs/lure_mechanism_factorial_v3_20261031.py"
    source_sha = release.sha(tmp_path / worker)
    plan = {
        "sessions": release.SESSIONS,
        "session_prefix": "jfactor1031",
        "adopt_sessions": [],
        "deadline": release.DEADLINE.isoformat(),
        "max_cycles": 12,
        "frozen_worker_sha256": source_sha,
        "frozen_builder_sha256": source_sha,
        "indirect_runtime_sources": {worker: source_sha},
        "protocol": {"model_local_streaming": True},
        "cycles": [],
        "jobs": [],
    }
    state = {
        "supervisor_status": "running",
        "deadline": release.DEADLINE.isoformat(),
        "session_prefix": "jfactor1031",
        "owned_sessions": release.SESSIONS,
        "jobs": {},
        "active_sessions": {},
        "protected_sessions": {},
        "cpu_analysis_active_job_ids": [],
        "cpu_analysis_waiting_job_ids": [],
        "model_local_stream": {
            "schema_version": 1,
            "training_rule": "inverse_relation_composition",
            "reviews": {},
        },
    }
    audited, fake_entries = {}, {}
    for index in range(12):
        dataset = f"experiments/assets/c{index:02d}/cohort.json"
        release.atomic_json(tmp_path / dataset, {"index": index})
        dataset_sha = release.sha(tmp_path / dataset)
        plan["cycles"].append(
            {
                "index": index,
                "dataset_path": dataset,
                "dataset_sha256": dataset_sha,
                "status": "running",
            }
        )
        for mid in sorted(release.MODELS):
            suffix = mid.split("-")[-1].lower() if not mid.endswith("A3B") else "35ba3b"
            name = f"research_20261031_factorial_c{index:02d}_mechanism_discovery_{suffix}"
            config = f"experiments/configs/{name}.toml"
            write_text(
                tmp_path / config,
                (
                    f'[run]\nname="{name}"\njob="lure_mechanism_factorial_v3_20261031"\n'
                    f'[model]\nid="{mid}"\n[probe]\nphase="mechanism_discovery"\n'
                    f'cycle_index={index}\ndataset_path="{dataset}"\ndataset_sha256="{dataset_sha}"\n'
                    f'[provenance]\njob_source_sha256="{source_sha}"\n'
                    f'worker_contract_sources={{"{worker}"="{source_sha}"}}\n'
                    f'indirect_runtime_sources={{"{worker}"="{source_sha}"}}\n'
                ),
            )
            job = {
                "id": name,
                "config": config,
                "model_id": mid,
                "cycle_index": index,
                "dataset_sha256": dataset_sha,
                "phase": "mechanism_discovery",
            }
            plan["jobs"].append(job)
            session = next((s for s, m in release.SLOTS.items() if m == mid), "jfactor1031-d")
            run = tmp_path / "results/runs" / name
            run.mkdir(parents=True)
            (run / "artifacts.zip").write_bytes(f"fully-audited-fixture-{name}".encode())
            (run / "source.zip").write_bytes(b"source independently audited by fake")
            (run / "config.toml").write_bytes((tmp_path / config).read_bytes())
            archive = release.sha(run / "artifacts.zip")
            release.atomic_json(
                run / "collection_status.json",
                {
                    "status": "collected",
                    "scope": "full",
                    "compute_status": "validated_complete",
                    "session": session,
                    "sha256": archive,
                    "crc_verified": True,
                    "remote_sha256_verified": True,
                },
            )
            release.atomic_json(
                run / "collection_receipt.json",
                {
                    "scope": "full",
                    "archive_sha256": archive,
                    "archive_bytes": (run / "artifacts.zip").stat().st_size,
                    "remote_file_manifest_available": True,
                    "not_collected_from_full_manifest": [],
                },
            )
            release.atomic_json(
                run / "exec_status.json",
                {
                    "returncode": 0,
                    "failure_codes": [],
                    "done_marker_seen": True,
                    "archive_sha256": archive,
                },
            )
            release.atomic_json(
                run / "artifacts/native_proof.json",
                {
                    "model_id": mid,
                    "head_dtype": "torch.bfloat16",
                    "quantization_applied": False,
                    "CPU_or_disk_offload": False,
                    "gpu": [
                        {"name": "NVIDIA RTX PRO 6000 Blackwell", "total_memory_bytes": 96_000}
                    ],
                },
            )
            row = {
                "status": "succeeded",
                "session": session,
                "pid": 700 + index,
                "fingerprint": hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest(),
                "run_dir": str(run),
            }
            state["jobs"][name] = row
            state["model_local_stream"]["reviews"][name] = {
                "verified": True,
                "result_missing": False,
                "scheduler_status": "succeeded",
                "model_id": mid,
                "phase": job["phase"],
                "cycle_index": index,
                "dataset_sha256": dataset_sha,
                "archive_sha256": archive,
            }
            fake_entries[str(run)] = {
                "verified": True,
                "FULL_verified": True,
                "native_proof_verified": True,
                "model_id": mid,
                "phase": job["phase"],
                "cycle_index": index,
                "dataset_sha256": dataset_sha,
                "training_rule": "inverse_relation_composition",
                "archive_sha256": archive,
                "source_job_sha256": source_sha,
                "artifact_sha256": {
                    "native_proof.json": release.sha(run / "artifacts/native_proof.json")
                },
            }
            audited[name] = run
    release.atomic_json(paths.queue, plan)
    release.atomic_json(paths.lease, {"deadline": release.DEADLINE.isoformat()})
    release.atomic_json(paths.native / "state.json", state)
    release.atomic_json(
        paths.native / "launch_pid.json",
        {
            "sessions": release.SESSIONS,
            "deadline": release.DEADLINE.isoformat(),
            "pids": {"controller_watchdog": 100},
        },
    )
    calls, probes, waits, assignments = (
        [],
        [],
        [],
        [
            {
                "endpoint": "fixture-endpoint",
                "accelerator": "G4",
                "runtime_proxy_info": {
                    "url": "https://fresh-private.invalid",
                    "token": "fresh-token",
                },
            }
        ],
    )

    def command(args, **kwargs):
        calls.append((args, kwargs))
        assignments.clear()
        return SimpleNamespace(returncode=0, stdout="private-token", stderr="private-url")

    def probe(candidate):
        probes.append(candidate)
        return {
            "health_code": "remote_idle",
            "http_status": 200,
            "kernel_matches": True,
            "execution_state": "idle",
        }

    return SimpleNamespace(
        paths=paths,
        plan=plan,
        state=state,
        now=NOW,
        api=Processes(paths),
        store=Store(),
        calls=calls,
        probes=probes,
        waits=waits,
        assignments=assignments,
        command=command,
        probe=probe,
        runs=audited,
        entries=fake_entries,
    )


def seal(workspace):
    return release.create_seal(workspace.paths, now=lambda: workspace.now)


def once(workspace, **kwargs):
    return release.release_once(
        SESSION,
        paths=workspace.paths,
        store=workspace.store,
        fetch=kwargs.pop("fetch", lambda: copy.deepcopy(workspace.assignments)),
        probe=kwargs.pop("probe", workspace.probe),
        run=kwargs.pop("run", workspace.command),
        now=lambda: workspace.now,
        api=workspace.api,
        live=kwargs.pop("live", lambda _pid: False),
        sleep=kwargs.pop("sleep", workspace.waits.append),
        audit=kwargs.pop("audit", lambda run, **_: workspace.entries[run]),
        **kwargs,
    )


def change_state(workspace, mutate):
    state = release.read(workspace.paths.native / "state.json")
    mutate(state)
    release.atomic_json(workspace.paths.native / "state.json", state)


def target_id(workspace):
    return next(j["id"] for j in workspace.plan["jobs"] if j["model_id"] == release.SLOTS[SESSION])


def test_allowlist_excludes_T4_aux_and_foreign(workspace):
    assert set(release.SLOTS) == {f"jfactor1031-{x}" for x in "abc"}
    for name in ("jfactor1031-d", "jread1031-b", "foreign", "jfactor1031-z"):
        with pytest.raises(ValueError):
            release.release_once(name, paths=workspace.paths)
    assert not workspace.calls


def test_without_seal_is_report_only(workspace):
    assert once(workspace, apply=True)["reason"] == "no_seal_report_only"
    assert not workspace.calls and not workspace.probes


def test_seal_has_no_GPU_actions_and_never_changes_campaign(workspace):
    original = (
        workspace.paths.queue.read_bytes(),
        (workspace.paths.native / "state.json").read_bytes(),
    )
    assert seal(workspace)["status"] == "catalogue_sealed_no_GPU_action"
    record = release.read(workspace.paths.seal)
    assert record["max_cycles"] == 12 and record["controller_has_no_release_fence"]
    assert len(record["job_pins"]) == 48
    assert seal(workspace)["status"] == "existing_immutable_seal_verified"
    assert original == (
        workspace.paths.queue.read_bytes(),
        (workspace.paths.native / "state.json").read_bytes(),
    )
    assert not workspace.calls and not workspace.probes


def test_dry_run_does_not_stop_and_requires_three_idle_samples(workspace):
    seal(workspace)
    assert once(workspace)["status"] == "eligible_dry_run_no_stop"
    assert len(workspace.probes) == 3 and workspace.waits == [5, 5]
    assert not workspace.calls and not (workspace.paths.output / "attempts").exists()


def test_apply_stops_only_exact_target_once_after_durable_intent(workspace):
    seal(workspace)
    original = (workspace.paths.native / "state.json").read_bytes()

    def command(args, **kwargs):
        intent = release.read(workspace.paths.output / "attempts" / f"{SESSION}.json")
        assert intent["status"] == "stop_intent_inflight_never_repeat"
        assert len(intent["audited_jobs"]) == 12
        return workspace.command(args, **kwargs)

    result = once(workspace, apply=True, run=command)
    assert result["status"] == "released_assignment_absence_verified"
    assert workspace.calls[0][0] == [release.CLI, "stop", "-s", SESSION]
    assert len(workspace.calls) == 1 and len(workspace.probes) == 4
    assert (workspace.paths.native / "state.json").read_bytes() == original
    assert once(workspace, apply=True)["status"] == "already_released_no_repeat"
    assert len(workspace.calls) == 1
    receipt = (workspace.paths.output / "attempts" / f"{SESSION}.json").read_text()
    assert "fixture-endpoint" not in receipt and "private-token" not in receipt


@pytest.mark.parametrize("field", ["active_sessions", "protected_sessions", "analysis_waiting"])
def test_target_active_or_protected_is_preserved(workspace, field):
    seal(workspace)
    change_state(workspace, lambda state: state.update({field: {SESSION: target_id(workspace)}}))
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


@pytest.mark.parametrize("field", ["cpu_analysis_active_job_ids", "cpu_analysis_waiting_job_ids"])
def test_target_CPU_work_is_preserved(workspace, field):
    seal(workspace)
    change_state(workspace, lambda state: state.update({field: [target_id(workspace)]}))
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


def test_other_model_active_does_not_block_target_release(workspace):
    seal(workspace)
    other = next(j["id"] for j in workspace.plan["jobs"] if j["model_id"].endswith("27B"))
    change_state(
        workspace,
        lambda state: state.update(
            active_sessions={"jfactor1031-c": other},
            protected_sessions={"jfactor1031-a": "unrelated-protection"},
            cpu_analysis_waiting_job_ids=[other],
        ),
    )
    assert once(workspace, apply=True)["status"] == "released_assignment_absence_verified"


@pytest.mark.parametrize("journal", release.JOURNALS)
def test_any_transition_defers_release(workspace, journal):
    seal(workspace)
    change_state(workspace, lambda state: state.update({journal: {"pending": True}}))
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


@pytest.mark.parametrize("state_value", ["failed", "running", "retry_wait", "skipped_condition"])
def test_every_target_job_must_be_successful_not_just_terminal(workspace, state_value):
    seal(workspace)
    change_state(
        workspace, lambda state: state["jobs"][target_id(workspace)].update(status=state_value)
    )
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


def test_verified_ledger_is_required(workspace):
    seal(workspace)
    change_state(
        workspace,
        lambda state: state["model_local_stream"]["reviews"][target_id(workspace)].update(
            verified=False
        ),
    )
    assert (
        once(workspace, apply=True)["reason"]
        == "all_twelve_strict_verified_stream_receipts_required"
    )


@pytest.mark.parametrize("attribute", ["FULL_verified", "verified", "native_proof_verified"])
def test_fresh_independent_audit_not_only_ledger(workspace, attribute):
    seal(workspace)
    workspace.entries[str(workspace.runs[target_id(workspace)])][attribute] = False
    assert (
        once(workspace, apply=True)["reason"]
        == "fresh_independent_FULL_native_source_dataset_audit_required"
    )
    assert not workspace.calls


def test_local_live_or_reused_pid_preserves_target(workspace):
    seal(workspace)
    assert once(workspace, apply=True, live=lambda pid: pid is not None)["reason"] == (
        "target_launcher_collector_or_auditor_still_alive"
    )
    assert not workspace.calls


def test_unrecorded_target_descendant_is_preserved(workspace):
    seal(workspace)
    workspace.api.tree[101].append(400)
    workspace.api.args[400] = [release.CLI, "download", "-s", SESSION]
    assert once(workspace, apply=True)["reason"] == "target_session_process_descendant_still_alive"


def test_missing_controller_cannot_release(workspace):
    seal(workspace)
    workspace.api.tree[100] = []
    assert once(workspace, apply=True)["reason"] == "one_exact_live_controller_required"


@pytest.mark.parametrize(
    "field,value",
    [("running", True), ("accelerator", "T4"), ("kernel_id", None)],
)
def test_unverified_or_wrong_GPU_cache_preserved(workspace, field, value):
    seal(workspace)
    workspace.store.row[field] = value
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


@pytest.mark.parametrize("bad", ["remote_busy", "remote_kernel_missing", "fresh_probe_http_error"])
def test_busy_missing_auth_or_unknown_kernel_is_never_stopped(workspace, bad):
    seal(workspace)
    assert once(workspace, apply=True, probe=lambda _: {"health_code": bad})["reason"] == (
        "fresh_exact_kernel_must_be_idle"
    )
    assert not workspace.calls


def test_assignment_presence_is_required(workspace):
    seal(workspace)
    workspace.assignments.clear()
    assert once(workspace, apply=True)["reason"] == "exact_endpoint_assignment_presence_required"


def test_installed_CLI_idle_running_None_is_accepted(workspace):
    seal(workspace)
    workspace.store.row["running"] = None
    assert once(workspace)["status"] == "eligible_dry_run_no_stop"


@pytest.mark.parametrize("pid", [None, -1, 0, "500"])
def test_unpinned_keepalive_PID_is_preserved(workspace, pid):
    seal(workspace)
    workspace.store.row["keep_alive_pid"] = pid
    assert once(workspace, apply=True)["reason"] == "pinned_owned_keepalive_PID_required"
    assert not workspace.calls


def test_foreign_or_reused_keepalive_PID_is_preserved(workspace):
    seal(workspace)
    workspace.api.args[500] = [release.PYTHON, "some_unrelated_job.py"]
    assert once(workspace, apply=True)["reason"] == "exact_owned_keepalive_command_required"
    assert not workspace.calls


def test_changed_keepalive_process_identity_is_preserved(workspace):
    seal(workspace)

    def sleep(_seconds):
        workspace.api.args[500][-1] = "jread1031-b"

    assert once(workspace, apply=True, sleep=sleep)["reason"] == (
        "exact_owned_keepalive_command_required"
    )
    assert not workspace.calls


def test_stop_and_deadline_abort_before_network(workspace):
    seal(workspace)
    workspace.now = release.DEADLINE - timedelta(seconds=60)
    assert once(workspace, apply=True)["reason"] == "user_stop_or_near_deadline_preserve"
    workspace.now = NOW
    release.atomic_json(workspace.paths.stop, {})
    assert once(workspace, apply=True)["reason"] == "user_stop_or_near_deadline_preserve"
    assert not workspace.calls and not workspace.probes


@pytest.mark.parametrize("mutation", ["source", "config", "dataset", "upper_bound", "old_job"])
def test_seal_detects_immutable_input_changes(workspace, mutation):
    seal(workspace)
    if mutation == "source":
        write_text(workspace.paths.controller, "# changed source")
    elif mutation == "config":
        path = workspace.paths.root / workspace.plan["jobs"][0]["config"]
        write_text(path, path.read_text() + "\n# changed config\n")
    elif mutation == "dataset":
        release.atomic_json(workspace.paths.root / workspace.plan["cycles"][0]["dataset_path"], {})
    else:
        plan = release.read(workspace.paths.queue)
        if mutation == "upper_bound":
            plan["max_cycles"] = 13
        else:
            plan["jobs"][0]["max_attempts"] = 2
        release.atomic_json(workspace.paths.queue, plan)
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


def test_mid_probe_dispatch_change_defers_without_stop(workspace):
    seal(workspace)

    def sleep(_seconds):
        change_state(
            workspace, lambda state: state.update(active_sessions={SESSION: target_id(workspace)})
        )

    assert (
        once(workspace, apply=True, sleep=sleep)["status"] == "preserved_or_uncertain_no_stop_retry"
    )
    assert not workspace.calls


def test_artifacts_changed_after_audit_are_not_discarded(workspace):
    seal(workspace)

    def probe(candidate):
        result = workspace.probe(candidate)
        if len(workspace.probes) == 3:
            (workspace.runs[target_id(workspace)] / "source.zip").write_bytes(b"changed")
        return result

    assert (
        once(workspace, apply=True, probe=probe)["reason"]
        == "audited_artifacts_changed_before_stop"
    )
    assert not workspace.calls


def test_ambiguous_stop_is_never_repeated_and_later_absence_can_confirm(workspace):
    seal(workspace)

    def timeout(args, **kwargs):
        workspace.calls.append((args, kwargs))
        raise subprocess.TimeoutExpired(args, 25, output="private-token")

    result = once(workspace, apply=True, run=timeout)
    assert result["GPU_stop_requested_this_call"] is True
    assert "private-token" not in json.dumps(result)
    assert (
        once(workspace, apply=True)["status"] == "stop_uncertain_assignment_still_present_no_repeat"
    )
    workspace.assignments.clear()
    assert once(workspace, apply=True)["status"] == "released_assignment_absence_verified"
    assert len(workspace.calls) == 1


def test_failed_intent_persistence_means_no_stop(workspace, monkeypatch):
    seal(workspace)

    def no_write(*_args, **_kwargs):
        raise OSError("private-url")

    monkeypatch.setattr(release, "atomic_json", no_write)
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


def test_nonmaterialized_catalogue_cannot_release(workspace):
    plan = workspace.plan
    plan["cycles"] = plan["cycles"][:2]
    plan["jobs"] = [j for j in plan["jobs"] if j["cycle_index"] < 2]
    for index in range(2, 12):
        folder = workspace.paths.root / f"experiments/assets/c{index:02d}"
        folder.rename(folder.with_name(f"future_c{index:02d}"))
    release.atomic_json(workspace.paths.queue, plan)
    seal(workspace)
    assert (
        once(workspace, apply=True)["reason"] == "full_twelve_cohort_catalogue_not_yet_materialized"
    )


def test_future_append_below_bound_is_allowed_but_existing_jobs_are_immutable(workspace):
    full = copy.deepcopy(workspace.plan)
    plan = copy.deepcopy(full)
    plan["cycles"] = plan["cycles"][:2]
    plan["jobs"] = [j for j in plan["jobs"] if j["cycle_index"] < 2]
    for index in range(2, 12):
        folder = workspace.paths.root / f"experiments/assets/c{index:02d}"
        folder.rename(folder.with_name(f"future_c{index:02d}"))
    release.atomic_json(workspace.paths.queue, plan)
    seal(workspace)
    for index in range(2, 12):
        folder = workspace.paths.root / f"experiments/assets/future_c{index:02d}"
        folder.rename(folder.with_name(f"c{index:02d}"))
    release.atomic_json(workspace.paths.queue, full)
    assert once(workspace)["status"] == "eligible_dry_run_no_stop"


def test_staged_c12_directory_blocks_release(workspace):
    seal(workspace)
    (workspace.paths.root / "experiments/assets/c12").mkdir()
    assert once(workspace, apply=True)["reason"] == (
        "staged_future_or_unknown_cohort_must_be_preserved"
    )
    assert not workspace.calls


def test_keepalive_PID_replacement_in_cache_blocks_release(workspace):
    seal(workspace)

    def probe(candidate):
        result = workspace.probe(candidate)
        if len(workspace.probes) == 2:
            workspace.store.row["keep_alive_pid"] = 501
        return result

    assert once(workspace, apply=True, probe=probe)["reason"] == "owned_connection_changed"
    assert not workspace.calls


def test_user_stop_during_last_probe_cancels_stop_request(workspace):
    seal(workspace)

    def probe(candidate):
        result = workspace.probe(candidate)
        if len(workspace.probes) == 3:
            release.atomic_json(workspace.paths.stop, {})
        return result

    assert (
        once(workspace, apply=True, probe=probe)["reason"] == "user_stop_or_near_deadline_preserve"
    )
    assert not workspace.calls


def test_user_stop_after_durable_intent_still_cancels_stop(workspace):
    seal(workspace)

    def probe(candidate):
        result = workspace.probe(candidate)
        if len(workspace.probes) == 4:
            release.atomic_json(workspace.paths.stop, {})
        return result

    result = once(workspace, apply=True, probe=probe)
    assert result["reason"] == "user_stop_or_near_deadline_preserve"
    assert result["durable_stop_intent_exists"] is True
    assert result["GPU_stop_requested_this_call"] is False
    assert not workspace.calls


def test_unknown_or_incomplete_prior_intent_is_never_replayed(workspace):
    seal(workspace)
    release.atomic_json(
        workspace.paths.output / "attempts" / f"{SESSION}.json",
        {"session": SESSION, "status": "unexpected"},
    )
    assert once(workspace, apply=True)["status"] == "preserved_or_uncertain_no_stop_retry"
    assert not workspace.calls


def test_cli_seal_is_separate_from_apply_and_watch():
    with pytest.raises(ValueError):
        release.main(["--seal", "--apply"])
    with pytest.raises(ValueError):
        release.main(["--seal", "--watch"])
