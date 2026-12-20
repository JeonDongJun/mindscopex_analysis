"""CPU-only ownership, deadline and immutable-source follow-up safeguards."""

from __future__ import annotations

import json
from datetime import timedelta
from unittest.mock import patch

import pytest

from scripts import run_jlens_followup_20261010 as runner


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name, value in {
        "ROOT": tmp_path,
        "OUTPUT": tmp_path / "results/analysis/followup",
        "QUEUE": tmp_path / "experiments/queues/followup.json",
        "NATIVE": tmp_path / "private_native",
        "SNAPSHOT": tmp_path / "results/analysis/followup/state.json",
        "ASSETS": tmp_path / "experiments/assets/followup",
        "JOB_PATH": tmp_path / "experiments/jobs/jlens_followup_20261010.py",
    }.items():
        monkeypatch.setattr(runner, name, value)
    manifest = tmp_path / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    runner.immutable_json(
        manifest,
        {"models": {"Qwen/Qwen3.5-" + size: {"revision": "pinned"} for size in runner.MODELS}},
    )
    for path in (
        runner.JOB_PATH,
        tmp_path / "src/mindscopex_analysis/jlens_published_20261010.py",
        tmp_path / "experiments/jobs/jlens_generalization_20261010.py",
        tmp_path / "experiments/jobs/jlens_generalization_v2_20261010.py",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture only\n", encoding="utf-8")
    data = runner.immutable_json(
        runner.ASSETS / "r00.json",
        {
            "cases": [
                {"case_id": "discovery", "split": "DISC"},
                {"case_id": "valid", "split": "VALID"},
            ]
        },
    )
    controls = runner.immutable_json(runner.ASSETS / "controls.json", {"cases": []})
    monkeypatch.setattr(runner, "utc_now", lambda: runner.DEADLINE - timedelta(hours=8))
    return data, controls


def test_same_cohort_four_models_owned_names_deadline_and_one_attempt(workspace):
    data, controls = workspace
    value = runner.prepare(data, controls, "fixture_builder")
    assert value["jobs"] == 4
    plan = runner.read(runner.QUEUE)
    assert plan["sessions"] == ["jfollow1010-a", "jfollow1010-b", "jfollow1010-c"]
    assert plan["adopt_sessions"] == []
    assert plan["deadline"] == "2026-10-10T13:00:00+00:00"
    assert len({job["dataset_sha256"] for job in plan["jobs"]}) == 1
    assert {job["model_id"] for job in plan["jobs"]} == {
        "Qwen/Qwen3.5-" + size for size in runner.MODELS
    }
    assert all(job["max_attempts"] == 1 for job in plan["jobs"])
    assert all(job["max_collection_attempts"] == 3 for job in plan["jobs"])


def test_prepare_never_overwrites_state(workspace):
    data, controls = workspace
    runner.prepare(data, controls, "fixture_builder")
    frozen = runner.QUEUE.read_bytes()
    with pytest.raises(ValueError, match="overwritten"):
        runner.prepare(data, controls, "fixture_builder")
    assert runner.QUEUE.read_bytes() == frozen


def test_final_test_cannot_enter_followup(workspace):
    data, controls = workspace
    value = runner.read(data)
    value["cases"][0]["split"] = "FINAL_TEST"
    other = runner.immutable_json(runner.ASSETS / "bad.json", value)
    with pytest.raises(ValueError, match="Only_new_development"):
        runner.prepare(other, controls, "fixture_builder")


def test_immutable_json_rejects_mutation(workspace):
    data, _ = workspace
    before = data.read_bytes()
    assert runner.immutable_json(data, runner.read(data)) == data
    with pytest.raises(ValueError, match="frozen"):
        runner.immutable_json(data, {"cases": []})
    assert data.read_bytes() == before


def test_asset_paths_cannot_escape_workspace(workspace, tmp_path):
    with pytest.raises(ValueError, match="inside_workspace"):
        runner.relative(tmp_path.parent / "outside.json")


def test_parent_copy_requires_fresh_sha(workspace):
    data, controls = workspace
    runner.prepare(data, controls, "fixture_builder")
    parent = runner.immutable_json(runner.ASSETS / "parent.json", {"eligible_pairs": ["p1"]})
    with pytest.raises(ValueError, match="parent_result_SHA"):
        runner.make_job(
            runner.read(runner.QUEUE),
            "27B",
            0,
            "causal_screen",
            parent={
                "path": str(parent),
                "sha256": "wrong",
                "phase": "clean_screen",
                "job_id": "parent",
            },
        )


def test_parent_provenance_attests_original_archive(workspace):
    import tomllib

    data, controls = workspace
    runner.prepare(data, controls, "fixture_builder")
    plan = runner.read(runner.QUEUE)
    parent = runner.immutable_json(runner.ASSETS / "parent.json", {"eligible_pairs": ["p1"]})
    job = runner.make_job(
        plan,
        "27B",
        0,
        "causal_screen",
        parent={
            "path": str(parent),
            "sha256": runner.sha(parent),
            "phase": "clean_screen",
            "job_id": plan["jobs"][0]["id"],
            "source_run_dir": "/scoped/original/run",
            "source_archive_sha256": "native_archive_hash",
        },
    )
    config = tomllib.loads((runner.ROOT / job["config"]).read_text(encoding="utf-8"))
    assert config["provenance"]["parent_source_run_dir"] == "/scoped/original/run"
    assert config["provenance"]["parent_source_archive_sha256"] == "native_archive_hash"
    assert config["probe"]["parent_result_sha256"] == runner.sha(parent)
    assert config["model"]["dtype"] == "bfloat16"
    assert config["probe"]["off_max_new_tokens"] == 64


def test_report_timeout_must_not_stop_gpu_controller(workspace):
    import subprocess

    runner.NATIVE.mkdir(parents=True)
    runner.immutable_json(runner.SNAPSHOT, {"jobs": {}})
    with patch.object(
        runner.subprocess, "run", side_effect=subprocess.TimeoutExpired("report", 120)
    ):
        value = runner.refresh_report()
    assert value["status"] == "report_retry_next_interval"


def test_final_report_has_longer_bounded_audit_budget(workspace):
    import subprocess

    runner.NATIVE.mkdir(parents=True)
    runner.immutable_json(runner.SNAPSHOT, {"jobs": {}})
    with patch.object(
        runner.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
    ) as invoke:
        assert runner.refresh_report(final=True)["returncode"] == 0
    assert invoke.call_args.kwargs["timeout"] == 600
    assert invoke.call_args.kwargs["env"]["MINDSCOPEX_FOLLOWUP_FINAL"] == "1"


def test_cli_registry_requires_full_archive():
    from experiments.runners import launch_colab

    assert launch_colab.JOB_PATHS[runner.JOB].endswith("jlens_followup_20261010.py")
    assert runner.JOB in launch_colab.SUMMARY_REQUIRED_JOBS
    assert runner.JOB in launch_colab.FULL_ARCHIVE_REQUIRED_JOBS


def test_no_independent_repeats_promised_in_protocol(workspace):
    data, controls = workspace
    runner.prepare(data, controls, "fixture_builder")
    text = json.dumps(runner.read(runner.QUEUE)["protocol"])
    assert "no_independent_replay_counting" in text
    assert "not_causal_proof" in text
    assert "FINAL_TEST" in text
    assert runner.MAX_ROUNDS == 12


def test_independent_deadline_report_writes_receipt_without_chat_push(workspace):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(runner, "utc_now", lambda: runner.DEADLINE)
    expected = {"returncode": 0, "final": True}
    try:
        with patch.object(runner, "refresh_report", return_value=expected) as refresh:
            assert runner.deadline_report() == expected
        refresh.assert_called_once_with(final=True)
        receipt = runner.read(runner.OUTPUT / "deadline_report_receipt.json")
        assert receipt["scheduled_at"] == "2026-10-10T13:00:00+00:00"
        assert receipt["chat_push"] is False
        assert receipt["result"] == expected
    finally:
        monkeypatch.undo()


def test_deadline_report_manual_stop_never_restarts_experiments(workspace):
    runner.immutable_json(runner.NATIVE / "stop_requested.json", {"user_stop": True})
    with patch.object(runner, "refresh_report") as refresh:
        result = runner.deadline_report()
    assert result["status"] == "cancelled_by_user_stop_request"
    refresh.assert_not_called()


@pytest.mark.parametrize("verified", [True, False])
def test_cpu_only_recovery_requires_fresh_full_native_audit(workspace, verified):
    from types import SimpleNamespace

    auditor_path = runner.ROOT / (runner.REPORTER.replace(".", "/") + ".py")
    auditor_path.parent.mkdir(parents=True, exist_ok=True)
    auditor_path.write_text("# fresh fixture auditor\n", encoding="utf-8")
    supervisor = object.__new__(runner.FollowupSupervisor)
    supervisor.plan = {"jobs": [{"id": "finished_gpu"}, {"id": "compute_failure"}]}
    supervisor.state = {
        "jobs": {
            "finished_gpu": {
                "status": "failed",
                "error": "analysis returned 1",
                "run_dir": str(runner.ROOT / "results/runs/frozen"),
            },
            "compute_failure": {"status": "failed", "error": "GPU_failed"},
        }
    }
    supervisor.save = lambda: None
    supervisor.event = lambda *_args, **_kwargs: None
    calls = []

    def audit_run(path):
        calls.append(path)
        return {
            "verified": verified,
            "FULL_verified": verified,
            "native_proof_verified": verified,
        }

    reporter = SimpleNamespace(audit_run=audit_run)
    with (
        patch.object(runner.importlib, "import_module", return_value=reporter),
        patch.object(runner.importlib, "reload", return_value=reporter),
    ):
        supervisor.retry_cpu_audits()
        supervisor.retry_cpu_audits()
    state = supervisor.state["jobs"]["finished_gpu"]
    assert state["status"] == ("succeeded" if verified else "failed")
    assert len(calls) == 1
    assert state["cpu_reaudit_history"][0]["GPU_reexecuted"] is False
    assert supervisor.state["jobs"]["compute_failure"]["status"] == "failed"


def test_no_direction_gpu_job_without_unseen_same_type_validation():
    cases = [
        {"case_id": "a", "split": "DISC", "primary_type": "relation", "semantic_lineage": "f1"},
        {"case_id": "b", "split": "DISC", "primary_type": "relation", "semantic_lineage": "f2"},
        {"case_id": "c", "split": "VALID", "primary_type": "premise", "semantic_lineage": "f3"},
    ]
    pairs = [{"trap": "a"}, {"trap": "b"}]
    assert runner.candidate_phases(cases, pairs, 3) == ["feature_scan"]
    assert runner.candidate_phases(cases, pairs, 0) == []
    cases[-1]["primary_type"] = "relation"
    assert runner.candidate_phases(cases, pairs, 3) == ["feature_scan", "direction_transfer"]
    cases[-1]["semantic_lineage"] = "f1"
    assert runner.candidate_phases(cases, pairs, 3) == ["feature_scan"]
    cases[1]["primary_type"] = "role"
    assert runner.candidate_phases(cases, pairs, 3) == []
