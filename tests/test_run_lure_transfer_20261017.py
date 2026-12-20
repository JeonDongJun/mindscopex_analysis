"""CPU-only tests: never allocate a runtime or execute the experiment."""

import json
import tomllib
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_lure_transfer_20261017 as study


@pytest.mark.parametrize(
    ("count", "expected"),
    [(24, [11, 17, 23]), (32, [15, 23, 31]), (64, [31, 47, 63]), (40, [19, 29, 39])],
)
def test_layers_prespecified_by_native_depth(count, expected):
    assert study.normalized_layers(count) == expected


@pytest.mark.parametrize("count", [True, 0, 3, "32"])
def test_invalid_layer_counts(count):
    with pytest.raises(ValueError, match="layer_count"):
        study.normalized_layers(count)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    previous = study.previous
    tracked = {
        previous: (
            "OUTPUT",
            "QUEUE",
            "NATIVE",
            "SNAPSHOT",
            "SESSIONS",
            "ASSETS",
            "DEADLINE",
            "REPORTER",
            "__file__",
            "FollowupSupervisor",
            "refresh_report",
        ),
        study.transport: ("OUTPUT", "QUEUE", "NATIVE", "SNAPSHOT", "SESSIONS"),
    }
    for module, keys in tracked.items():
        for key in keys:
            monkeypatch.setattr(module, key, getattr(module, key))
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(study, "SNAPSHOT", tmp_path / "output/state.json")
    monkeypatch.setattr(study, "NATIVE", tmp_path / "native")
    monkeypatch.setattr(study, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(study, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(previous, "ROOT", tmp_path)
    return tmp_path


def test_scoped_controller_config_keeps_worker_frozen(isolated):
    worker_hash = study.previous.sha(study.WORKER)
    study.configure()
    assert study.previous.__file__ == study.__file__
    assert study.previous.FollowupSupervisor is study.TransferSupervisor
    assert study.previous.DEADLINE == study.DEADLINE
    assert study.previous.SESSIONS == study.SESSIONS
    assert study.previous.JOB_PATH == study.WORKER
    assert study.previous.sha(study.WORKER) == worker_hash == study.WORKER_SHA


def test_start_spawns_new_not_expired_entrypoint(isolated, monkeypatch):
    study.configure()
    monkeypatch.setattr(study.previous.sys, "platform", "linux")
    monkeypatch.setattr(study.previous, "read", lambda _: {"deadline": study.DEADLINE.isoformat()})
    monkeypatch.setattr(study.previous, "validate_plan", lambda value, _: value)
    monkeypatch.setattr(study.previous, "utc_now", lambda: study.DEADLINE - timedelta(hours=1))
    argv = []

    def spawn(args, **kwargs):
        argv.append(args)
        assert kwargs["start_new_session"] is True
        return SimpleNamespace(pid=100 + len(argv))

    monkeypatch.setattr(study.previous.subprocess, "Popen", spawn)
    result = study.previous.start()
    assert result["status"] == "detached_processes_started"
    assert {args[-1] for args in argv} == {"--watch", "--deadline-report"}
    assert all(Path(args[1]).name == "run_lure_transfer_20261017.py" for args in argv)


def test_job_uses_same_data_native_policy_and_small_capture_inventory(isolated, monkeypatch):
    model = "Qwen/Qwen3.5-9B"
    manifest = isolated / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"models": {model: {"revision": "pinned", "num_hidden_layers": 32}}})
    )
    monkeypatch.setattr(study, "check_worker", lambda: None)
    monkeypatch.setattr(study.previous, "sha", lambda _: "a" * 64)
    plan = {
        "round_assets": {"3": "assets/cohort.json"},
        "controls_path": "assets/controls.json",
        "jobs": [],
    }
    job = study.make_job(plan, "9B", 3, "clean_screen")
    config = tomllib.loads((isolated / job["config"]).read_text())
    assert config["run"]["name"].startswith("research_20261017_")
    assert config["run"]["job"] == "jlens_followup_20261010"
    assert config["model"]["dtype"] == "bfloat16"
    assert config["probe"]["capture_layers"] == [15, 23, 31]
    assert config["probe"]["max_solvability_pairs"] == 24
    assert config["probe"]["alphas"] == [0.5]
    assert len(config["probe"]["random_direction_seeds"]) == 3
    assert job["min_remaining_seconds"] >= 2400
    assert job["max_attempts"] == 1
    assert job["max_collection_attempts"] == 3
    assert job["analysis"][0]["argv"][1].endswith("report_lure_transfer_20261017.py")
    assert config["provenance"]["job_source_sha256"] == study.WORKER_SHA


def test_frozen_worker_real_digest():
    study.check_worker()


def test_do_not_dispatch_old_or_unplanned_phase():
    with pytest.raises(ValueError, match="preregistered"):
        study.make_job({}, "9B", 3, "lens_calibration")


def test_existing_state_never_overwritten(isolated):
    study.QUEUE.write_text("existing user data")
    with pytest.raises(ValueError, match="overwrite"):
        study.prepare()
    assert study.QUEUE.read_text() == "existing user data"
