"""Controller tests without allocating or executing any remote runtime."""

import json
import tomllib
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_lure_features_20261018 as study


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    tracked = {
        study.previous: (
            "ROOT",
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
            "JOB",
            "JOB_PATH",
        ),
        study.transport: ("OUTPUT", "QUEUE", "NATIVE", "SNAPSHOT", "SESSIONS"),
    }
    for module, keys in tracked.items():
        for key in keys:
            monkeypatch.setattr(module, key, getattr(module, key))
    for key, value in {
        "ROOT": tmp_path,
        "OUTPUT": tmp_path / "output",
        "QUEUE": tmp_path / "queue.json",
        "NATIVE": tmp_path / "native",
        "SNAPSHOT": tmp_path / "output/state.json",
        "ASSETS": tmp_path / "assets",
        "JOB_PATH": tmp_path / "worker.py",
    }.items():
        monkeypatch.setattr(study, key, value)
    monkeypatch.setattr(study.previous, "ROOT", tmp_path)
    study.JOB_PATH.write_text("prospectively frozen worker")
    study.ASSETS.mkdir()
    return tmp_path


def setup_assets(root):
    manifest = root / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest.parent.mkdir(parents=True)
    models = {
        "Qwen/Qwen3.5-" + size: {"revision": "pinned", "num_hidden_layers": depth}
        for size, depth in (("2B", 24), ("9B", 32), ("27B", 64), ("35B-A3B", 40))
    }
    manifest.write_text(json.dumps({"models": models}))
    preparation = {
        "dataset_path": "assets/cohort.json",
        "dataset_sha256": "c" * 64,
        "n_cases": 216,
        "banks": {
            model: {
                "bank_path": "assets/bank.pt",
                "bank_sha256": "b" * 64,
                "bank_manifest_path": "assets/bank.json",
                "bank_manifest_sha256": "a" * 64,
            }
            for model in models
        },
    }
    (study.ASSETS / "preparation.json").write_text(json.dumps(preparation))
    for path in study.CONTRACT_SOURCES:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("immutable helper")
    return preparation


@pytest.mark.parametrize(
    "size,expected",
    [
        ("2B", [11, 17, 20, 23]),
        ("9B", [15, 23, 27, 31]),
        ("27B", [31, 47, 55, 63]),
        ("35B-A3B", [19, 29, 34, 39]),
    ],
)
def test_native_configs_same_inputs_and_explicit_source_contract(isolated, size, expected):
    setup_assets(isolated)
    plan = {"frozen_worker_sha256": study.sha(study.JOB_PATH), "jobs": []}
    job = study.make_job(plan, size, "frozen_confirmation")
    config = tomllib.loads((isolated / job["config"]).read_text())
    assert config["run"]["job"] == "lure_features_20261018"
    assert config["run"]["name"].startswith("research_20261018_lure_")
    assert config["model"]["dtype"] == "bfloat16"
    assert config["probe"]["dataset_sha256"] == "c" * 64
    assert config["probe"]["capture_layers"] == expected
    assert config["probe"]["direction_alpha"] == 0.5
    assert len(config["probe"]["sae_regions"]) == 2
    assert config["probe"]["max_sae_features"] == 2
    assert len(config["provenance"]["worker_contract_sources"]) == 8
    assert job["max_attempts"] == 1 and job["max_collection_attempts"] == 3
    assert job["min_remaining_seconds"] >= 3600


def test_source_change_stops_dispatch(isolated):
    with pytest.raises(ValueError, match="worker_changed"):
        study.make_job({"frozen_worker_sha256": "0" * 64}, "9B", "frozen_confirmation")


def test_unplanned_phase_refused():
    with pytest.raises(ValueError, match="preregistered"):
        study.make_job({}, "9B", "repeated_greedy")


def test_existing_state_not_overwritten(isolated):
    study.QUEUE.write_text("user existing state")
    with pytest.raises(ValueError, match="overwritten"):
        study.prepare()
    assert study.QUEUE.read_text() == "user existing state"


def test_watchdog_spawns_new_controller_only(isolated, monkeypatch):
    study.configure()
    monkeypatch.setattr(study.previous.sys, "platform", "linux")
    monkeypatch.setattr(study.previous, "read", lambda _: {"deadline": study.DEADLINE.isoformat()})
    monkeypatch.setattr(study.previous, "validate_plan", lambda value, _: value)
    monkeypatch.setattr(study.previous, "utc_now", lambda: study.DEADLINE - timedelta(hours=1))
    calls = []

    def spawn(args, **kwargs):
        assert kwargs["start_new_session"]
        calls.append(args)
        return SimpleNamespace(pid=10 + len(calls))

    monkeypatch.setattr(study.previous.subprocess, "Popen", spawn)
    study.previous.start()
    assert {call[-1] for call in calls} == {"--watch", "--deadline-report"}
    assert all(Path(call[1]).name == "run_lure_features_20261018.py" for call in calls)
    assert study.previous.JOB_PATH == study.JOB_PATH


def test_immutable_config_and_native_state_boundaries(isolated):
    setup_assets(isolated)
    plan = {"frozen_worker_sha256": study.sha(study.JOB_PATH), "jobs": []}
    job = study.make_job(plan, "9B", "frozen_confirmation")
    path = isolated / job["config"]
    original = path.read_bytes()
    assert study.make_job(plan, "9B", "frozen_confirmation") == job
    assert path.read_bytes() == original
    path.write_text("different already frozen policy")
    with pytest.raises(ValueError, match="frozen_config"):
        study.make_job(plan, "9B", "frozen_confirmation")
