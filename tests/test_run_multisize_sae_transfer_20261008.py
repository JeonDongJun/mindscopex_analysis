"""Finite ownership and immutable-input tests; no real GPU/API calls."""

import copy
import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import run_multisize_sae_transfer_20261008 as batch

NOW = datetime(2026, 10, 8, 0, 0, tzinfo=UTC)


def jobs():
    return [
        {
            "id": batch.PREFIX + f"fixture_{i}",
            "model_id": model,
            "model_key": model.removeprefix("Qwen/Qwen3.5-"),
            "layers_zero_based": layers,
            "config": f"experiments/configs/mst_fixture_{i}.toml",
            "max_attempts": 1,
            "collection_timeout_seconds": 600,
            "max_collection_attempts": 3,
            "depends_on": [],
            "opaque": {"v": 1},
        }
        for i, (model, layers) in enumerate(batch.LAYERS.items())
    ]


def inputs():
    files = {}
    for entry in jobs():
        files[entry["config"]] = (
            f'[run]\nname="{entry["id"]}"\njob="{batch.JOB}"\n[model]\nid="{entry["model_id"]}"\n'
        ).encode()
        files[f"experiments/assets/{entry['id']}.json"] = b"{}"
        files[f"experiments/assets/{entry['id']}.pt"] = b"fixture, not tensors"
    return files


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(
        batch, "PLAN", tmp_path / "experiments/queues/multisize_sae_transfer_20261008.json"
    )
    monkeypatch.setattr(
        batch, "OUTPUT", tmp_path / "results/analysis/multisize_sae_transfer_20261008"
    )
    monkeypatch.setattr(batch, "SNAPSHOT", batch.OUTPUT / "state.json")
    monkeypatch.setattr(batch, "NATIVE", tmp_path / "native")
    return tmp_path


def test_exact3_inventory_preserved_own_finite_and_no27B_replay():
    entries = jobs()
    before = copy.deepcopy(entries)
    plan = batch.plan_for(entries, now=NOW)
    assert batch.validate_owned(plan, now=NOW) == NOW + timedelta(hours=6)
    assert plan["jobs"] == entries == before
    plan["jobs"][0]["opaque"]["v"] = 2
    assert entries == before
    assert plan["adopt_sessions"] == []
    assert batch.SESSIONS == ["mst1008-a", "mst1008-b", "mst1008-c"]
    assert "Qwen/Qwen3.5-27B" not in batch.MODELS


@pytest.mark.parametrize(
    "key,value",
    [
        ("sessions", ["foreign"]),
        ("adopt_sessions", ["mst1008-a"]),
        ("session_prefix", "lds1007"),
        ("cleanup_reserve_seconds", True),
        ("checkpoint_interval_seconds", 301),
        ("remote_health_probes", False),
        ("collection_retry_delay_seconds", 0),
        ("session_retry_seconds", 0),
        ("queue_extension_grace_seconds", 1),
        ("planned_models", []),
        ("prespecified_layers_zero_based", {}),
        ("prespecified_strengths", [1.25]),
    ],
)
def test_modified_ownership_and_policy_refused(key, value):
    plan = batch.plan_for(jobs(), now=NOW)
    plan[key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


@pytest.mark.parametrize(
    "key,value",
    [
        ("id", "foreign"),
        ("model_id", "Qwen/Qwen3.5-27B"),
        ("layers_zero_based", [47, 55, 63]),
        ("max_attempts", 2),
        ("max_attempts", True),
        ("collection_timeout_seconds", 601),
        ("max_collection_attempts", 2),
        ("depends_on", ["oldjob"]),
    ],
)
def test_wrong_model_site_and_compute_repeats_refused(key, value):
    plan = batch.plan_for(jobs(), now=NOW)
    plan["jobs"][0][key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


def test_invalid_inventories_and_clock_refused():
    for entries in (jobs()[:-1], jobs() + [jobs()[0]], [jobs()[0]] * 3):
        with pytest.raises(ValueError):
            batch.validate_owned(batch.plan_for(entries, now=NOW), now=NOW)
    with pytest.raises(ValueError):
        batch.plan_for(jobs(), now=NOW.replace(tzinfo=None))
    for hours in (-1, 0, 5, 7):
        plan = batch.plan_for(jobs(), now=NOW)
        plan["deadline"] = (NOW + timedelta(hours=hours)).isoformat()
        with pytest.raises(ValueError):
            batch.validate_owned(plan, now=NOW)
    plan = batch.plan_for(jobs(), now=NOW)
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW + timedelta(hours=7))
    batch.validate_owned(plan, now=NOW + timedelta(hours=7), allow_expired=True)


def test_only_scoped_owned_credentials_and_watchdog():
    cmds = batch.commands(batch.plan_for(jobs(), now=NOW), now=NOW)
    assert "--watchdog" in cmds["controller"]
    assert cmds["credentials"][cmds["credentials"].index("--sessions") + 1 :][:3] == batch.SESSIONS
    assert cmds["report"][-1] == "--save"
    assert not any(
        v in {"status", "prune", "reset", "bash", "-c"} for c in cmds.values() for v in c
    )


def test_prepare_pure_immutable_inventory(isolated, monkeypatch):
    monkeypatch.setattr(
        batch,
        "helper",
        lambda: SimpleNamespace(build_inputs=lambda **k: (inputs(), jobs(), {"fixture": True})),
    )
    result = batch.prepare(now=NOW)
    assert list(isolated.rglob("*")) == []
    assert not result["applied"] and result["GPU_or_API_calls"] == 0
    assert len(result["proposed_files"]) == 9
    assert result["new_jobs"] == jobs()


def test_input_conflict_no_write_and_exact_config_job(isolated):
    files = inputs()
    old = batch.input_path(next(iter(files)))
    old.parent.mkdir(parents=True)
    old.write_bytes(b"user changes")
    with pytest.raises(ValueError, match="byte_exact"):
        batch.check_inputs(files, jobs())
    assert len([p for p in isolated.rglob("*") if p.is_file()]) == 1


@pytest.mark.parametrize(
    "path",
    ["../outside.json", "results/x.json", "experiments/../x.json", "experiments\\assets\\x.pt"],
)
def test_noncanonical_and_outside_inputs_refused(isolated, path):
    with pytest.raises(ValueError):
        batch.input_path(path)


@pytest.mark.parametrize(
    "flags",
    [
        ["--apply"],
        ["--launch", "--prepare"],
        ["--dry-run", "--report"],
        ["--prepare", "--apply", "--dry-run"],
    ],
)
def test_cli_conflicts_before_any_work(flags):
    with pytest.raises(SystemExit):
        batch.main(flags)


@pytest.mark.parametrize("timeout,refresher_error", [(False, False), (True, False), (False, True)])
def test_child_cleanup_only_owned_pids(isolated, monkeypatch, timeout, refresher_error):
    batch.PLAN.parent.mkdir(parents=True)
    batch.PLAN.write_text(json.dumps(batch.plan_for(jobs(), now=NOW)), encoding="utf8")
    monkeypatch.setattr(batch.sys, "platform", "linux")
    monkeypatch.setattr(batch, "CLI_PYTHON", isolated / "cli")
    batch.CLI_PYTHON.write_bytes(b"fixture")
    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None)
    )
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda p, **k: original(p, **{**k, "now": NOW}))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(batch, "datetime", Clock)
    children = []

    class Child:
        pid = 12
        running = True

        def poll(self):
            return None if self.running else 0

        def wait(self, timeout):
            assert 0 < timeout <= 6 * 3600 + 600
            if self is children[0] and self.running and timeout > 20 and timed_out:
                raise batch.subprocess.TimeoutExpired("fixture", timeout)
            self.running = False
            return 0

        def terminate(self):
            self.running = False

        def kill(self):
            pytest.fail("unexpected kill")

    timed_out = timeout

    def popen(argv, **kwargs):
        assert "shell" not in kwargs
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        if children and refresher_error:
            raise OSError("fixture")
        child = Child()
        children.append(child)
        return child

    def final_report(argv, **kwargs):
        assert all(not c.running for c in children)
        assert kwargs["timeout"] == 3600 and argv[-1] == "--save"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "Popen", popen)
    monkeypatch.setattr(batch.subprocess, "run", final_report)
    if refresher_error:
        with pytest.raises(OSError):
            batch.run()
    else:
        result = batch.run()
        assert result["controller_returncode"] == (124 if timeout else 0)
    assert all(not c.running for c in children)
