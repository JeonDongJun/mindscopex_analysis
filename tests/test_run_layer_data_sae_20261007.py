"""Tiny fixtures only: finite ownership, immutable inputs and child lifecycle."""

import copy
import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import run_layer_data_sae_20261007 as batch

NOW = datetime(2026, 10, 7, 15, 0, tzinfo=UTC)


def jobs():
    return [
        {
            "id": batch.PREFIX + f"{layer}_{bank}",
            "model_id": batch.MODEL,
            "layer_zero_based": layer,
            "bank_group": bank,
            "config": f"experiments/configs/sae_test_{layer}_{bank}.toml",
            "max_attempts": 1,
            "collection_timeout_seconds": 600,
            "max_collection_attempts": 3,
            "depends_on": [],
            "preserve_unknown": {"v": 1},
        }
        for layer in batch.LAYERS
        for bank in batch.BANK_GROUPS
    ]


def inputs():
    files = {}
    for entry in jobs():
        files[entry["config"]] = (
            f'[run]\nname="{entry["id"]}"\njob="{batch.JOB}"\n[model]\nid="{entry["model_id"]}"\n'
        ).encode()
        files[f"experiments/assets/{entry['id']}.json"] = b"{}"
        files[f"experiments/assets/{entry['id']}.pt"] = b"test fixture, not tensors"
    return files


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "PLAN", tmp_path / "experiments/queues/layer_data_sae_20261007.json")
    monkeypatch.setattr(batch, "OUTPUT", tmp_path / "results/analysis/layer_data_sae_20261007")
    monkeypatch.setattr(batch, "SNAPSHOT", batch.OUTPUT / "state.json")
    monkeypatch.setattr(batch, "NATIVE", tmp_path / "native_sae")
    return tmp_path


def test_exact9_inventory_owned_finite_and_verbatim_jobs():
    entries = jobs()
    before = copy.deepcopy(entries)
    plan = batch.plan_for(entries, now=NOW)
    assert batch.validate_owned(plan, now=NOW) == NOW + timedelta(hours=6)
    assert plan["jobs"] == entries == before
    plan["jobs"][0]["preserve_unknown"]["v"] = 7
    assert entries == before
    assert plan["adopt_sessions"] == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("sessions", ["foreign"]),
        ("adopt_sessions", ["lds1007-a"]),
        ("session_prefix", "ldx1007"),
        ("cleanup_reserve_seconds", True),
        ("checkpoint_interval_seconds", 301),
        ("remote_health_probes", False),
        ("collection_retry_delay_seconds", 600),
        ("session_retry_seconds", 0),
        ("queue_extension_grace_seconds", 1),
        ("planned_models", []),
        ("prespecified_layers_zero_based", [63]),
        ("prespecified_bank_groups", ["foreign"]),
    ],
)
def test_altered_ownership_or_safety_refused(key, value):
    plan = batch.plan_for(jobs(), now=NOW)
    plan[key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


@pytest.mark.parametrize("hours", [0, -1, 5, 7, 100])
def test_no_short_or_extended_deadline(hours):
    plan = batch.plan_for(jobs(), now=NOW)
    plan["deadline"] = (NOW + timedelta(hours=hours)).isoformat()
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


def test_expired_can_report_but_not_launch_naive_refused():
    plan = batch.plan_for(jobs(), now=NOW)
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW + timedelta(hours=7))
    batch.validate_owned(plan, now=NOW + timedelta(hours=7), allow_expired=True)
    with pytest.raises(ValueError):
        batch.plan_for(jobs(), now=NOW.replace(tzinfo=None))


@pytest.mark.parametrize(
    "key,value",
    [
        ("id", "foreign"),
        ("model_id", "different"),
        ("layer_zero_based", 55),
        ("bank_group", "wrong"),
        ("max_attempts", 2),
        ("max_attempts", True),
        ("collection_timeout_seconds", 601),
        ("max_collection_attempts", 2),
        ("depends_on", ["old_job"]),
    ],
)
def test_job_inventory_or_compute_repeat_refused(key, value):
    plan = batch.plan_for(jobs(), now=NOW)
    plan["jobs"][0][key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


def test_missing_duplicate_or_extra_job_refused():
    for entries in (jobs()[:-1], jobs() + [jobs()[0]], [jobs()[0]] * 9):
        with pytest.raises(ValueError):
            batch.validate_owned(batch.plan_for(entries, now=NOW), now=NOW)


def test_commands_only_owned_and_no_shell_or_global_mutation():
    argv = batch.commands(batch.plan_for(jobs(), now=NOW), now=NOW)
    assert "--watchdog" in argv["controller"]
    assert argv["credentials"][argv["credentials"].index("--sessions") + 1 :][:3] == batch.SESSIONS
    assert argv["report"][-1] == "--save"
    assert "report_layer_data_sae_20261007.py" in argv["report"][1]
    assert not any(
        v in {"status", "prune", "reset", "bash", "-c"} for cmd in argv.values() for v in cmd
    )


def test_prepare_pure_and_pt_anchors_verbatim(isolated, monkeypatch):
    monkeypatch.setattr(
        batch,
        "helper",
        lambda: SimpleNamespace(build_inputs=lambda **k: (inputs(), jobs(), {"note": "pure"})),
    )
    before = list(isolated.rglob("*"))
    result = batch.prepare(now=NOW)
    assert list(isolated.rglob("*")) == before
    assert result["new_jobs"] == jobs()
    assert not result["applied"] and result["GPU_or_API_calls"] == 0
    assert len(result["proposed_files"]) == 27


def test_conflict_before_materialization(isolated):
    files = inputs()
    old = batch.input_path(next(iter(files)))
    old.parent.mkdir(parents=True)
    old.write_bytes(b"user change")
    with pytest.raises(ValueError, match="byte_exact"):
        batch.check_inputs(files, jobs())
    assert len([p for p in isolated.rglob("*") if p.is_file()]) == 1


@pytest.mark.parametrize(
    "path",
    [
        "../outside.json",
        "results/file.json",
        "experiments/../old.json",
        "experiments\\assets\\bad.pt",
    ],
)
def test_outside_or_noncanonical_inputs_refused(isolated, path):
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
def test_cli_conflicts_before_action(flags):
    with pytest.raises(SystemExit):
        batch.main(flags)


@pytest.mark.parametrize("timeout,refresher_error", [(False, False), (True, False), (False, True)])
def test_finite_child_lifecycle_only_own_children(isolated, monkeypatch, timeout, refresher_error):
    batch.PLAN.parent.mkdir(parents=True)
    batch.PLAN.write_text(json.dumps(batch.plan_for(jobs(), now=NOW)), encoding="utf8")
    monkeypatch.setattr(batch.sys, "platform", "linux")
    monkeypatch.setattr(batch, "CLI_PYTHON", isolated / "mock_cli")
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
        pid = 10

        def __init__(self):
            self.running = True

        def poll(self):
            return None if self.running else 0

        def wait(self, timeout):
            assert 0 < timeout <= 6 * 3600 + 600
            if self is children[0] and self.running and timeout > 20 and timed_out:
                raise batch.subprocess.TimeoutExpired("mock", timeout)
            self.running = False
            return 0

        def terminate(self):
            self.running = False

        def kill(self):
            pytest.fail("unexpected kill")

    timed_out = timeout

    def popen(argv, **kwargs):
        assert "shell" not in kwargs and kwargs["env"]["OMP_NUM_THREADS"] == "1"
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
