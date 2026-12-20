"""No real execution, VM allocation, network requests or CLI cache writes."""

import copy
import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import warmup_owned_colab_kernels_20261031 as warmup

SESSION = "jfactor1031-d"
NOW = datetime(2026, 10, 31, 13, tzinfo=UTC)


class Store:
    def __init__(self, row):
        self.row = row

    def get(self, name):
        assert name == SESSION
        return copy.deepcopy(self.row)


@pytest.fixture
def fixture(tmp_path):
    paths = warmup.paths_for(SESSION, root=tmp_path, native_root=tmp_path / "native")
    state = {
        "deadline": warmup.DEADLINE.isoformat(), "owned_sessions": [SESSION],
        "active_sessions": {}, "protected_sessions": {}, "jobs": {},
        "transport_preallocations": {SESSION: {
            "status": "allocation_succeeded_awaiting_kernel", "requested_gpu": "T4",
            "request_count": 1, "requested_at": NOW.isoformat(),
        }},
    }
    warmup.atomic_json(paths["state"], state)
    warmup.atomic_json(paths["lease"], {"deadline": warmup.DEADLINE.isoformat()})
    row = {"name": SESSION, "endpoint": "fixture-endpoint", "kernel_id": None,
           "running": None, "token": "private-fixture-token", "url": "https://fixture.invalid/",
           "accelerator": "T4"}
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        compile(kwargs["input"], "warmup-code", "exec")
        nonce = re.search(r"'nonce':\s*'([0-9a-f]{32})'", kwargs["input"])[1]
        return SimpleNamespace(returncode=0, stderr="private-fixture-token", stdout=(
            "CLI diagnostic\n" + warmup.PREFIX + json.dumps({
                "nonce": nonce, "cuda_available": True, "gpu": "NVIDIA T4"
            }) + "\n"
        ))

    return SimpleNamespace(paths=paths, state=state, store=Store(row), calls=calls, run=run,
                           output=tmp_path / "sidecar", now=NOW,
                           fetch=lambda: [{"endpoint": "fixture-endpoint", "accelerator": "T4"}])


def once(fixture, **kwargs):
    return warmup.warmup_once(
        SESSION, paths=fixture.paths, output=fixture.output, store=fixture.store,
        fetch=kwargs.pop("fetch", fixture.fetch), run=kwargs.pop("run", fixture.run),
        now=kwargs.pop("now", lambda: fixture.now), **kwargs,
    )


def edit(fixture, function):
    value = json.loads(fixture.paths["state"].read_bytes())
    function(value)
    warmup.atomic_json(fixture.paths["state"], value)


def test_only_expected_seven_names_are_in_scope():
    assert set(warmup.OWNED) == {f"jfactor1031-{x}" for x in "abcd"} | {
        f"jread1031-{x}" for x in "abc"}
    with pytest.raises(ValueError):
        warmup.paths_for("foreign")


def test_dry_run_validates_without_intent_or_execution(fixture):
    result = once(fixture, dry_run=True)
    assert result["status"] == "eligible_verified_no_write_no_exec"
    assert fixture.calls == []
    assert not fixture.output.exists()


def test_warmup_is_one_nonce_print_cuda_name_only_and_no_state_writes(fixture):
    before = fixture.paths["state"].read_bytes()
    result = once(fixture)
    assert result["status"] == "nonce_verified_first_kernel_initialized"
    assert result["model_executed"] is False
    assert result["runtime_allocated"] is False
    assert result["nonce_verified"] is True
    assert len(fixture.calls) == 1
    args, options = fixture.calls[0]
    assert args == [warmup.CLI, "exec", "-s", SESSION, "--timeout", "40"]
    assert "get_device_name" in options["input"]
    assert not any(word in options["input"] for word in (
        "AutoModel", "from_pretrained", ".generate", "torch.load", "open("))
    assert fixture.paths["state"].read_bytes() == before
    assert "private-fixture-token" not in json.dumps(result)


def test_same_endpoint_never_gets_a_second_remote_cell(fixture):
    assert once(fixture)["status"] == "nonce_verified_first_kernel_initialized"
    assert once(fixture)["status"] == "prior_attempt_preserved_no_repeat"
    assert len(fixture.calls) == 1


@pytest.mark.parametrize("field", ["active_sessions", "protected_sessions", "analysis_waiting"])
def test_active_or_protected_session_is_never_initialized(fixture, field):
    edit(fixture, lambda state: state.update({field: {SESSION: "fixture-job"}}))
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


@pytest.mark.parametrize("status", sorted(warmup.BLOCKING))
def test_busy_job_status_is_never_initialized(fixture, status):
    edit(fixture, lambda state: state.update(jobs={
        "fixture-job": {"session": SESSION, "status": status, "pid": None}}))
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_stale_nonterminal_pid_that_is_still_alive_preserves_session(fixture):
    edit(fixture, lambda state: state.update(jobs={
        "fixture-job": {"session": SESSION, "status": "failed", "pid": os.getpid()}}))
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_missing_ownership_never_adopts_registration(fixture):
    edit(fixture, lambda state: state.update(owned_sessions=[]))
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


@pytest.mark.parametrize("field,value", [("kernel_id", "existing-kernel"),
                                          ("running", {"pid": 42}),
                                          ("name", "foreign"), ("accelerator", "L4")])
def test_existing_or_mismatched_cached_identity_is_preserved(fixture, field, value):
    fixture.store.row[field] = value
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_no_successful_preallocation_receipt_means_no_execution(fixture):
    edit(fixture, lambda state: state["transport_preallocations"][SESSION].update(
        status="verified_idle"))
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_assignment_endpoint_absence_means_no_execution(fixture):
    assert once(fixture, fetch=lambda: [])["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_assignment_hardware_mismatch_means_no_execution(fixture):
    assert once(fixture, fetch=lambda: [
        {"endpoint": "fixture-endpoint", "accelerator": "G4"}
    ])["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_controller_dispatching_after_first_inventory_read_cancels_before_cell(fixture):
    def fetch():
        edit(fixture, lambda state: state.update(active_sessions={SESSION: "new-live-job"}))
        return [{"endpoint": "fixture-endpoint", "accelerator": "T4"}]

    assert once(fixture, fetch=fetch)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_stop_marker_always_prevents_initialization(fixture):
    warmup.atomic_json(fixture.paths["stop"], {})
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_lease_cannot_extend_user_deadline(fixture):
    warmup.atomic_json(fixture.paths["lease"], {
        "deadline": (warmup.DEADLINE + timedelta(days=1)).isoformat()})
    assert once(fixture)["status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_near_deadline_warmup_is_not_started(fixture):
    assert once(fixture, now=lambda: warmup.DEADLINE - timedelta(seconds=30))[
        "status"] == "preserved_no_model_execution"
    assert fixture.calls == []


def test_timeout_never_repeats_an_ambiguous_remote_cell(fixture):
    def run(*args, **kwargs):
        fixture.calls.append(args)
        raise subprocess.TimeoutExpired("fixture", 55, output="PRIVATE_PROXY_TOKEN")

    result = once(fixture, run=run)
    assert result["status"] == "preserved_no_model_execution"
    assert "PRIVATE_PROXY_TOKEN" not in json.dumps(result)
    assert once(fixture, run=run)["status"] == "prior_attempt_preserved_no_repeat"
    assert len(fixture.calls) == 1


def test_wrong_nonce_never_reports_initialization_success(fixture):
    def run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stderr="", stdout=warmup.PREFIX + json.dumps({
            "nonce": "wrong", "cuda_available": True, "gpu": "NVIDIA T4"}))

    assert once(fixture, run=run)["status"] == "preserved_no_model_execution"


def test_duplicate_nonce_lines_are_ambiguous(fixture):
    def run(*args, **kwargs):
        result = fixture.run(*args, **kwargs)
        return SimpleNamespace(returncode=0, stderr="", stdout=result.stdout + result.stdout)

    assert once(fixture, run=run)["status"] == "preserved_no_model_execution"
