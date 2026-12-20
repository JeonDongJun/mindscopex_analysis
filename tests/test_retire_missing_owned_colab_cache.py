"""Proof checks use fabricated connections and no network or Colab mutation."""

import copy

import pytest

from scripts.retire_missing_owned_colab_cache import idle_owned, missing_proof, remove_exact

NAME = "greedy1006-c"


def record():
    return {"name": NAME, "endpoint": "fixture-endpoint", "kernel_id": "fixture-kernel",
            "running": None, "token": "fixture-token", "url": "fixture-url", "unknown": [1]}


def health():
    return {"source": "jupyter_rest", "health_code": "remote_kernel_missing",
            "http_status": 404, "local_running": False}


def state():
    return {"owned_sessions": [NAME], "active_sessions": {}, "protected_sessions": {}, "jobs": {}}


def test_two_reads_and_exact_404_allow_proof_without_mutation():
    r = record()
    old = copy.deepcopy(r)
    missing_proof(r, [], [], health())
    idle_owned(state(), NAME)
    assert r == old


@pytest.mark.parametrize("which", (0, 1))
def test_either_assignment_match_refuses_retirement(which):
    reads = [[], []]
    reads[which] = [{"endpoint": "fixture-endpoint"}]
    with pytest.raises(ValueError):
        missing_proof(record(), *reads, health())


@pytest.mark.parametrize("key,value", (("http_status", True), ("http_status", 401),
    ("local_running", True), ("local_running", None), ("source", "local_cache"),
    ("health_code", "remote_idle"), ("health_code", "probe_unavailable")))
def test_nonproof_and_busy_auth_failure_refuse_retirement(key, value):
    h = health()
    h[key] = value
    with pytest.raises(ValueError):
        missing_proof(record(), [], [], h)


@pytest.mark.parametrize("field", ("active_sessions", "protected_sessions"))
def test_controller_active_and_protected_names_preserved(field):
    s = state()
    s[field][NAME] = "fixture-job"
    with pytest.raises(ValueError):
        idle_owned(s, NAME)


@pytest.mark.parametrize("status", ("running", "collecting", "analyzing", "awaiting_collection"))
def test_uncollected_and_active_jobs_preserved(status):
    s = state()
    s["jobs"]["fixture"] = {"session": NAME, "status": status}
    with pytest.raises(ValueError):
        idle_owned(s, NAME)


def test_unrelated_records_and_unknown_fields_preserved_in_pure_cas():
    records = {NAME: record(), "unrelated": {"token": "another-fixture", "running": True}}
    before = copy.deepcopy(records)
    result = remove_exact(records, NAME, record())
    assert result == {"unrelated": before["unrelated"]}
    assert records == before
    with pytest.raises(ValueError):
        remove_exact(records, NAME, {**record(), "kernel_id": "changed"})
