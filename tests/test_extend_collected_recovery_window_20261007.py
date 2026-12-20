import copy
from datetime import datetime

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.extend_collected_recovery_window_20261007 import CAT_ID, MISSING_CLI, extended

NOW = datetime.fromisoformat("2026-10-07T07:10:00+09:00")


def sources():
    sessions = ["targeted1007-" + s for s in "abc"]
    jobs = [{"id": "job_" + s, "config": s + ".toml"} for s in "abc"]
    plan = {
        "session_prefix": "targeted1007",
        "sessions": sessions,
        "adopt_sessions": [],
        "deadline": "2026-10-07T07:30:00+09:00",
        "jobs": jobs,
    }
    state = {
        "session_prefix": "targeted1007",
        "deadline": plan["deadline"],
        "owned_sessions": sessions,
        "protected_sessions": {},
        "active_sessions": dict(zip(sessions, (j["id"] for j in jobs))),
        "jobs": {
            j["id"]: {"status": "analyzing", "session": s, "fingerprint": fingerprint(j)}
            for j, s in zip(jobs, sessions)
        },
    }
    evidence = {
        s: {
            "transport_verified": True,
            "scientific_checked": False,
            "job_fingerprint": fingerprint(j),
        }
        for s, j in zip(sessions, jobs)
    }
    health = {s: {"health_code": "remote_idle"} for s in sessions}
    return plan, state, evidence, health


def test_only_deadline_and_transparent_receipt_change():
    plan, state, proof, health = sources()
    originals = copy.deepcopy((plan, state, proof, health))
    p, s = extended(plan, state, proof, health, now=NOW)
    assert (plan, state, proof, health) == originals
    assert p["jobs"] == plan["jobs"] and s["jobs"] == state["jobs"]
    assert p["deadline"] == s["deadline"] == "2026-10-07T09:00:00+09:00"
    p["deadline"] = plan["deadline"]
    s["deadline"] = state["deadline"]
    del s["collected_recovery_window"]
    assert (p, s) == (plan, state)


@pytest.mark.parametrize(
    "code",
    ["remote_busy", "remote_kernel_missing", "probe_unavailable", "local_session_missing", None],
)
def test_unverified_kernels_refused(code):
    plan, state, proof, health = sources()
    health["targeted1007-c"] = {"health_code": code}
    with pytest.raises(ValueError, match="kernel"):
        extended(plan, state, proof, health, now=NOW)


def test_exact_retired_missing_c_is_allowed_without_promoting_science():
    plan, state, proof, health = sources()
    health["targeted1007-c"] = {
        "health_code": "local_session_missing",
        "verified_retirement_receipt": True,
    }
    _, new = extended(plan, state, proof, health, now=NOW)
    assert new["jobs"] == state["jobs"]


def test_receipt_cannot_authorize_other_session():
    plan, state, proof, health = sources()
    health["targeted1007-a"] = {
        "health_code": "local_session_missing",
        "verified_retirement_receipt": True,
    }
    with pytest.raises(ValueError, match="kernel"):
        extended(plan, state, proof, health, now=NOW)


@pytest.mark.parametrize(
    "deadline",
    ["2026-10-07T07:30:00+09:00", "2026-10-07T07:00:00+09:00", "2026-10-07T12:00:00+09:00"],
)
def test_no_shortening_or_unbounded_extension(deadline):
    with pytest.raises(ValueError, match="bounded"):
        extended(*sources(), now=NOW, deadline=deadline)


@pytest.mark.parametrize(
    "field,value",
    [
        ("transport_verified", False),
        ("transport_verified", 1),
        ("scientific_checked", True),
        ("scientific_checked", 0),
        ("job_fingerprint", "wrong"),
    ],
)
def test_complete_typed_scientific_unchecked_evidence_required(field, value):
    plan, state, proof, health = sources()
    proof["targeted1007-b"][field] = value
    with pytest.raises(ValueError, match="evidence_identity"):
        extended(plan, state, proof, health, now=NOW)


def test_original_definition_cannot_change():
    plan, state, proof, health = sources()
    plan["jobs"][0]["config"] = "other.toml"
    with pytest.raises(ValueError, match="definition_changed"):
        extended(plan, state, proof, health, now=NOW)


def test_protected_collection_never_interrupted():
    plan, state, proof, health = sources()
    state["protected_sessions"] = {"targeted1007-a": "job_a"}
    with pytest.raises(ValueError, match="unprotected"):
        extended(plan, state, proof, health, now=NOW)


def test_unmapped_interrupted_job_refused():
    plan, state, proof, health = sources()
    del state["active_sessions"]["targeted1007-a"]
    del proof["targeted1007-a"]
    with pytest.raises(ValueError, match="Every_interrupted_job"):
        extended(plan, state, proof, health, now=NOW)


def test_missing_or_extra_evidence_refused():
    plan, state, proof, health = sources()
    del proof["targeted1007-a"]
    with pytest.raises(ValueError, match="transport_evidence"):
        extended(plan, state, proof, health, now=NOW)


def test_unknown_job_status_not_normalized_to_success():
    plan, state, proof, health = sources()
    state["jobs"]["job_a"]["status"] = "done"
    with pytest.raises(ValueError, match="Unknown"):
        extended(plan, state, proof, health, now=NOW)


def missing_cat():
    plan, state, proof, health = sources()
    old = plan["jobs"][1]["id"]
    plan["jobs"][1]["id"] = CAT_ID
    record = state["jobs"].pop(old)
    record.update(status="running", fingerprint=fingerprint(plan["jobs"][1]))
    state["jobs"][CAT_ID] = record
    state["active_sessions"]["targeted1007-b"] = CAT_ID
    proof["targeted1007-b"].update(
        transport_verified=False,
        missing_original_launcher_receipt=True,
        reason_code=MISSING_CLI,
        job_fingerprint=record["fingerprint"],
        run_directory="/exact/cat/run",
    )
    return plan, state, proof, health


def test_real_missing_cli_is_failed_never_promoted_and_originals_preserved():
    plan, state, proof, health = missing_cat()
    before = copy.deepcopy((plan, state, proof, health))
    new_plan, new_state = extended(plan, state, proof, health, now=NOW)
    assert (plan, state, proof, health) == before
    assert new_plan["jobs"] == plan["jobs"]
    assert new_state["jobs"][CAT_ID]["status"] == "failed"
    assert new_state["jobs"][CAT_ID]["full_verified_success"] is False
    assert "targeted1007-b" not in new_state["active_sessions"]
    assert new_state["collected_recovery_window"]["workflow_failures_recorded"] == [CAT_ID]


@pytest.mark.parametrize(
    "field,value",
    [
        ("missing_original_launcher_receipt", False),
        ("reason_code", "generic_failure"),
        ("scientific_checked", True),
    ],
)
def test_cat_failure_exception_is_tightly_scoped(field, value):
    plan, state, proof, health = missing_cat()
    proof["targeted1007-b"][field] = value
    with pytest.raises(ValueError, match="evidence_identity"):
        extended(plan, state, proof, health, now=NOW)


def test_active_ownership_cannot_be_forged():
    plan, state, proof, health = sources()
    state["owned_sessions"].remove("targeted1007-a")
    with pytest.raises(ValueError, match="owned"):
        extended(plan, state, proof, health, now=NOW)


def test_exact_failed_cat_retirement_releases_only_missing_local_ownership():
    plan, state, proof, health = missing_cat()
    health["targeted1007-b"] = {
        "health_code": "local_session_missing",
        "verified_retirement_receipt": True,
    }
    _, new = extended(plan, state, proof, health, now=NOW)
    assert new["owned_sessions"] == ["targeted1007-a", "targeted1007-c"]
    assert new["jobs"][CAT_ID]["status"] == "failed"
    assert state["owned_sessions"] == list(plan["sessions"])


def test_missing_cat_cache_without_retirement_receipt_stays_protected():
    plan, state, proof, health = missing_cat()
    health["targeted1007-b"] = {"health_code": "local_session_missing"}
    with pytest.raises(ValueError, match="kernel"):
        extended(plan, state, proof, health, now=NOW)
