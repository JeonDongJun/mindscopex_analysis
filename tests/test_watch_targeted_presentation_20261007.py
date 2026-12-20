import pytest

from scripts.watch_targeted_presentation_20261007 import completed_signature


def test_other_session_prefix_rejected():
    with pytest.raises(ValueError, match="owned"):
        completed_signature({"session_prefix": "someone_else", "jobs": {}})


def test_imported_jobs_ignored_and_pending_remain_visible():
    state = {
        "session_prefix": "targeted1007",
        "imported_terminal_job_ids": ["historical"],
        "jobs": {
            "historical": {"status": "succeeded"},
            "new": {"status": "pending", "fingerprint": "frozen"},
        },
    }
    signature = completed_signature(state)
    assert signature == (("new", "pending", None, "frozen"),)
    state["jobs"]["new"].update(status="succeeded", run_dir="verified_run")
    assert completed_signature(state) != signature


def test_heartbeat_changes_do_not_repeat_export():
    state = {"session_prefix": "targeted1007", "jobs": {}}
    first = completed_signature(state)
    state["active_sessions"] = {"targeted1007-a": "new"}
    state["last_heartbeat"] = "now"
    assert completed_signature(state) == first
