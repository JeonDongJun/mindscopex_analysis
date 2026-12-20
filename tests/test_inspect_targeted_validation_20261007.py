import copy

import pytest

from scripts.inspect_targeted_validation_20261007 import SESSIONS, snapshot


def inputs():
    return (
        {
            "session_prefix": "targeted1007", "owned_sessions": list(SESSIONS),
            "active_sessions": {SESSIONS[0]: "active"},
            "protected_sessions": {}, "imported_terminal_job_ids": ["old"],
            "jobs": {
                "old": {"status": "succeeded"}, "active": {"status": "running"},
                "pending": {"status": "pending"},
            },
        },
        {
            "session_prefix": "targeted1007", "sessions": list(SESSIONS),
            "adopt_sessions": [], "jobs": [{"id": "pending"}, {"id": "active"}],
        },
    )


def test_read_only_snapshot_separates_imported_history_and_pending_order():
    state, queue = inputs()
    before = copy.deepcopy((state, queue))
    result = snapshot(state, queue)
    assert (state, queue) == before
    assert result["own_workflow_counts"] == {"pending": 1, "running": 1}
    assert result["next_pending"] == ["pending"]
    assert result["GPU_or_kernel_mutations"] == result["queue_and_state_writes"] == 0


@pytest.mark.parametrize("field", ["state_prefix", "queue_prefix", "owned", "active", "adopt"])
def test_foreign_scope_rejected_before_any_remote_probe(field):
    state, queue = inputs()
    if field == "state_prefix":
        state["session_prefix"] = "foreign"
    elif field == "queue_prefix":
        queue["session_prefix"] = "foreign"
    elif field == "owned":
        state["owned_sessions"].append("foreign")
    elif field == "active":
        state["active_sessions"]["foreign"] = "active"
    else:
        queue["adopt_sessions"] = ["foreign"]
    with pytest.raises(ValueError):
        snapshot(state, queue)
