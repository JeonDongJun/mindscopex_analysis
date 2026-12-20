from scripts.build_research_queue_20261006 import behavior_job, build_plan


def test_queue_uses_three_exact_owned_sessions_and_finite_deadline():
    plan = build_plan()
    assert plan["deadline"] == "2026-10-06T23:00:00+09:00"
    assert plan["sessions"] == ["research1006-a", "research1006-b", "research1006-c"]
    assert plan["adopt_sessions"] == []
    assert len(plan["jobs"]) == 82
    assert len({job["id"] for job in plan["jobs"]}) == 82
    assert [job["id"] for job in plan["jobs"][:3]] == [
        "research_20261006_l47_group_matrix",
        "research_20261006_l55_group_matrix",
        "research_20261006_behavior_27b_common_chunk01_budget2048",
    ]


def test_followups_use_recorded_evidence_and_retrieval_does_not_recompute():
    plan = build_plan()
    for job in plan["jobs"]:
        assert job["max_attempts"] == 1
        assert job["max_collection_attempts"] == 3
    for kind, signal in (
        ("retry", "reasoning_truncated_cases"),
        ("confirmation", "behavior_lure_candidate_pairs"),
    ):
        job = behavior_job("27b", 1, kind)
        assert job["when"]["json_key"] == "signals." + signal
        assert job["when"]["value"] == 0
        assert job["when"]["op"] == ">"
