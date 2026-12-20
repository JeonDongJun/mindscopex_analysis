from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from experiments.runners.overnight_research import atomic_json
from scripts.research_observer import (
    Observer,
    behavior_lines,
    describe_group,
    finding_blocks,
    group_findings,
    publish_once,
    text_of,
    valid_behavior_completion,
)


def observer(tmp_path: Path) -> Observer:
    return Observer(
        tmp_path / "plan.json",
        tmp_path / "supervisor.json",
        tmp_path / "observer.json",
        tmp_path / "output",
    )


@pytest.mark.parametrize("suffix", [
    "<|im_end|>\n<|endoftext|>",
    "<|endoftext|>\n<|im_end|>",
    "\n<|im_end|>\n<|endoftext|>\n<|im_end|>\n",
])
def test_behavior_completion_repeated_suffixes_keep_raw_labels_and_protocol_checks(suffix):
    row = {"raw_text": "20" + suffix, "enable_thinking": False,
           "answer_label": "correct", "hit_max_tokens": False}
    before = row.copy()
    assert valid_behavior_completion(row)
    assert row == before
    assert valid_behavior_completion({**row, "enable_thinking": True, "answer": "20" + suffix})
    assert valid_behavior_completion({**row, "numeric_scoring_text": "20" + suffix})
    assert not valid_behavior_completion({**row, "hit_max_tokens": True})
    assert not valid_behavior_completion({**row, "thinking_protocol_ok": False})
    assert not valid_behavior_completion({**row, "raw_text": "20<|im_end|>extra" + suffix})
    assert not valid_behavior_completion({**row, "raw_text": "<think>Compute</think>20" + suffix})


def test_local_only_tick_never_calls_notion(tmp_path, monkeypatch):
    import scripts.research_observer as module

    atomic_json(tmp_path / "plan.json", {"sessions": [], "jobs": []})
    atomic_json(
        tmp_path / "supervisor.json", {"owned_sessions": [], "active_sessions": {}, "jobs": {}}
    )
    monkeypatch.setattr(module, "api", lambda *_a, **_k: pytest.fail("Notion is disabled"))
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "", ""),
    )
    obj = Observer(
        tmp_path / "plan.json",
        tmp_path / "supervisor.json",
        tmp_path / "observer.json",
        tmp_path / "output",
        publish_notion=False,
    )
    obj.tick()
    assert (tmp_path / "output" / "index.json").is_file()
    assert not obj.verified_page


@pytest.mark.parametrize(
    "result,expected",
    [
        (subprocess.CompletedProcess([], 0, "Status: BUSY", ""), "BUSY"),
        (subprocess.CompletedProcess([], 0, "Status: IDLE", ""), "IDLE"),
        (subprocess.CompletedProcess([], 1, "", "Session not found"), "NOT_FOUND"),
        (subprocess.CompletedProcess([], 0, "Status: NOT_FOUND", ""), "NOT_FOUND"),
        (subprocess.CompletedProcess([], 1, "Status: BUSY", "lookup failed"), "UNVERIFIED"),
        (subprocess.CompletedProcess([], 0, "unknown", ""), "UNVERIFIED"),
    ],
)
def test_runtime_checks_only_owned_exact_status_command(tmp_path, monkeypatch, result, expected):
    import scripts.research_observer as module

    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return result

    monkeypatch.setattr(module.subprocess, "run", run)
    obj = observer(tmp_path)
    obj.check_runtimes(
        {"owned_sessions": ["research-a"], "active_sessions": {"research-a": "job"}},
        {"sessions": ["research-a", "research-b"]},
    )
    assert calls[0][0] == ["colab", "status", "-s", "research-a"]
    assert calls[0][1]["timeout"] == 10
    assert obj.state["runtime_checks"]["research-a"]["kernel_status"] == expected
    obj.check_runtimes(
        {"owned_sessions": ["research-a"], "active_sessions": {"research-a": "job"}},
        {"sessions": ["research-a"]},
    )
    assert len(calls) == 1  # cooldown: no extra status call


@pytest.mark.parametrize("exc", [subprocess.TimeoutExpired("status", 10), OSError("unavailable")])
def test_runtime_timeout_or_cli_unavailable_is_deferred(tmp_path, monkeypatch, exc):
    import scripts.research_observer as module

    monkeypatch.setattr(
        module.subprocess, "run", lambda *_args, **_kwargs: (_ for _ in ()).throw(exc)
    )
    obj = observer(tmp_path)
    obj.check_runtimes(
        {"owned_sessions": ["research-a"], "active_sessions": {"research-a": "job"}},
        {"sessions": ["research-a"]},
    )
    assert obj.state["runtime_checks"]["research-a"]["kernel_status"] == "CHECK_DEFERRED"


@pytest.mark.parametrize(
    "allowed,owned,active",
    [
        (["research-a"], ["research-a"], {"research-b": "job"}),
        (["research-a"], [], {"research-a": "job"}),
        ("research-a", ["research"], {"research": "job"}),
        (["research-a"], "research-a", {"research-a": "job"}),
        (["research-a"], ["research-a"], {"research-a": "job", "research-b": "other"}),
    ],
)
def test_invalid_allowlist_is_rejected_before_any_status_call(
    tmp_path, monkeypatch, allowed, owned, active
):
    import scripts.research_observer as module

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unauthorized call")),
    )
    with pytest.raises(ValueError):
        observer(tmp_path).check_runtimes(
            {"owned_sessions": owned, "active_sessions": active}, {"sessions": allowed}
        )


def test_findings_require_actual_lure_rescue_and_ignore_random_and_discovery() -> None:
    groups = [
        {"phase": "heldout", "arm": "suppress", "correct_gain": 1, "paired_lure_to_correct": 0},
        {"phase": "discovery", "arm": "suppress", "correct_gain": 2, "paired_lure_to_correct": 2},
        {
            "phase": "heldout",
            "arm": "random_direction",
            "correct_gain": 2,
            "paired_lure_to_correct": 2,
        },
        {"phase": "heldout", "arm": "suppress", "correct_gain": 2, "paired_lure_to_correct": 2},
        {"phase": "heldout", "arm": "suppress", "correct_gain": -1},
    ]
    positive, negative = group_findings({"groups": groups})
    assert positive == [groups[3]]
    assert negative == [groups[4]]


def test_behavior_reports_modes_and_truncation_separately(tmp_path: Path) -> None:
    atomic_json(
        tmp_path / "baselines.json",
        [
            {"enable_thinking": False, "answer_label": "lure"},
            {"enable_thinking": True, "answer_label": "correct"},
            {"enable_thinking": True, "answer_label": "other", "hit_max_tokens": True},
        ],
    )
    lines = behavior_lines(tmp_path)
    assert "함정답 1회" in lines[0]
    assert "정답 1회" in lines[1] and "길이 제한 1회" in lines[1]


def test_ambiguous_published_marker_prevents_duplicate_append(monkeypatch) -> None:
    import scripts.research_observer as module

    marker = {
        "type": "paragraph",
        "paragraph": {"rich_text": [{"plain_text": "실험 기록 ID: once"}]},
    }
    monkeypatch.setattr(module, "page_blocks", lambda _: [marker])
    monkeypatch.setattr(
        module, "api", lambda *_: (_ for _ in ()).throw(AssertionError("duplicated write"))
    )
    assert publish_once("page", "once", [])


def test_group_summary_includes_harm_not_just_success() -> None:
    text = describe_group(
        {
            "case_id": "case",
            "n": 16,
            "baseline_correct": 2,
            "correct": 8,
            "paired_lure_to_correct": 6,
            "paired_correct_to_wrong": 1,
        }
    )
    assert "2→8회(16회 반복)" in text
    assert "정답→오답 1회" in text


def test_behavior_condition_scoring_and_timing_do_not_count_truncated_correct(tmp_path):
    atomic_json(
        tmp_path / "baselines.json",
        [
            {
                "enable_thinking": False,
                "condition": "trap",
                "answer_label": "lure",
                "numeric_scoring_text": "2",
                "elapsed_seconds": 1.0,
            },
            {
                "enable_thinking": False,
                "condition": "clean",
                "answer_label": "correct",
                "numeric_scoring_text": "3",
                "elapsed_seconds": 2.0,
            },
            {
                "enable_thinking": True,
                "condition": "trap",
                "answer_label": "correct",
                "numeric_scoring_text": "3",
                "hit_max_tokens": True,
                "elapsed_seconds": 3.0,
            },
            {
                "enable_thinking": True,
                "condition": "trap",
                "answer_label": "correct",
                "numeric_scoring_text": "$3",
                "elapsed_seconds": 5.0,
            },
        ],
    )
    lines = behavior_lines(tmp_path)
    assert len(lines) == 3
    assert any("OFF/함정" in line and "함정답 1회" in line for line in lines)
    assert any("OFF/대조" in line and "정답 1회" in line for line in lines)
    line = next(line for line in lines if "ON/함정" in line)
    assert (
        "정답 0회" in line
        and "위반 1회" in line
        and "길이 제한 1회" in line
        and "평균 4.00초" in line
    )


def test_finding_block_cap_and_unmatched_controls_are_explicit(tmp_path):
    groups = []
    for index in range(30):
        groups.append(
            {
                "phase": "heldout",
                "case_id": f"case{index}",
                "source_type": f"bank{index}",
                "condition": "trap",
                "arm": "suppress",
                "fraction": 1.0,
                "n": 4,
                "baseline_correct": 1,
                "correct": 2,
                "correct_gain": 1,
                "paired_lure_to_correct": 1,
            }
        )
    groups.append({**groups[0], "source_type": "harm", "correct_gain": -1, "correct": 0})
    for seed in range(3):
        groups.append({**groups[0], "arm": f"random_direction_{seed}", "correct_gain": 0})
    atomic_json(
        tmp_path / "artifacts/random_active_audit.json",
        [
            {
                "case_id": "case0",
                "source_type": "bank0",
                "fraction": 1.0,
                "matched": False,
                "reason": "insufficient_other_active_features_for_count_match",
            }
        ],
    )
    blocks = finding_blocks(
        {"id": "job"}, tmp_path, {"run_name": "research_20261006_job", "groups": groups}
    )
    texts = [text_of(item) for item in blocks]
    assert len(blocks) < 80
    assert any("총 31개 중 12개" in text for text in texts)
    assert any("미일치·제외 1개" in text for text in texts)
    assert any("손상 관찰" in text for text in texts)
    assert sum("random_direction_" in text for text in texts) == 3
    assert any("개발용 관찰" in text for text in texts)


def test_verified_completion_updates_placeholder_with_one_shared_page_read(tmp_path, monkeypatch):
    import scripts.research_observer as module

    run_dir = tmp_path / "results/runs/job"
    atomic_json(run_dir / "analysis.json", {"run_name": "job", "groups": []})
    obj = observer(tmp_path)
    atomic_json(obj.plan_path, {"notion_page_id": "page", "jobs": [{"id": "job"}], "sessions": []})
    atomic_json(
        obj.supervisor_state,
        {
            "jobs": {"job": {"status": "succeeded", "run_dir": str(run_dir)}},
            "owned_sessions": [],
            "active_sessions": {},
        },
    )
    obj.verified_page = True
    calls, reads = [], []
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(
        module.subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], 0, "", "")
    )
    monkeypatch.setattr(
        module,
        "page_blocks",
        lambda page: (
            reads.append(page)
            or [
                {
                    "id": "status",
                    "type": "paragraph",
                    "paragraph": {"rich_text": [{"plain_text": "현재 상태: 이전"}]},
                },
                {
                    "id": "completed",
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [
                            {
                                "plain_text": (
                                    "아직 없음. 파일 회수와 채점까지 확인된 결과만 추가한다."
                                )
                            }
                        ]
                    },
                },
            ]
        ),
    )
    monkeypatch.setattr(module, "api", lambda *args: calls.append(args) or {})
    obj.tick()
    assert len(reads) == 1
    assert len(calls) == 2
    completion = next(args[2] for args in calls if args[1] == "/blocks/completed")
    assert "검증 완료 결과 1개" in completion["paragraph"]["rich_text"][0]["text"]["content"]
    assert obj.state["completed_placeholder_count"] == 1
