from __future__ import annotations

from scripts.render_overnight_report import matrix_splits, scoped_transfer_matrix, transfer_section


def run(scope):
    row = {"split": "control", "source_type": "cat24", "target_type": "crt_difference",
           "condition": "published_original", "arm": "suppress", "fraction": 1.0,
           "n": 50, "baseline_correct": 45, "correct": 44, "lure": 6, "truncated": 0,
           "invalid": 0, "n_cases": 50, "paired_correct_to_correct": 44,
           "paired_correct_to_lure": 1, "paired_correct_to_other": 0}
    return {"summary": {"evaluation_role": scope, "transfer_matrix": [row]}, "groups": []}


def test_external_bookkeeping_is_not_called_clean_or_fresh():
    scope = "external_published_source_transfer"
    assert matrix_splits(scope) == {"control"}
    assert len(scoped_transfer_matrix(run(scope))) == 1
    text = transfer_section(run(scope))
    assert "하겐도르프 원본" in text
    assert "새 독립 평가가 아닙니다" in text
    assert "함정을 제거한 대조 문항을 뜻하지 않습니다" in text
    assert "출판 원본 함정 문항" in text
    assert "새 문항에서 유형별 특징 줄이기" not in text
    assert "정답→오답·미완료" in text
    assert "45/50 → 44/50회" in text


def test_reused_synthetic_is_not_counted_as_separate_independent_test():
    scope = "exploratory_reused_synthetic_transfer_from_development"
    assert matrix_splits(scope) == {"heldout", "control"}
    text = transfer_section(run(scope))
    assert "앞서 사용한 42문항" in text
    assert "별도의 새 독립 평가로 세지 않습니다" in text


def test_unknown_scope_does_not_expand_control_range():
    assert matrix_splits("unknown") == {"heldout"}
    assert scoped_transfer_matrix(run("unknown")) == []
