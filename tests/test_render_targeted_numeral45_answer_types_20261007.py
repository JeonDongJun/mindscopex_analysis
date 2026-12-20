"""Tiny read-only QA of completed format errors versus unavailable results."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from scripts import render_targeted_numeral45_answer_types_20261007 as view


def records():
    folder = view.ROOT / view.FOLDER
    return (
        view.csv_rows((folder / "answer_types.csv").read_bytes()),
        json.loads((folder / "metrics.json").read_bytes()),
        view.csv_rows((folder / "normal_feature_activations/feature_table.csv").read_bytes()),
    )


def test_actual_saved_rows_are_eight_complete_and_two_format_not_missing():
    rows, metrics, features = records()
    view.validate(rows, metrics, features)
    assert sum(r["K8_scoring_category"].startswith("single_number") for r in rows) == 2
    raw = view.document(rows)
    assert "출력이 잘린 것이 아닙니다" in raw
    assert "after_available=True" in raw
    assert "숫자 오답" in raw and "형식 위반" in raw and "24/24 정답" in raw
    assert "중단/출력 오류" not in raw
    for path in (
        "answer_types.csv",
        "metrics.json",
        "normal_feature_activations/feature_table.csv",
        "report.html",
    ):
        assert f'href="{path}"' in raw and (view.ROOT / view.FOLDER / path).is_file()


@pytest.mark.parametrize(
    "change", ["missing", "unavailable", "raw", "truncated", "RD", "feature_missing"]
)
def test_no_uncollected_or_altered_result_promoted_to_completed(change):
    rows, metrics, features = copy.deepcopy(records())
    if change == "missing":
        rows.pop()
    elif change == "unavailable":
        metrics["cases"][2]["outputs"]["fixed_bank"]["available"] = False
    elif change == "raw":
        rows[2]["K8_raw_text"] = "40"
    elif change == "truncated":
        rows[2]["ended_with_eos"] = "false"
    elif change == "RD":
        metrics["groups"][0]["RD3_correct"] = 0
    else:
        features[16]["after_available"] = "False"
    with pytest.raises(ValueError):
        view.validate(rows, metrics, features)


def test_new_view_receipt_only_and_original_sources_unchanged(tmp_path):
    folder = tmp_path / view.FOLDER
    for path in view.INPUT_PINS:
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(view.ROOT / view.FOLDER / path, target)
    proof = view.save(root=tmp_path)
    assert proof["original_files_preserved"] is True
    assert proof["scientific_audit_performed"] is False
    assert proof["output_sha256"] == view.sha((folder / view.OUTPUT).read_bytes())
    assert (
        proof["original_report_manifest_sha256_before"]
        == proof["original_report_manifest_sha256_after"]
    )
    assert (folder / view.RECEIPT).is_file()


def test_modified_input_pin_rejected_before_any_new_file(tmp_path):
    folder = tmp_path / view.FOLDER
    for path in view.INPUT_PINS:
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(view.ROOT / view.FOLDER / path, target)
    (folder / "answer_types.csv").write_bytes(b"fake")
    with pytest.raises(ValueError):
        view.save(root=tmp_path)
    assert not (folder / view.OUTPUT).exists()
