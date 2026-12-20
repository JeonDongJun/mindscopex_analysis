"""Actual FULL V2 source and pending/null/no-pooling display boundaries."""

import copy
import csv
import io
import json
import tomllib
from pathlib import Path

import pytest

from scripts import report_targeted_reasoning_budget_v2_20261007 as report

RUN = "results/runs/20261007-031517_targeted_20261007_typepilot_on8192_v2_27b_1ce2d13dfd9e"
CONFIG = "experiments/configs/targeted_20261007_typepilot_on8192_v2_27b_1ce2d13dfd9e.toml"
JOB = "targeted_20261007_typepilot_on8192_v2_27b_1ce2d13dfd9e"


@pytest.fixture(scope="module")
def actual():
    if not (report.ROOT / RUN / "artifacts.zip").is_file():
        pytest.skip("Actual V2 FULL has not been collected in this checkout")
    native_state = Path(
        "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json")
    saved_state = report.ROOT / "results/analysis/targeted_validation_20261007/state.json"
    state_path = native_state if native_state.is_file() else saved_state
    if not state_path.is_file():
        pytest.skip("Actual controller/source-routing context is required by the frozen auditor")
    plan = json.loads(
        (report.ROOT / "experiments/queues/targeted_validation_20261007.json").read_bytes())
    return report.verified_rows(report.ROOT / RUN, plan=plan,
                                state=json.loads(state_path.read_bytes()))


def test_actual_FULL_wholeanswer_all4096_prefix_and_nativehead(actual):
    rows, audit = actual
    assert audit["FULL_all_member_hashes_verified"] is True
    assert len(rows) == 1
    row = rows[0]
    assert row["OFF_actual_answer"] == "13" and row["gold"] == "10"
    assert row["followup_final_answer"] == "10"
    assert row["followup_actual_generated_tokens"] == 5336
    assert row["followup_generation_seconds"] == pytest.approx(276.7301463069998)
    assert row["prefix_comparison"]["compared_tokens"] == 4096
    assert row["prefix_comparison"]["prefix_bit_exact"] is True
    assert row["source_first_head_input_sha256"] == row["followup_first_head_input_sha256"]
    assert row["first_token_OFF_wrong_vs_clean_correct_distinguishable"] is False
    assert row["source_original_workflow"]["status"] == "failed"
    assert row["effective_generation_policy"]["max_new_tokens"] == 8192
    assert row["combine_with_full96_accuracy_allowed"] is False


def routing(tmp_path, status="succeeded"):
    run = tmp_path / RUN
    run.mkdir(parents=True)
    config_path = tmp_path / CONFIG
    config_path.parent.mkdir(parents=True)
    raw = (report.ROOT / CONFIG).read_bytes()
    config_path.write_bytes(raw)
    (run / "config.toml").write_bytes(raw)
    config = tomllib.loads(raw.decode())
    asset_path = tmp_path / config["probe"]["cohort_path"]
    asset_path.parent.mkdir(parents=True)
    asset_path.write_bytes((report.ROOT / config["probe"]["cohort_path"]).read_bytes())
    source_path = tmp_path / report.authority.SCRIPT_PATH
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes((report.ROOT / report.authority.SCRIPT_PATH).read_bytes())
    entry = {"id": JOB, "config": CONFIG}
    state = {"jobs": {JOB: {"status": status, "run_dir": str(run),
                            "fingerprint": report.fingerprint(entry)}}}
    return {"jobs": [entry]}, state


@pytest.mark.parametrize("status", ["pending", "running", "collecting", "failed", "analyzing"])
def test_pending_or_computed_never_enters_results(tmp_path, monkeypatch, status):
    plan, state = routing(tmp_path, status)
    config = tomllib.loads((report.ROOT / CONFIG).read_text())
    asset = report.authority.load_inputs(config)
    monkeypatch.setattr(report.authority, "load_inputs", lambda *a, **k: asset)

    def forbidden(*args, **kwargs):
        raise AssertionError("A non-FULL run was treated as a scientific result")

    # Reporter own source is needed only to identify this fresh export.
    target = tmp_path / report.SCRIPT_PATH
    target.write_bytes((report.ROOT / report.SCRIPT_PATH).read_bytes())
    output = report.collect(plan, state, root=tmp_path, reader=forbidden)
    assert output["rows"] == []
    assert output["source_statuses"][0]["available"] is False
    assert output["source_statuses"][0]["followup_final_answer"] is None
    assert output["source_statuses"][0]["followup_actual_generated_tokens"] is None
    assert output["no_pooled_all_model_accuracy"] is True
    html = report.outputs(output)["report.html"].decode()
    assert "아직 결과 없음" in html


def test_incomplete_answer_stays_null_not_zero_and_hashmanifest_matches(actual):
    row = copy.deepcopy(actual[0][0])
    row.update(followup_final_answer=None, followup_completed=False,
               followup_outcome="still_truncated", followup_answer_label="truncated")
    data = {"rows": [row], "source_statuses": [], "interpretation_limit": report.LIMIT}
    files = report.outputs(data)
    csv_row = list(csv.DictReader(io.StringIO(files["cases.csv"].decode())))[0]
    assert csv_row["followup_final_answer"] == ""
    assert "답변 미완료" in files["report.html"].decode()
    manifest = json.loads(files["report_manifest.json"])
    for name, receipt in manifest["files"].items():
        assert report.authority.common.digest(files[name]) == receipt["sha256"]
    assert "원본 family-metadata" in files["README.md"].decode()
    assert "첫 토큰 J 점수로 구분할 수 없습니다" in files["README.md"].decode()


def test_fingerprint_and_returned_config_guard(tmp_path, monkeypatch):
    plan, state = routing(tmp_path)
    state["jobs"][JOB]["fingerprint"] = "changed"
    target = tmp_path / report.SCRIPT_PATH
    target.write_bytes((report.ROOT / report.SCRIPT_PATH).read_bytes())
    assert not report.collect(plan, state, root=tmp_path)["rows"]
    state["jobs"][JOB]["fingerprint"] = report.fingerprint(plan["jobs"][0])
    config = tomllib.loads((report.ROOT / CONFIG).read_text())
    asset = report.authority.load_inputs(config)
    monkeypatch.setattr(report.authority, "load_inputs", lambda *a, **k: asset)
    (tmp_path / RUN / "config.toml").write_bytes(b"changed actual configuration")
    with pytest.raises(ValueError, match="returned_config"):
        report.collect(plan, state, root=tmp_path)


def test_current_artifacts_cannot_differ_from_fresh_audit(tmp_path, actual):
    run = tmp_path / "source"
    (run / "artifacts").mkdir(parents=True)
    (run / "artifacts/baselines.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed_after_fresh_audit"):
        report._verified_json(run, "baselines.json", actual[1])


def test_wrong_scientific_status_never_displays_rows(monkeypatch):
    monkeypatch.setattr(report.authority, "audit_run", lambda *a, **k: {"status": "computed"})
    with pytest.raises(ValueError, match="complete_separate_V2"):
        report.verified_rows(report.ROOT / RUN)
