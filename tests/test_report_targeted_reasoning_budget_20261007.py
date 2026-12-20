"""Separate-budget actual archive and no-pooling/unknown-answer regressions."""

import copy
import csv
import io
import json
from pathlib import Path

import pytest

from scripts import report_targeted_reasoning_budget_20261007 as report

RUNS = (
    "results/runs/20261007-015443_targeted_20261007_on8192_2b_869826ede5d8",
    "results/runs/20261007-015548_targeted_20261007_on8192_35ba3b_0765209597c6",
)


def fixture():
    path = report.DEFAULT / "metrics.json"
    if not path.is_file():
        pytest.skip("Actual completed budget presentation export unavailable")
    return json.loads(path.read_bytes())


@pytest.mark.parametrize(
    "index,answer,tokens,outcome",
    [
        (0, None, 8192, "still_truncated"),
        (1, "7", 4703, "recovered_correct"),
    ],
)
def test_actual_frozen_FULL_auditor_and_all4096_prefix_ids(index, answer, tokens, outcome):
    run = report.ROOT / RUNS[index]
    if not run.is_dir():
        pytest.skip("Actual FULL followup not collected in checkout")
    rows, audit = report.verified_rows(run)
    assert audit["status"] == "verified_complete_separate_ON8192_followup"
    row = rows[0]
    assert row["OFF_actual_answer"] == "10"
    assert row["followup_final_answer"] == answer
    assert row["followup_actual_generated_tokens"] == tokens
    assert row["followup_outcome"] == outcome
    assert row["prefix_comparison"]["compared_tokens"] == 4096
    assert row["prefix_comparison"]["prefix_bit_exact"] is True
    assert row["source_ON4096_generated_tokens"] == 4096
    assert row["no_SAE_or_steering"] is True
    assert row["combine_with_full96_accuracy_allowed"] is False


def test_incomplete_answer_is_null_not_zero_in_JSON_CSV_and_HTML():
    data = fixture()
    raw = report.outputs(data)
    assert set(raw) == {"metrics.json", "cases.csv", "report.html", "README.md"}
    rows = list(csv.DictReader(io.StringIO(raw["cases.csv"].decode())))
    incomplete = next(r for r in rows if r["followup_outcome"] == "still_truncated")
    assert incomplete["followup_final_answer"] == ""
    assert "答" not in raw["report.html"].decode()
    assert "答" not in raw["README.md"].decode()
    assert "답변 미완료" in raw["report.html"].decode()
    assert "모델 크기만의 효과" in raw["README.md"].decode()
    assert "서로 다른" in raw["metrics.json"].decode()
    assert data["no_pooled_all_model_accuracy"] is True


def routing(tmp_path, *, status="succeeded"):
    root = tmp_path
    run = root / "results/runs/budget"
    run.mkdir(parents=True)
    config = "experiments/configs/budget.toml"
    (root / config).parent.mkdir(parents=True)
    (root / config).write_bytes(b"fixture config")
    (run / "config.toml").write_bytes(b"fixture config")
    entry = {"id": "targeted_20261007_on8192_2b_fixture", "config": config}
    state = {
        "jobs": {
            entry["id"]: {
                "status": status,
                "run_dir": str(run),
                "fingerprint": report.fingerprint(entry),
            }
        }
    }
    return root, {"jobs": [entry]}, state


@pytest.mark.parametrize("status", ["running", "failed", "pending", "collecting"])
def test_compute_or_uncollected_is_never_a_negative_case(tmp_path, status):
    root, plan, state = routing(tmp_path, status=status)

    def forbidden(*args, **kwargs):
        raise AssertionError("Not FULL source reached actual reader")

    data = report.collect(plan, state, root=root, reader=forbidden)
    assert data["rows"] == []
    assert data["source_statuses"][0]["available"] is False
    assert data["source_statuses"][0]["controller_status"] == status


def test_fingerprint_config_and_duplicate_outcome_boundaries(tmp_path):
    root, plan, state = routing(tmp_path)
    original = copy.deepcopy(state)
    state["jobs"][plan["jobs"][0]["id"]]["fingerprint"] = "different"
    data = report.collect(
        plan, state, root=root, reader=lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )
    assert not data["rows"]
    assert "fingerprint_mismatch" in data["source_statuses"][0]["reason"]
    state = original
    (root / "results/runs/budget/config.toml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="config_changed"):
        report.collect(plan, state, root=root)


def test_followup_token_tamper_fails_independent_prefix_recount(monkeypatch):
    run = report.ROOT / RUNS[0]
    if not run.is_dir():
        pytest.skip("Actual followup not collected")
    audit = report.frozen.audit_run(run)
    path = run / "artifacts/baselines.json"
    changed = json.loads(path.read_bytes())
    changed[0]["generated_token_ids"][4095] += 1
    raw = report.frozen.encoded(changed)
    original = Path.read_bytes
    monkeypatch.setattr(report.frozen, "audit_run", lambda *a, **k: audit)
    monkeypatch.setattr(Path, "read_bytes", lambda p: raw if p == path else original(p))
    with pytest.raises(ValueError, match="prefix_or_token_count"):
        report.verified_rows(run)


def test_bad_scientific_status_fails_before_any_case_display(tmp_path, monkeypatch):
    root, _, _ = routing(tmp_path)
    monkeypatch.setattr(report.frozen, "audit_run", lambda *a, **k: {"status": "computed"})
    with pytest.raises(ValueError, match="actual_ON8192_FULL"):
        report.verified_rows(root / "results/runs/budget", root=root)
