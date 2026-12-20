"""Whole96 support denominator fixtures; no GPU or SAE imports/loads."""

import copy
import json
from pathlib import Path

import pytest

from scripts import report_targeted_typepilot_discovery_support_20261007 as reporting
from tests import test_targeted_typepilot_recovered_wrappers_20261007 as fixtures


def report_for(tmp_path, monkeypatch):
    runs, _, _ = fixtures.make_sources(tmp_path, monkeypatch, (1, 2, 3))
    return reporting.planner.plan_runs(runs, root=tmp_path)


def test_whole_support_keeps_DISC_held_CF_distinct(tmp_path, monkeypatch):
    report = report_for(tmp_path, monkeypatch)
    summary = reporting.summarize_behavior(report)
    assert summary["eligible_DISC_pairs"] == 24
    assert summary["eligible_held_pairs_not_used_for_fit"] == 8
    assert summary["CF_cases_never_fit"] == 32
    assert summary["heldout_or_CF_used_to_find_features"] is False
    assert summary["SAE_loaded"] is False
    assert all(s["DISC_pairs"] == 6 for s in summary["support_by_type"])


def test_zero_eligible_reasons_are_descriptive_overlapping_not_feature_claims(
    tmp_path, monkeypatch
):
    report = report_for(tmp_path, monkeypatch)
    for pair in report["cohorts"][0]["paired_gates"]:
        if pair["split"] == "discovery":
            pair.update(
                behavior_gate=None,
                discovery_candidate=False,
                trap_OFF_label="correct",
                clean_OFF_label="other",
                trap_ON_label="truncated",
                ineligible_reasons=[
                    "trap_OFF_not_completed_error",
                    "clean_OFF_not_correct",
                    "trap_ON_truncated",
                    "trap_ON_not_completed_correct",
                ],
            )
    summary = reporting.summarize_behavior(report)
    assert summary["status"] == "no_eligible_DISC_no_SAE_load"
    assert summary["eligible_DISC_pairs"] == summary["feature_banks_created"] == 0
    assert len(summary["overlapping_rejection_reasons"]) == 16
    assert summary["rejection_reasons_mutually_exclusive"] is False
    assert all(
        s["trap_OFF_already_correct"] == s["clean_OFF_not_correct"] == s["trap_ON_truncated"] == 6
        for s in summary["support_by_type"]
    )


@pytest.mark.parametrize("mutation", ["source_partial", "pair_partial", "split", "type"])
def test_missing_or_changed_denominators_fail_closed(tmp_path, monkeypatch, mutation):
    report = report_for(tmp_path, monkeypatch)
    cohort = report["cohorts"][0]
    if mutation == "source_partial":
        report["sources"].pop()
    elif mutation == "pair_partial":
        cohort["paired_gates"][0]["complete_pair_inputs"] = False
    elif mutation == "split":
        next(p for p in cohort["paired_gates"] if p["split"] == "discovery")["split"] = (
            "internal_heldout_development"
        )
    else:
        cohort["paired_gates"][0]["primary_type"] = "unknown"
    with pytest.raises(ValueError):
        reporting.summarize_behavior(report)


def test_summary_output_is_separate_immutable_and_bound_to_actual_plan(tmp_path, monkeypatch):
    report = report_for(tmp_path, monkeypatch)
    target = tmp_path / reporting.SCRIPT_PATH
    target.write_bytes((reporting.ROOT / reporting.SCRIPT_PATH).read_bytes())
    summary = reporting.summarize_behavior(report)
    output = "results/analysis/targeted_20261007/support_fixture"
    saved = reporting.save_summary(output, report, summary, root=tmp_path)
    assert reporting.save_summary(output, report, summary, root=tmp_path) == saved
    actual = json.loads(Path(saved[1]).read_bytes())
    assert actual["actual_behavior_plan_sha256"] == reporting.planner.digest(
        reporting.planner.encoded(report)
    )
    changed = copy.deepcopy(summary)
    changed["status"] = "different"
    with pytest.raises(ValueError, match="frozen"):
        reporting.save_summary(output, report, changed, root=tmp_path)
    with pytest.raises(ValueError, match="Separate_local_analysis"):
        reporting.save_summary("results/runs/source", report, summary, root=tmp_path)


@pytest.mark.parametrize(
    "status", ["awaiting_analysis", "running", "pending", "failed", "succeeded"]
)
def test_original_terminal_state_is_required_before_any_fresh_audit(tmp_path, monkeypatch, status):
    runs, calls, _ = fixtures.make_sources(tmp_path, monkeypatch, (1, 2, 3))
    entries = [{"id": f"fake_27b_c{i:02}", "config": f"fixture_{i}.toml"} for i in (1, 2, 3)]
    state = {
        "jobs": {
            entry["id"]: {
                "status": status,
                "run_dir": run.relative_to(tmp_path).as_posix(),
                "fingerprint": reporting.reporting.fingerprint(entry),
            }
            for run, entry in zip(runs, entries, strict=True)
        }
    }
    if status in {"failed", "succeeded"}:
        reporting.require_terminal_sources(runs, root=tmp_path, plan={"jobs": entries}, state=state)
    else:
        with pytest.raises(ValueError, match="must_be_terminal"):
            reporting.require_terminal_sources(
                runs, root=tmp_path, plan={"jobs": entries}, state=state
            )
    assert calls == []
