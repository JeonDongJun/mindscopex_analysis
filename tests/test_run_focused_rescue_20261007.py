import json
import shutil
import tomllib
from datetime import UTC, datetime, timedelta

import pytest

from scripts import run_focused_rescue_20261007 as batch
from scripts.run_focused_rescue_20261007 import SESSIONS, commands, plan_for, validate_owned


def proposal():
    now = datetime(2026, 10, 7, 12, 0, tzinfo=UTC)
    jobs = [{"id": "research_20261007_focused_route_phases_test", "max_attempts": 1}]
    return now, plan_for(jobs, now=now)


def test_owned_finite_queue_command():
    now, plan = proposal()
    result = commands(plan, now=now)
    assert SESSIONS == ["fcr1007-a", "fcr1007-b", "fcr1007-c"]
    assert "--watchdog" in result["controller"]
    assert "--report" in result["report"]
    assert not any("status" == part for argv in result.values() for part in argv)
    assert plan["queue_extension_grace_seconds"] == 1800


@pytest.mark.parametrize(
    "field,value",
    [
        ("sessions", ["foreign-a"]),
        ("adopt_sessions", ["fcr1007-a"]),
        ("session_prefix", "opus1007"),
        ("remote_health_probes", False),
    ],
)
def test_foreign_or_unsafe_plan_rejected(field, value):
    now, plan = proposal()
    plan[field] = value
    with pytest.raises(ValueError):
        validate_owned(plan, now=now)


@pytest.mark.parametrize("hours", [-1, 0, 5])
def test_invalid_deadline(hours):
    now, plan = proposal()
    plan["deadline"] = (now + timedelta(hours=hours)).isoformat()
    with pytest.raises(ValueError):
        validate_owned(plan, now=now)


def test_repeats_or_unknown_job_rejected():
    now, plan = proposal()
    plan["jobs"][0]["max_attempts"] = 2
    with pytest.raises(ValueError):
        validate_owned(plan, now=now)
    plan["jobs"][0] = {"id": "unscoped", "max_attempts": 1}
    with pytest.raises(ValueError):
        validate_owned(plan, now=now)


def test_research_precedence_prefix_allowed():
    now, plan = proposal()
    plan["jobs"].append({"id": "research_20261007_focus_precedence_L47_v1", "max_attempts": 1})
    validate_owned(plan, now=now)


@pytest.fixture
def sealed_proposal(tmp_path, monkeypatch):
    relative = "experiments/plans/focused_precedence_rescue_20261007.json"
    source = batch.ROOT / relative
    data = json.loads(source.read_bytes())
    paths = set(data["proposed_files"])
    for job in data["new_jobs"]:
        config = tomllib.loads((batch.ROOT / job["config"]).read_text(encoding="utf-8"))
        paths.update(
            config["provenance"][f"{stem}_path"]
            for stem in ("job_source", "builder_source", "scanner_source")
        )
    paths.add(relative)
    for path in paths:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(batch.ROOT / path, destination)
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    return tmp_path / relative, data


def test_sealed_existing_inputs_need_no_fit(sealed_proposal):
    path, _ = sealed_proposal
    files, jobs = batch.sealed_precedence_inputs(path)
    assert len(files) == 9
    assert [j["layer_zero_based"] for j in jobs] == [47, 55, 63]


def test_sealed_input_tamper_rejected(sealed_proposal):
    path, data = sealed_proposal
    asset = batch.ROOT / next(iter(data["proposed_files"]))
    asset.write_bytes(asset.read_bytes() + b" ")
    with pytest.raises(ValueError, match="input_hash_changed"):
        batch.sealed_precedence_inputs(path)


def test_sealed_source_tamper_rejected(sealed_proposal):
    path, _ = sealed_proposal
    source = batch.ROOT / "experiments/jobs/targeted_opus_precedence_off_causal_20261007.py"
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source_hash_changed"):
        batch.sealed_precedence_inputs(path)


def test_other_proposal_path_rejected(sealed_proposal):
    path, _ = sealed_proposal
    with pytest.raises(ValueError, match="exact_owned"):
        batch.sealed_precedence_inputs(path.with_name("other.json"))


def test_reasoning_qualified_proposal_rejected(sealed_proposal):
    path, data = sealed_proposal
    data["reasoning_success_required"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="OFF_only"):
        batch.sealed_precedence_inputs(path)


def test_closed_queue_preserves_deadline_and_original_job(tmp_path, monkeypatch):
    now, plan = proposal()
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(batch, "PLAN", path)
    monkeypatch.setattr(batch, "validate_owned", lambda value: validate_owned(value, now=now))
    result = batch.append_files({}, [], close_queue=True)
    assert result["queue_closed_after_prespecified_jobs"]
    assert not result["deadline_extended"]
    assert not result["old_job_definitions_changed"]
    assert json.loads(path.read_bytes()) == plan


def test_repair_wait_requires_actual_recorded_failure(tmp_path, monkeypatch):
    now, plan = proposal()
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"jobs": {}}), encoding="utf-8")
    monkeypatch.setattr(batch, "PLAN", path)
    monkeypatch.setattr(batch, "SNAPSHOT", state)
    monkeypatch.setattr(batch, "validate_owned", lambda value: validate_owned(value, now=now))
    with pytest.raises(ValueError, match="recorded_route_interface_failure"):
        batch.append_files({}, [], await_repair=True)


def test_pending_report_cannot_claim_verified_results(tmp_path, monkeypatch):
    _, plan = proposal()
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(batch, "PLAN", path)
    monkeypatch.setattr(batch, "OUTPUT", tmp_path / "analysis")
    monkeypatch.setattr(batch, "SNAPSHOT", tmp_path / "missing.json")
    result = batch.report()
    assert result["status"] == "partial_or_pending"
    assert result["verified_conditions"] == 0
    summary = json.loads((tmp_path / "analysis/summary.json").read_bytes())
    assert summary["comparisons"] == []
    assert summary["actual_generation_calls"] == 0
    assert summary["runs"][0]["scientific_status"] == "not_yet_verified"


def test_report_counts_per_arm_not_per_question_role(tmp_path, monkeypatch):
    from scripts import prepare_opus_precedence_off_causal_20261007 as audit

    job_id = "research_20261007_focus_precedence_fixture"
    run = tmp_path / "results/runs/fixture"
    (run / "artifacts").mkdir(parents=True)
    (run / "analysis.json").write_text("{}", encoding="utf-8")
    ledger = []
    for arm in ("baseline", "K8", "K24"):
        for role, gold in (("trap", "10"), ("clean", "10"), ("counterfactual", "5")):
            answer = "5" if role == "trap" and arm != "K24" else gold
            ledger.append(
                {
                    "case_id": role,
                    "condition": role,
                    "arm": arm,
                    "answer": answer,
                    "correct_answer": gold,
                    "answer_label": "correct" if answer == gold else "lure",
                    "valid_complete_answer": True,
                    "generation_calls": 1,
                }
            )
    (run / "artifacts/response_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    plan = tmp_path / "queue.json"
    plan.write_text(
        json.dumps({"deadline": "fixture", "jobs": [{"id": job_id, "layer_zero_based": 47}]}),
        encoding="utf-8",
    )
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps({"jobs": {job_id: {"status": "succeeded", "run_dir": str(run)}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "PLAN", plan)
    monkeypatch.setattr(batch, "SNAPSHOT", state)
    monkeypatch.setattr(batch, "OUTPUT", tmp_path / "analysis")
    monkeypatch.setattr(audit, "audit_run", lambda path: {})
    batch.report()
    summary = json.loads((tmp_path / "analysis/summary.json").read_bytes())
    groups = {r["condition"]: r for r in summary["comparisons"]}
    assert set(groups) == {"baseline", "K8", "K24"}
    assert all(group["condition_slots"] == 3 for group in groups.values())
    assert all(group["initially_wrong"] == 1 for group in groups.values())
    assert all(group["initially_correct"] == 2 for group in groups.values())
    assert groups["K24"]["corrected"] == 1
    assert groups["K8"]["corrected"] == 0
    assert groups["K24"]["damaged"] == 0
