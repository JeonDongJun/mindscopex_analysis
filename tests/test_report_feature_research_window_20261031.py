import copy
import json
from datetime import UTC, datetime, timedelta

import pytest

from scripts import report_feature_research_window_20261031 as report

MODEL = report.MODELS[0]
COHORT = "a" * 64
ARCHIVE = "b" * 64
HARDWARE = {
    "gpu_names": ["Tesla T4"],
    "dtype": "bfloat16",
    "numerical_mode": "T4_hardware_emulated_BF16",
}
NOW = datetime(2026, 10, 31, 13, 35, tzinfo=UTC)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_campaign(root, name, state, plan):
    directory = report.CAMPAIGNS[name]["directory"]
    output = root / "results/analysis" / directory
    dump(output / "state.json", state)
    dump(root / "experiments/queues" / (directory + ".json"), plan)
    return output


def main_fixture(*, status="succeeded", verified=True, gate=None):
    job = {
        "id": "main_c00_2b",
        "model_id": MODEL,
        "dataset_sha256": COHORT,
        "phase": "mechanism_discovery",
        "cycle_index": 0,
    }
    receipt = {
        "job_id": job["id"],
        "model_id": MODEL,
        "dataset_sha256": COHORT,
        "phase": job["phase"],
        "scheduler_status": status,
        "verified": verified,
        "result_missing": not verified,
        "archive_sha256": ARCHIVE,
        "hardware_stratum": HARDWARE,
        "policy_gate": gate,
    }
    state = {
        "jobs": {job["id"]: {"status": status}},
        "model_local_stream": {"reviews": {job["id"]: receipt}},
    }
    return state, {"jobs": [job]}, receipt


def pilot_fixture(hardware2=None, *, full=True):
    jobs, rows, entries = [], {}, []
    for chunk in (1, 2):
        job = {
            "id": f"pilot_c{chunk}",
            "model_id": MODEL,
            "batch_index": 0,
            "chunk": chunk,
            "dataset_sha256": COHORT,
        }
        jobs.append(job)
        rows[job["id"]] = {"status": "succeeded"}
        entries.append(
            {
                "verified": True,
                "FULL_verified": full,
                "model_id": MODEL,
                "batch_index": 0,
                "chunk": chunk,
                "cohort_sha256": COHORT,
                "archive_sha256": ARCHIVE,
                "hardware_stratum": hardware2 if chunk == 2 and hardware2 else HARDWARE,
                "metrics": {
                    "pairs": 16,
                    "OFF_lure_clean_correct": 3,
                    "ON_recovered_pairs": 2,
                    "truncated": 1,
                    "invalid": 0,
                },
            }
        )
    return {"jobs": rows}, {"jobs": jobs}, {"runs": entries}


def test_missing_empty_and_partial_json_are_unknown_not_zero_effect(tmp_path):
    directory = tmp_path / "results/analysis" / report.CAMPAIGNS["main"]["directory"]
    directory.mkdir(parents=True)
    (directory / "state.json").write_text("", encoding="utf-8")
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    assert len(status["five_lines"]) == 5
    assert status["main_verified_results"] == []
    assert status["pilot_verified_results"] == []
    assert status["warnings"]
    assert status["chat_push"] is False
    assert status["remote_calls_performed"] is False
    assert all(
        m["intervention_effect_status"] == "not_executed_or_not_FULL_verified"
        for m in status["models"]
    )


def test_failed_c01_partial_support_is_not_official_success(tmp_path):
    state, plan, receipt = main_fixture(
        status="failed", verified=False, gate={"designated_lure_repairs": 10}
    )
    receipt["partial_eligible_pairs"] = 10
    save_campaign(tmp_path, "main", state, plan)
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    assert not status["main_verified_results"]
    assert status["campaigns"]["main"]["failed_or_incomplete_jobs"] == ["main_c00_2b"]
    assert "실패·불완전 1개" in status["five_lines"][2]
    assert status["models"][0]["main_FULL_jobs"] == 0


def test_strict_stream_full_without_candidate_is_not_zero_intervention(tmp_path):
    state, plan, _ = main_fixture()
    save_campaign(tmp_path, "main", state, plan)
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    assert len(status["main_verified_results"]) == 1
    assert status["models"][0]["intervention_effect_status"] == "not_measured_or_no_candidate"
    assert "개입 효과 0이라는 뜻이 아님" in report.render(status)


@pytest.mark.parametrize(
    "field,value",
    [
        ("verified", False),
        ("result_missing", True),
        ("archive_sha256", "missing"),
        ("phase", "wrong"),
        ("dataset_sha256", "c" * 64),
        ("hardware_stratum", {}),
    ],
)
def test_main_receipt_requires_exact_strict_proof(field, value):
    state, plan, receipt = main_fixture()
    receipt[field] = value
    assert report.scientific_main(state, plan, []) == []


def test_full_report_fallback_rejects_partial_or_native_unverified():
    state, plan, receipt = main_fixture()
    state["model_local_stream"]["reviews"] = {}
    entry = dict(receipt, FULL_verified=True, native_proof_verified=False)
    assert not report.scientific_main(state, plan, [{"runs": [entry]}])
    entry["native_proof_verified"] = True
    assert len(report.scientific_main(state, plan, [{"runs": [entry]}])) == 1


def test_frozen_fresh_confirmation_is_recorded_without_universal_claim(tmp_path):
    gate = {
        "policy_kind": "dense_direction",
        "designated_lure_repairs": 2,
        "harms": 0,
        "matched_net_gain": 2,
    }
    state, plan, receipt = main_fixture(gate=gate)
    plan["jobs"][0]["phase"] = receipt["phase"] = "mechanism_confirmation"
    receipt.update(
        fixed_policy={"policy_id": "frozen-id", "candidates": [{"kind": "dense_direction"}]},
        weak_confirmation_passed=True,
    )
    save_campaign(tmp_path, "main", state, plan)
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    result = status["main_verified_results"][0]
    assert result["policy_kind"] == "dense_direction"
    assert result["fixed_policy_fresh_cohort_review"] is True
    assert "약한 통과 신호 1개" in status["five_lines"][3]
    assert "일반화의 증명은 아님" in " ".join(status["limitations"])


def test_duplicate_main_same_dataset_not_counted_twice():
    state, plan, receipt = main_fixture()
    second = copy.deepcopy(plan["jobs"][0])
    second["id"] = "different_job_same_dataset"
    plan["jobs"].append(second)
    state["jobs"][second["id"]] = {"status": "succeeded"}
    state["model_local_stream"]["reviews"][second["id"]] = dict(receipt, job_id=second["id"])
    assert len(report.scientific_main(state, plan, [])) == 1


def test_pilot_completed_summary_without_strict_runs_never_counts():
    state, plan, summary = pilot_fixture(full=False)
    summary["models"] = [
        {"model_id": MODEL, "completed": True, "metrics": {"OFF_lure_clean_correct": 99}}
    ]
    assert report.scientific_aux(state, plan, [summary]) == []


def test_pilot_same_hardware_combines_two_chunks_but_not_duplicate_cache():
    state, plan, summary = pilot_fixture()
    entries = report.scientific_aux(state, plan, [summary, summary])
    assert len(entries) == 2
    grouped = report.groups(entries, pilot=True)
    assert len(grouped) == 1
    assert grouped[0]["complete_same_hardware_batch"] is True
    assert grouped[0]["metrics"]["OFF_lure_clean_correct"] == 6


def test_hardware_mixed_chunks_never_pool_or_claim_same_hardware_batch():
    state, plan, summary = pilot_fixture(
        hardware2={"gpu_names": ["NVIDIA L4"], "dtype": "bfloat16"}
    )
    grouped = report.groups(report.scientific_aux(state, plan, [summary]), pilot=True)
    assert len(grouped) == 2
    assert all(not g["complete_same_hardware_batch"] for g in grouped)
    assert {tuple(g["completed_chunks"]) for g in grouped} == {(1,), (2,)}
    assert all(g["metrics"]["OFF_lure_clean_correct"] == 3 for g in grouped)


def test_different_cohort_and_sae_dense_remain_separate():
    state, plan, _ = main_fixture(
        gate={"policy_kind": "sae_features", "designated_lure_repairs": 1}
    )
    entries = report.scientific_main(state, plan, [])
    second = dict(
        entries[0],
        job_id="fresh",
        dataset_sha256="c" * 64,
        policy_kind="dense_direction",
        policy_gate={"policy_kind": "dense_direction"},
    )
    assert len(report.groups(entries + [second])) == 2


def remote_fixture(state, plan, *, observed=NOW):
    job_id = plan["jobs"][0]["id"]
    state["jobs"][job_id]["status"] = "running"
    state["active_sessions"] = {"owned-a": job_id}
    return {
        "kind": "read_only_live_progress_sample_not_complete_native_proof",
        "method": "read_only_contents_GET",
        "remote_runtime_mutated": False,
        "completed_native_proof": False,
        "observed_at_utc": observed.isoformat(),
        "freshness_limit_seconds": 600,
        "samples": [
            {
                "session": "owned-a",
                "job_id": job_id,
                "stage": "native_OFF",
                "status": "running",
                "complete": False,
                "failed": False,
                "failure": None,
                "count": {"completed": 12},
            }
        ],
    }


@pytest.mark.parametrize("age,expected", [(0, 1), (599, 1), (601, None), (-1, None)])
def test_remote_observation_requires_freshness_not_scientific_full(tmp_path, age, expected):
    state, plan, _ = main_fixture()
    sample = remote_fixture(state, plan, observed=NOW - timedelta(seconds=age))
    save_campaign(tmp_path, "main", state, plan)
    dump(tmp_path / "results/runtime/feature_remote_progress_20261031.json", sample)
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    assert status["campaigns"]["main"]["remote_running_confirmed"] == expected
    assert not status["main_verified_results"]


def test_foreign_remote_session_not_adopted(tmp_path):
    state, plan, _ = main_fixture()
    sample = remote_fixture(state, plan)
    sample["samples"][0]["session"] = "foreign-session"
    save_campaign(tmp_path, "main", state, plan)
    dump(tmp_path / "results/runtime/feature_remote_progress_20261031.json", sample)
    status = report.build_status(tmp_path, native_root=tmp_path / "native", now=NOW)
    assert status["campaigns"]["main"]["remote_running_confirmed"] is None


def test_once_writes_three_outputs_and_leaves_inputs_unchanged(tmp_path):
    state, plan, _ = main_fixture()
    directory = save_campaign(tmp_path, "main", state, plan)
    before = (directory / "state.json").read_bytes()
    output = tmp_path / "report"
    report.watch(
        tmp_path, output=output, native_root=tmp_path / "native", once=True, clock=lambda: NOW
    )
    assert (directory / "state.json").read_bytes() == before
    assert len((output / "summary_5lines.txt").read_text(encoding="utf-8").splitlines()) == 5
    assert json.loads((output / "status.json").read_bytes())["chat_push"] is False
    assert "../factorial_mechanism_20261031/index.html" in (output / "index.html").read_text(
        encoding="utf-8"
    )


def test_watch_stops_at_1710_not_1700_and_sleeps_at_most_sixty(tmp_path):
    current, sleeps = [report.DEADLINE], []

    def sleep(seconds):
        sleeps.append(seconds)
        current[0] += timedelta(seconds=seconds)

    status = report.watch(
        tmp_path,
        output=tmp_path / "report",
        native_root=tmp_path / "native",
        clock=lambda: current[0],
        sleeper=sleep,
    )
    assert sleeps == [60] * 10
    assert status["phase"] == "final"


def test_two_campaign_stop_markers_end_watch_without_remote_actions(tmp_path):
    native = tmp_path / "native"
    for spec in report.CAMPAIGNS.values():
        dump(native / spec["directory"] / "stop_requested.json", {})
    status = report.watch(
        tmp_path,
        output=tmp_path / "report",
        native_root=native,
        clock=lambda: NOW,
        sleeper=lambda _: pytest.fail("must stop immediately"),
    )
    assert status["phase"] == "both_campaigns_stop_requested"


def test_only_one_campaign_stop_does_not_end_other_campaign_monitor(tmp_path):
    native = tmp_path / "native"
    dump(native / report.CAMPAIGNS["main"]["directory"] / "stop_requested.json", {})
    status = report.watch(
        tmp_path, output=tmp_path / "report", native_root=native, once=True, clock=lambda: NOW
    )
    assert status["phase"] == "monitoring"


def test_unique_report_watch_lock_prevents_duplicate_watchers(tmp_path):
    output = tmp_path / "report"
    with report.ReportLock(output / "watch.lock"):
        with pytest.raises((OSError, BlockingIOError)):
            report.watch(tmp_path, output=output, once=True, clock=lambda: NOW)
