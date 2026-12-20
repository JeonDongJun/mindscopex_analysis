"""Pure native-shaped fixtures; no experiment, checkpoint, model or API calls."""

import copy
import hashlib
import json

import pytest

from scripts import report_layer_data_sae_20261007 as report
from scripts import run_layer_data_sae_20261007 as batch
from tests.test_run_layer_data_sae_20261007 import NOW, jobs


def science_proof(entry, *, dedup=False):
    arms = sorted(report.ARMS - ({"K8"} if dedup else set()))
    rows, attempts = [], []
    for i in range(100):
        cid = f"case_{i}"
        for arm in arms:
            rows.append(
                {
                    "case_id": cid,
                    "pair_id": f"pair_{i // 3}",
                    "condition_key": f"{cid}:{arm}",
                    "arm": arm,
                    "model_id": batch.MODEL,
                    "layer_zero_based": entry["layer_zero_based"],
                    "answer": "5",
                    "correct_answer": "5",
                    "lure_answer": "10",
                    "answer_label": "correct",
                    "valid_complete_answer": True,
                    "hit_max_tokens": False,
                    "condition": ["trap", "clean", "counterfactual", "numeric_control"][i % 4],
                    "primary_type": "premise",
                    "semantic_group": "mock_family",
                    "split": ["DISC", "HELD_SAME_FAMILY", "exploratory_probe", "numeric_control"][
                        i % 4
                    ],
                    "generation_calls": 1,
                    "elapsed_seconds": 0.5,
                    "control_geometry": {} if arm == "baseline" else {"actual_l2": 0.0},
                }
            )
            attempts.append({"case_id": cid, "arm": arm, "status": "completed"})
    return {
        "status": report.AUDIT_STATUS,
        "rows": rows,
        "attempts": attempts,
        "bank_group": entry["bank_group"],
        "layer_zero_based": entry["layer_zero_based"],
        "file_sha256": {},
        "archive_sha256": "fixture",
        "summary": {},
        "elapsed_seconds": 78,
        "technical_completed": True,
        "causal_protocol_gate": True,
        "OFF_only_feature_fit": True,
        "CF_or_HELD_or_numeric_used_for_fit": False,
        "source_named_weight_snapshot_available": True,
        "reasoning_solvability_verified": False,
    }


def mutate_row(proof, case, arm, **changes):
    row = next(r for r in proof["rows"] if r["case_id"] == f"case_{case}" and r["arm"] == arm)
    row.update(changes)
    return row


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "PLAN", tmp_path / "experiments/queues/layer_data_sae_20261007.json")
    monkeypatch.setattr(batch, "OUTPUT", tmp_path / "results/analysis/layer_data_sae_20261007")
    monkeypatch.setattr(batch, "SNAPSHOT", batch.OUTPUT / "state.json")
    monkeypatch.setattr(report, "OUTPUT", batch.OUTPUT)
    monkeypatch.setattr(
        report, "PRESENTATION", tmp_path / "results/analysis/presentation/layer_data_sae_20261007"
    )
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda p, **k: original(p, **{**k, "now": NOW}))
    return tmp_path


def install(root, entry, proof):
    run = root / "results/runs" / entry["id"]
    (run / "artifacts").mkdir(parents=True)
    config = root / entry["config"]
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(b"mockconfig")
    (run / "config.toml").write_bytes(b"mockconfig")
    for name, data in (
        ("progress.json", {"elapsed_seconds": 78}),
        (
            "case_metadata.json",
            [
                {
                    "case_id": "case_0",
                    "condition": "trap",
                    "primary_type": "premise",
                    "question": "<script>unsafe example</script>",
                    "correct_answer": "5",
                }
            ],
        ),
    ):
        raw = json.dumps(data).encode()
        (run / "artifacts" / name).write_bytes(raw)
        proof["file_sha256"][name] = hashlib.sha256(raw).hexdigest()
    (run / "analysis.json").write_text(json.dumps(proof), encoding="utf8")
    return {"status": "succeeded", "run_dir": str(run), "fingerprint": report.fingerprint(entry)}


def test_native_matrix_full_denominators_and_dedup():
    for dedup, n in ((False, 700), (True, 600)):
        rows, attempts = report.scoped_rows(science_proof(jobs()[0], dedup=dedup), jobs()[0])
        assert len(rows) == len(attempts) == n
        assert all(r["diagnostic_scope"] in {"baseline_behavior", "upstream_SAE"} for r in rows)


def test_l63_always_diagnostic_not_upstream():
    entry = jobs()[-1]
    rows, _ = report.scoped_rows(science_proof(entry), entry)
    assert all(
        r["diagnostic_scope"] == "direct_readout_control" for r in rows if r["arm"] != "baseline"
    )


def test_wrong_correction_invalid_baseline_not_wrong_and_damage_separate():
    proof = science_proof(jobs()[0])
    mutate_row(proof, 0, "baseline", answer="10", answer_label="lure")
    mutate_row(proof, 1, "baseline", valid_complete_answer=False, answer_label="invalid")
    mutate_row(proof, 2, "K24", answer="10", answer_label="lure")
    mutate_row(
        proof, 3, "K24", valid_complete_answer=False, answer_label="truncated", hit_max_tokens=True
    )
    rows, _ = report.scoped_rows(proof, jobs()[0])
    by_case = {r["case_id"]: r for r in rows if r["arm"] == "K24"}
    assert by_case["case_0"]["corrected"]
    assert not by_case["case_1"]["corrected"] and by_case["case_1"]["baseline_invalid"]
    assert by_case["case_2"]["damaged"]
    assert by_case["case_3"]["damaged"] and by_case["case_3"]["truncated"]


def test_alias_is_actual_same_case_not_extra_call_or_timing():
    proof = science_proof(jobs()[0])
    mutate_row(
        proof,
        0,
        "K24",
        generation_calls=0,
        alias_of_condition_key="case_0:baseline",
        elapsed_seconds=999,
    )
    next(a for a in proof["attempts"] if a["case_id"] == "case_0" and a["arm"] == "K24")[
        "status"
    ] = "aliased"
    rows, attempts = report.scoped_rows(proof, jobs()[0])
    groups, counts = report.aggregate(rows, {jobs()[0]["id"]: attempts})
    assert sum(r["generation_calls"] for r in rows) == 699
    assert sum(r["alias_of"] is not None for r in rows) == 1
    timing = next(t for t in report.timing_rows(rows) if t["arm"] == "K24")
    assert timing["sum_seconds"] == 49.5 and timing["actual_generation_calls"] == 99
    assert counts[jobs()[0]["id"]]["planned_slots"] == 700
    assert groups


def test_unavailable_kept_in_matrix_not_answer_failure():
    proof = science_proof(jobs()[0])
    proof["rows"] = [r for r in proof["rows"] if r["condition_key"] != "case_0:RD_19101"]
    next(a for a in proof["attempts"] if a["case_id"] == "case_0" and a["arm"] == "RD_19101")[
        "status"
    ] = "unavailable"
    rows, attempts = report.scoped_rows(proof, jobs()[0])
    _, counts = report.aggregate(rows, {jobs()[0]["id"]: attempts})
    assert counts[jobs()[0]["id"]]["by_arm"]["RD_19101"]["unavailable_slots"] == 1
    assert not any(r["damaged"] for r in rows)


@pytest.mark.parametrize(
    "changes",
    [
        {"generation_calls": True},
        {"generation_calls": 2},
        {"valid_complete_answer": 1},
        {"layer_zero_based": True},
        {"model_id": "wrong"},
        {"elapsed_seconds": -1},
        {"elapsed_seconds": float("nan")},
        {"generation_calls": 0, "alias_of_condition_key": "case_1:baseline"},
        {"split": "independent_family_heldout"},
    ],
)
def test_invalid_typed_or_foreign_row_refused(changes):
    proof = science_proof(jobs()[0])
    mutate_row(proof, 0, "K24", **changes)
    with pytest.raises(ValueError):
        report.scoped_rows(proof, jobs()[0])


def test_missing_arm_or_case_denominator_refused():
    for field, value in (("arm", "identity"), ("case_id", "case_99")):
        proof = science_proof(jobs()[0])
        proof["attempts"] = [a for a in proof["attempts"] if a[field] != value]
        with pytest.raises(ValueError):
            report.scoped_rows(proof, jobs()[0])


def test_all9_fresh_typed_scientific_receipts_and_escaped_report(isolated):
    plan, state, proofs = batch.plan_for(jobs(), now=NOW), {"jobs": {}}, {}
    for entry in plan["jobs"]:
        proof = science_proof(entry)
        state["jobs"][entry["id"]] = install(isolated, entry, proof)
        proofs[entry["id"]] = proof
    calls = []

    def audit(run, root):
        calls.append(run.name)
        return proofs[run.name]

    data = report.collect_report(plan, state, audit=audit)
    assert len(calls) == 9 and data["final_fresh_scientific_verification"]
    assert data["status"] == "complete_fresh_FULL_verified"
    assert data["actual_generation_calls"] == 6300
    assert data["planned_unique_questions"] == 100
    assert all(g["layer_zero_based"] != 63 for g in data["upstream_comparisons"])
    markup = report.render_report(data).decode()
    assert "&lt;script&gt;" in markup and "<script>unsafe" not in markup


@pytest.mark.parametrize(
    "status", ["pending", "running", "collecting", "analysis_waiting", "analyzing", "failed"]
)
def test_pending_runs_no_premature_science_or_failure_answers(isolated, status):
    plan = batch.plan_for(jobs(), now=NOW)
    data = report.collect_report(
        plan,
        {"jobs": {j["id"]: {"status": status} for j in plan["jobs"]}},
        audit=lambda *a, **k: pytest.fail("premature audit"),
    )
    assert data["rows"] == [] and data["actual_generation_calls"] == 0
    assert not data["final_fresh_scientific_verification"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("causal_protocol_gate", False),
        ("OFF_only_feature_fit", False),
        ("CF_or_HELD_or_numeric_used_for_fit", True),
        ("source_named_weight_snapshot_available", False),
    ],
)
def test_protocol_gate_refuses_counts_even_with_saved_receipt(isolated, key, value):
    plan, proof = batch.plan_for(jobs(), now=NOW), science_proof(jobs()[0])
    proof[key] = value
    record = install(isolated, jobs()[0], proof)
    data = report.collect_report(
        plan, {"jobs": {jobs()[0]["id"]: record}}, audit=lambda *a, **k: proof
    )
    assert data["rows"] == [] and data["runs"][0]["scientific_status"] == "fresh_audit_failed"


def test_changed_saved_receipt_and_changed_small_artifact_refuse_all_counts(isolated):
    plan, proof = batch.plan_for(jobs(), now=NOW), science_proof(jobs()[0])
    record = install(isolated, jobs()[0], proof)
    changed = copy.deepcopy(proof)
    changed["rows"][0]["generation_calls"] = True
    data = report.collect_report(
        plan, {"jobs": {jobs()[0]["id"]: record}}, audit=lambda *a, **k: changed
    )
    assert data["rows"] == []
    run = isolated / "results/runs" / jobs()[0]["id"]
    (run / "artifacts/progress.json").write_bytes(b"{}")
    data = report.collect_report(
        plan, {"jobs": {jobs()[0]["id"]: record}}, audit=lambda *a, **k: proof
    )
    assert data["rows"] == []


def test_preview_never_final_or_fresh_audit(isolated):
    plan, proof = batch.plan_for(jobs(), now=NOW), science_proof(jobs()[0])
    record = install(isolated, jobs()[0], proof)
    data = report.collect_report(
        plan,
        {"jobs": {jobs()[0]["id"]: record}},
        fresh=False,
        audit=lambda *a, **k: pytest.fail("preview fresh audit"),
    )
    assert data["rows"] and not data["final_fresh_scientific_verification"]
    assert data["cached_controller_summary_display_only"]


def test_preview_files_never_overwrite_final_or_presentation(isolated, monkeypatch):
    batch.PLAN.parent.mkdir(parents=True)
    batch.PLAN.write_text(json.dumps(batch.plan_for(jobs(), now=NOW)), encoding="utf8")
    report.OUTPUT.mkdir(parents=True)
    final = report.OUTPUT / "summary.json"
    final.write_bytes(b"prior final evidence")
    monkeypatch.setattr(report, "auditor", lambda: pytest.fail("pending preview auditor"))
    result = report.report(fresh=False)
    assert not result["final_fresh_scientific_verification"]
    assert final.read_bytes() == b"prior final evidence"
    assert not report.PRESENTATION.exists()
    assert (report.OUTPUT / "preview/report.html").is_file()
