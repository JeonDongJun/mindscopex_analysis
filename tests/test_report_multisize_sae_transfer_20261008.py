"""Synthetic ledgers only: correct denominators, damage and fail-closed reporting."""

import hashlib
import json
from datetime import UTC, datetime

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts import report_multisize_sae_transfer_20261008 as report
from scripts import run_multisize_sae_transfer_20261008 as batch

NOW = datetime(2026, 10, 8, 0, 0, tzinfo=UTC)


def entry(model="Qwen/Qwen3.5-2B"):
    key = model.removeprefix("Qwen/Qwen3.5-")
    return {
        "id": batch.PREFIX + key.replace("-", ""),
        "model_id": model,
        "model_key": key,
        "layers_zero_based": batch.LAYERS[model],
        "config": f"experiments/configs/mst_fixture_{key}.toml",
        "max_attempts": 1,
        "collection_timeout_seconds": 600,
        "max_collection_attempts": 3,
        "depends_on": [],
    }


def proof(entry, *, unavailable_layer=None):
    attempts, rows = [], []
    for i in range(100):
        cid = f"case{i:03}"
        condition = ("trap", "clean", "counterfactual", "numeric_control")[i % 4]
        meta = {
            "case_id": cid,
            "condition": condition,
            "primary_type": "premise",
            "semantic_group": "fixture_family",
            "split": "DISC" if i < 50 else "HELD_SAME_FAMILY",
            "correct_answer": "10",
            "lure_answer": "5",
        }
        specs = [(None, "baseline", None)]
        for layer in entry["layers_zero_based"]:
            specs.append((layer, "identity", None))
            specs.extend(
                (layer, arm, alpha)
                for alpha in report.ALPHAS
                for arm in sorted(report.ARMS - {"baseline", "identity"})
            )
        for layer, arm, alpha in specs:
            key = report.condition_key(cid, layer, arm, alpha)
            unavailable = layer == unavailable_layer and arm not in {"baseline", "identity"}
            attempt = {
                "case_id": cid,
                "condition_key": key,
                "arm": arm,
                "layer_zero_based": layer,
                "alpha": alpha,
                "status": "unavailable" if unavailable else "completed",
            }
            if unavailable:
                attempt["unavailable_reason"] = "fixture_calibration_rejected"
            attempts.append(attempt)
            if unavailable:
                continue
            baseline_correct = i >= 25
            corrected = i < 3 and arm == "K24"
            damaged = i == 26 and arm == "K24"
            correct = (baseline_correct or corrected) and not damaged
            row = {
                **meta,
                **attempt,
                "model_id": entry["model_id"],
                "answer": "10" if correct else "5",
                "answer_label": "correct" if correct else "lure",
                "valid_complete_answer": True,
                "hit_max_tokens": False,
                "generation_calls": 1,
                "elapsed_seconds": 0.2,
                "control_geometry": {
                    "actual_l2": 1.0 if arm not in {"baseline", "identity"} else 0.0,
                    "active_features": [1, 2],
                    "target_arm": "K24" if arm.startswith("RD_") else None,
                },
            }
            rows.append(row)
    return {
        "status": report.AUDIT_STATUS,
        "model_id": entry["model_id"],
        "layers_zero_based": entry["layers_zero_based"],
        "rows": rows,
        "attempts": attempts,
        "technical_completed": True,
        "causal_protocol_gate": True,
        "source_named_weight_snapshot_available": True,
        "CF_or_HELD_or_numeric_used_for_fit": False,
        "reasoning_solvability_verified": False,
        "archive_sha256": "fixture_archive",
        "elapsed_seconds": 10.0,
        "summary": {"completed": True},
        "file_sha256": {},
    }


def test_all3400_denominator_100baseline_ownlastsite_and_damage():
    job = entry()
    own, attempts = report.scoped_rows(proof(job), job)
    assert len(own) == len(attempts) == 3400
    assert len([r for r in own if r["arm"] == "baseline"]) == 100
    totals = report.aggregate(own, detailed=False)
    k24 = [r for r in totals if r["arm"] == "K24"]
    assert len(k24) == 6
    assert all(r["planned_slots"] == r["available_slots"] == 100 for r in totals)
    assert all(r["initially_wrong"] == 25 and r["initially_correct"] == 75 for r in totals)
    assert all(r["corrected"] == 3 and r["damaged"] == 1 for r in k24)
    assert all(
        r["diagnostic_scope"] == "direct_readout_control"
        for r in own
        if r["layer_zero_based"] == 23
    )
    assert all(
        r["diagnostic_scope"] == "upstream_Base_SAE_transfer"
        for r in own
        if r["layer_zero_based"] == 17
    )
    rd = report.rd_comparisons(totals)
    assert len(rd) == 6 and all(r["norm_reference_arm"] == "K24" for r in rd)
    assert all(r["RD_corrected_min"] == r["RD_corrected_max"] == 0 for r in rd)
    detail = report.rd_comparisons(report.aggregate(own), detailed=True)
    assert len(detail) > 6 and all(r["all_planned_available_each_arm"] for r in detail)
    assert all("split" in r and "semantic_group" in r for r in detail)


def test_calibration_rejected_site_kept_unavailable_not_wrong_or_damage():
    job = entry()
    own, _ = report.scoped_rows(proof(job, unavailable_layer=17), job)
    unavailable = [r for r in own if not r["available"]]
    assert len(unavailable) == 1000
    assert all(r["unavailable_reason"] == "fixture_calibration_rejected" for r in unavailable)
    assert all(r["after_valid"] is r["corrected"] is r["damaged"] is None for r in unavailable)
    totals = report.aggregate(own, detailed=False)
    rejected = [
        r
        for r in totals
        if r["layer_zero_based"] == 17 and r["arm"] not in {"baseline", "identity"}
    ]
    assert all(
        r["planned_slots"] == r["unavailable_slots"] == 100 and r["available_slots"] == 0
        for r in rejected
    )
    assert all(r["damaged"] == r["corrected"] == r["initially_wrong"] == 0 for r in rejected)
    rd = [r for r in report.rd_comparisons(totals) if r["layer_zero_based"] == 17]
    assert all(not r["all100_available_each_arm"] and r["K24_corrected"] is None for r in rd)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "foreign_model",
        "foreign_layer",
        "bad_strength",
        "baseline_alias",
        "metadata",
        "fake_alias",
        "identity_unavailable",
    ],
)
def test_incomplete_or_false_native_matrix_refused(mutation):
    job = entry()
    data = proof(job)
    if mutation == "missing":
        data["attempts"].pop()
    elif mutation == "duplicate":
        data["attempts"][-1] = data["attempts"][0]
    elif mutation == "foreign_model":
        data["rows"][1]["model_id"] = "Qwen/Qwen3.5-9B"
    elif mutation == "foreign_layer":
        data["rows"][1]["layer_zero_based"] = 55
    elif mutation == "bad_strength":
        data["rows"][2]["alpha"] = True
    elif mutation == "baseline_alias":
        data["rows"][0]["alias_of_condition_key"] = "bad"
    elif mutation == "metadata":
        data["rows"][1]["correct_answer"] = "999"
    elif mutation == "fake_alias":
        data["rows"][2]["alias_of_condition_key"] = "case999:baseline"
        data["rows"][2]["generation_calls"] = 0
        data["attempts"][2]["status"] = "aliased"
    else:
        key = data["rows"][1]["condition_key"]
        data["rows"] = [r for r in data["rows"] if r["condition_key"] != key]
        data["attempts"][1]["status"] = "unavailable"
    with pytest.raises(ValueError):
        report.scoped_rows(data, job)


def test_physical_alias_generation_count_and_time_not_duplicated():
    job = entry()
    data = proof(job)
    row = data["rows"][2]
    baseline = data["rows"][0]
    row.update(
        alias_of_condition_key=baseline["condition_key"],
        generation_calls=0,
        answer=baseline["answer"],
        answer_label=baseline["answer_label"],
    )
    data["attempts"][2]["status"] = "aliased"
    own, _ = report.scoped_rows(data, job)
    assert sum(r["generation_calls"] for r in own) == 3399
    assert sum(r["alias_of"] is not None for r in own) == 1
    assert sum(r["actual_generation_calls"] for r in report.timing_rows(own)) == 3399


def plan():
    return batch.plan_for([entry(m) for m in batch.MODELS], now=NOW)


def test_pending_report_no_modelcalls_no_false_complete():
    data = report.collect_report(
        plan(), {"jobs": {}}, audit=lambda *a, **k: pytest.fail("unexpected audit")
    )
    assert data["status"] == "partial_or_pending"
    assert data["rows"] == []
    assert not data["final_fresh_scientific_verification"]
    assert data["planned_slots_total"] == 10200
    assert data["base_to_posttrained_transfer"] and not data["exact_SAE_training_match"]
    text = report.render_report(data).decode()
    assert "Base" in text and "2B" in text and "출력 직전" in text


@pytest.fixture
def collected(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(report, "select_examples", lambda cases: [])
    current = plan()
    state = {"jobs": {}}
    proofs = {}
    for job in current["jobs"]:
        run = tmp_path / "results/runs" / job["model_key"]
        (run / "artifacts").mkdir(parents=True)
        config = batch.input_path(job["config"])
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_bytes(b"fixture_config")
        (run / "config.toml").write_bytes(config.read_bytes())
        data = proof(job)
        for name, value in (
            ("progress.json", {"elapsed_seconds": 10.0}),
            ("case_metadata.json", []),
        ):
            raw = json.dumps(value).encode()
            (run / "artifacts" / name).write_bytes(raw)
            data["file_sha256"][name] = hashlib.sha256(raw).hexdigest()
        (run / "analysis.json").write_text(json.dumps(data), encoding="utf8")
        proofs[str(run)] = data
        state["jobs"][job["id"]] = {
            "status": "succeeded",
            "fingerprint": fingerprint(job),
            "run_dir": str(run),
        }
    return current, state, proofs


def test_complete_requires_fresh_equal_receipts_and_smallhash(collected):
    current, state, proofs = collected

    def audit(run, **kwargs):
        return proofs[str(run)]

    data = report.collect_report(current, state, audit=audit)
    assert data["final_fresh_scientific_verification"]
    assert data["actual_generation_calls"] == 10200
    assert len(data["rows"]) == 10200
    cached = report.collect_report(
        current, state, fresh=False, audit=lambda *a, **k: pytest.fail("cached calls audit")
    )
    assert not cached["final_fresh_scientific_verification"]
    first = next(iter(proofs.values()))
    first["summary"]["changed"] = True
    failed = report.collect_report(current, state, audit=audit)
    assert failed["status"] == "partial_or_pending" and not failed["runs"][0]["available"]


def test_smallartifact_or_config_changed_after_audit_refused(collected):
    current, state, proofs = collected
    run = report.Path(state["jobs"][current["jobs"][0]["id"]]["run_dir"])
    (run / "artifacts/progress.json").write_bytes(b"changed")
    data = report.collect_report(current, state, audit=lambda run, **k: proofs[str(run)])
    assert not data["final_fresh_scientific_verification"] and not data["runs"][0]["available"]


def test_preview_never_writes_presentation_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(batch, "SNAPSHOT", tmp_path / "state.json")
    batch.PLAN.write_text(json.dumps(plan()), encoding="utf8")
    monkeypatch.setattr(report, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(report, "PRESENTATION", tmp_path / "presentation")
    result = report.report(fresh=False)
    assert not result["final_fresh_scientific_verification"]
    assert (report.OUTPUT / "preview/report.html").is_file()
    assert not report.PRESENTATION.exists()
