"""Presentation denominators, aliasing and exclusion without GPU/model loading."""

from __future__ import annotations

import copy
import csv
import io
import json

import pytest

from scripts import report_targeted_type_bank_causal_20261007 as report


@pytest.fixture
def item():
    cases = [
        {
            "case_id": condition,
            "condition": condition,
            "split": "discovery" if condition in {"trap", "clean"} else "safety_only",
            "semantic_group": "transport_one_family",
            "pair_id": "transport_pair",
            "primary_type": "premise",
            "prompt": "Exact problem <not HTML> " + condition,
            "question": "Question " + condition,
            "correct_answer": gold,
            "lure_answer": "3",
        }
        for condition, gold in (
            ("trap", "7"),
            ("clean", "7"),
            ("counterfactual_1", "3"),
            ("counterfactual_2", "0"),
        )
    ]
    banks = [
        {
            "bank_id": "bank8",
            "requested_widths": [8],
            "feature_ids": list(range(8)),
            "actual_width": 8,
        },
        {
            "bank_id": "bank24",
            "requested_widths": [24],
            "feature_ids": list(range(24)),
            "actual_width": 24,
        },
    ]
    asset = {
        "cases": cases,
        "banks": banks,
        "bank_scope": "family_exploratory_candidate",
        "behavior_gate": "B_OTHER",
        "primary_type": "premise",
        "stage": "discovery_causal",
        "bundle_id": "fixed_bundle",
        "alpha": 1.25,
        "encoder_algorithm": "fixed_own_encoder",
        "source_model_regime": {"key": "native_old_named_source"},
        "source_runs": [{"n_cases": 32}, {"n_cases": 32}],
    }
    rows, attempts = [], report.science.planned_attempts(cases, banks)
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        case = next(c for c in cases if c["case_id"] == cid)
        answer = "10" if cid in {"trap", "counterfactual_1"} else case["correct_answer"]
        if arm == "K24" and cid == "counterfactual_1":
            answer = "3"
        label = "correct" if answer == case["correct_answer"] else "other"
        baseline_state = arm in {"baseline", "identity"}
        physical = "h0_" + cid if baseline_state else arm + "_post_" + cid
        norm = 0.0 if baseline_state else 10.0
        row = {
            **case,
            "arm": arm,
            "condition_key": cid + ":" + arm,
            "enable_thinking": False,
            "model_id": report.science.MODEL,
            "generation_calls": 1,
            "generation_reused_noop": False,
            "answer_label": label,
            "answer": answer,
            "raw_text": "=dangerous formula " + answer,
            "valid_complete_answer": True,
            "generated_token_ids": [int(answer), 99],
            "h0_sha256": "h0_" + cid,
            "observed_post_sha256": physical,
            "actual_delta_sha256": "delta_" + physical,
            "actual_edit_l2": norm,
        }
        rows.append(row)
        attempt["status"] = "completed"
        if arm != "baseline":
            attempt["control_geometry"] = {"available": True, "actual_l2": norm}
    return {
        "asset": asset,
        "rows": rows,
        "attempts": attempts,
        "config": {"model": {"id": report.science.MODEL, "revision": "fixed_pin"}},
        "evidence": {"run_directory": "one_actual_run"},
    }


def test_inputs_are_not_condition_slots_or_independent_repeats(item):
    report.validate_condition_matrix(item["asset"], item["rows"], item["attempts"])
    metrics = report.assemble([item], [])
    scope = metrics["scopes"][0]
    assert scope["unique_inputs"] == 4
    assert scope["semantic_lineage_count"] == 1
    assert scope["planned_condition_slots"] == 28
    assert scope["available_condition_slots"] == 28
    assert scope["unique_recipient_physical_states"] == 24
    assert scope["source_behavior_inputs_FULL_verified"] == 64
    assert scope["generic_intuition_feature_claim"] is False
    counts = {(c["arm"], c["condition"]): c for c in metrics["condition_counts"]}
    assert counts["baseline", "all"]["correct"] == 2
    assert counts["K24", "all"]["correct"] == 3
    assert counts["K24", "counterfactual_1"]["OTHER_to_correct"] == 1
    assert counts["K24", "trap"]["OTHER_to_correct"] == 0
    assert counts["K24", "all"]["designated_foil_to_correct"] == 0
    assert counts["K24", "all"]["independent_replicates"] is None


def test_unavailable_conditions_keep_planned_denominator_and_raw_before(item):
    target = next(a for a in item["attempts"] if a["case_id"] == "trap" and a["arm"] == "K8")
    target.update(status="unavailable", control_geometry={"available": False, "reason": "norm"})
    item["rows"] = [r for r in item["rows"] if not (r["case_id"] == "trap" and r["arm"] == "K8")]
    report.validate_condition_matrix(item["asset"], item["rows"], item["attempts"])
    metrics = report.assemble([item], [])
    count = next(
        c for c in metrics["condition_counts"] if c["arm"] == "K8" and c["condition"] == "all"
    )
    assert (count["planned_inputs"], count["available_inputs"], count["unavailable_inputs"]) == (
        4,
        3,
        1,
    )
    row = next(e for e in metrics["case_examples"] if e["case_id"] == "trap" and e["arm"] == "K8")
    assert row["after_answer"] is None
    assert row["after_raw"] is None
    assert row["before_raw"] == "=dangerous formula 10"


def test_physical_alias_is_one_state_with_multiple_conditions_not_replicates(item):
    selected = [r for r in item["rows"] if r["case_id"] == "trap"]
    bank = next(r for r in selected if r["arm"] == "K24")
    random = next(r for r in selected if r["arm"] == "RD_19101")
    for field in ("observed_post_sha256", "actual_delta_sha256", "actual_edit_l2"):
        random[field] = bank[field]
    unique = report.physically_unique(selected, "scope")
    alias = next(u for u in unique if u["has_RD_and_bank_alias"])
    assert alias["generated_condition_slots"] == 2
    assert alias["unique_physical_states"] == 1
    assert alias["independent_replication_claim"] is False
    random["actual_delta_sha256"] = "wrong_delta"
    with pytest.raises(ValueError, match="delta_receipt"):
        report.physically_unique(selected, "scope")


def test_short_equal_banks_have_one_arm_with_both_width_labels(item):
    item["asset"]["banks"] = [
        {
            "bank_id": "short",
            "requested_widths": [8, 24],
            "feature_ids": [3],
            "actual_width": 1,
        }
    ]
    item["rows"] = [r for r in item["rows"] if r["arm"] != "K8"]
    item["attempts"] = [a for a in item["attempts"] if a["arm"] != "K8"]
    report.validate_condition_matrix(item["asset"], item["rows"], item["attempts"])
    metrics = report.assemble([item], [])
    assert metrics["scopes"][0]["planned_condition_slots"] == 24
    assert all(c["arm"] != "K8" for c in metrics["condition_counts"])
    assert "K8·K24 동일 묶음" in report.html_report(metrics)


@pytest.mark.parametrize("dimension", ["alpha", "stage", "revision", "bank", "regime"])
def test_different_protocol_scopes_are_never_combined(item, dimension):
    second = copy.deepcopy(item)
    if dimension == "revision":
        second["config"]["model"]["revision"] = "different_pin"
    elif dimension == "bank":
        second["asset"]["banks"][0]["feature_ids"][0] = 100
    elif dimension == "regime":
        second["asset"]["source_model_regime"]["key"] = "other_regime"
    else:
        second["asset"][dimension] = 1.0 if dimension == "alpha" else "held_family"
    assert len(report.assemble([item, second], [])["scopes"]) == 2


def test_duplicate_input_replay_in_same_scope_is_not_fresh_evidence(item):
    with pytest.raises(ValueError, match="Duplicate_input_replay"):
        report.assemble([item, copy.deepcopy(item)], [])


@pytest.mark.parametrize(
    "field,value",
    [("phase", "FP32_head"), ("generation_calls", 2), ("generation_reused_noop", True)],
)
def test_native_only_actual_once_constraints(item, field, value):
    item["rows"][0][field] = value
    with pytest.raises(ValueError, match="Native_BF16_once"):
        report.validate_condition_matrix(item["asset"], item["rows"], item["attempts"])


def test_waiting_export_does_not_create_empty_success_folder(tmp_path):
    metrics = report.assemble([], [{"status": "computed", "included_in_results": False}])
    assert report.export(metrics, root=tmp_path)["written"] is False
    assert not (tmp_path / report.OUT).exists()


def test_html_escapes_problem_and_csv_keeps_raw_exact_inert(item):
    metrics = report.assemble([item], [])
    metrics["case_examples"][0]["question"] = "Question <script>"
    metrics["case_examples"][0]["prompt"] = "Full original problem <script>"
    rendered = report.html_report(metrics)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    rows = list(
        csv.DictReader(io.StringIO(report.csv_bytes(metrics["case_examples"]).decode("utf-8-sig")))
    )
    assert rows[0]["before_raw"].startswith('"=')
    assert json.loads(rows[0]["before_raw"]) == metrics["case_examples"][0]["before_raw"]


def test_unrelated_existing_output_is_preserved(item, tmp_path):
    target = tmp_path / report.OUT
    target.mkdir(parents=True)
    (target / "user.txt").write_text("owned by user", encoding="utf8")
    with pytest.raises(ValueError, match="Unrelated_existing"):
        report.export(report.assemble([item], []), root=tmp_path)
    assert (target / "user.txt").read_text(encoding="utf8") == "owned by user"


def test_failed_without_recovery_receipt_is_excluded(monkeypatch, tmp_path):
    config = "experiments/configs/test.toml"
    destination = tmp_path / config
    destination.parent.mkdir(parents=True)
    destination.write_text('[run]\njob = "' + report.science.JOB + '"\n', encoding="utf8")
    entry = {"id": report.recovery.KNOWN_RUN_NAME, "config": config}
    state = {
        "jobs": {
            entry["id"]: {
                "status": "failed",
                "error": "analysis returned 1",
                "fingerprint": report.fingerprint(entry),
                "run_dir": "results/runs/missing",
            }
        }
    }
    items, records = report.collect({"jobs": [entry]}, state, root=tmp_path)
    assert items == []
    assert records[0]["included_in_results"] is False
    assert records[0]["reason"] == "excluded_FULL_or_scientific_verification_failed"


def test_known_recovered_result_keeps_original_failed_history(monkeypatch, tmp_path, item):
    config = "experiments/configs/test.toml"
    destination = tmp_path / config
    destination.parent.mkdir(parents=True)
    destination.write_text(
        '[run]\njob = "'
        + report.science.JOB
        + '"\nname = "'
        + report.recovery.KNOWN_RUN_NAME
        + '"\n',
        encoding="utf8",
    )
    entry = {
        "id": report.recovery.KNOWN_RUN_NAME,
        "config": config,
        "expected_unique_inputs": 4,
        "expected_condition_slots": 28,
    }
    state = {
        "jobs": {
            entry["id"]: {
                "status": "failed",
                "error": "analysis returned 1",
                "fingerprint": report.fingerprint(entry),
                "run_dir": "results/runs/known_recovery",
            }
        }
    }
    item["config"] = {"run": {"job": report.science.JOB, "name": entry["id"]}}
    item["evidence"].update(archive_sha256="known", missing_DONE_audit_recovery=True)
    monkeypatch.setattr(report, "read_verified_run", lambda *args, **kwargs: item)
    items, records = report.collect({"jobs": [entry]}, state, root=tmp_path)
    assert items == [item]
    assert records[0]["status"] == "failed_original__separate_FULL_audit_recovered"
    assert records[0]["included_in_results"] is True
    assert state["jobs"][entry["id"]]["status"] == "failed"


@pytest.mark.parametrize("status", ["pending", "running", "computed", "collected"])
def test_no_computed_uncollected_or_pending_result_is_included(tmp_path, status):
    config = "experiments/configs/test.toml"
    destination = tmp_path / config
    destination.parent.mkdir(parents=True)
    destination.write_text('[run]\njob = "' + report.science.JOB + '"\n', encoding="utf8")
    entry = {"id": report.science.PREFIX + "not_complete", "config": config}
    state = {
        "jobs": {
            entry["id"]: {
                "status": status,
                "fingerprint": report.fingerprint(entry),
                "run_dir": "ignored",
            }
        }
    }
    items, records = report.collect({"jobs": [entry]}, state, root=tmp_path)
    assert items == []
    assert records[0]["included_in_results"] is False
