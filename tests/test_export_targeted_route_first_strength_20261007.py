"""Lightweight presentation tables; numerical protocol has separate FULL42 QA."""

import copy
from pathlib import Path

import pytest

from scripts import export_targeted_route_first_strength_20261007 as exporter


def fixture_data():
    cases = [
        {
            "case_id": "CPU_" + condition,
            "condition": condition,
            "correct_answer": "3" if condition == "counterfactual" else "10",
            "lure_answer": "10" if condition == "counterfactual" else "3",
            "question": "CPU-only synthetic fixture",
            "prompt": "CPU fixture Answer:",
        }
        for condition in ("trap", "clean", "counterfactual")
    ]
    attempts = [
        {**a, "status": "completed"} for a in exporter.authority.science.planned_attempts(cases)
    ]
    rows, traces, references, refevents = [], {}, [], {}

    def make(case, arm, role):
        baseline_answer = {"trap": "13", "clean": "10", "counterfactual": "3"}[case["condition"]]
        answer = baseline_answer
        if arm.endswith(":K24") and case["condition"] == "trap":
            answer = "10"
        ids = (
            [18, 99]
            if case["condition"] == "counterfactual"
            else [16, 15 if answer == "10" else 18, 99]
        )
        phase = arm.split(":")[0]
        row = {
            **case,
            "arm": arm,
            "condition_key": case["case_id"] + ":" + arm,
            "evaluation_role": role,
            "answer": answer,
            "answer_label": "correct" if answer == case["correct_answer"] else "other",
            "raw_text": answer + "<EOS>",
            "valid_complete_answer": True,
            "hit_max_tokens": False,
            "generated_token_ids": ids,
            "eos_token_ids": [99],
            "first_head_logits": {"CPU_fixture_only": True},
            "first_head_input_sha256": "1" * 64,
            "temporal_phase": phase,
            "nonzero_edit_steps": int(arm not in ("baseline", "identity")),
            "zero_edit_steps": 0,
            "unmodified_steps": len(ids) - int(arm not in ("baseline", "identity")),
        }
        events = [
            {
                "step": step,
                "input_token_ids": [42] if step == 0 else [ids[step - 1]],
                "h0_sha256": "0" * 64,
                "post_sha256": "1" * 64,
                "head_input_sha256": "2" * 64,
                "raw_head_logits_sha256": "3" * 64,
                "control_geometry": {
                    "applied": step == 1 and arm not in ("baseline", "identity"),
                    "actual_l2": 1.0 if step == 1 else 0.0,
                },
            }
            for step in range(len(ids))
        ]
        return row, events

    for attempt in attempts:
        case = next(c for c in cases if c["case_id"] == attempt["case_id"])
        row, events = make(case, attempt["arm"], exporter.authority.science.ROLE)
        rows.append(row)
        traces[row["condition_key"]] = events
    for case in cases:
        for arm in ("K24", *("RD_" + str(s) for s in exporter.authority.science.SEEDS)):
            row, events = make(
                case, "first_decode_only:" + arm, exporter.authority.science.position.ROLE
            )
            references.append(row)
            refevents[row["condition_key"]] = events
    asset = {
        "cases": cases,
        "run_name": "CPU_strength_curve",
        "source_run": {
            "alpha125_first_decode_reference_rows": references,
            "alpha125_first_decode_reference_events": refevents,
            "alpha125_reference_new_generations": 0,
            "run_directory": "CPU_source",
            "archive_sha256": "a" * 64,
            "scientific_proof_sha256": "b" * 64,
            "source_zip_sha256": "c" * 64,
            "artifact_file_sha256": {"CPU_fixture": "d" * 64},
        },
    }
    proof = {
        "status": exporter.STATUS,
        "causal_protocol_gate": True,
        "technical_completed": True,
        "FULL_all_member_hashes_verified": True,
        "native_first_generated_token_and_recipient_identity_verified": True,
        "zero_replay_alpha125_actual_physical_and_archived_native_head_proof": True,
        "strength_selected": False,
        "archive_sha256": "e" * 64,
    }
    return proof, asset, rows, attempts, traces


def test_42actual_12references_are_separate_not54questions_or_new_generations(tmp_path):
    data = exporter.presentation_data(*fixture_data())
    assert data["counts"]["actual_current_generations"] == 42
    assert data["counts"]["unique_inputs"] == 3
    assert data["counts"]["archived_alpha125_condition_references"] == 12
    assert data["counts"]["archived_alpha125_new_generations"] == 0
    assert data["counts"]["known_semantic_families"] == 1
    assert len(data["dose_curve"]) == 12
    assert {r["decoder_contribution_subtraction_percent"] for r in data["dose_curve"]} == {
        50,
        100,
        125,
        150,
    }
    assert all(
        r["actual_current_generation_calls"] == 0 for r in data["archived_alpha125_references"]
    )
    assert all(
        r["historical_source_actual_generation_calls"] == 1
        for r in data["archived_alpha125_references"]
    )
    assert all(
        r["origin"] == "archived_alpha125_reference"
        for r in data["dose_curve"]
        if r["alpha"] == 1.25
    )
    assert all(
        r["K24_actual_edited_outputs_all_EOS"]
        for r in data["dose_curve"]
        if r["condition"] == "counterfactual"
    )
    assert data["dose_selection_performed"] is False
    paths = exporter.save(data, root=tmp_path)
    assert len(paths) == 5 and all(Path(p).is_file() for p in paths)
    assert exporter.save(data, root=tmp_path) == paths


@pytest.mark.parametrize(
    "gate",
    [
        "status",
        "technical_completed",
        "causal_protocol_gate",
        "FULL_all_member_hashes_verified",
        "native_first_generated_token_and_recipient_identity_verified",
        "zero_replay_alpha125_actual_physical_and_archived_native_head_proof",
        "strength_selected",
    ],
)
def test_scientific_proof_is_not_inferred_from_table_data(gate):
    values = list(copy.deepcopy(fixture_data()))
    values[0][gate] = "failed" if gate == "status" else gate == "strength_selected"
    with pytest.raises(ValueError):
        exporter.presentation_data(*values)


@pytest.mark.parametrize("kind", ["new_ROLE", "archived_ROLE", "matrix", "replay"])
def test_other_condition_or_original_role_cannot_be_pooled(kind):
    values = list(copy.deepcopy(fixture_data()))
    if kind == "new_ROLE":
        values[2][0]["evaluation_role"] = "other_model"
    elif kind == "archived_ROLE":
        values[1]["source_run"]["alpha125_first_decode_reference_rows"][0]["evaluation_role"] = (
            exporter.authority.science.ROLE
        )
    elif kind == "matrix":
        values[3].pop()
    else:
        values[1]["source_run"]["alpha125_reference_new_generations"] = 12
    with pytest.raises(ValueError):
        exporter.presentation_data(*values)


def test_duplicate_archived_RD_cannot_fake_three_random_controls():
    values = list(copy.deepcopy(fixture_data()))
    refs = values[1]["source_run"]["alpha125_first_decode_reference_rows"]
    refs[2] = copy.deepcopy(refs[1])
    with pytest.raises(ValueError):
        exporter.presentation_data(*values)


def test_invalid_and_physical_noop_stay_in_separate_denominators():
    values = list(copy.deepcopy(fixture_data()))
    row = values[2][2]
    row.update(
        valid_complete_answer=False,
        hit_max_tokens=True,
        nonzero_edit_steps=0,
        unmodified_steps=len(row["generated_token_ids"]),
    )
    for event in values[4][row["condition_key"]]:
        event["control_geometry"].update(applied=False, actual_l2=0.0)
    data = exporter.presentation_data(*values)
    assert data["counts"]["actual_current_generations"] == 42
    assert data["counts"]["current_invalid_or_truncated"] == 1
    assert data["counts"]["archived_invalid_or_truncated"] == 0
    dose = next(r for r in data["dose_curve"] if r["condition"] == "trap" and r["alpha"] == 0.5)
    assert dose["K24_whole_answer_correct"] is False
    assert dose["K24_actual_nonzero_edit_steps"] == 0


def test_read_actual_calls_fresh_own_auditor_before_artifact_read(monkeypatch, tmp_path):
    run = tmp_path / "results/runs/CPU"
    run.mkdir(parents=True)
    calls = []

    def fail_fresh(*args, **kwargs):
        calls.append((args, kwargs))
        raise ValueError("FRESH_OWN_AUDITOR_REQUIRED")

    monkeypatch.setattr(exporter.authority, "audit_run", fail_fresh)
    with pytest.raises(ValueError, match="FRESH_OWN_AUDITOR_REQUIRED"):
        exporter.read_actual(run, root=tmp_path)
    assert len(calls) == 1
