"""Lightweight synthetic ledgers, never an assertion about an actual model result."""

import copy
import csv
import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import export_targeted_route_family_decode_transfer_20261007 as export


def fixture():
    cases = [{
        "case_id": cid, "pair_id": cid.rsplit("__", 1)[0], "primary_type": "premise",
        "semantic_group": export.SEMANTIC_GROUP, "condition": cid.rsplit("__", 1)[1],
        "split": "development", "source_split": "posthoc_development",
        "question": "<script> fixture only </script> " + cid, "prompt": "fixture " + cid,
        "correct_answer": gold, "lure_answer": "99", "facts": {"fixture": True},
    } for cid, gold in sorted(export.GOLDS.items())]
    bank = {"actual_width": 24, "feature_ids": list(range(24))}
    asset = {
        "cases": cases, "alpha": 1.25, "layer_zero_based": 55,
        "phases": ["decode_only"], "evaluation_role": export.ROLE,
        "recipient_scope": export.SCOPE, "recipient_outcomes_used_for_selection": False,
        "old_transfer_authority_flag_modified": False, "bank": bank,
        "bank_authority": {
            "bank": copy.deepcopy(bank), "source_original_transfer_flag": False,
            "source_flag_modified": False, "CF_HELD_math_used_for_selection": False,
            "feature_strength_or_timing_search_in_transfer": False, "bank_rankings_changed": False,
        },
        "recipient_source": {
            "dataset_sha256": export.DATASET_SHA, "all12_recipients_used": True,
            "behavior_or_CF_selection": False, "new_feature_fit": False,
            "known_same_family_not_independent": True,
        },
    }
    proof = {
        "status": export.STATUS, "job": export.JOB, "layer": 55,
        "run_name": "synthetic_fixture_not_actual", "archive_sha256": "a" * 64,
        "independent_final_validation": False, "new_feature_fit": False,
        "n_planned_conditions": 72, "n_completed_generations": 72,
        "n_aliased_conditions": 0, "n_unavailable_conditions": 0,
    }
    for gate in ("technical_completed", "causal_protocol_gate", "identity_passed",
                 "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
                 "FULL_all_member_hashes_verified", "known_same_family_posthoc_replication",
                 "all12_outcome_unselected"):
        proof[gate] = True
    rows, attempts, trajectories = [], [], {}
    for case in cases:
        cid, gold = case["case_id"], case["correct_answer"]
        for arm in export.ARMS:
            label, valid, truncated, answer = "correct", True, False, gold
            nonzero = int(arm not in {"baseline", "identity"})
            if cid == "route_factorial_r1__trap":
                answer, label = "13", "other"
                if arm == "decode_only:K24":
                    answer, label = gold, "correct"
            if cid == "route_factorial_r2__trap":
                answer, label = "99", "lure"
            if arm == "decode_only:K24" and cid == "route_factorial_r3__clean":
                answer, label, valid = "", "other", False
            if arm == "decode_only:K24" and cid == "route_factorial_r4__counterfactual":
                answer, label, valid, truncated = "prose", "other", False, True
            if cid == "route_factorial_r1__counterfactual":
                nonzero = 0
            key = cid + ":" + arm
            ids = [16, 99]
            rows.append({
                "case_id": cid, "condition": case["condition"], "arm": arm,
                "condition_key": key, "correct_answer": gold, "lure_answer": case["lure_answer"],
                "answer": answer, "answer_label": label, "valid_complete_answer": valid,
                "hit_max_tokens": truncated, "generation_calls": 1,
                "nonzero_edit_steps": nonzero, "evaluation_role": export.ROLE,
                "generated_token_ids": ids, "first_head_logits": {
                    "correct_first_token_id": 18 if cid == "route_factorial_r2__trap" else 16},
                "raw_text": answer,
            })
            attempts.append({"case_id": cid, "arm": arm, "status": "completed"})
            trajectories[key] = [
                {"control_geometry": {"applied": False, "available": True, "actual_l2": 0.0}},
                {"control_geometry": {
                    "applied": arm not in {"baseline", "identity"}, "available": True,
                    "actual_l2": 2.0 if nonzero else 0.0,
                    "hypothetical_own_K24_actual_l2": 2.0 if nonzero else 0.0,
                }},
            ]
    return proof, asset, rows, attempts, trajectories


def item():
    return export.presentation_data(*fixture())


def test_all72_all12_and_one_known_family_not_independent_mechanisms():
    data = item()
    assert data["counts"] == {
        "unique_inputs": 12, "fact_settings": 4, "known_semantic_families": 1,
        "planned_conditions": 72, "actual_generations": 72, "aliases": 0, "unavailable": 0,
        "trap_inputs": 4, "clean_inputs": 4, "counterfactual_inputs": 4,
    }
    main = next(r for r in export.endpoints(data) if r["arm"] == "decode_only:K24")
    assert (main["before_correct"], main["after_correct"]) == (10, 9)
    assert main["active_rescues"] == 1 and main["complete_wrong_opportunities"] == 2
    assert main["designated_foil_opportunities"] == main["OTHER_opportunities"] == 1
    assert main["correct_harmed"] == main["invalid_or_truncated"] == 2
    assert main["truncated"] == 1 and main["physical_noop_inputs"] == 1
    rd = next(r for r in export.endpoints(data) if r["arm"] == "decode_only:RD_19101")
    assert rd["RD_positive_norm_matched_steps"] == 11 and rd["RD_zero_target_steps"] == 1
    assert rd["correct_harmed"] == rd["active_rescues"] == 0


@pytest.mark.parametrize("dimension", ["condition", "correct_answer",
                                     "baseline_first_token_matches_correct"])
def test_strata_sum_to_global_without_case_selection(dimension):
    data = item()
    overall = next(r for r in export.endpoints(data) if r["arm"] == "decode_only:K24")
    rows = [r for r in export.endpoints(data, dimension) if r["arm"] == "decode_only:K24"]
    for key in ("inputs", "before_correct", "after_correct", "complete_wrong_opportunities",
                "active_rescues", "correct_harmed", "invalid_or_truncated", "physical_noop_inputs"):
        assert sum(r[key] for r in rows) == overall[key]


@pytest.mark.parametrize("mutation", [
    "gate", "scope", "layer_float", "alpha", "planned_float", "actual_bool", "alias",
    "unavailable", "source_dataset", "fit", "bank", "missing_case", "gold", "duplicate",
    "pending", "generation_bool", "role", "row_gold", "condition", "token_bool",
    "first_token_changed", "norm_nan", "norm_bool", "norm_unavailable", "wrong_step_count",
    "missing_trace", "trace_length", "valid_int", "label", "step_bool", "source_false_flag",
])
def test_partial_mutated_or_unverified_conditions_fail_closed(mutation):
    proof, asset, rows, attempts, traces = fixture()
    if mutation == "gate":
        proof["FULL_all_member_hashes_verified"] = False
    elif mutation == "scope":
        asset["recipient_scope"] = "whole_family_HELD_development"
    elif mutation == "layer_float":
        proof["layer"] = 55.0
    elif mutation == "alpha":
        asset["alpha"] = 1.5
    elif mutation == "planned_float":
        proof["n_planned_conditions"] = 72.0
    elif mutation == "actual_bool":
        proof["n_completed_generations"] = True
    elif mutation == "alias":
        proof["n_aliased_conditions"] = 1
    elif mutation == "unavailable":
        proof["n_unavailable_conditions"] = 1
    elif mutation == "source_dataset":
        asset["recipient_source"]["dataset_sha256"] = "b" * 64
    elif mutation == "fit":
        asset["recipient_source"]["new_feature_fit"] = True
    elif mutation == "bank":
        asset["bank"]["feature_ids"][0] = 999
    elif mutation == "missing_case":
        asset["cases"].pop()
    elif mutation == "gold":
        asset["cases"][0]["correct_answer"] = "999"
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[-2])
    elif mutation == "pending":
        attempts[-1]["status"] = "not_run"
    elif mutation == "generation_bool":
        rows[-1]["generation_calls"] = True
    elif mutation == "role":
        rows[-1]["evaluation_role"] = "source_old_role"
    elif mutation == "row_gold":
        rows[-1]["correct_answer"] = "7"
    elif mutation == "condition":
        rows[-1]["condition"] = "wrong"
    elif mutation == "token_bool":
        rows[-1]["generated_token_ids"][0] = True
    elif mutation == "first_token_changed":
        rows[-1]["generated_token_ids"] = [88, 99]
    elif mutation in {"norm_nan", "norm_bool", "norm_unavailable"}:
        geo = traces[rows[-1]["condition_key"]][-1]["control_geometry"]
        if mutation == "norm_unavailable":
            geo["available"] = False
        else:
            geo["actual_l2"] = float("nan") if mutation == "norm_nan" else True
    elif mutation == "wrong_step_count":
        rows[-1]["nonzero_edit_steps"] = 9
    elif mutation == "missing_trace":
        traces.pop(rows[-1]["condition_key"])
    elif mutation == "trace_length":
        traces[rows[-1]["condition_key"]].pop()
    elif mutation == "valid_int":
        rows[-1]["valid_complete_answer"] = 1
    elif mutation == "label":
        rows[-1]["answer_label"] = "invalid"
    elif mutation == "step_bool":
        rows[-1]["nonzero_edit_steps"] = True
    else:
        asset["bank_authority"]["source_original_transfer_flag"] = True
    with pytest.raises(ValueError):
        export.presentation_data(proof, asset, rows, attempts, traces)


def test_empty_generated_output_is_not_excluded_from_wrong_or_invalid_denominator():
    proof, asset, rows, attempts, traces = fixture()
    for row in rows[:6]:
        row.update(generated_token_ids=[], nonzero_edit_steps=0, answer="", raw_text="",
                   answer_label="other", valid_complete_answer=False)
        traces[row["condition_key"]] = []
    data = export.presentation_data(proof, asset, rows, attempts, traces)
    assert data["counts"]["unique_inputs"] == 12
    main = next(r for r in export.endpoints(data) if r["arm"] == "decode_only:K24")
    assert main["inputs"] == 12 and main["invalid_or_truncated"] == 3
    prefix = [r for r in export.endpoints(data, "baseline_first_token_matches_correct")
              if r["arm"] == "decode_only:K24" and r["stratum"] is False]
    assert sum(r["inputs"] for r in prefix) == 2


def test_noop_already_correct_preservation_is_not_rescue():
    data = item()
    cf = next(r for r in data["conditions"] if r["case_id"] == "route_factorial_r1__counterfactual"
              and r["arm"] == "decode_only:K24")
    assert cf["physical_noop"] and cf["after_correct"] and not cf["active_rescue"]


def test_bubbles_escape_all12_source_and_tables_use_actual_token_ids():
    document, readme = export.landing(item(), export_name="fixture.json")
    assert "완료12/12입력" in document and "실제72생성" in document
    assert "<script> fixture only" not in document and "&lt;script&gt; fixture only" in document
    assert document.count("<article>") == 12
    assert "문자 첫자리로 대체하지 않음" in document
    assert "의미 계열은 1개" in document and "독립 문제틀" in readme
    assert "각자의 현재 경로" in document and "정답 손상" in readme


def test_save_only_new_scoped_contentaddressed_outputs_and_derived_landing(tmp_path):
    data = item()
    before = export.encoded(data)
    paths = export.save_export(data, root=tmp_path)
    assert len(paths) == 6 and export.encoded(data) == before
    directory = tmp_path / export.OUTPUT
    assert len(list(directory.glob("*.json"))) == 1
    actual_csv = next(directory.glob("*_actual72.csv"))
    with actual_csv.open(encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 72
    assert json.loads(next(directory.glob("*.json")).read_bytes()) == data
    export.save_export(data, root=tmp_path)
    assert len(list(directory.glob("*.json"))) == 1
    actual_csv.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="Immutable"):
        export.save_export(data, root=tmp_path)
    with pytest.raises(ValueError, match="Dedicated"):
        export.save_export(data, root=tmp_path, output="results/runs/outside")


def test_csv_serializes_arrays_without_dropping_rows_or_numeric_labels():
    rows = [{"answer": "15", "norms": [1.0, 2.0], "extra": "a,b\nquoted\""}]
    result = list(csv.DictReader(io.StringIO(export.csv_bytes(rows).decode("utf-8-sig"))))
    assert result[0]["answer"] == "15" and result[0]["extra"] == rows[0]["extra"]
    assert json.loads(result[0]["norms"]) == [1.0, 2.0]


def test_actual_authority_refuses_before_reading_ledgers(tmp_path, monkeypatch):
    run = tmp_path / "results/runs/fixture"
    run.mkdir(parents=True)
    pins = {}
    for path in export.PINS:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixture source")
        pins[path] = export.sha(target.read_bytes())
    dataset = tmp_path / export.DATASET_PATH
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_bytes(b"fixture literal asset")
    monkeypatch.setattr(export, "PINS", pins)
    monkeypatch.setattr(export, "DATASET_SHA", export.sha(dataset.read_bytes()))
    calls = []

    def refuses(path, **kwargs):
        calls.append((path, kwargs))
        raise ValueError("actual FULL authority refused")

    module = SimpleNamespace(audit_run=refuses)
    key = "scripts.prepare_targeted_route_family_decode_transfer_20261007"
    monkeypatch.setitem(sys.modules, key, module)
    import scripts

    monkeypatch.setattr(scripts, "prepare_targeted_route_family_decode_transfer_20261007",
                        module, raising=False)
    with pytest.raises(ValueError, match="actual FULL authority refused"):
        export.read_actual(run, root=tmp_path, checkpoint="unused_fixture", plan={}, state={})
    assert len(calls) == 1 and not (run / "artifacts").exists()


@pytest.mark.parametrize("seed", ["0", "17", "random"])
def test_cold_import_is_stdlib_only_default_waiting_and_no_save(tmp_path, seed):
    env = {**os.environ, "PYTHONHASHSEED": seed, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    script = (
        "import json,sys; from scripts import "
        "export_targeted_route_family_decode_transfer_20261007 as e; "
        "assert 'torch' not in sys.modules; "
        "print(e.sha(e.encoded(e.GOLDS)))"
    )
    result = subprocess.run([sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pycache"),
                             "-c", script], cwd=export.ROOT, env=env, capture_output=True,
                            check=True, text=True, timeout=20)
    assert result.stdout.strip() == export.sha(export.encoded(export.GOLDS))


def test_no_result_cli_waits_without_audit_or_scientific_exports(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    script = export.ROOT / "scripts" / (export.__name__.split(".")[-1] + ".py")
    result = subprocess.run([sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pycache"),
                             str(script)],
                            cwd=tmp_path, env=env, capture_output=True, check=True,
                            text=True, timeout=20)
    value = json.loads(result.stdout)
    assert value["status"] == "waiting_actual_FULL_all12_causal_result"
    assert value["new_model_generation_calls"] == 0 and value["saved_paths"] == []
    assert not (tmp_path / export.OUTPUT).exists()
