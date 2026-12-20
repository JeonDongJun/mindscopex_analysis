import copy
import json
import shutil

import pytest

from scripts import export_targeted_generic_causal_20261007 as exporter


def recipe(layer=55, *, alias=False, unavailable=False, rescue=False):
    cases = [{"case_id": exporter.PAIR_ID + "__" + c, "pair_id": exporter.PAIR_ID,
              "condition": c, "split": "safety_only" if c == "counterfactual" else "discovery",
              "primary_type": "premise", "question": "<facts> Same target question?",
              "correct_answer": "12" if c == "counterfactual" else "7", "lure_answer": "12"}
             for c in ("trap", "clean", "counterfactual")]
    banks = [{"requested_widths": [w], "feature_ids": list(range(w))} for w in (8, 24)]
    arms = ("baseline", "identity", "K8", "K24", *exporter.RANDOM_ARMS)
    attempts, rows = [], []
    for case in cases:
        for arm in arms:
            missing = unavailable and case["condition"] == "clean" and arm == "RD_19103"
            aliased = alias and case["condition"] == "counterfactual" and arm == "K8"
            status = "unavailable" if missing else "aliased" if aliased else "completed"
            geometry = {"available": not missing, "active_features": [{"feature_id": 1}],
                        "target_arm": "K24", "target_l2": 10.0, "relative_gap": 0.002}
            attempts.append({"case_id": case["case_id"], "arm": arm, "status": status,
                             "control_geometry": geometry})
            if missing:
                continue
            answer = "4" if case["condition"] == "trap" else case["correct_answer"]
            if rescue and arm == "K8" and case["condition"] == "trap":
                answer = "7"
            rows.append({"case_id": case["case_id"], "arm": arm,
                         "generation_calls": int(not aliased),
                         "answer": answer, "answer_label": "other" if answer == "4" else "correct",
                         "raw_text": answer + "<|im_end|>", "valid_complete_answer": True,
                         "hit_max_tokens": False, "actual_edit_l2": 0.0 if arm in
                         {"baseline", "identity"} else 10.0,
                         "alias_of_condition_key": "source_actual" if aliased else None})
    actual = sum(r["generation_calls"] for r in rows)
    proof = {key: True for key in ("technical_completed", "causal_protocol_gate", "identity_passed",
        "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
        "FULL_all_member_hashes_verified")}
    proof.update(status=exporter.STATUS, layer=layer, run_name="warranty",
                 run_directory="results/runs/warranty", archive_sha256="a" * 64,
                 n_generated_conditions=actual, n_response_conditions=len(rows),
                 counts={"cases": 3, "baselines": 3, "interventions": actual - 3,
                         "planned_conditions": 21, "unavailable": int(unavailable),
                         "aliases": int(alias)})
    asset = {"layer_zero_based": layer, "alpha": 1.25, "stage": "discovery_causal",
             "behavior_gate": "B_OTHER", "bank_scope": "family_exploratory_candidate",
             "cases": cases, "banks": banks, "source_code_sha256": {},
             "source_runs": [{"original_workflow_evidence": {"status": "failed"}}],
             "encoder_protocol": {}, "source_model_regime": {"historical_commit": None},
             "historical_named_snapshot_claimed": False, "sae_checkpoint_receipt": {}}
    return proof, asset, rows, attempts


def test_three_inputs_one_family_21_slots_no_automatic_transfer():
    data = exporter.presentation_data(*recipe())
    assert data["unique_inputs"] == 3 and data["semantic_families"] == data["DISC_pairs"] == 1
    assert data["planned_conditions"] == data["actual_native_generations"] == 21
    assert data["transfer_authority_granted"] is False
    assert data["DISC_bank_rescue_and_clean_preservation_observed"] is False
    assert data["source_original_workflow_evidence"] == [{"status": "failed"}]
    assert data["source_recipe"]["source_model_regime"]["historical_commit"] is None


def test_same_post_alias_and_unavailable_keep_planned_denominator():
    data = exporter.presentation_data(*recipe(alias=True, unavailable=True))
    assert data["planned_conditions"] == 21 and data["actual_native_generations"] == 19
    assert data["aliased_conditions"] == data["unavailable_conditions"] == 1
    assert len(data["conditions"]) == 21
    random = next(e for e in data["endpoints"] if e["arm"] == "RD_19103")
    assert random["norm_control_available_cases"] == 2
    assert random["clean_preserved"] == 0


def test_OTHER_rescue_not_designated_foil_and_not_final_generalization():
    data = exporter.presentation_data(*recipe(rescue=True))
    row = next(r for r in data["conditions"] if r["condition"] == "trap" and r["arm"] == "K8")
    assert row["OTHER_to_correct"] and not row["designated_foil_to_correct"]
    assert data["DISC_bank_rescue_and_clean_preservation_observed"]
    assert not data["whole_type_common_feature_established"]
    assert not data["transfer_authority_granted"]


def test_invalid_including_eos_output_and_truncated_correct_number_are_harms():
    proof, asset, rows, attempts = recipe()
    clean = next(r for r in rows if r["case_id"].endswith("__clean") and r["arm"] == "K24")
    clean.update(answer="", answer_label="invalid", valid_complete_answer=False)
    cf = next(r for r in rows if r["case_id"].endswith("__counterfactual") and r["arm"] == "K24")
    cf.update(valid_complete_answer=False, hit_max_tokens=True)
    data = exporter.presentation_data(proof, asset, rows, attempts)
    endpoint = next(e for e in data["endpoints"] if e["arm"] == "K24")
    assert endpoint["original_correct_harmed"] == endpoint["invalid_or_truncated"] == 2
    assert endpoint["clean_preserved"] == endpoint["CF_preserved"] == 0
    document, _ = exporter.landing([{**data, "export_name": "proof.json"}])
    assert "출력 오류" in document and "길이 제한" in document


def test_zero_physical_edit_correct_output_is_not_an_active_rescue():
    proof, asset, rows, attempts = recipe(rescue=True)
    row = next(r for r in rows if r["case_id"].endswith("__trap") and r["arm"] == "K8")
    row["actual_edit_l2"] = 0.0
    data = exporter.presentation_data(proof, asset, rows, attempts)
    assert not data["DISC_bank_rescue_and_clean_preservation_observed"]


@pytest.mark.parametrize("mutation", [
    "partial", "bad_gate", "layer_float", "count_float", "call_bool", "duplicate", "held",
    "wrong_pair", "missing_identity", "nonfinite_norm", "negative_norm",
    "scope_common", "lure_pool",
])
def test_not_publishable_without_same_frozen_audit_scope_and_denominators(mutation):
    proof, asset, rows, attempts = recipe()
    if mutation == "partial":
        proof["status"] = "checkpoint_only"
    elif mutation == "bad_gate":
        proof["source_replay_passed"] = False
    elif mutation == "layer_float":
        proof["layer"] = 55.0
    elif mutation == "count_float":
        proof["counts"]["planned_conditions"] = 21.0
    elif mutation == "call_bool":
        rows[0]["generation_calls"] = True
    elif mutation == "duplicate":
        attempts[-1] = copy.deepcopy(attempts[0])
    elif mutation == "held":
        asset["cases"][0]["split"] = "internal_heldout_development"
    elif mutation == "wrong_pair":
        asset["cases"][0]["pair_id"] = "different"
    elif mutation == "missing_identity":
        rows[:] = [r for r in rows if r["arm"] != "identity"]
    elif mutation == "nonfinite_norm":
        rows[0]["actual_edit_l2"] = float("nan")
    elif mutation == "negative_norm":
        rows[0]["actual_edit_l2"] = -1
    elif mutation == "scope_common":
        asset["bank_scope"] = "type_common_candidate"
    else:
        asset["behavior_gate"] = "A_designated_foil"
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, asset, rows, attempts)


def test_HTML_missing_layers_not_failed_and_original_answers_verbatim():
    data = {**exporter.presentation_data(*recipe()), "export_name": "proof.json"}
    document, readme = exporter.landing([data])
    assert "1/3층 FULL 감사 완료" in document and "미완료층은 분모 제외" in readme
    assert "4 → 4" in document and "7 → 7" in document and "12 → 12" in document
    assert "원 오답 교정 없음" in document and "전이 실험을 자동으로" in document
    assert "&lt;facts&gt;" in document and "<facts>" not in document
    assert "OTHER" in document and "최적층" in readme


def test_save_immutable_export_and_duplicate_layer_rejected(tmp_path):
    data = exporter.presentation_data(*recipe())
    paths = exporter.save_export([data], root=tmp_path)
    assert len(paths) == 2
    exported = next((tmp_path / exporter.OUTPUT).glob("*.json"))
    before = exported.read_bytes()
    exporter.save_export([data], root=tmp_path)
    assert exported.read_bytes() == before
    exported.write_bytes(b"{}")
    with pytest.raises(ValueError, match="immutable"):
        exporter.save_export([data], root=tmp_path)
    with pytest.raises(ValueError, match="Same_layer"):
        exporter.landing([data, data])


def test_empty_default_waits_and_writes_no_report(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(exporter, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["exporter"])
    exporter.main()
    assert json.loads(capsys.readouterr().out)["generation_calls"] == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("post_audit_mutation", [False, True])
def test_reads_only_after_fresh_original_FULL_audit_and_rehashes_members(
    tmp_path, monkeypatch, post_audit_mutation,
):
    from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as auditor

    proof, asset, rows, attempts = recipe()
    for path in (exporter.DRIVER_PATH, exporter.AUDITOR_PATH):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exporter.ROOT / path, target)
    run = tmp_path / "results/runs/readonly_source"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    proof["artifact_file_sha256"] = {}
    for name, value in (("original_cohort.json", asset), ("response_ledger.json", rows),
                        ("attempt_ledger.json", attempts)):
        raw = exporter.encoded(value)
        (artifacts / name).write_bytes(raw)
        proof["artifact_file_sha256"][name] = exporter.digest(raw)
    calls = []

    def audit(actual_run, **kwargs):
        calls.append((actual_run, kwargs))
        if post_audit_mutation:
            (artifacts / "response_ledger.json").write_bytes(b"[]")
        return proof

    monkeypatch.setattr(auditor, "audit_run", audit)
    if post_audit_mutation:
        with pytest.raises(ValueError, match="Post_FULL"):
            exporter.read_actual(run, root=tmp_path, checkpoint="existing_only")
    else:
        result = exporter.read_actual(run, root=tmp_path, checkpoint="existing_only")
        assert result["new_model_generation_calls"] == 0
        assert result["actual_native_generations"] == 21
    assert len(calls) == 1 and calls[0][1]["checkpoint"] == "existing_only"
