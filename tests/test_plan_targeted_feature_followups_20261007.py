"""Pure gates, mandatory source audit, pending shards and matched-model safeguards."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from experiments.jobs.sae_domain_transfer_preflight import tensor_sha256
from experiments.jobs.sae_precision_bridge import tensor_digest
from scripts import plan_targeted_feature_followups_20261007 as planner

ROOT = Path(__file__).resolve().parents[1]
PILOT = "experiments/assets/targeted_type_expansion_20261007_v2.json"
STRUCTURAL = "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"


def prepared_cases(path=PILOT):
    asset = json.loads((ROOT / path).read_bytes())
    cases = copy.deepcopy(asset["cases"])
    for case in cases:
        case["prompt"] = case["question"] + " Give one number only.\nAnswer:"
    return asset, cases


def row_for(case, thinking, label="correct"):
    answer = {"correct": case["correct_answer"], "lure": case["lure_answer"],
              "other": "-999"}.get(label, "not complete")
    completed = label in ("correct", "lure", "other")
    status = "completed" if completed else "truncated" if label == "truncated" else "invalid_format"
    return {**copy.deepcopy(case), "model_id": planner.MODEL, "seed": 42,
            "enable_thinking": thinking, "answer_label": label, "answer": answer,
            "raw_text": answer if not thinking else "<think>calculation</think>\n" + answer,
            "valid_complete_answer": completed, "hit_max_tokens": label == "truncated",
            "scoring_status": status, "prompt_token_ids": [11, 12, 13]}


def rows_for(cases):
    return [row_for(case, mode) for mode in (False, True) for case in cases]


def set_label(rows, case_id, mode, label):
    index = next(i for i, row in enumerate(rows)
                 if row["case_id"] == case_id and row["enable_thinking"] is mode)
    rows[index] = row_for(rows[index], mode, label)


def test_both_frozen_assets_have_whole_family_splits_and_same_answer_facts():
    for path, sha in planner.ASSETS.items():
        raw = (ROOT / path).read_bytes()
        assert planner.digest(raw) == sha
        assert len(planner.validate_asset(json.loads(raw))) == 96


@pytest.mark.parametrize("mutation", ["split", "facts", "answer", "target", "duplicate"])
def test_asset_mutations_fail_closed(mutation):
    asset, _ = prepared_cases()
    trap, clean = asset["cases"][:2]
    if mutation == "split":
        trap["split"] = clean["split"] = "internal_heldout_development"
    elif mutation == "facts":
        clean["factual_sentences"][0] = "A different fact."
    elif mutation == "answer":
        clean["correct_answer"] = "999"
    elif mutation == "target":
        clean["question_target"] = "Ask a different target."
    else:
        asset["cases"].append(copy.deepcopy(trap))
    with pytest.raises(ValueError):
        planner.validate_asset(asset)


def test_strict_and_other_and_heldout_never_mixed():
    _, cases = prepared_cases()
    rows = rows_for(cases)
    set_label(rows, "weighted_group_mean__p01__trap", False, "lure")
    set_label(rows, "fixed_fee_and_variable_rate__p01__trap", False, "lure")
    set_label(rows, "weighted_group_mean__p02__trap", False, "other")
    set_label(rows, "conditional_test_probability__p01__trap", False, "lure")
    gates = planner.pair_gates(cases, rows)
    support = planner.support_table(gates)
    strict = next(r for r in support if r["primary_type"] == "relation"
                  and r["gate"] == "A_designated_foil")
    other = next(r for r in support if r["primary_type"] == "relation"
                 and r["gate"] == "B_OTHER")
    assert strict["eligible_pairs"] == strict["eligible_semantic_families"] == 2
    assert strict["contrast_status"] == "type_common_candidate_contrast"
    assert other["eligible_pairs"] == other["eligible_semantic_families"] == 1
    assert other["contrast_status"] == "family_exploratory_candidate_contrast"
    held = next(r for r in gates if r["pair_id"] == "conditional_test_probability__p01")
    assert held["behavior_gate"] == "A_designated_foil"
    assert held["discovery_candidate"] is False
    assert held["heldout_never_select"] is True
    assert all(r["actual_shared_features_found"] == 0 for r in support)
    assert all(r["automatic_feature_fit_allowed"] is False for r in support)


def test_numeric_variants_are_one_family_no_forced_bank():
    _, cases = prepared_cases()
    rows = rows_for(cases)
    for parameter in ("p01", "p02"):
        set_label(rows, "weighted_group_mean__" + parameter + "__trap", False, "lure")
    support = planner.support_table(planner.pair_gates(cases, rows))
    actual = next(r for r in support if r["primary_type"] == "relation"
                  and r["gate"] == "A_designated_foil")
    assert actual["eligible_pairs"] == 2
    assert actual["eligible_semantic_families"] == 1
    assert actual["contrast_status"] == "family_exploratory_candidate_contrast"
    assert all(r["contrast_status"] == "no_feature_fit" for r in support if r is not actual)


@pytest.mark.parametrize("location,label,reason", [
    ("trap_ON", "truncated", "trap_ON_truncated"),
    ("trap_ON", "invalid", "trap_ON_invalid_format"),
    ("clean_OFF", "other", "clean_OFF_not_correct"),
    ("trap_OFF", "correct", "trap_OFF_not_completed_error"),
])
def test_all_failed_denominators_and_reasons_remain(location, label, reason):
    _, cases = prepared_cases()
    rows = rows_for(cases)
    set_label(rows, "weighted_group_mean__p01__trap", False, "lure")
    condition, mode = location.split("_")
    set_label(rows, "weighted_group_mean__p01__" + condition, mode == "ON", label)
    gates = planner.pair_gates(cases, rows)
    assert len(gates) == 32
    pair = next(p for p in gates if p["pair_id"] == "weighted_group_mean__p01")
    assert pair["behavior_gate"] is None
    assert pair["discovery_candidate"] is False
    assert reason in pair["ineligible_reasons"]


@pytest.mark.parametrize("mutation", ["duplicate", "mode_int", "seed_bool", "false_complete",
                                      "unknown_case", "wrong_model", "raw_words", "wrong_label"])
def test_typed_actual_matrix_and_whole_numeric_gate(mutation):
    _, cases = prepared_cases()
    rows = rows_for(cases)
    row = rows[0]
    if mutation == "duplicate":
        rows[-1] = copy.deepcopy(row)
    elif mutation == "mode_int":
        row["enable_thinking"] = 0
    elif mutation == "seed_bool":
        row["seed"] = True
    elif mutation == "false_complete":
        row["valid_complete_answer"] = 1
    elif mutation == "unknown_case":
        row["case_id"] = "unknown"
    elif mutation == "wrong_model":
        row["model_id"] = "Qwen/Qwen3.5-9B"
    elif mutation == "raw_words":
        row["raw_text"] = "The answer is " + row["correct_answer"]
    else:
        row["answer_label"] = "lure"
    with pytest.raises(ValueError):
        planner.pair_gates(cases, rows)


def test_split_pair_is_waiting_not_discarded_and_pool_can_complete_it():
    _, cases = prepared_cases()
    own = cases[32:64]
    pending = planner.pair_gates(own, rows_for(own), allow_partial_pairs=True)
    pair = next(p for p in pending if p["pair_id"] == "opponent_bound_points__p02")
    assert pair["complete_pair_inputs"] is False
    assert pair["discovery_candidate"] is False
    assert pair["ineligible_reasons"] == ["paired_condition_not_yet_FULL_collected"]
    full = planner.pair_gates(cases, rows_for(cases))
    assert next(p for p in full if p["pair_id"] == pair["pair_id"])["complete_pair_inputs"]


def make_source(tmp_path, monkeypatch, chunk=1, job=planner.TARGETED_JOB, failure=None):
    root = tmp_path
    target = root / PILOT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / PILOT).read_bytes())
    _, all_cases = prepared_cases()
    cases = all_cases[(chunk - 1) * 32:chunk * 32]
    rows = rows_for(cases)
    for row in rows:
        if row["condition"] == "trap" and row["enable_thinking"] is False:
            row.update(row_for(row, False, "lure"))
    name = f"fake_27b_c{chunk:02}"
    run = root / "results/runs" / ("20261007-000000_" + name)
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    config = (f'[run]\nname="{name}"\njob="{job}"\n'
              f'[model]\nid="{planner.MODEL}"\nrevision="' + "a" * 40 + '"\n'
              f'[probe]\ncohort_path="{PILOT}"\nchunk={chunk}\n')
    (run / "config.toml").write_text(config)
    states = {}
    for row in rows:
        cid = row["case_id"]
        own = {layer: torch.full((5120,), float(layer), dtype=torch.bfloat16)
               for layer in planner.LAYERS} if not row["enable_thinking"] else {}
        row["residual_sha256"] = {str(layer): tensor_digest(value)
                                  for layer, value in own.items()}
        states[cid + ("::ON" if row["enable_thinking"] else "::OFF")] = {
            "head_input": torch.ones(5120, dtype=torch.bfloat16), "residuals": own}
    torch.save(states, artifacts / "prefill_states.pt")
    proof = {"verified_snapshot_shards": [{"path": "one.safetensors", "sha256": "b" * 64}],
             "native_consumed_files_attested": False}
    for filename, value in (("case_metadata.json", cases), ("baselines.json", rows),
                            ("model_proof.json", proof), ("progress.json", {
                                "completed": len(rows), "total": len(rows)})):
        (artifacts / filename).write_bytes(planner.encoded(value))
    (run / "artifacts.zip").write_bytes(b"Fixture: mandatory auditor is separately mocked")
    (run / "source.zip").write_bytes(b"submitted source fixture")
    (run / "collection_receipt.json").write_bytes(planner.encoded({
        "baseline_rows": len(rows), "intervention_rows": 0}))
    (run / "exec_status.json").write_bytes(b"{}")
    calls = []

    def audited(actual, **kwargs):
        calls.append(Path(actual))
        if failure:
            raise ValueError(failure)
        config_name = __import__("tomllib").loads((Path(actual) / "config.toml").read_text())["run"]
        return {"status": "verified_complete_multimodel_behavior", "model_id": planner.MODEL,
                "run_name": config_name["name"], "archive_sha256": "e" * 64, "file_sha256": {}}

    monkeypatch.setattr(planner, "audit_source", audited)
    return root, run, calls


def test_mandatory_full_audit_failure_does_not_use_any_partial_rows(tmp_path, monkeypatch):
    root, run, calls = make_source(tmp_path, monkeypatch, failure="arbitrary hidden error")
    result = planner.plan_runs([run], root=root)
    assert calls == [run]
    assert result["cohorts"] == []
    assert result["sources"][0]["status"] == "rejected_FULL_audit"
    assert result["sources"][0]["partial_rows_used"] == 0
    assert "hidden" not in json.dumps(result)


def test_pending_full_source_never_reads_checkpoint_or_calls_auditor(tmp_path, monkeypatch):
    root, run, calls = make_source(tmp_path, monkeypatch)
    (run / "collection_receipt.json").unlink()
    (run / "artifacts/baselines.json").write_bytes(b"not even parsed")
    result = planner.plan_runs([run], root=root)
    assert calls == []
    assert result["sources"][0]["status"] == "waiting_FULL_archive"
    assert result["cohorts"] == []


def test_full_chunks_merge_split_pair_and_held_safety_never_select(tmp_path, monkeypatch):
    root, one, _ = make_source(tmp_path, monkeypatch, 1)
    _, two, _ = make_source(tmp_path, monkeypatch, 2)
    _, three, calls = make_source(tmp_path, monkeypatch, 3)
    result = planner.plan_runs([one, two, three], root=root)
    assert len(calls) == 3
    cohort = result["cohorts"][0]
    assert cohort["all_cohort_cases_FULL_verified"] is True
    assert cohort["verified_cases"] == cohort["whole_expected_cases"] == 96
    assert len(cohort["paired_gates"]) == 32
    assert all(p["complete_pair_inputs"] for p in cohort["paired_gates"])
    assert sum(r["eligible_pairs"] for r in cohort["candidate_support"]) == 24
    assert all(r["eligible_semantic_families"] == 3 for r in cohort["candidate_support"]
               if r["gate"] == "A_designated_foil")
    assert len(cohort["required_later_evaluation_case_ids"]["safety_only"]) == 32
    assert len(cohort["required_later_evaluation_case_ids"]["internal_heldout_development"]) == 16
    assert result["feature_fit_performed"] is False
    assert result["queue_writes"] == result["GPU_calls"] == 0
    assert result["sae_followup_contract"]["Base_or_other_model_feature_ID_reuse_allowed"] is False


def test_partial_family_not_fit_even_when_local_pair_gate_passes(tmp_path, monkeypatch):
    root, run, _ = make_source(tmp_path, monkeypatch, 1)
    cohort = planner.plan_runs([run], root=root)["cohorts"][0]
    pair = next(p for p in cohort["paired_gates"] if p["pair_id"] == "protected_reserve_floor__p01")
    assert pair["behavior_gate"] == "A_designated_foil"
    assert pair["whole_family_FULL_collected"] is False
    assert pair["discovery_candidate"] is False
    assert "whole_semantic_family_not_yet_FULL_collected" in pair["ineligible_reasons"]


@pytest.mark.parametrize("mutation", ["cached_hash", "layer_bool", "hidden_width", "dtype",
                                      "progress_float", "receipt_bool", "asset_sha"])
def test_secondary_full_cache_and_typed_guards(tmp_path, monkeypatch, mutation):
    root, run, _ = make_source(tmp_path, monkeypatch)
    artifact = run / "artifacts"
    if mutation in ("cached_hash", "layer_bool", "hidden_width", "dtype"):
        path = artifact / "prefill_states.pt"
        saved = torch.load(path, weights_only=True)
        first = next(v for k, v in saved.items() if k.endswith("::OFF"))["residuals"]
        if mutation == "cached_hash":
            first[47][0] += 1
        elif mutation == "layer_bool":
            first[True] = first.pop(47)
        elif mutation == "hidden_width":
            first[47] = first[47][:-1]
        else:
            first[47] = first[47].float()
        torch.save(saved, path)
    elif mutation == "progress_float":
        (artifact / "progress.json").write_bytes(planner.encoded({"completed": 64.0, "total": 64}))
    elif mutation == "receipt_bool":
        (run / "collection_receipt.json").write_bytes(planner.encoded({
            "baseline_rows": 64, "intervention_rows": False}))
    else:
        (root / PILOT).write_bytes((root / PILOT).read_bytes() + b" ")
    result = planner.plan_runs([run], root=root)
    assert result["sources"][0]["status"] == "rejected_FULL_audit"
    assert result["cohorts"] == []


def test_original_and_generic_storage_hash_protocol_are_not_confused(tmp_path):
    _, cases = prepared_cases()
    cases = cases[:2]
    rows = rows_for(cases)
    states = {case["case_id"]: {layer: torch.zeros(5120, dtype=torch.bfloat16)
                                for layer in planner.LAYERS} for case in cases}
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    torch.save(states, artifacts / "off_prefill_states.pt")
    for row in rows:
        if not row["enable_thinking"]:
            row["prefill_state_sha256"] = {str(layer): tensor_sha256(value)
                                           for layer, value in states[row["case_id"]].items()}
    config = {"run": {"job": planner.STRUCTURAL_JOB}}
    result = planner._cached_states(tmp_path, config, cases, rows)
    example = result["cases"][cases[0]["case_id"]]
    assert example["row_recorded_h0_sha256"] != example["shape_dtype_and_h0_sha256"]
    assert result["same_current_model_identity_replay_required"] is True


def test_model_regimes_do_not_pool_by_ID_alone():
    generic = {"run": {"job": planner.TARGETED_JOB}, "model": {"revision": "a" * 40}}
    old = {"run": {"job": planner.STRUCTURAL_JOB}}
    g = planner._model_regime(generic, {"verified_snapshot_shards": [{"sha256": "x"}],
                                       "native_consumed_files_attested": False})
    o = planner._model_regime(old, {"named_parameter_snapshot": {"some_weights": "x"},
                                   "source_checkpoint_parameter_continuity_established": True})
    assert g["key"] != o["key"]
    assert g["cross_regime_pooling_allowed"] is o["cross_regime_pooling_allowed"] is False


def test_duplicate_source_cases_not_selected_posthoc(tmp_path, monkeypatch):
    root, run, _ = make_source(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Duplicate_source_run"):
        planner.plan_runs([run, run], root=root)
    import shutil

    other = run.with_name("20261007-000001_same_source")
    shutil.copytree(run, other)
    with pytest.raises(ValueError, match="Duplicate_source_cases"):
        planner.plan_runs([run, other], root=root)


@pytest.mark.parametrize("path", ["../outside", "results/analysis/run", "experiments/run"])
def test_arbitrary_source_paths_refused(tmp_path, path):
    with pytest.raises(ValueError, match="Repository_results_run"):
        planner.plan_runs([path], root=tmp_path)


def test_explicit_output_is_separate_immutable_atomic_and_default_is_pure(tmp_path):
    result = planner.plan_runs([], root=tmp_path)
    assert list(tmp_path.iterdir()) == []
    path = "results/analysis/targeted_20261007/gate_plan_001.json"
    planner.write_report(path, result, root=tmp_path)
    before = (tmp_path / path).read_bytes()
    planner.write_report(path, result, root=tmp_path)
    assert (tmp_path / path).read_bytes() == before
    with pytest.raises(ValueError, match="frozen"):
        planner.write_report(path, {"changed": True}, root=tmp_path)
    with pytest.raises(ValueError, match="Dedicated_local"):
        planner.write_report("results/runs/old/analysis.json", result, root=tmp_path)


def test_hashseed_default_report_deterministic_without_torch_import():
    script = str(ROOT / "scripts/plan_targeted_feature_followups_20261007.py")
    outputs = []
    for seed in ("1", "93"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        completed = subprocess.run([sys.executable, "-B", script], cwd=ROOT, env=env,
                                   capture_output=True, check=True, timeout=15)
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0])["feature_fit_performed"] is False


@pytest.mark.parametrize("suffix", ["<|im_end|>", "<|endoftext|>",
                                    "<|im_end|><|endoftext|><|im_end|>",
                                    " <|im_end|> \n<|endoftext|>\n"])
def test_native_repeated_trailing_EOS_numeric_compatibility(suffix):
    _, cases = prepared_cases()
    rows = rows_for(cases)
    for row in rows:
        if not row["enable_thinking"]:
            row["raw_text"] += suffix
        else:
            row["answer"] += suffix
    assert len(planner.pair_gates(cases, rows)) == 32


@pytest.mark.parametrize("text", ["<|im_end|>7", "7<|im_end|> words",
                                  "The answer is 7<|im_end|>", "7<|im_end|>8<|im_end|>",
                                  "<think>7</think><|im_end|>", "٧<|im_end|>"])
def test_EOS_normalization_never_strips_prose_middle_markers_or_reasoning(text):
    with pytest.raises(ValueError):
        planner.numeric_generated_output(text)
