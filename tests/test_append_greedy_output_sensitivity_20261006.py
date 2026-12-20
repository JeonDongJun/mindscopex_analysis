"""Frozen recipe and independent semantic audits use temporary local fixtures."""

from __future__ import annotations

import copy
import json
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs import sae_output_sensitivity as sensitivity
from scripts import append_greedy_output_sensitivity_20261006 as builder


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path
    source_run = root / builder.SOURCE_RUN
    (source_run / "artifacts").mkdir(parents=True)
    original_bank = json.loads((builder.ROOT / builder.BANK55).read_bytes())
    ids = [member["feature_id"] for member in original_bank["selections"]["cat24"]["members"]]
    directions = {fid: torch.eye(24, 5120)[index] for index, fid in enumerate(ids)}
    torch.save(directions, source_run / "artifacts/decoder_directions.pt")
    cases = [{"case_id": case, "condition": condition, "prompt": "What is the answer?\nAnswer:",
              "correct_answer": "50" if index > 1 else "0",
              "lure_answer": "0" if index > 1 else "50",
              "source_raw_text": "50<|im_end|>" if index != 1 else "0<|im_end|>",
              "source_prompt_token_ids": [1, 2, 3], "source_residual": [0.0] * 5120,
              "known_development": True}
             for index, (case, condition) in enumerate(zip(builder.CASE_IDS, builder.CONDITIONS))]
    source = {"run": source_run, "bank": original_bank, "config_sha256": "a" * 64,
              "archive_sha256": "b" * 64, "source_file_sha256": {}, "cases": cases,
              "decoder_sha256": {str(fid): sensitivity.tensor_sha256(value)
                                  for fid, value in directions.items()}}
    monkeypatch.setattr(builder, "frozen_source", lambda *args: source)
    files, jobs = builder.build_inputs(root)
    for relative, raw in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    config = tomllib.loads(files[builder.CONFIG].decode())
    asset, bank = json.loads(files[builder.ASSET]), json.loads(files[builder.BANK])
    run = root / "results/runs/target"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
    baselines, responses, attributions, fd, paths, scores, identities = [], [], [], [], [], [], []
    gradients, sparse = {}, {}
    gradient = torch.zeros(5120)
    gradient[0] = 1
    for case in cases:
        case_id = case["case_id"]
        raw = case["source_raw_text"]
        label = "lure" if case_id == builder.CASE_IDS[0] else "correct"
        baseline = {**{key: case[key] for key in (
            "case_id", "condition", "prompt", "correct_answer", "lure_answer")},
                    "model_id": builder.MODEL, "seed": 42, "enable_thinking": False,
                    "raw_text": raw, "answer_label": label, "evaluation_label": label,
                    "valid_complete_answer": True, "generation_attempts": 1,
                    "hit_max_tokens": False, "reasoning_tokens": 0, "output_tokens": 2}
        baselines.append(baseline)
        identities.append({"case_id": case_id, "same_raw_output": True})
        own = {fid: 1.0 for fid in ids}
        sparse[case_id] = {str(fid): value for fid, value in own.items()}
        gradients[case_id] = gradient.tolist()
        probes, full = sensitivity.probe_directions(directions, own)
        responses.append({**baseline, "source_type": "identity", "arm": "self", "fraction": 0.0,
                          "baseline_raw_text": raw, "edit_l2": 0.0, "prefill_patch_count": 1})
        for alpha in (0.5, 1.0):
            responses.append({**baseline, "source_type": "cat24", "arm": "suppress",
                              "fraction": alpha, "baseline_raw_text": raw,
                              "edit_l2": float((alpha * full).norm()), "prefill_patch_count": 1})
        features = []
        for fid in ids:
            derivative = float(torch.dot(gradient, directions[fid]))
            features.append({"feature_id": fid, "own_positive_activation": 1.0,
                             "decoder_l2": 1.0, "direction_derivative": derivative,
                             "unit_direction_derivative": derivative,
                             "activation_weighted_derivative": derivative})
        attributions.append({"case_id": case_id, "feature_ids": ids, "features": features,
                             "alpha1_linear_prediction": -1.0, "gradient_l2": 1.0,
                             "own_full_suppression_l2": float(full.norm())})
        for direction, vector in probes.items():
            for epsilon in sensitivity.FD_STEPS:
                half = epsilon * vector
                plus = {"actual": half, "margin": float(torch.dot(gradient, half))}
                minus = {"actual": -half, "margin": -float(torch.dot(gradient, half))}
                fd.append({"case_id": case_id, **sensitivity.finite_difference_record(
                    gradient, vector, epsilon, plus, minus, name=direction)})
        paths.append({"case_id": case_id, "prefix_identical": True,
                      "fixed_original_prefill_anchor": True, "zero_score_max_abs": 0.0,
                      "teacher_prepatch_state_max_abs": 0.0, "anchor_score_max_abs": 0.0,
                      "cache_score_max_abs": 0.0, "cache_logit_max_abs": 0.0,
                      "source_baseline_raw_identical": True, "source_first_argmax_matches": True,
                      "source_output_derived_first_token_id": 20,
                      "current_uncached_first_argmax_id": 20, "passed": True})
        scores.append({"case_id": case_id, "correct_string": case["correct_answer"],
                       "lure_string": case["lure_answer"], "original_prefill_index": 2,
                       "correct_token_ids": [10, 99], "lure_token_ids": [20, 99],
                       "correct_score": -3.0, "lure_score": -4.0, "margin": -1.0})
    data = {
        "config_snapshot.json": config, "original_cohort.json": asset,
        "feature_bank_source.json": {"path": builder.BANK, "bank": bank},
        "provenance_validation.json": {}, "baselines.json": baselines, "responses.json": responses,
        "attributions.json": attributions, "finite_differences.json": fd,
        "answer_scores.json": scores, "path_audit.json": paths,
        "residual_gradients.json": gradients, "sparse_activations.json": sparse,
        "selected_features.json": bank["selections"], "prompt_token_ids.json": {},
        "identity_audit.json": {"n": 4, "mismatches": 0, "cases": identities},
        "gradient_status.json": {"status": "completed", "backward_calls": 8,
                                 "parameter_gradients": False},
        "runtime.json": {"model_id": builder.MODEL, "layer_zero_based": 55, "seed": 42,
                         "model_training": False, "parameters_frozen": True,
                         "actual_output_head_dtype": "torch.float32", "stop_token_id": 99,
                         "eos_token_ids": [99], "official_trained_jlens": False,
                         "use_cache_for_gradient": False},
        "summary.json": {"mode": "sae_output_sensitivity", "evaluation_role": builder.ROLE,
                         "n_cases": 4, "n_baselines": 4, "n_interventions": 12,
                         "n_generated_interventions": 12, "n_noop_reused": 0,
                         "technical_gate": True, "attribution_validated": True,
                         "finite_difference_gate": True, "path_gate": True,
                         "identity_gate": True, "identity_mismatches": 0,
                         "backward_calls": 8, "tolerances": builder.TOLERANCES,
                         "elapsed_seconds": 1.0},
        "progress.json": {"stage": "complete", "completed": 4, "total": 4,
                          "n_baselines": 4, "n_responses": 12},
        "artifact_manifest.json": {"run_name": builder.NAME, "job": "sae_output_sensitivity",
                                   "job_returncode": 0},
    }
    def verified(*args, **kwargs):
        return data, {}, {"baseline_rows": len(data["baselines.json"]),
                          "intervention_rows": len(data["responses.json"])}
    monkeypatch.setattr(builder, "verified_payloads", verified)
    return root, run, config, files, jobs, data


def test_prespecified_pure_recipe_and_local_completed_audit(fixture):
    root, run, config, files, jobs, _ = fixture
    assert len(files) == 3 and len(jobs) == 1
    assert jobs[0]["timeout_seconds"] == 2700 and jobs[0]["depends_on"] == [builder.SOURCE55]
    assert config["generation"]["max_new_tokens"] == 64
    assert jobs[0]["analysis"][0]["argv"][-2:] == ["--analyze-run", "{run_dir}"]
    result = builder.audit_run(run, root=root, write_analysis=True)
    assert result["signals"]["technical_gate"] == 1
    assert result["counts"]["finite_difference_checks"] == 56
    assert result["signals"]["improved_case_arms"] == 0
    assert (run / "analysis.json").is_file()


def test_default_audit_is_read_only(fixture):
    root, run, *_ = fixture
    assert builder.audit_run(run, root=root)["signals"]["technical_gate"] == 1
    assert not (run / "analysis.json").exists()


@pytest.mark.parametrize("mutation", [
    "model", "snapshot", "foreign_baseline", "raw_label", "truncation", "duplicate_response",
    "wrong_patch", "false_identity", "false_path", "negative_gap", "nonfinite_gap", "bool_gap",
    "false_argmax", "missing_argmax", "false_fd", "fd_observed", "fd_delta", "fd_norm",
    "fd_relative_error", "fd_duplicate", "duplicate_attribution", "wrong_bank_order",
    "inactive_weight", "wrong_gradient", "wrong_unit_derivative", "wrong_full_sum",
    "duplicate_scores", "missing_eos", "wrong_index", "false_parameter_freeze", "wrong_head",
    "too_many_backward", "remote_failure", "raw_input_archive",
    "false_subgate", "false_progress_count", "bool_identity_count", "false_gradient_norm",
    "false_full_norm", "negative_edit_norm", "null_answer_scores",
])
def test_forged_or_drifted_evidence_is_never_validated(fixture, mutation):
    root, run, config, _, _, data = fixture
    if mutation == "model":
        config["model"]["id"] = "Qwen/Qwen3.5-9B"
        (run / "config.toml").write_text(builder.render_toml(config), encoding="utf-8")
    elif mutation == "snapshot":
        data["config_snapshot.json"] = {}
    elif mutation == "foreign_baseline":
        data["baselines.json"][0]["case_id"] = "foreign"
    elif mutation == "raw_label":
        data["baselines.json"][0]["answer_label"] = "correct"
    elif mutation == "truncation":
        data["baselines.json"][0]["hit_max_tokens"] = True
    elif mutation == "duplicate_response":
        data["responses.json"][1] = copy.deepcopy(data["responses.json"][0])
    elif mutation == "wrong_patch":
        data["responses.json"][1]["prefill_patch_count"] = 0
    elif mutation == "false_identity":
        data["responses.json"][0]["raw_text"] = "0<|im_end|>"
    elif mutation in {"false_path", "negative_gap", "nonfinite_gap", "bool_gap"}:
        value = {"false_path": 1.0, "negative_gap": -1.0,
                 "nonfinite_gap": float("nan"), "bool_gap": False}[mutation]
        data["path_audit.json"][0]["cache_score_max_abs"] = value
    elif mutation in {"false_argmax", "missing_argmax"}:
        data["path_audit.json"][0]["current_uncached_first_argmax_id"] = (
            21 if mutation == "false_argmax" else None)
    elif mutation.startswith("fd_") or mutation == "false_fd":
        fd = next(row for row in data["finite_differences.json"]
                  if row["direction"] == "feature_74064")
        if mutation == "false_fd":
            fd["passed"] = False
        elif mutation == "fd_observed":
            fd["plus_margin"] += 1
        elif mutation == "fd_delta":
            fd["realized_half_difference"][0] += 1
        elif mutation == "fd_norm":
            fd["realized_half_difference_l2"] += 1
        elif mutation == "fd_relative_error":
            fd["relative_error"] = 10
        else:
            data["finite_differences.json"][0] = copy.deepcopy(fd)
    elif mutation == "duplicate_attribution":
        data["attributions.json"][1] = copy.deepcopy(data["attributions.json"][0])
    elif mutation == "wrong_bank_order":
        data["attributions.json"][0]["feature_ids"] = list(reversed(
            data["attributions.json"][0]["feature_ids"]))
    elif mutation in {"inactive_weight", "wrong_unit_derivative"}:
        feature = data["attributions.json"][0]["features"][1]
        field = "activation_weighted_derivative" if mutation == "inactive_weight" else (
            "unit_direction_derivative")
        feature[field] = 1.0
    elif mutation == "wrong_gradient":
        data["residual_gradients.json"][builder.CASE_IDS[0]][0] += 1
    elif mutation == "wrong_full_sum":
        data["attributions.json"][0]["alpha1_linear_prediction"] = 1.0
    elif mutation == "duplicate_scores":
        data["answer_scores.json"][1] = copy.deepcopy(data["answer_scores.json"][0])
    elif mutation == "missing_eos":
        data["answer_scores.json"][0]["correct_token_ids"] = [10]
    elif mutation == "wrong_index":
        data["answer_scores.json"][0]["original_prefill_index"] = 3
    elif mutation == "false_parameter_freeze":
        data["runtime.json"]["parameters_frozen"] = False
    elif mutation == "wrong_head":
        data["runtime.json"]["actual_output_head_dtype"] = "torch.bfloat16"
    elif mutation == "too_many_backward":
        data["gradient_status.json"]["backward_calls"] = 9
    elif mutation == "remote_failure":
        data["artifact_manifest.json"]["job_returncode"] = 1
    elif mutation == "false_subgate":
        data["summary.json"]["path_gate"] = False
    elif mutation == "false_progress_count":
        data["progress.json"]["completed"] = 3
    elif mutation == "bool_identity_count":
        data["summary.json"]["identity_mismatches"] = False
    elif mutation == "false_gradient_norm":
        data["attributions.json"][0]["gradient_l2"] += 1
    elif mutation == "false_full_norm":
        data["attributions.json"][0]["own_full_suppression_l2"] += 1
    elif mutation == "negative_edit_norm":
        data["responses.json"][1]["edit_l2"] = -1
    elif mutation == "null_answer_scores":
        data["answer_scores.json"] = None
    else:
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(builder.ASSET, b"changed")
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, write_analysis=False)


def test_honest_failed_physical_fd_is_completed_but_unvalidated_not_model_error(fixture):
    root, run, _, _, _, data = fixture
    fd = next(row for row in data["finite_differences.json"] if row["direction"] == "feature_74064")
    fd["plus_margin"], fd["minus_margin"] = -fd["plus_margin"], -fd["minus_margin"]
    fd["observed_half_margin_difference"] *= -1
    fd.update(passed=False, sign_agrees=False, relative_error=2.0)
    data["summary.json"].update(technical_gate=False, attribution_validated=False,
                                finite_difference_gate=False)
    result = builder.audit_run(run, root=root, write_analysis=False)
    assert result["status"] == "completed_unvalidated_diagnostic"
    assert result["signals"]["technical_gate"] == 0
    assert result["signals"]["harmed_case_arms"] == 0


def test_pre_model_technical_failure_keeps_zero_case_denominator_and_no_attribution(fixture):
    root, run, _, _, _, data = fixture
    for name in ("baselines.json", "responses.json", "attributions.json", "finite_differences.json",
                 "answer_scores.json", "path_audit.json"):
        data[name] = []
    data["residual_gradients.json"] = data["sparse_activations.json"] = {}
    data["identity_audit.json"] = {"n": 0, "mismatches": None, "cases": []}
    data["gradient_status.json"].update(status="technical_failure", backward_calls=0)
    data["runtime.json"] = {"status": "not_loaded", "official_trained_jlens": False}
    data["summary.json"].update(technical_gate=False, attribution_validated=False, backward_calls=0,
                                n_baselines=0, n_interventions=0, n_generated_interventions=0,
                                finite_difference_gate=False, path_gate=False, identity_gate=False,
                                identity_mismatches=None)
    data["progress.json"].update(completed=0, n_baselines=0, n_responses=0)
    result = builder.audit_run(run, root=root, write_analysis=False)
    assert result["signals"]["technical_gate"] == 0
    assert result["counts"]["baselines"] == 0
    assert result["counts"]["attributions"] == 0


def metadata_setup_failure(data):
    for name in ("baselines.json", "responses.json", "attributions.json", "finite_differences.json",
                 "answer_scores.json", "path_audit.json"):
        data[name] = []
    data["residual_gradients.json"] = data["sparse_activations.json"] = {}
    data["identity_audit.json"] = {"n": 0, "mismatches": None, "cases": []}
    data["gradient_status.json"].update(
        status="technical_failure", backward_calls=0, failed_stage="model_load",
        exception_type="AttributeError")
    data["runtime.json"] = {"status": "not_loaded", "official_trained_jlens": False}
    data["summary.json"].update(
        technical_gate=False, attribution_validated=False, backward_calls=0,
        n_baselines=0, n_interventions=0, n_generated_interventions=0,
        finite_difference_gate=False, path_gate=False, identity_gate=False,
        identity_mismatches=None)
    data["progress.json"].update(completed=0, n_baselines=0, n_responses=0)


def test_metadata_retry_is_separate_same_inputs_and_does_not_lower_any_gate(fixture, monkeypatch):
    root, parent, config, original_files, _, data = fixture
    metadata_setup_failure(data)
    monkeypatch.setattr(builder, "verified_payloads", lambda *a, **k: (
        data, {}, {"baseline_rows": 0, "intervention_rows": 0, "archive_sha256": "d" * 64}))
    files, jobs = builder.build_inputs(
        root, run_name=builder.METADATA_RETRY_NAME, metadata_retry_parent=parent)
    new_config_path = jobs[0]["config"]
    retry_config = tomllib.loads(files[new_config_path].decode())
    assert new_config_path != builder.CONFIG and builder.CONFIG not in files
    assert files[builder.ASSET] == original_files[builder.ASSET]
    assert files[builder.BANK] == original_files[builder.BANK]
    assert retry_config["model"] == config["model"]
    assert retry_config["generation"] == config["generation"]
    assert retry_config["sensitivity"] == config["sensitivity"]
    assert jobs[0]["depends_on"] == [builder.SOURCE55, builder.NAME]
    assert retry_config["provenance"]["numerical_tolerances_unchanged"] is True
    assert retry_config["provenance"]["automatic_budget_retry"] is False
    assert (root / builder.CONFIG).read_bytes() == original_files[builder.CONFIG]
    assert not (root / new_config_path).exists()


@pytest.mark.parametrize("field,value", [
    ("failed_stage", "finite_difference"), ("exception_type", "ValueError"),
    ("exception_type", "RuntimeError"), ("backward_calls", False),
])
def test_metadata_retry_refuses_numerical_or_budget_or_ambiguous_failures(
        fixture, monkeypatch, field, value):
    root, parent, _, _, _, data = fixture
    metadata_setup_failure(data)
    data["gradient_status.json"][field] = value
    monkeypatch.setattr(builder, "verified_payloads", lambda *a, **k: (
        data, {}, {"baseline_rows": 0, "intervention_rows": 0, "archive_sha256": "d" * 64}))
    with pytest.raises(ValueError):
        builder.verified_metadata_retry_parent(root, parent)


def test_metadata_retry_requires_parent_and_does_not_allow_infinite_name_variants(fixture):
    root = fixture[0]
    with pytest.raises(ValueError, match="verified original parent"):
        builder.build_inputs(root, run_name=builder.METADATA_RETRY_NAME)
    with pytest.raises(ValueError, match="Unknown sensitivity"):
        builder.build_inputs(root, run_name=builder.METADATA_RETRY_NAME + "_again")


def path_failure_parent(fixture, monkeypatch):
    root, parent, config, _, _, data = fixture
    parent_config = copy.deepcopy(config)
    parent_config["run"]["name"] = builder.METADATA_RETRY_NAME
    (parent / "config.toml").write_text(builder.render_toml(parent_config), encoding="utf-8")
    data["gradient_status.json"].update(
        status="technical_failure", backward_calls=2, parameter_gradients=False,
        failed_stage="true_output_gradient", exception_type="RuntimeError")
    data["path_audit.json"] = data["finite_differences.json"] = []
    data["answer_scores.json"] = data["answer_scores.json"][:1]
    data["residual_gradients.json"] = {
        builder.CASE_IDS[0]: data["residual_gradients.json"][builder.CASE_IDS[0]]}
    analysis = {"status": "completed_unvalidated_diagnostic", "counts": {
        "baselines": 4, "interventions": 0, "attributions": 1,
        "finite_difference_checks": 0}}
    monkeypatch.setattr(builder, "audit_run", lambda *a, **k: copy.deepcopy(analysis))
    monkeypatch.setattr(builder, "verified_payloads", lambda *a, **k: (
        data, {}, {"archive_sha256": "d" * 64}))
    return root, parent, config, data, analysis


def test_path_diagnostic_is_one_trace_only_job_not_a_looser_scientific_replication(
        fixture, monkeypatch):
    root, parent, config, _, _ = path_failure_parent(fixture, monkeypatch)
    files, jobs = builder.build_inputs(
        root, run_name=builder.PATH_DIAGNOSTIC_NAME, path_diagnostic_parent=parent)
    diagnostic = tomllib.loads(files[jobs[0]["config"]].decode())
    for key in ("model", "generation", "sae", "probe", "sensitivity"):
        assert diagnostic[key] == config[key]
    assert files[builder.ASSET] == fixture[3][builder.ASSET]
    assert files[builder.BANK] == fixture[3][builder.BANK]
    assert diagnostic["provenance"]["trace_instrumentation_only"] is True
    assert diagnostic["provenance"]["scientific_replication_claim"] is False
    assert diagnostic["provenance"]["numerical_tolerances_unchanged"] is True
    assert jobs[0]["depends_on"] == [builder.SOURCE55, builder.METADATA_RETRY_NAME]
    assert jobs[0]["max_attempts"] == 1


@pytest.mark.parametrize("change", [
    "backward_bool", "different_stage", "completed_gate", "fd_started", "path_started",
    "foreign_gradient_case", "wrong_error_class", "different_counts",
])
def test_trace_diagnostic_refuses_other_numerical_failure_or_success(
        fixture, monkeypatch, change):
    root, parent, _, data, analysis = path_failure_parent(fixture, monkeypatch)
    if change == "backward_bool":
        data["gradient_status.json"]["backward_calls"] = True
    elif change == "different_stage":
        data["gradient_status.json"]["failed_stage"] = "finite_difference"
    elif change == "completed_gate":
        analysis["status"] = "validated_local_sensitivity"
    elif change == "fd_started":
        data["finite_differences.json"] = [{}]
    elif change == "path_started":
        data["path_audit.json"] = [{}]
    elif change == "foreign_gradient_case":
        data["residual_gradients.json"] = {builder.CASE_IDS[1]: [0.0] * 5120}
    elif change == "wrong_error_class":
        data["gradient_status.json"]["exception_type"] = "ValueError"
    else:
        analysis["counts"]["attributions"] = 4
    with pytest.raises(ValueError, match="exact verified first-case"):
        builder.verified_path_diagnostic_parent(root, parent)


def test_trace_diagnostic_parent_cannot_be_missing_recursive_or_outside(fixture, monkeypatch):
    root, parent, config, _, _ = path_failure_parent(fixture, monkeypatch)
    with pytest.raises(ValueError, match="verified first-case"):
        builder.build_inputs(root, run_name=builder.PATH_DIAGNOSTIC_NAME)
    recursive_config = copy.deepcopy(config)
    recursive_config["run"]["name"] = builder.PATH_DIAGNOSTIC_NAME
    (parent / "config.toml").write_text(builder.render_toml(recursive_config), encoding="utf-8")
    with pytest.raises(ValueError, match="Only the recorded metadata"):
        builder.verified_path_diagnostic_parent(root, parent)
    with pytest.raises(ValueError, match="existing repository"):
        builder.verified_path_diagnostic_parent(root, root.parent / "outside")
    with pytest.raises(ValueError, match="separately named"):
        builder.prepare(root / "queue.json", root=root,
                        metadata_retry_parent=parent, path_diagnostic_parent=parent)


def cache_failure_parent(fixture, monkeypatch):
    """Represent the independently archived first-case cache failure, not FD failure."""
    root, parent, config, _, _, data = fixture
    parent_config = copy.deepcopy(config)
    parent_config["run"]["name"] = builder.PATH_DIAGNOSTIC_NAME
    (parent / "config.toml").write_text(builder.render_toml(parent_config), encoding="utf-8")
    data["gradient_status.json"].update(
        status="technical_failure", backward_calls=2, parameter_gradients=False,
        failed_stage="sequential_cache", exception_type="RuntimeError",
        exception_message_sha256=builder.CACHE_EXCEPTION_SHA256,
        source_traceback=[{"filename": "modeling_qwen3_5.py",
                           "function": "apply_rotary_pos_emb", "lineno": 706}])
    data["path_audit.json"] = data["finite_differences.json"] = data["responses.json"] = []
    data["answer_scores.json"] = data["answer_scores.json"][:1]
    data["attributions.json"] = data["attributions.json"][:1]
    data["residual_gradients.json"] = {
        builder.CASE_IDS[0]: data["residual_gradients.json"][builder.CASE_IDS[0]]}
    data["runtime.json"].update(
        stop_token_id=248046, eos_token_ids=[248046, 248044],
        fp32_head={"applied": True, "head_path": "lm_head", "to_dtype": "torch.float32"},
        backend={"transformers_version": builder.CACHE_TRANSFORMERS_VERSION,
                 "modeling_source_sha256": builder.CACHE_MODELING_SOURCE_SHA256,
                 "model_class": "Qwen3_5ForConditionalGeneration",
                 "model_class_module": "transformers.models.qwen3_5.modeling_qwen3_5"})
    analysis = {"status": "completed_unvalidated_diagnostic", "counts": {
        "baselines": 4, "interventions": 0, "attributions": 1,
        "finite_difference_checks": 0}}
    receipt = {"archive_sha256": "d" * 64, "baseline_rows": 4, "intervention_rows": 0}
    hashes = {name: "e" * 64 for name in builder.TARGET_FILES}
    monkeypatch.setattr(builder, "audit_run", lambda *a, **k: copy.deepcopy(analysis))
    monkeypatch.setattr(builder, "verified_payloads", lambda *a, **k: (data, hashes, receipt))
    return root, parent, config, data, analysis, receipt


def test_cache_repair_is_fourth_frozen_recipe_not_an_automatic_scientific_retry(
        fixture, monkeypatch):
    root, parent, original_config, _, _, _ = cache_failure_parent(fixture, monkeypatch)
    parent_before = (parent / "config.toml").read_bytes()
    files, jobs = builder.build_inputs(
        root, run_name=builder.CACHE_PROTOCOL_REPAIR_NAME, cache_protocol_repair_parent=parent)
    assert len(files) == 3 and len(jobs) == 1
    config_path = jobs[0]["config"]
    config = tomllib.loads(files[config_path].decode())
    for key in ("model", "generation", "sae", "probe", "sensitivity", "colab", "remote"):
        assert builder.typed_equal(config[key], original_config[key])
    assert files[builder.ASSET] == fixture[3][builder.ASSET]
    assert files[builder.BANK] == fixture[3][builder.BANK]
    assert builder.CONFIG not in files
    assert jobs[0]["depends_on"] == [builder.SOURCE55, builder.PATH_DIAGNOSTIC_NAME]
    assert jobs[0]["max_attempts"] == 1
    assert jobs[0]["expected_total_cases"] == 4
    assert jobs[0]["expected_backward_calls"] == 8
    assert jobs[0]["expected_finite_difference_checks"] == 56
    provenance = config["provenance"]
    assert provenance["cache_protocol_repair_only"] is True
    assert provenance["scientific_replication_claim"] is False
    assert provenance["numerical_tolerances_unchanged"] is True
    assert provenance["automatic_budget_retry"] is False
    assert provenance["cache_protocol_source_links"] == list(builder.CACHE_SOURCE_LINKS)
    assert provenance["cache_protocol_repair_parent_input_archive_sha256"] == builder.sha256(
        (parent / "source.zip").read_bytes())
    assert set(json.loads(provenance["cache_protocol_repair_parent_file_sha256_json"])) == set(
        builder.TARGET_FILES)
    assert (parent / "config.toml").read_bytes() == parent_before
    assert (root / builder.CONFIG).read_bytes() == fixture[3][builder.CONFIG]
    assert not (root / config_path).exists()
    assert not (parent / "analysis.json").exists()


@pytest.mark.parametrize("change", [
    "backward_bool", "backward_zero", "parameter_gradient", "different_stage",
    "completed_gate", "fd_started", "path_started", "foreign_gradient_case",
    "wrong_error_class", "different_counts", "bool_counts", "wrong_version",
    "wrong_source_sha", "wrong_error_sha", "wrong_tail_line", "bool_tail_line",
    "wrong_tail_function", "missing_trace", "missing_backend", "wrong_stop",
    "wrong_eos", "head_not_applied", "wrong_head", "foreign_attribution",
    "extra_answer_score", "wrong_receipt_count", "bool_receipt_count", "wrong_archive_sha",
])
def test_cache_repair_refuses_other_failures_versions_or_forged_evidence(
        fixture, monkeypatch, change):
    root, parent, _, data, analysis, receipt = cache_failure_parent(fixture, monkeypatch)
    status, runtime = data["gradient_status.json"], data["runtime.json"]
    if change == "backward_bool":
        status["backward_calls"] = True
    elif change == "backward_zero":
        status["backward_calls"] = 0
    elif change == "parameter_gradient":
        status["parameter_gradients"] = True
    elif change == "different_stage":
        status["failed_stage"] = "finite_difference"
    elif change == "completed_gate":
        analysis["status"] = "validated_local_sensitivity"
    elif change == "fd_started":
        data["finite_differences.json"] = [{}]
    elif change == "path_started":
        data["path_audit.json"] = [{}]
    elif change == "foreign_gradient_case":
        data["residual_gradients.json"] = {builder.CASE_IDS[1]: [0.0] * 5120}
    elif change == "wrong_error_class":
        status["exception_type"] = "ValueError"
    elif change == "different_counts":
        analysis["counts"]["attributions"] = 4
    elif change == "bool_counts":
        analysis["counts"]["finite_difference_checks"] = False
    elif change == "wrong_version":
        runtime["backend"]["transformers_version"] = "5.19.0"
    elif change == "wrong_source_sha":
        runtime["backend"]["modeling_source_sha256"] = "f" * 64
    elif change == "wrong_error_sha":
        status["exception_message_sha256"] = "f" * 64
    elif change == "wrong_tail_line":
        status["source_traceback"][-1]["lineno"] = 707
    elif change == "bool_tail_line":
        status["source_traceback"][-1]["lineno"] = True
    elif change == "wrong_tail_function":
        status["source_traceback"][-1]["function"] = "forward"
    elif change == "missing_trace":
        status.pop("source_traceback")
    elif change == "missing_backend":
        runtime["backend"] = None
    elif change == "wrong_stop":
        runtime["stop_token_id"] = 99
    elif change == "wrong_eos":
        runtime["eos_token_ids"] = [248046]
    elif change == "head_not_applied":
        runtime["fp32_head"]["applied"] = False
    elif change == "wrong_head":
        runtime["actual_output_head_dtype"] = "torch.bfloat16"
    elif change == "foreign_attribution":
        data["attributions.json"][0]["case_id"] = builder.CASE_IDS[1]
    elif change == "extra_answer_score":
        data["answer_scores.json"].append(copy.deepcopy(data["answer_scores.json"][0]))
    elif change == "wrong_receipt_count":
        receipt["baseline_rows"] = 3
    elif change == "bool_receipt_count":
        receipt["intervention_rows"] = False
    else:
        receipt["archive_sha256"] = "not_a_hash"
    with pytest.raises(ValueError, match="exact verified source-pinned cache failure"):
        builder.verified_cache_protocol_repair_parent(root, parent)


@pytest.mark.parametrize("wrong_name", [builder.NAME, builder.METADATA_RETRY_NAME,
                                       builder.CACHE_PROTOCOL_REPAIR_NAME,
                                       builder.CACHE_PROTOCOL_REPAIR_NAME + "_again"])
def test_cache_parent_requires_finite_exact_ancestor_not_recursive_or_unknown_name(
        fixture, monkeypatch, wrong_name):
    root, parent, config, _, _, _ = cache_failure_parent(fixture, monkeypatch)
    config["run"]["name"] = wrong_name
    (parent / "config.toml").write_text(builder.render_toml(config), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded path diagnosis"):
        builder.verified_cache_protocol_repair_parent(root, parent)


def test_cache_repair_default_proposal_does_not_write_queue_assets_or_analysis(
        fixture, monkeypatch):
    root, parent, _, _, _, _ = cache_failure_parent(fixture, monkeypatch)
    queue = root / "queue.json"
    queue.write_text(json.dumps({"jobs": []}), encoding="utf-8")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    result = builder.prepare(queue, root=root, cache_protocol_repair_parent=parent)
    assert result["applied"] is False and result["resulting_jobs"] == 1
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    with pytest.raises(ValueError, match="verified cache protocol"):
        builder.build_inputs(root, run_name=builder.CACHE_PROTOCOL_REPAIR_NAME)
    with pytest.raises(ValueError, match="Unknown sensitivity"):
        builder.build_inputs(root, run_name=builder.CACHE_PROTOCOL_REPAIR_NAME + "_again")
    with pytest.raises(ValueError, match="separately named"):
        builder.prepare(queue, root=root, cache_protocol_repair_parent=parent,
                        path_diagnostic_parent=parent)


@pytest.mark.parametrize("change", ["none", "failed_fd", "version", "source_sha", "recipe"])
def test_cache_repair_postrun_retains_exact_recipe_and_all_original_numerical_gates(
        fixture, monkeypatch, change):
    root, run, _, _, _, data = fixture
    original_audit = builder.audit_run
    completed = copy.deepcopy(data)
    _, parent, _, _, _, _ = cache_failure_parent(fixture, monkeypatch)
    proof = builder.verified_cache_protocol_repair_parent(root, parent)
    monkeypatch.setattr(builder, "verified_cache_protocol_repair_parent",
                        lambda *a, **k: copy.deepcopy(proof))
    files, jobs = builder.build_inputs(
        root, run_name=builder.CACHE_PROTOCOL_REPAIR_NAME, cache_protocol_repair_parent=parent)
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    data.clear()
    data.update(completed)
    data["config_snapshot.json"] = config
    data["artifact_manifest.json"]["run_name"] = builder.CACHE_PROTOCOL_REPAIR_NAME
    data["runtime.json"].update(
        stop_token_id=248046, eos_token_ids=[248046, 248044],
        backend={"transformers_version": builder.CACHE_TRANSFORMERS_VERSION,
                 "modeling_source_sha256": builder.CACHE_MODELING_SOURCE_SHA256})
    for score in data["answer_scores.json"]:
        score["correct_token_ids"][-1] = score["lure_token_ids"][-1] = 248046
    (run / "config.toml").write_bytes(files[jobs[0]["config"]])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path, raw in files.items():
            archive.writestr(path, raw)
    monkeypatch.setattr(builder, "verified_payloads", lambda *a, **k: (
        data, {}, {"baseline_rows": 4, "intervention_rows": 12}))
    if change == "failed_fd":
        fd = next(row for row in data["finite_differences.json"]
                  if row["direction"] == "feature_74064")
        fd["plus_margin"], fd["minus_margin"] = -fd["plus_margin"], -fd["minus_margin"]
        fd["observed_half_margin_difference"] *= -1
        fd.update(passed=False, sign_agrees=False, relative_error=2.0)
        data["summary.json"].update(technical_gate=False, attribution_validated=False,
                                    finite_difference_gate=False)
    elif change == "version":
        data["runtime.json"]["backend"]["transformers_version"] = "5.19.0"
    elif change == "source_sha":
        data["runtime.json"]["backend"]["modeling_source_sha256"] = "f" * 64
    elif change == "recipe":
        config["sensitivity"]["fd_steps"][0] *= 10
        (run / "config.toml").write_text(builder.render_toml(config), encoding="utf-8")
    if change in {"version", "source_sha", "recipe"}:
        with pytest.raises(ValueError):
            original_audit(run, root=root, write_analysis=False)
    else:
        result = original_audit(run, root=root, write_analysis=False)
        assert result["signals"]["technical_gate"] == int(change == "none")
        assert result["signals"]["attribution_validated"] == int(change == "none")
        assert result["counts"]["finite_difference_checks"] == 56
        assert not (run / "analysis.json").exists()
