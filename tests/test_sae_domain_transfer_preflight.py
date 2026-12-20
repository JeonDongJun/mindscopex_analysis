"""CPU-only preflight checks: no weights, network, model run or GPU."""

from __future__ import annotations

import copy
import json
import tomllib
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import sae_domain_transfer_preflight as preflight
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import append_greedy_sae_domain_preflight_20261006 as builder


def tiny_sae():
    return QwenScopeSAE(
        repo_id="test/Base", layer=0, top_k=2,
        W_enc=torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]),
        W_dec=torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
        b_enc=torch.tensor([-3., -4., -5.]), b_dec=torch.tensor([7., 11.]),
    )


def test_signed_topk_preserves_negative_values_and_decoder_bias():
    sae = tiny_sae()
    original = torch.tensor([[1., 1.], [2., -2.]], dtype=torch.bfloat16)
    reconstructed, values, ids = preflight.reconstruct_signed_topk(original, sae)
    assert values[0].tolist() == [-2., -3.]
    assert ids[0].tolist() == [0, 1]
    assert reconstructed[0].tolist() == [-1., -12.]
    assert values[1].tolist() == [-1., -6.]
    assert reconstructed[1].tolist() == [-6., -23.]
    assert original.tolist() == [[1., 1.], [2., -2.]]
    report = preflight.activation_metrics(values[0])
    assert report["negative_retained_count"] == 2
    assert report["positive_retained_count"] == 0
    assert report["relu_applied"] is False


def test_topk_zero_values_and_no_relu():
    values = torch.tensor([-2., 0., 1., 3.])
    report = preflight.activation_metrics(values)
    assert (report["negative_retained_count"], report["zero_retained_count"],
            report["positive_retained_count"]) == (1, 1, 2)
    assert report["retained_mean"] == .5
    assert report["retained_topk_count"] == 4


@pytest.mark.parametrize("name", ["W_enc", "W_dec", "b_enc", "b_dec"])
def test_sae_guard_rejects_wrong_shape_nonfinite_and_dtype(name):
    sae = tiny_sae()
    preflight.validate_sae(sae, d_model=2, d_sae=3, top_k=2)
    original = getattr(sae, name)
    setattr(sae, name, original.double())
    with pytest.raises(ValueError, match="dtype"):
        preflight.validate_sae(sae, d_model=2, d_sae=3, top_k=2)
    setattr(sae, name, original.clone())
    getattr(sae, name).view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        preflight.validate_sae(sae, d_model=2, d_sae=3, top_k=2)
    setattr(sae, name, original.reshape(-1))
    if original.ndim == 2:
        with pytest.raises(ValueError, match="shape"):
            preflight.validate_sae(sae, d_model=2, d_sae=3, top_k=2)


def test_27b_or_wrong_width_dictionary_is_not_interchangeable():
    sae = tiny_sae()
    with pytest.raises(ValueError, match="topk|shape"):
        preflight.validate_sae(sae)
    sae.top_k = 4
    with pytest.raises(ValueError, match="topk"):
        preflight.validate_sae(sae, d_model=2, d_sae=3, top_k=2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_residual_and_activation_fail_closed(bad):
    with pytest.raises(ValueError, match="finite"):
        preflight.reconstruct_signed_topk(torch.tensor([[bad, 1.]]), tiny_sae())
    with pytest.raises(ValueError, match="nonfinite"):
        preflight.activation_metrics(torch.tensor([1., bad]))


def test_metrics_exact_and_zero_denominator_definitions():
    original = torch.tensor([1., 2., 3.])
    exact = preflight.reconstruction_metrics(original, original)
    assert exact["relative_l2_error"] == 0
    assert exact["cosine_similarity"] == pytest.approx(1)
    assert exact["r_squared"] == 1
    assert exact["explained_variance"] == 1
    shifted = preflight.reconstruction_metrics(original, original + 1)
    assert shifted["r_squared"] == -.5
    assert shifted["explained_variance"] == 1
    zero = preflight.reconstruction_metrics(torch.zeros(3), torch.ones(3))
    assert zero["relative_l2_error"] is None
    assert zero["cosine_similarity"] is None
    assert zero["r_squared"] is None
    assert zero["explained_variance"] is None
    constant = preflight.reconstruction_metrics(torch.ones(3), torch.zeros(3))
    assert constant["relative_l2_error"] == 1
    assert constant["zero_original_centered_variance"] is True


def test_identity_includes_exact_dtype_tokens_and_raw_invalid_output():
    original = torch.tensor([1., 2.], dtype=torch.bfloat16)
    row = {"raw_text": "invalid prose<|im_end|>", "generated_token_ids": [9, 7],
           "prompt_token_ids": [1, 2]}
    good = preflight.exact_identity(row, row, original, original.clone(), [1, 2])
    assert all(good.values())
    changed = copy.deepcopy(row)
    changed["generated_token_ids"] = [8, 7]
    check = preflight.exact_identity(row, changed, original, original.float(), [1, 2])
    assert check["raw_output_exact"] is True
    assert check["generated_token_ids_exact"] is False
    assert check["original_prefill_state_exact"] is False
    changed["prompt_token_ids"] = [1, 3]
    assert preflight.exact_identity(row, changed, original, original, [1, 2])[
        "prompt_token_ids_exact"] is False


def valid_config():
    files, _ = builder.build_inputs()
    return tomllib.loads(files[builder.CONFIG_PATH].decode())


def test_production_recipe_agrees_with_public_pins_and_same_main_system():
    config = valid_config()
    preflight.validate_config(config)
    assert config["model"]["revision"] == preflight.MODEL_REVISION
    assert config["sae"]["revision"] == preflight.SAE_REVISION
    assert config["generation"]["system_prompt"] == preflight.SYSTEM
    assert builder.LIMITATION == preflight.LIMITATION
    assert config["sae"]["layers"] == [15, 23, 27, 31]
    assert config["sae"]["training_model_id"] != config["model"]["id"]


@pytest.mark.parametrize("section,field,value", [
    ("model", "id", "Qwen/Qwen3.5-27B"),
    ("model", "revision", "main"),
    ("model", "dtype", "float32"),
    ("model", "attn_implementation", "eager"),
    ("sae", "layers", [15, 23, 31]),
    ("sae", "d_sae", 81920),
    ("sae", "repo_id", "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"),
    ("generation", "seeds", [42, 43]),
    ("generation", "max_new_tokens", 128),
    ("generation", "do_sample", True),
    ("generation", "enable_thinking", True),
    ("generation", "use_cache", False),
    ("diagnostic", "feature_selection_allowed", True),
    ("diagnostic", "causal_interpretation_allowed", True),
    ("diagnostic", "automatic_reuse_allowed", True),
    ("provenance", "cohort_sha256", "0" * 64),
])
def test_fixed_config_rejects_cross_model_banks_and_protocol_changes(section, field, value):
    config = valid_config()
    config[section][field] = value
    with pytest.raises(ValueError, match="fixed_protocol"):
        preflight.validate_config(config)


def test_feature_bank_is_forbidden_even_if_shape_matches():
    config = valid_config()
    config["sae"]["feature_bank_path"] = "whatever.json"
    with pytest.raises(ValueError, match="selection_or_bank_forbidden"):
        preflight.validate_config(config)


def test_bf16_hash_distinguishes_small_bit_changes_without_float_reinterpretation():
    first = torch.tensor([1., 2.], dtype=torch.bfloat16)
    second = first.clone()
    second[0] = 1.0078125
    assert preflight.tensor_sha256(first) == preflight.tensor_sha256(first.clone())
    assert preflight.tensor_sha256(first) != preflight.tensor_sha256(second)


def test_failure_reason_never_echoes_unknown_network_or_library_exception_text():
    assert preflight.safe_failure_reason(ValueError("Identity_exact_copy_mismatch")) == (
        "Identity_exact_copy_mismatch")
    assert preflight.safe_failure_reason(ValueError("do_not_echo_unknown_text")) == "ValueError"
    assert preflight.safe_failure_reason(RuntimeError("do_not_echo_unknown_text")) == "RuntimeError"


def test_partial_summary_never_promotes_identity_only_or_drops_invalid_cases():
    baseline = {"case_id": "a", "raw_text": "bad", "generated_token_ids": [1],
                "answer_label": "invalid", "valid_complete_answer": False,
                "hit_max_tokens": False}
    changed = {**baseline, "arm": "reconstruction_only", "layer": 15,
               "raw_text": "1", "answer_label": "correct", "valid_complete_answer": True}
    report = preflight.descriptive_summary([baseline], [changed], [], complete=False,
                                           identity_checks=[])
    assert report["n_cases"] == 1 and report["baseline_invalid"] == 1
    assert report["layers"]["15"]["reconstruction_output_changed"] == 1
    assert report["preflight_passed_technical"] is False
    assert report["scientific_sae_trust_established"] is False
    assert report["causal_interpretation_allowed"] is False
    assert report["feature_selection_allowed"] is False
    assert report["automatic_reuse_allowed"] is False
    assert "improved_case_arms" not in report
    promoted = preflight.descriptive_summary([baseline], [changed], [], complete=True,
                                             identity_checks=[])
    assert promoted["preflight_passed_technical"] is False
    assert promoted["all_expected_case_layer_arms_present"] is False


def test_runtime_failure_preserves_partial_baselines_and_fails_technical(tmp_path, monkeypatch):
    """Exercise the real checkpoint/failure path with tiny fake CPU generation."""
    source_root = Path(builder.ROOT)
    target_cohort = tmp_path / preflight.COHORT_PATH
    target_cohort.parent.mkdir(parents=True)
    target_cohort.write_bytes((source_root / preflight.COHORT_PATH).read_bytes())
    files, _ = builder.build_inputs()
    for relative, raw in files.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    fake_model = SimpleNamespace(generation_config=SimpleNamespace(
        eos_token_id=7, pad_token_id=0))
    fake_tokenizer = SimpleNamespace(eos_token_id=7)
    monkeypatch.setattr(preflight, "load_pinned_model",
                        lambda unused: (fake_model, fake_tokenizer, {}))
    monkeypatch.setattr(preflight, "prepare_qwen_inputs", lambda *args, **kwargs: {
        "input_ids": torch.tensor([[1, 2]])})

    @contextmanager
    def fake_hook(model, layers, **kwargs):
        yield SimpleNamespace(
            vectors={layer: torch.zeros(4096, dtype=torch.bfloat16) for layer in layers},
            calls={layer: 1 for layer in layers})

    monkeypatch.setattr(preflight, "prefill_state_hook", fake_hook)
    count = 0

    def fake_generate(model, tokenizer, case, **kwargs):
        nonlocal count
        count += 1
        raw = "changed" if count == 69 else "1<|im_end|>"
        return {
            "case_id": case.case_id, "raw_text": raw, "prompt_token_ids": [1, 2],
            "generated_token_ids": [5, 7], "input_tokens": 2, "answer_label": "invalid",
            "valid_complete_answer": False, "hit_max_tokens": False,
        }

    monkeypatch.setattr(preflight, "generate_record", fake_generate)

    def fake_sae(layer):
        return QwenScopeSAE(
            repo_id="test/Base", layer=layer, top_k=2,
            W_enc=torch.zeros(3, 4096), W_dec=torch.zeros(4096, 3),
            b_enc=torch.zeros(3), b_dec=torch.ones(4096)), {}

    monkeypatch.setattr(preflight, "load_pinned_sae", fake_sae)
    with pytest.raises(RuntimeError, match="Identity_exact_copy_mismatch"):
        preflight.run(tmp_path / builder.CONFIG_PATH, tmp_path / "outputs")
    output = tmp_path / "outputs" / preflight.NAME
    summary = json.loads((output / "summary.json").read_bytes())
    progress = json.loads((output / "progress.json").read_bytes())
    assert summary["n_baselines"] == 66
    assert summary["n_responses"] == 3
    assert summary["n_metrics"] == 66
    assert summary["baseline_invalid"] == 66
    assert summary["status"] == "failed_technical_preflight"
    assert summary["failure_reason_code"] == "Identity_exact_copy_mismatch"
    assert summary["preflight_passed_technical"] is False
    assert progress["complete"] is False and progress["failed"] is True
    assert len(json.loads((output / "responses.json").read_bytes())) == 3
    assert (output / "states.pt").is_file()


def audit_fixture(tmp_path, monkeypatch):
    """A complete synthetic file matrix without downloading or executing a model."""
    from scripts import append_greedy_cat_norm_diagnostic_20261006 as verified

    files, _ = builder.build_inputs()
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    inventory = json.loads(files[builder.INVENTORY_PATH])
    run = tmp_path / "run"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    (run / "launcher_manifest.json").write_text(json.dumps({"payload": {
        "run_name": preflight.NAME, "job": "sae_domain_transfer_preflight",
        "source": "archive", "remote_output_root": "/content/mindscopex_artifacts"}}))
    source_job = Path(preflight.__file__).read_bytes()
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(builder.COHORT_PATH, (builder.ROOT / builder.COHORT_PATH).read_bytes())
        archive.writestr(builder.INVENTORY_PATH, files[builder.INVENTORY_PATH])
        archive.writestr("experiments/jobs/sae_domain_transfer_preflight.py", source_job)
    baseline = []
    for case in inventory["cases"]:
        baseline.append({
            "case_id": case["case_id"], "prompt": case["prompt"], "model_id": preflight.MODEL,
            "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
            "arm": "baseline", "seed": 42, "enable_thinking": False,
            "raw_text": case["correct_answer"] + "<|im_end|>", "answer_label": "correct",
            "output_tokens": 2, "generated_token_ids": [5, 248044],
            "prompt_token_ids": [1, 2], "eos_token_ids": [248044], "ended_with_eos": True,
            "valid_complete_answer": True, "hit_max_tokens": False, "use_cache": True,
            "evaluation_role": preflight.ROLE, "causal_interpretation_allowed": False,
            "feature_selection_allowed": False, "target_type": case["primary_type"],
            "semantic_group": case["semantic_group"], "elapsed_seconds": 0.1,
            "condition": case["condition"], "input_tokens": 2,
            "effective_generation_policy": preflight.fixed_generation_policy(),
        })
    base_states, rec_states, replacements = {}, {}, {}
    metrics, checks, rows = [], [], []
    sparse = {}
    for layer in preflight.LAYERS:
        base_states[layer], rec_states[layer], replacements[layer] = {}, {}, {}
        sparse[str(layer)] = {}
        for base in baseline:
            case_id = base["case_id"]
            x = torch.zeros(4096, dtype=torch.bfloat16)
            y = x.float()
            base_states[layer][case_id] = x
            rec_states[layer][case_id] = y
            replacements[layer][case_id] = x.clone()
            metrics.append({
                "case_id": case_id, "layer": layer,
                "semantic_group": base["semantic_group"], "target_type": base["target_type"],
                "condition": base["condition"],
                **preflight.reconstruction_metrics(x, y),
                **preflight.activation_metrics(torch.zeros(50)),
                "realized_bf16": preflight.reconstruction_metrics(x, x),
                "original_state_sha256": preflight.tensor_sha256(x),
                "requested_fp32_reconstruction_sha256": preflight.tensor_sha256(y),
                "realized_bf16_replacement_sha256": preflight.tensor_sha256(x),
                "decoder_bias_included": True, "sae_error_retained": False,
            })
            sparse[str(layer)][case_id] = {"indices": list(range(50)), "values": [0.] * 50}
        for arm in ("identity", "reconstruction_only"):
            for base in baseline:
                state = base_states[layer][base["case_id"]]
                row = {**base, "arm": arm, "layer": layer,
                       "prefill_patch_count": 1, "generation_reused_noop": False,
                       "edit_l2": 0., "replacement_state_sha256": preflight.tensor_sha256(state),
                       "actual_prefill_state_sha256": preflight.tensor_sha256(state)}
                rows.append(row)
                if arm == "identity":
                    checks.append({"case_id": base["case_id"], "layer": layer,
                                   **preflight.exact_identity(base, row, state, state, [1, 2])})
    summary = preflight.descriptive_summary(baseline, rows, metrics, complete=True,
                                            identity_checks=checks)
    values = {
        "config_snapshot.json": config, "summary.json": summary,
        "progress.json": {"complete": True, "completed": 594, "total": 594,
                          "failed": False, "elapsed_seconds": 59.4},
        "runtime.json": {"model_id": preflight.MODEL,
                         "model_revision": preflight.MODEL_REVISION,
                         "sae_repo_id": preflight.SAE_REPO,
                         "sae_revision": preflight.SAE_REVISION,
                         "layers_zero_based": list(preflight.LAYERS),
                         "head_dtype": "torch.bfloat16", "state_dtype": "torch.bfloat16",
                         "sae_dtype": "torch.float32", "use_cache": True,
                         "model_provenance": {"config_sha256": preflight.MODEL_CONFIG_SHA256,
                                              "attn_implementation_actual": "sdpa"},
                         "job_source_sha256": builder.sha256(source_job),
                         "causal_interpretation_allowed": False},
        "cohort.json": builder.frozen_cohort(builder.ROOT),
        "case_metadata.json": {base["case_id"]: {field: base[field] for field in (
            "semantic_group", "target_type", "condition", "evaluation_role")} for base in baseline},
        "baselines.json": baseline, "responses.json": rows,
        "reconstruction_metrics.json": metrics,
        "identity_audit.json": {"checks": checks, "n": 264, "mismatches": 0,
                                "all_cases_all_layers": True},
        "prompt_token_ids.json": {base["case_id"]: [1, 2] for base in baseline},
        "retained_topk_activations.json": sparse,
        "sae_provenance.json": [{
            "repo_id": preflight.SAE_REPO, "revision": preflight.SAE_REVISION,
            "config_sha256": preflight.SAE_CONFIG_SHA256, "layer": layer,
            "training_model_id": preflight.TRAINING_MODEL, "d_model": 4096,
            "d_sae": 65536, "top_k": 50, "hook_point": "resid_post", "dtype": "torch.float32",
            "file_size_bytes": preflight.SAE_FILE_BYTES,
            "file_sha256": preflight.SAE_FILE_SHA256[layer],
            "tensor_sha256": {name: "a" * 64 for name in ("W_enc", "W_dec", "b_enc", "b_dec")},
        } for layer in preflight.LAYERS],
        "artifact_manifest.json": {"files": [], "run_name": preflight.NAME,
                                   "job": "sae_domain_transfer_preflight", "job_returncode": 0,
                                   "remote_run_dir": "/content/mindscopex_artifacts/"
                                   + preflight.NAME},
    }
    for name, tensors in (("states.pt", base_states),
                          ("reconstruction_states_fp32.pt", rec_states),
                          ("replacement_states_bf16.pt", replacements)):
        torch.save(tensors, artifacts / name)
        raw = (artifacts / name).read_bytes()
        values["artifact_manifest.json"]["files"].append({
            "name": name, "size": len(raw), "sha256": builder.sha256(raw)})
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name in ("states.pt", "reconstruction_states_fp32.pt", "replacement_states_bf16.pt"):
            archive.write(artifacts / name, name)
    receipt = {"baseline_rows": 66, "intervention_rows": 528, "archive_sha256": "b" * 64}
    monkeypatch.setattr(
        verified, "verified_payloads", lambda *args, **kwargs: (values, {}, receipt))
    return run, values


def test_complete_audit_remains_descriptive_without_scientific_trust(tmp_path, monkeypatch):
    run, _ = audit_fixture(tmp_path, monkeypatch)
    proof = builder.audit_run(run)
    assert proof["total_generations"] == 594
    assert proof["technical_audit"] == "passed"
    assert proof["scientific_sae_trust_established"] is False
    assert proof["causal_interpretation_allowed"] is False
    assert proof["automatic_reuse_allowed"] is False
    assert proof["descriptive_summary"]["preflight_passed_technical"] is True
    assert not (run / "analysis.json").exists()


@pytest.mark.parametrize("mutation,error", [
    ("missing_arm", "matrix"), ("duplicate_arm", "matrix"),
    ("bad_role", "provenance"), ("wrong_seed", "provenance"),
    ("raw_prose_scored_correct", "numeric"), ("wrong_eos", "terminal"),
    ("bad_revision", "runtime"), ("wrong_SAE_checkpoint", "provenance"),
    ("bad_rec_metric", "recompute"), ("missing_identity", "identity"),
])
def test_audit_rejects_partial_or_changed_evidence(tmp_path, monkeypatch, mutation, error):
    run, values = audit_fixture(tmp_path, monkeypatch)
    row = values["responses.json"][0]
    if mutation == "missing_arm":
        values["responses.json"].pop()
    elif mutation == "duplicate_arm":
        values["responses.json"][-1] = copy.deepcopy(row)
    elif mutation == "bad_role":
        row["evaluation_role"] = "independent_final"
    elif mutation == "wrong_seed":
        row["seed"] = True
    elif mutation == "raw_prose_scored_correct":
        row["raw_text"] = "The answer is " + row["correct_answer"]
    elif mutation == "wrong_eos":
        row["ended_with_eos"] = False
    elif mutation == "bad_revision":
        values["runtime.json"]["model_revision"] = "main"
    elif mutation == "wrong_SAE_checkpoint":
        values["sae_provenance.json"][0]["file_sha256"] = "0" * 64
    elif mutation == "bad_rec_metric":
        values["reconstruction_metrics.json"][0]["relative_l2_error"] = 0.1
    elif mutation == "missing_identity":
        values["identity_audit.json"]["checks"].pop()
    with pytest.raises(ValueError, match=error):
        builder.audit_run(run)
    assert not (run / "analysis.json").exists()
