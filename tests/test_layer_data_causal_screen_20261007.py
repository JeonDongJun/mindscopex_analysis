import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import QwenTextResponse, classify_lure_answer
from scripts import prepare_layer_data_causal_screen_20261007 as builder


@pytest.fixture(scope="module")
def proposal():
    return builder.build_inputs()


def materialized_temp(tmp_path, proposal):
    files, jobs, _ = proposal
    for path in (*builder.SOURCE_CLOSURE, builder.DATASET_PATH, builder.MANIFEST_PATH):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    for path, content in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return jobs


def test_pure_proposal_contains_4_models_and_shared_100_inputs(proposal):
    files, jobs, info = proposal
    assert len(files) == 8 and len(jobs) == 4
    assert info["new_compute_calls"] == info["queue_writes"] == 0
    assert info["all_planned_conditions"] == 3190
    assert {j["model_key"] for j in jobs} == set(builder.dataset.MODELS)
    questions = []
    for j in jobs:
        config = tomllib.loads(files[j["config"]].decode())
        asset = json.loads(files[config["provenance"]["cohort_path"]])
        questions.append([c["question"] for c in asset["dataset"]["cases"]])
        assert j["max_attempts"] == 1
        assert j["collection_timeout_seconds"] == 600
        assert j["max_collection_attempts"] == 3
        assert j["analysis"][0]["argv"][1:3] == [builder.SCRIPT_PATH, "--analyze-run"]
        assert j["expected_unique_inputs"] == j["expected_baselines"] == 100
        assert config["generation"]["thinking_modes"] == [False]
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["do_sample"] is False
        assert config["causal"]["SAE_loaded"] is False
        layers = config["probe"]["capture_residual_layers"]
        assert layers == (list(range(64)) if j["model_key"] == "27B" else [])
        assert j["expected_condition_slots"] == (2890 if j["model_key"] == "27B" else 100)
    assert all(q == questions[0] for q in questions)


def test_load_inputs_requires_no_historical_results_on_remote(tmp_path, proposal):
    jobs = materialized_temp(tmp_path, proposal)
    assert not (tmp_path / "results").exists()
    for j in jobs:
        config = tomllib.loads((tmp_path / j["config"]).read_text())
        asset, cases, manifest = builder.load_inputs(config, root=tmp_path)
        assert len(cases) == 100
        assert all(c["prompt"] == c["question"] + builder.native.SUFFIX for c in cases)
        assert manifest["id"] == asset["model_id"] == config["model"]["id"]
        assert (
            len(builder.science.planned_attempts(cases, manifest["id"]))
            == asset["expected_condition_slots"]
        )


@pytest.mark.parametrize(
    "field,value",
    (
        ("non_thinking_max_new_tokens", 128),
        ("do_sample", True),
        ("seeds", [43]),
        ("thinking_modes", [True]),
    ),
)
def test_edited_generation_recipe_fails_closed(tmp_path, proposal, field, value):
    jobs = materialized_temp(tmp_path, proposal)
    config = tomllib.loads((tmp_path / jobs[0]["config"]).read_text())
    config["generation"][field] = value
    with pytest.raises(ValueError, match="config"):
        builder.load_inputs(config, root=tmp_path)


def test_dependency_closure_change_fails_closed(tmp_path, proposal):
    jobs = materialized_temp(tmp_path, proposal)
    config = tomllib.loads((tmp_path / jobs[0]["config"]).read_text())
    (tmp_path / builder.JOB_PATH).write_bytes(b"tampered dispatch")
    with pytest.raises(ValueError, match="dependency"):
        builder.load_inputs(config, root=tmp_path)


def test_shared_dataset_bytes_change_fails_closed(tmp_path, proposal):
    jobs = materialized_temp(tmp_path, proposal)
    config = tomllib.loads((tmp_path / jobs[0]["config"]).read_text())
    (tmp_path / builder.DATASET_PATH).write_bytes(b"{}")
    with pytest.raises(ValueError, match="dataset"):
        builder.load_inputs(config, root=tmp_path)


def test_random_directions_deterministic_dimensions_and_old_5120_bytes():
    a, b = builder.random_directions(5120), builder.science.support.base.frozen_random_directions()
    assert set(a) == set(b) == set(builder.science.support.frozen.SEEDS)
    for seed in a:
        assert torch.equal(a[seed], b[seed])
        assert a[seed].dtype == torch.float32 and a[seed].shape == (5120,)
        assert abs(builder.science.support.base.physical_norm(a[seed]) - 1.0) < 1e-6
    assert all(v.shape == (2048,) for v in builder.random_directions(2048).values())
    with pytest.raises(ValueError):
        builder.random_directions(True)


def test_alias_requires_actual_same_case_same_layer_physical_parent():
    state = {k: torch.ones(4, dtype=torch.bfloat16) for k in ("h0", "actual", "head_input")}
    parent = {
        "case_id": "a",
        "condition_key": "old",
        "layer_zero_based": 7,
        "generation_calls": 1,
        "raw_text": "5",
        "generated_token_ids": [5],
        "prompt_token_ids": [1],
        "first_head_logits": {"x": 1},
        "decoded_generated_text": "5",
        "first_head_input_sha256": "a" * 64,
    }
    alias = {**parent, "generation_calls": 0, "condition_key": "new"}
    positions = {"old": 0, "new": 1}
    builder.check_alias(alias, state, parent, state, positions)
    for mutation in ("case", "layer", "output", "head", "parent_not_actual", "future"):
        a, p, s = copy.deepcopy(alias), copy.deepcopy(parent), copy.deepcopy(state)
        pos = copy.deepcopy(positions)
        if mutation == "case":
            a["case_id"] = "b"
        elif mutation == "layer":
            a["layer_zero_based"] = 15
        elif mutation == "output":
            a["raw_text"] = "10"
        elif mutation == "head":
            s["head_input"][0] = 2
        elif mutation == "parent_not_actual":
            p["generation_calls"] = 0
        else:
            pos = {"old": 2, "new": 1}
        with pytest.raises(ValueError):
            builder.check_alias(a, s, p, state, pos)


def test_reverse_clean_and_readout_controls_do_not_count_as_forward_harm():
    base = {
        "case_id": "a",
        "condition": "trap",
        "primary_type": "premise",
        "split": "DISC",
        "arm": "baseline",
        "answer": "10",
        "answer_label": "correct",
        "valid_complete_answer": True,
        "hit_max_tokens": False,
        "generation_calls": 1,
    }
    rows = [base]
    for condition, layer in (("trap", 7), ("clean", 7), ("trap", 63), ("clean", 63)):
        rows.append(
            {
                **base,
                "arm": "paired_state",
                "condition": condition,
                "layer_zero_based": layer,
                "answer": "5",
                "answer_label": "lure",
            }
        )
    views = builder.normalized_rows(rows, {"a": base})
    assert [r["diagnostic_scope"] for r in views] == [
        "baseline_behavior",
        "forward_steering",
        "reverse_clean_donor_sensitivity",
        "direct_readout_control",
        "reverse_clean_donor_sensitivity",
    ]
    assert sum(r["forward_steering_damage"] for r in views) == 1
    assert sum(r["reverse_clean_damage"] for r in views) == 2
    counts = builder.effect_counts(views)
    assert sum(r["forward_steering_damage"] for r in counts) == 1
    assert sum(r["damaged"] for r in counts) == 4


def test_invalid_baseline_is_not_a_numeric_wrong_to_right_rescue():
    baseline = {
        "case_id": "a",
        "condition": "trap",
        "primary_type": "premise",
        "split": "DISC",
        "arm": "baseline",
        "answer": "",
        "answer_label": "invalid",
        "valid_complete_answer": False,
        "hit_max_tokens": True,
        "generation_calls": 1,
    }
    after = {
        **baseline,
        "arm": "paired_state",
        "layer_zero_based": 7,
        "answer": "10",
        "answer_label": "correct",
        "valid_complete_answer": True,
        "hit_max_tokens": False,
    }
    views = builder.normalized_rows([baseline, after], {"a": baseline})
    assert views[1]["corrected"] is False
    counts = builder.effect_counts(views)
    assert counts[0]["baseline_wrong"] == counts[0]["corrected"] == 0
    assert counts[0]["baseline_invalid"] == 1


def native_runtime():
    initial = {
        "non_head_weights_sha256": "a" * 64,
        "non_head_parameter_elements": 100,
        "head_weight_sha256": "b" * 64,
        "head_weight_as_bf16_sha256": "b" * 64,
        "head_bias_sha256": None,
        "head_bias_as_bf16_sha256": None,
        "head_dtype": "torch.bfloat16",
        "head_shape": [100, 4],
    }
    return {
        "loaded_initial_weight_snapshot": initial,
        "final_weight_snapshot": copy.deepcopy(initial),
        "initial_hook_inventory": {"": [[], []]},
        "final_hook_inventory": {"": [[], []]},
        "restoration": {
            "snapshot": copy.deepcopy(initial),
            "attempted": False,
            "weight_modification_performed": False,
            "passed": True,
        },
        "model_proof": {"proof": "actual"},
        "SAE_loaded": False,
        "head_precision_cross_performed": False,
        "head_dtype_modified": False,
        "elapsed_seconds": 2.5,
    }


def test_actual_unmodified_named_weights_and_hook_continuity():
    runtime = native_runtime()
    assert builder.check_native_continuity(runtime, {"proof": "actual"}) == 2.5
    for mutation in (
        "missing_hooks",
        "head_cast",
        "weight_change",
        "restored_after_write",
        "invalid_time",
    ):
        bad = copy.deepcopy(runtime)
        if mutation == "missing_hooks":
            bad.pop("initial_hook_inventory")
            bad.pop("final_hook_inventory")
        elif mutation == "head_cast":
            bad["head_dtype_modified"] = True
        elif mutation == "weight_change":
            bad["final_weight_snapshot"]["head_weight_sha256"] = "c" * 64
        elif mutation == "restored_after_write":
            bad["restoration"]["attempted"] = True
        else:
            bad["elapsed_seconds"] = float("nan")
        with pytest.raises(ValueError):
            builder.check_native_continuity(bad, {"proof": "actual"})


def test_nonfinite_wrong_dtype_or_wrong_size_physical_states_fail_closed():
    builder.checked_state(torch.ones(4, dtype=torch.bfloat16), 4)
    for value in (
        torch.ones(4),
        torch.ones(5, dtype=torch.bfloat16),
        torch.full((4,), float("nan"), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError):
            builder.checked_state(value, 4)


def test_full_auditor_refuses_missing_transport_receipt(tmp_path):
    with pytest.raises(FileNotFoundError):
        builder.audit_run(tmp_path)


def full_2b_test_fixture(tmp_path, proposal, *, mutation=None):
    """Synthetic transport fixture ONLY: not a model run or scientific evidence.

    Exercise genuine shared-source loading, native scoring, FULL byte/CRC checks
    and the entire CPU auditor without downloading/claiming any model weights.
    """
    jobs = materialized_temp(tmp_path, proposal)
    entry = next(j for j in jobs if j["model_key"] == "2B")
    config_path = tmp_path / entry["config"]
    config = tomllib.loads(config_path.read_text())
    asset, cases, manifest = builder.load_inputs(config, root=tmp_path)
    run = tmp_path / "test_only_FULL_run"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(config_path.read_bytes())
    rows, states = [], {}
    for case in cases:
        state = torch.ones(manifest["hidden_size"], dtype=torch.bfloat16)
        lure_case = LureCase(
            case["case_id"],
            case["primary_type"],
            case["prompt"],
            case["correct_answer"],
            case["lure_answer"],
        )
        response = QwenTextResponse(
            model_id=manifest["id"],
            case_id=case["case_id"],
            family=case["primary_type"],
            enable_thinking=False,
            prompt=case["prompt"],
            correct_answer=case["correct_answer"],
            lure_answer=case["lure_answer"],
            raw_text="5<|im_end|>",
            thinking="",
            answer="5",
            answer_label=classify_lure_answer("5", lure_case),
            input_tokens=2,
            output_tokens=2,
            elapsed_seconds=0.1,
            seed=42,
            hit_max_tokens=False,
            reasoning_tokens=0,
        )
        score = json.loads(json.dumps(numeric_behavior_row(response)))
        observed = score["valid_complete_answer"] and score["answer_label"] == "lure"
        rows.append(
            {
                **case,
                **score,
                "arm": "baseline",
                "condition_key": case["case_id"] + ":baseline",
                "evaluation_role": builder.science.ROLE,
                "target_type": case["primary_type"],
                "prompt_token_ids": [11, 12],
                "generated_token_ids": [5, 1],
                "eos_token_ids": [1],
                "ended_with_eos": True,
                "decoded_generated_text": "5<|im_end|>",
                "chat_template_messages": [
                    {"role": "system", "content": builder.native.SYSTEM},
                    {"role": "user", "content": case["prompt"]},
                ],
                "multimodal_text_content": False,
                "thinking_open_tag_synthesized_from_prompt": False,
                "legacy_textual_thinking_fallback_used": False,
                "effective_generation_policy": builder.native.native.policy(False),
                "behavior_label": "hypothesized_foil" if observed else score["answer_label"],
                "hypothesized_foil_observed_this_run": observed,
                "first_head_input_sha256": builder.tensor_digest(state),
                "first_head_input_capture_count": 1,
                "first_head_logits": {
                    "capture_count": 1,
                    "head_logits_dtype": "torch.bfloat16",
                    "correct_first_logit": 0.0,
                    "lure_first_logit": 1.0,
                    "lure_minus_correct_first_logit": 1.0,
                    "global_max_logit": 1.0,
                },
                "captured_residual_layers": [],
                "residual_sha256": {},
                "generation_calls": 1,
                "generation_reused_noop": False,
                "max_retries": 0,
                "use_cache": True,
            }
        )
        states[case["case_id"]] = {"head_input": state, "residuals": {}}
    if mutation == "bad_head_SHA":
        rows[0]["first_head_input_sha256"] = "0" * 64
    elif mutation == "scoring_tamper":
        rows[0]["answer_label"] = "correct"
    elif mutation == "multiple_generation":
        rows[0]["generation_calls"] = 2
    attempts = builder.science.planned_attempts(cases, manifest["id"])
    for a in attempts:
        a["status"] = "completed"
    summary = builder.science.evaluate(
        rows, attempts, complete=True, identity=True, restoration=True
    )
    proof = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "model_eval": True,
        "parameters_frozen": True,
        "SAE_loaded": False,
    }
    runtime = native_runtime()
    for key in ("loaded_initial_weight_snapshot", "final_weight_snapshot"):
        runtime[key]["head_shape"] = [100, manifest["hidden_size"]]
    runtime["restoration"]["snapshot"]["head_shape"] = [100, manifest["hidden_size"]]
    runtime["model_proof"] = proof
    marker = (
        f"DONE layer data screen: {summary['n_actual_generations']}/100 actual; "
        "0 aliases; 0 unavailable\n"
    )
    json_values = {
        "startup_validation.json": builder.native.startup.validate_startup_directory(artifacts),
        "config_snapshot.json": config,
        "cohort.json": asset,
        "case_metadata.json": cases,
        "model_manifest.json": manifest,
        "model_proof.json": proof,
        "runtime.json": runtime,
        "baselines.json": rows,
        "responses.json": [],
        "response_ledger.json": rows,
        "attempt_ledger.json": attempts,
        "control_receipts.json": {},
        "progress.json": {
            "stage": "complete",
            "total": 100,
            "completed": 100,
            "elapsed_seconds": 2.5,
        },
        "summary.json": summary,
    }
    members = {name: builder.encoded(value) for name, value in json_values.items()}
    members["job.log"] = marker.encode()
    members["config.toml"] = (run / "config.toml").read_bytes()
    for name, value in (("prefill_states.pt", states), ("edited_states.pt", {})):
        buf = io.BytesIO()
        torch.save(value, buf)
        members[name] = buf.getvalue()
    artifact_manifest = {
        "run_name": asset["run_name"],
        "job": builder.science.JOB,
        "remote_run_dir": "/content/mindscopex_artifacts/" + asset["run_name"],
        "job_returncode": 0,
        "files": [
            {"name": name, "size": len(raw), "sha256": builder.dataset.digest(raw)}
            for name, raw in members.items()
        ],
    }
    members["artifact_manifest.json"] = builder.encoded(artifact_manifest)
    for name, raw in members.items():
        (artifacts / name).write_bytes(raw)
    with zipfile.ZipFile(run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "archive_sha256": builder.dataset.digest(archive_raw),
        "archive_bytes": len(archive_raw),
        "baseline_rows": 99 if mutation == "receipt_count" else 100,
        "intervention_rows": 0,
        "json_files": {
            name: {"sha256": builder.dataset.digest(members[name]), "size": len(members[name])}
            for name in builder.REQUIRED
        },
    }
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(
        builder.encoded(
            {
                "status": "collected",
                "compute_status": "validated_complete",
            }
        )
    )
    (run / "exec_status.json").write_bytes(
        builder.encoded(
            {
                "returncode": 0,
                "done_marker_seen": True,
                "failure_codes": [],
                "archive_sha256": receipt["archive_sha256"],
            }
        )
    )
    paths = [
        config["provenance"]["cohort_path"],
        entry["config"],
        builder.DATASET_PATH,
        builder.MANIFEST_PATH,
        *builder.SOURCE_CLOSURE,
    ]
    with zipfile.ZipFile(run / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.writestr(path, (tmp_path / path).read_bytes())
    return run


def test_whole_full_2b_transport_and_scientific_audit_positive(tmp_path, proposal):
    run = full_2b_test_fixture(tmp_path, proposal)
    proof = builder.audit_run(run, root=tmp_path)
    assert proof["status"] == builder.STATUS
    assert len(proof["rows"]) == 100
    assert proof["summary"]["n_actual_generations"] == 100
    assert proof["attempt_counts"] == {"completed": 100}
    assert proof["layer_effect_counts"] == []
    assert proof["SAE_loaded"] is False


@pytest.mark.parametrize(
    "mutation", ("bad_head_SHA", "scoring_tamper", "multiple_generation", "receipt_count")
)
def test_full_resealed_fixture_scientific_tampering_rejected(tmp_path, proposal, mutation):
    run = full_2b_test_fixture(tmp_path, proposal, mutation=mutation)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=tmp_path)


def test_actual_prepare_cli_materializes_once_via_correct_save_fixed_interface(
    tmp_path, monkeypatch, capsys
):
    path = "experiments/assets/test_only_cli_asset.json"
    raw = b'{"test_only": true}\n'
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(
        builder, "build_inputs", lambda: ({path: raw}, [], {"test_only_not_a_model_run": True})
    )
    assert builder.main(["--prepare"]) == 0
    assert (tmp_path / path).read_bytes() == raw
    assert builder.main(["--prepare"]) == 0
    assert "test_only_not_a_model_run" in capsys.readouterr().out
