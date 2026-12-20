"""Independent CPU-only frozen proposal and FULL-ledger prompt/budget audits."""

from __future__ import annotations

import ast
import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs import greedy_prompt_budget_cross as diagnostic
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.generation import QwenTextResponse, split_qwen_thinking
from scripts import append_greedy_prompt_budget_cross_20261006 as builder
from scripts import cpu_audit_bridge

REAL_ROOT = builder.ROOT
REAL_SOURCE_EVIDENCE = builder.source_evidence


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def copy_original_inputs(root):
    for name in (builder.COHORT_PATH, builder.PUBLIC_PATH):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REAL_ROOT / name).read_bytes())


def proposal_evidence(root):
    cohort = json.loads((root / builder.COHORT_PATH).read_bytes())
    pairs = {pair["pair_id"]: pair for pair in cohort["pairs"]}
    public = json.loads((root / builder.PUBLIC_PATH).read_bytes())
    question = next(row["question"] for row in public["cases"]
                    if row["case_id"] == "hagendorff_crt_difference_003")
    anchors = {}
    for pair_id, directory in builder.COMMON_SOURCES.items():
        for mode in ("trap", "clean"):
            case = pairs[pair_id][mode]
            anchors[case["case_id"]] = {
                "raw_text": case["correct_answer"], "answer": case["correct_answer"],
                "label": "correct", "prompt": case["prompt"], "output_budget": 64,
                "run_name": directory.split("_", 1)[1],
            }
    anchors["public_price_003"] = {
        "raw_text": "0.5", "answer": "0.5", "label": "correct",
        "prompt": question + builder.ANSWER_MARKER, "output_budget": 4096,
        "run_name": builder.PUBLIC_SOURCE.split("_", 1)[1],
    }
    return {
        "proofs": [{
            "run_name": directory.split("_", 1)[1],
            "run_directory": "results/runs/" + directory, "archive_sha256": "a" * 64,
            "file_sha256": {}, "source_zip_sha256": "b" * 64,
            "submitted_config_sha256": "c" * 64, "state_fingerprint": "d" * 64,
            "model_revision": None, "model_revision_identity_proven": False,
        } for directory in (*builder.COMMON_SOURCES.values(), builder.PUBLIC_SOURCE)],
        "anchors": anchors, "public_price_question": question,
        "source_model_revision_unknown": True,
    }


@pytest.fixture
def proposal_root(tmp_path, monkeypatch):
    copy_original_inputs(tmp_path)
    evidence = proposal_evidence(tmp_path)
    monkeypatch.setattr(
        builder, "source_evidence", lambda _root, _state=None: copy.deepcopy(evidence))
    return tmp_path


def make_queue(root):
    config = root / "experiments/configs/existing.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[run]\nname="existing"\n', encoding="utf8")
    queue = root / "queue.json"
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "fixture-prompt",
        "sessions": ["fixture-prompt-a"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml"}],
    }
    for directory in (*builder.COMMON_SOURCES.values(), builder.PUBLIC_SOURCE):
        identifier = directory.split("_", 1)[1]
        relative = "experiments/configs/" + identifier + ".toml"
        (root / relative).write_text('[run]\nname="' + identifier + '"\n', encoding="utf8")
        plan["jobs"].append({"id": identifier, "config": relative})
    queue.write_bytes(builder.encoded(plan))
    return queue, plan


def make_row(condition):
    raw = condition["correct_answer"] + "<|im_end|>"
    think, answer = split_qwen_thinking(raw)
    response = QwenTextResponse(
        model_id=builder.MODEL, case_id=condition["case_id"], family=condition["primary_type"],
        enable_thinking=False, prompt=condition["prompt"],
        correct_answer=condition["correct_answer"],
        lure_answer=condition["lure_answer"], raw_text=raw, thinking=think, answer=answer,
        answer_label="correct", input_tokens=3, output_tokens=2, elapsed_seconds=0.01,
        seed=42, hit_max_tokens=False, reasoning_tokens=0,
    )
    head = torch.tensor([-1.0, 1.0, 0.0, -0.5], dtype=torch.bfloat16)
    scores = head.float()
    row = {
        **numeric_behavior_row(response), **condition, "target_type": condition["primary_type"],
        "prompt_token_ids": [10, 11, 12], "generated_token_ids": [1, 2],
        "eos_token_ids": [2], "tokenizer_eos_token_ids": [2], "ended_with_eos": True,
        "use_cache": True, "effective_generation_policy": diagnostic.generation_policy(
            condition["max_new_tokens"]),
        "raw_head_argmax_token_id": 1, "processed_scores_argmax_token_id": 1,
        "actual_first_generated_token_id": 1, "raw_argmax_matches_actual_first": True,
        "processed_argmax_matches_actual_first": True,
        "raw_head_logits_sha256": diagnostic.tensor_sha256(head),
        "processed_generation_scores_sha256": diagnostic.tensor_sha256(scores),
        "head_calls": 2, "score_processor_calls": 2,
        "prefill_calls": {str(layer): 1 for layer in builder.LAYERS},
        "generation_reused_noop": False,
        "post_custom_processor_tail_guard": {
            "renormalize_logits": False, "watermarking_enabled": False},
    }
    capture = {"states": {layer: torch.zeros(4096, dtype=torch.bfloat16)
                          for layer in builder.LAYERS},
               "raw_head_logits": head, "processed_generation_scores": scores}
    return row, capture


def repack(run, values, *, manifest_updates=None):
    artifacts = run / "artifacts"
    raw = {p.name: p.read_bytes() for p in artifacts.iterdir() if p.is_file()
           and not p.name.endswith(".json")}
    raw.update({name: builder.encoded(value) for name, value in values.items()
                if name != "artifact_manifest.json"})
    manifest = {
        "run_name": builder.NAME, "job": "greedy_prompt_budget_cross", "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + builder.NAME,
        "files": [{"name": name, "size": len(content), "sha256": builder.sha256(content)}
                  for name, content in raw.items()],
    }
    if manifest_updates:
        manifest.update(manifest_updates)
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    values["artifact_manifest.json"] = manifest
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in raw.items():
            archive.writestr(name, content)
            (artifacts / name).write_bytes(content)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full", "archive_sha256": builder.sha256(archive_raw),
        "archive_bytes": len(archive_raw), "baseline_rows": len(values["baselines.json"]),
        "intervention_rows": len(values["responses.json"]),
        "remote_file_manifest_available": True, "not_collected_from_full_manifest": [],
        "json_files": {name: {"size": len(content), "sha256": builder.sha256(content)}
                       for name, content in raw.items() if name.endswith(".json")},
    }
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(builder.encoded({
        "status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.encoded({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"]}))


@pytest.fixture
def complete_run(proposal_root):
    root = proposal_root
    files, _ = builder.build_inputs(root)
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    inventory = json.loads(files[builder.INVENTORY_PATH])
    run = root / "results/runs/target"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    (artifacts / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    job_bytes = (REAL_ROOT / "experiments/jobs/greedy_prompt_budget_cross.py").read_bytes()
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name in (builder.COHORT_PATH, builder.PUBLIC_PATH):
            archive.writestr(name, (root / name).read_bytes())
        archive.writestr(builder.INVENTORY_PATH, files[builder.INVENTORY_PATH])
        archive.writestr("experiments/jobs/greedy_prompt_budget_cross.py", job_bytes)
        archive.writestr(builder.CONFIG_PATH, files[builder.CONFIG_PATH])
    (run / "launcher_manifest.json").write_bytes(builder.encoded({"payload": {
        "run_name": builder.NAME, "job": "greedy_prompt_budget_cross", "source": "archive",
        "remote_output_root": "/content/mindscopex_artifacts"}}))
    rows, captures = [], {}
    for condition in inventory["conditions"]:
        row, capture = make_row(condition)
        rows.append(row)
        captures[row["case_id"]] = capture
    torch.save(captures, artifacts / "actual_prefill_captures.pt")
    comparisons = diagnostic.compare_budgets(rows, captures)
    values = {
        "config_snapshot.json": config, "inventory.json": inventory, "baselines.json": rows,
        "responses.json": [], "budget_comparisons.json": comparisons,
        "summary.json": diagnostic.descriptive_summary(rows, comparisons, complete=True),
        "progress.json": {"complete": True, "failed": False, "stage": "complete",
                          "completed": 48, "total": 48, "n_baselines": 48, "n_responses": 0,
                          "elapsed_seconds": 0.48},
        "runtime.json": {
            "model_id": builder.MODEL, "model_revision": builder.MODEL_REVISION,
            "model_config_sha256": builder.MODEL_CONFIG_SHA256,
            "model_provenance": {
                "repo_id": builder.MODEL, "revision": builder.MODEL_REVISION,
                "config_sha256": builder.MODEL_CONFIG_SHA256, "model_class": "FixtureModel",
                "head_dtype": "torch.bfloat16", "model_training": False,
                "forced_fp32_output_head": False, "attn_implementation_requested": "sdpa",
                "attn_implementation_actual": "sdpa",
            },
            "layers_zero_based": list(builder.LAYERS), "head_dtype": "torch.bfloat16",
            "state_dtype": "torch.bfloat16", "use_cache": True,
            "generation_seeds": [42], "budgets": [64, 4096], "enable_thinking": False,
            "block_path_template": builder.BLOCK_PATH,
            "job_source_sha256": builder.sha256(job_bytes),
            "actual_prefill_inside_generate": True, "additional_standalone_forward": False,
            "raw_head_logits_before_builtin_processors": True,
            "processed_scores_after_builtin_processors_before_greedy_selection": True,
            "actual_first_token_from_generated_ids": True, "source_revision_known": False,
            "causal_interpretation_allowed": False, "feature_selection_allowed": False,
            "optimal_prompt_claim": False,
            "post_custom_processor_tail_guard": {
                "renormalize_logits": False, "watermarking_enabled": False},
        },
    }
    (artifacts / "job.log").write_text("DONE prompt-budget cross: 48 generated responses\n")
    repack(run, values)
    return run, values, captures, root


def audit(context):
    run, _values, _captures, root = context
    return builder.audit_run(run, root=root)


def test_pure_fixed48_conditions_pins_and_source_splits(proposal_root):
    before = snapshot(proposal_root)
    files, jobs = builder.build_inputs(proposal_root)
    assert (files, jobs) == builder.build_inputs(proposal_root)
    assert snapshot(proposal_root) == before
    assert len(files) == 2 and len(jobs) == 1
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    inventory = json.loads(files[builder.INVENTORY_PATH])
    assert len(inventory["base_cases"]) == inventory["n_base_cases"] == 6
    assert len(inventory["variants"]) == inventory["n_prompt_variants"] == 24
    assert len(inventory["conditions"]) == inventory["n_conditions"] == 48
    assert len(set(inventory["case_ids"])) == 48
    assert inventory["n_trap_clean_semantic_families"] == 2
    assert inventory["n_arithmetic_controls"] == 2
    assert config["model"]["revision"] == builder.MODEL_REVISION
    assert config["provenance"]["model_config_sha256"] == builder.MODEL_CONFIG_SHA256
    assert config["generation"]["seeds"] == [42]
    assert config["generation"]["enable_thinking"] is False
    assert config["generation"]["do_sample"] is False
    assert config["generation"]["budgets"] == [64, 4096]
    assert config["generation"]["system_prompt"] == builder.SYSTEM
    assert "sae" not in config
    assert config["provenance"]["case_selection_sha256"] == builder.sha256(
        files[builder.INVENTORY_PATH])
    assert config["probe"]["capture_layers"] == [15, 23, 27, 31]
    for proof in inventory["source_evidence"]["proofs"]:
        assert proof["model_revision"] is None
        assert proof["model_revision_identity_proven"] is False
    bases = {base["base_case_id"]: base for base in inventory["base_cases"]}
    for base in bases.values():
        assert base["evaluation_role"] == builder.ROLE and base["known_development"] is True
        if base["base_case_id"].startswith(builder.PRICE_PAIR):
            assert base["source_split"] == "heldout"
        elif base["base_case_id"].startswith(builder.RACE_PAIR):
            assert base["source_split"] == "discovery"
        else:
            assert base["source_split"] == "control"
    for condition in inventory["conditions"]:
        base = bases[condition["base_case_id"]]
        expected = base["body"] + (builder.SUFFIX if condition["numeric_instruction"] else "")
        expected += builder.ANSWER_MARKER if condition["answer_marker"] else ""
        assert condition["prompt"] == expected
        assert all(condition[key] == base[key] for key in (
            "correct_answer", "lure_answer", "semantic_group", "primary_type",
            "condition", "source_split"))
        assert condition["feature_selection_allowed"] is False
        assert condition["causal_interpretation_allowed"] is False
        assert condition["max_new_tokens"] in (64, 4096)
    assert jobs[0]["expected_total_generated_responses"] == 48
    assert jobs[0]["expected_baseline_responses"] == 48
    assert jobs[0]["expected_intervention_responses"] == 0
    assert jobs[0]["depends_on"] == config["provenance"]["source_run_names"]


def test_whole_verified_target_audit_is_read_only_and_not_scientific_promotion(complete_run):
    before = snapshot(complete_run[3])
    result = audit(complete_run)
    assert result["technical_audit"] == "passed"
    assert result["full_conditions"] == 48 and result["base_cases"] == 6
    assert result["budget_comparisons"] == 24 and result["prefill_equivalence_passed"] is True
    assert result["causal_interpretation_allowed"] is False
    assert result["feature_selection_allowed"] is False and result["optimal_prompt_claim"] is False
    assert snapshot(complete_run[3]) == before


def test_prepare_default_writes_zero_and_append_apply_is_idempotent(proposal_root):
    queue, plan = make_queue(proposal_root)
    before = snapshot(proposal_root)
    result = builder.prepare(queue, root=proposal_root)
    assert result["applied"] is False and snapshot(proposal_root) == before
    applied = builder.prepare(queue, root=proposal_root, apply=True)
    updated = json.loads(queue.read_bytes())
    assert applied["applied"] is True and updated["jobs"][:len(plan["jobs"])] == plan["jobs"]
    assert len(updated["jobs"]) == len(plan["jobs"]) + 1
    builder.prepare(queue, root=proposal_root, apply=True)
    assert json.loads(queue.read_bytes()) == updated


@pytest.mark.parametrize("name", ["config", "inventory"])
def test_frozen_files_cannot_be_overwritten(proposal_root, name):
    files, _ = builder.build_inputs(proposal_root)
    relative = builder.CONFIG_PATH if name == "config" else builder.INVENTORY_PATH
    path = proposal_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(files[relative] + b"changed")
    before = snapshot(proposal_root)
    with pytest.raises(ValueError):
        builder.build_inputs(proposal_root)
    assert snapshot(proposal_root) == before


def test_existing_job_definition_cannot_be_replaced(proposal_root):
    queue, plan = make_queue(proposal_root)
    _files, jobs = builder.build_inputs(proposal_root)
    altered = copy.deepcopy(jobs[0])
    altered["timeout_seconds"] = 2
    plan["jobs"].append(altered)
    queue.write_bytes(builder.encoded(plan))
    before = snapshot(proposal_root)
    with pytest.raises(ValueError):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert snapshot(proposal_root) == before


def test_queue_cas_refuses_concurrent_changes(proposal_root, monkeypatch):
    queue, _ = make_queue(proposal_root)
    old_validate = builder.validate_plan
    changed = None

    def concurrent_change(plan, root):
        nonlocal changed
        old_validate(plan, root)
        value = json.loads(queue.read_bytes())
        value["independent_external_change"] = True
        changed = builder.encoded(value)
        queue.write_bytes(changed)

    monkeypatch.setattr(builder, "validate_plan", concurrent_change)
    with pytest.raises(ValueError, match="Queue_changed_during_proposal"):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert queue.read_bytes() == changed


def test_completed_source_change_during_apply_is_refused(proposal_root, monkeypatch):
    queue, _ = make_queue(proposal_root)
    existing = builder.source_evidence
    calls = 0

    def changed_source(root, state_path):
        nonlocal calls
        calls += 1
        value = existing(root, state_path)
        if calls == 2:
            value["proofs"][0]["archive_sha256"] = "0" * 64
        return value

    monkeypatch.setattr(builder, "source_evidence", changed_source)
    before = snapshot(proposal_root)
    with pytest.raises(ValueError, match="Completed_source_changed_during_proposal"):
        builder.prepare(queue, root=proposal_root, apply=True)
    assert snapshot(proposal_root) == before


@pytest.mark.parametrize("mutation", [
    "missing_row", "duplicate_row", "foreign_case", "numeric_factor_int", "marker_factor_int",
    "budget_float", "wrong_role", "price_split", "wrong_source_prompt", "seed_bool",
    "token_bool", "prompt_token_float", "output_tokens_float", "input_tokens_float",
    "reasoning_tokens_float", "elapsed_negative", "elapsed_nan", "eos_duplicate",
    "ended_flag_int", "hit_max_flag_int", "actual_first_bool", "raw_argmax_float",
    "score_argmax_float", "score_processor_count_float", "prefill_count_bool",
    "noop_reuse", "wrong_raw_numeric_label", "comparison_forged", "summary_float_count",
    "progress_float", "progress_missing", "runtime_revision", "runtime_layers_float",
    "runtime_budgets_float", "runtime_thinking", "runtime_seed_float", "runtime_config_sha",
    "runtime_proof_config_sha", "runtime_proof_revision", "runtime_training",
    "runtime_forced_fp32", "runtime_raw_path_flag", "runtime_capture_source_flag",
    "tensor_layer_float", "tensor_state_fp32", "tensor_state_nonfinite", "tensor_head_fp32",
    "tensor_head_nonfinite", "tensor_score_nan", "tensor_score_positive_inf", "tensor_all_neginf",
    "tensor_missing_condition", "tensor_wrong_hash",
])
def test_target_semantic_and_typed_mutations_never_pass(complete_run, mutation):
    run, values, captures, _root = complete_run
    row = values["baselines.json"][0]
    capture = captures[row["case_id"]]
    if mutation == "missing_row":
        values["baselines.json"].pop()
    elif mutation == "duplicate_row":
        values["baselines.json"][-1] = copy.deepcopy(row)
    elif mutation == "foreign_case":
        row["case_id"] = "unknown_condition"
    elif mutation == "numeric_factor_int":
        row["numeric_instruction"] = 0
    elif mutation == "marker_factor_int":
        row["answer_marker"] = 0
    elif mutation == "budget_float":
        row["max_new_tokens"] = float(row["max_new_tokens"])
    elif mutation == "wrong_role":
        row["evaluation_role"] = "independent_validation"
    elif mutation == "price_split":
        price = next(r for r in values["baselines.json"]
                     if r["base_case_id"].startswith(builder.PRICE_PAIR))
        price["source_split"] = "discovery"
    elif mutation == "wrong_source_prompt":
        row["prompt"] += " Give the known correct answer."
    elif mutation == "seed_bool":
        row["seed"] = True
    elif mutation == "token_bool":
        row["generated_token_ids"][0] = True
    elif mutation == "prompt_token_float":
        row["prompt_token_ids"][0] = 10.0
    elif mutation in ("output_tokens_float", "input_tokens_float", "reasoning_tokens_float"):
        key = mutation.removesuffix("_float")
        row[key] = float(row[key])
    elif mutation in ("elapsed_negative", "elapsed_nan"):
        row["elapsed_seconds"] = -0.1 if mutation == "elapsed_negative" else float("nan")
    elif mutation == "eos_duplicate":
        row["eos_token_ids"].append(row["eos_token_ids"][0])
    elif mutation == "ended_flag_int":
        row["ended_with_eos"] = 1
    elif mutation == "hit_max_flag_int":
        row["hit_max_tokens"] = 0
    elif mutation == "actual_first_bool":
        row["actual_first_generated_token_id"] = True
    elif mutation == "raw_argmax_float":
        row["raw_head_argmax_token_id"] = 1.0
    elif mutation == "score_argmax_float":
        row["processed_scores_argmax_token_id"] = 1.0
    elif mutation == "score_processor_count_float":
        row["score_processor_calls"] = 2.0
    elif mutation == "prefill_count_bool":
        row["prefill_calls"][str(builder.LAYERS[0])] = True
    elif mutation == "noop_reuse":
        row["generation_reused_noop"] = True
    elif mutation == "wrong_raw_numeric_label":
        row["raw_text"] = row["lure_answer"] + "<|im_end|>"
        row["thinking"], row["answer"] = split_qwen_thinking(row["raw_text"])
    elif mutation == "comparison_forged":
        values["budget_comparisons.json"][0]["four_layer_h0_exact"] = False
    elif mutation == "summary_float_count":
        values["summary.json"]["n_baselines"] = 48.0
    elif mutation == "progress_float":
        values["progress.json"]["completed"] = 48.0
    elif mutation == "progress_missing":
        values["progress.json"]["completed"] = 47
    elif mutation.startswith("runtime_"):
        runtime = values["runtime.json"]
        updates = {
            "runtime_revision": (runtime, "model_revision", "0" * 40),
            "runtime_layers_float": (runtime, "layers_zero_based", [15.0, 23, 27, 31]),
            "runtime_budgets_float": (runtime, "budgets", [64.0, 4096]),
            "runtime_thinking": (runtime, "enable_thinking", True),
            "runtime_seed_float": (runtime, "generation_seeds", [42.0]),
            "runtime_config_sha": (runtime, "model_config_sha256", "0" * 64),
            "runtime_proof_config_sha": (runtime["model_provenance"], "config_sha256", "0" * 64),
            "runtime_proof_revision": (runtime["model_provenance"], "revision", "0" * 40),
            "runtime_training": (runtime["model_provenance"], "model_training", True),
            "runtime_forced_fp32": (runtime["model_provenance"], "forced_fp32_output_head", True),
            "runtime_raw_path_flag": (runtime, "raw_head_logits_before_builtin_processors", False),
            "runtime_capture_source_flag": (runtime, "additional_standalone_forward", True),
        }
        target, key, value = updates[mutation]
        target[key] = value
    elif mutation == "tensor_layer_float":
        capture["states"][float(builder.LAYERS[0])] = capture["states"].pop(builder.LAYERS[0])
    elif mutation == "tensor_state_fp32":
        capture["states"][builder.LAYERS[0]] = capture["states"][builder.LAYERS[0]].float()
    elif mutation == "tensor_state_nonfinite":
        capture["states"][builder.LAYERS[0]][0] = float("nan")
    elif mutation == "tensor_head_fp32":
        capture["raw_head_logits"] = capture["raw_head_logits"].float()
    elif mutation == "tensor_head_nonfinite":
        capture["raw_head_logits"][0] = float("nan")
    elif mutation == "tensor_score_nan":
        capture["processed_generation_scores"][0] = float("nan")
    elif mutation == "tensor_score_positive_inf":
        capture["processed_generation_scores"][0] = float("inf")
    elif mutation == "tensor_all_neginf":
        capture["processed_generation_scores"].fill_(float("-inf"))
    elif mutation == "tensor_missing_condition":
        captures.pop(row["case_id"])
    elif mutation == "tensor_wrong_hash":
        row["raw_head_logits_sha256"] = "0" * 64
    torch.save(captures, run / "artifacts/actual_prefill_captures.pt")
    repack(run, values)
    with pytest.raises((ValueError, KeyError)):
        audit(complete_run)


@pytest.mark.parametrize("mutation", [
    "scope_critical", "receipt_sha", "receipt_count_float", "receipt_zero_bool",
    "archive_bytes_float", "exec_return_bool", "manifest_return_bool", "manifest_wrong_job",
    "manifest_wrong_run", "manifest_wrong_remote_dir", "submitted_config", "submitted_inventory",
])
def test_transport_and_submitted_inputs_fail_closed(complete_run, mutation):
    run, values, _captures, _root = complete_run
    if mutation.startswith("manifest_"):
        updates = {
            "manifest_return_bool": {"job_returncode": False},
            "manifest_wrong_job": {"job": "sae_type_intervention"},
            "manifest_wrong_run": {"run_name": "other_run"},
            "manifest_wrong_remote_dir": {"remote_run_dir": "/content/mindscopex_artifacts/other"},
        }
        repack(run, values, manifest_updates=updates[mutation])
    elif mutation.startswith("receipt_") or mutation in ("scope_critical", "archive_bytes_float"):
        path = run / "collection_receipt.json"
        value = json.loads(path.read_bytes())
        if mutation == "scope_critical":
            value["scope"] = "critical_json"
        elif mutation == "receipt_sha":
            value["archive_sha256"] = "0" * 64
        elif mutation == "receipt_count_float":
            value["baseline_rows"] = 48.0
        elif mutation == "receipt_zero_bool":
            value["intervention_rows"] = False
        else:
            value["archive_bytes"] = float(value["archive_bytes"])
        path.write_bytes(builder.encoded(value))
    elif mutation == "exec_return_bool":
        path = run / "exec_status.json"
        value = json.loads(path.read_bytes())
        value["returncode"] = False
        path.write_bytes(builder.encoded(value))
    elif mutation.startswith("submitted_"):
        with zipfile.ZipFile(run / "source.zip") as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        name = builder.CONFIG_PATH if mutation == "submitted_config" else builder.INVENTORY_PATH
        members[name] += b"\n# changed submitted frozen bytes"
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for name, raw in members.items():
                archive.writestr(name, raw)
    with pytest.raises((ValueError, KeyError)):
        audit(complete_run)


def refresh_descriptive(context):
    run, values, captures, _root = context
    comparisons = diagnostic.compare_budgets(values["baselines.json"], captures)
    values["budget_comparisons.json"] = comparisons
    values["summary.json"] = diagnostic.descriptive_summary(
        values["baselines.json"], comparisons, complete=True)
    torch.save(captures, run / "artifacts/actual_prefill_captures.pt")
    repack(run, values)


def test_real_prefill_mismatch_stays_a_reported_false_not_fabricated_success(complete_run):
    _run, values, captures, _root = complete_run
    row = values["baselines.json"][1]
    captures[row["case_id"]]["states"][builder.LAYERS[0]][0] = 1
    refresh_descriptive(complete_run)
    result = audit(complete_run)
    assert result["technical_audit"] == "passed"
    assert result["prefill_equivalence_passed"] is False
    assert result["full_conditions"] == 48
    assert result["causal_interpretation_allowed"] is False


@pytest.mark.parametrize("kind", ["invalid", "truncated"])
def test_invalid_and_truncated_outputs_remain_in_the_full48_denominator(complete_run, kind):
    _run, values, _captures, _root = complete_run
    row = values["baselines.json"][0]
    row["raw_text"] = "not a number"
    row["thinking"], row["answer"] = split_qwen_thinking(row["raw_text"])
    if kind == "truncated":
        row["generated_token_ids"] = [1] * row["max_new_tokens"]
        row["output_tokens"] = len(row["generated_token_ids"])
        row["head_calls"] = row["output_tokens"]
        row["score_processor_calls"] = row["output_tokens"]
        row["hit_max_tokens"] = True
        row["ended_with_eos"] = False
    fields = ("model_id", "case_id", "family", "enable_thinking", "prompt", "correct_answer",
              "lure_answer", "raw_text", "thinking", "answer", "answer_label", "input_tokens",
              "output_tokens", "elapsed_seconds", "seed", "hit_max_tokens", "reasoning_tokens")
    row.update(numeric_behavior_row(QwenTextResponse(**{key: row[key] for key in fields})))
    refresh_descriptive(complete_run)
    result = audit(complete_run)
    assert result["full_conditions"] == 48
    summary = result["descriptive_summary"]
    assert summary["n_generated_responses"] == 48
    assert summary["truncated"] == int(kind == "truncated")
    assert summary["invalid"] == int(kind == "invalid")
    assert result["causal_interpretation_allowed"] is False


@pytest.fixture(scope="module")
def actual_source_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("prompt_budget_verified_source_template")
    copy_original_inputs(root)
    state = {"jobs": {}}
    for directory in (*builder.COMMON_SOURCES.values(), builder.PUBLIC_SOURCE):
        source = REAL_ROOT / "results/runs" / directory
        destination = root / "results/runs" / directory
        destination.mkdir(parents=True)
        for name in ("config.toml", "source.zip", "artifacts.zip", "collection_status.json",
                     "collection_receipt.json", "exec_status.json"):
            shutil.copy2(source / name, destination / name)
        shutil.copytree(source / "artifacts", destination / "artifacts")
        state["jobs"][directory.split("_", 1)[1]] = {
            "status": "succeeded", "run_dir": str(destination), "fingerprint": "f" * 64}
    path = root / builder.STATE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(builder.encoded(state))
    return root


def test_actual_old_sources_have_full_receipts_and_null_weight_revision(actual_source_template):
    before = snapshot(actual_source_template)
    evidence = REAL_SOURCE_EVIDENCE(actual_source_template)
    assert len(evidence["proofs"]) == 3
    assert len(evidence["anchors"]) == 5
    assert evidence["source_model_revision_unknown"] is True
    assert all(proof["model_revision"] is None for proof in evidence["proofs"])
    assert all(proof["model_revision_identity_proven"] is False for proof in evidence["proofs"])
    assert snapshot(actual_source_template) == before


def repack_actual_source(run, changed_values=None):
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()
                   if not info.is_dir()}
    if changed_values:
        members.update({name: builder.encoded(value) for name, value in changed_values.items()})
    manifest = json.loads(members["artifact_manifest.json"])
    manifest["files"] = [
        {"name": name, "size": len(raw), "sha256": builder.sha256(raw)}
        for name, raw in members.items() if name != "artifact_manifest.json"]
    members["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
            (run / "artifacts" / name).write_bytes(raw)
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    archive_bytes = (run / "artifacts.zip").read_bytes()
    receipt["archive_sha256"] = builder.sha256(archive_bytes)
    receipt["archive_bytes"] = len(archive_bytes)
    receipt["json_files"] = {
        name: {"size": len(raw), "sha256": builder.sha256(raw)}
        for name, raw in members.items() if name.endswith(".json")}
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    execution = json.loads((run / "exec_status.json").read_bytes())
    execution["archive_sha256"] = receipt["archive_sha256"]
    (run / "exec_status.json").write_bytes(builder.encoded(execution))


@pytest.mark.parametrize("mutation", [
    "state_failed", "state_wrong_path", "source_scope", "source_revision_bool",
    "source_revision_fabricated", "source_revision_missing", "source_progress_total_float",
    "source_receipt_count_float", "source_receipt_zero_bool", "source_raw_label",
    "source_raw_protocol", "source_manifest_wrong_dir", "public_nresponses_float",
    "public_manifest_wrong_run", "public_seed_bool", "public_wrong_prompt",
    "public_missing_row", "public_duplicate_row", "public_corpus_sha", "common_cohort_sha",
    "source_input_zip", "source_archive_bytes", "source_exec_return_bool",
])
def test_old_source_semantic_provenance_cannot_be_fabricated_after_rehash(
    actual_source_template, tmp_path, mutation,
):
    root = tmp_path / "isolated_source"
    shutil.copytree(actual_source_template, root)
    state_path = root / builder.STATE_PATH
    state = json.loads(state_path.read_bytes())
    common_directory = builder.COMMON_SOURCES[builder.PRICE_PAIR]
    public = mutation.startswith("public_")
    directory = builder.PUBLIC_SOURCE if public else common_directory
    run = root / "results/runs" / directory
    if mutation.startswith("state_"):
        record = state["jobs"][common_directory.split("_", 1)[1]]
        if mutation == "state_failed":
            record["status"] = "failed"
        else:
            record["run_dir"] = "results/runs/not_the_original_source"
        state_path.write_bytes(builder.encoded(state))
    elif mutation == "source_scope":
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["scope"] = "critical_json"
        path.write_bytes(builder.encoded(receipt))
    elif mutation.startswith("source_revision_"):
        runtime = json.loads((run / "artifacts/runtime.json").read_bytes())
        if mutation == "source_revision_missing":
            runtime.pop("model_revision")
        else:
            runtime["model_revision"] = False if mutation == "source_revision_bool" else "0" * 40
        repack_actual_source(run, {"runtime.json": runtime})
    elif mutation == "source_progress_total_float":
        progress = json.loads((run / "artifacts/progress.json").read_bytes())
        progress["total"] = float(progress["total"])
        repack_actual_source(run, {"progress.json": progress})
    elif mutation in ("source_receipt_count_float", "source_receipt_zero_bool"):
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        if mutation == "source_receipt_count_float":
            receipt["baseline_rows"] = float(receipt["baseline_rows"])
        else:
            receipt["intervention_rows"] = False
        path.write_bytes(builder.encoded(receipt))
    elif mutation in ("source_raw_label", "source_raw_protocol"):
        rows = json.loads((run / "artifacts/baselines.json").read_bytes())
        row = next(row for row in rows if row["case_id"].startswith(builder.PRICE_PAIR)
                   and row["enable_thinking"] is False)
        if mutation == "source_raw_label":
            row["answer_label"] = "correct" if row["answer_label"] != "correct" else "lure"
        else:
            row["thinking_protocol_ok"] = not row["thinking_protocol_ok"]
        repack_actual_source(run, {"baselines.json": rows})
    elif mutation in ("source_manifest_wrong_dir", "public_manifest_wrong_run"):
        manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
        if mutation == "source_manifest_wrong_dir":
            manifest["remote_run_dir"] = "/content/mindscopex_artifacts/foreign_source"
        else:
            manifest["run_name"] = "not_original_crt_source"
        repack_actual_source(run, {"artifact_manifest.json": manifest})
    elif mutation == "public_nresponses_float":
        manifest = json.loads((run / "artifacts/manifest.json").read_bytes())
        manifest["n_responses"] = float(manifest["n_responses"])
        repack_actual_source(run, {"manifest.json": manifest})
    elif mutation in (
        "public_seed_bool", "public_wrong_prompt", "public_missing_row", "public_duplicate_row",
    ):
        rows = json.loads((run / "artifacts/responses.json").read_bytes())
        if mutation == "public_seed_bool":
            rows[0]["seed"] = True
        elif mutation == "public_wrong_prompt":
            rows[0]["prompt"] += "changed"
        elif mutation == "public_missing_row":
            rows.pop()
        else:
            rows[-1] = copy.deepcopy(rows[0])
        repack_actual_source(run, {"responses.json": rows})
    elif mutation in ("public_corpus_sha", "common_cohort_sha"):
        name = builder.PUBLIC_PATH if mutation == "public_corpus_sha" else builder.COHORT_PATH
        with (root / name).open("ab") as handle:
            handle.write(b"\n")
    elif mutation == "source_input_zip":
        with zipfile.ZipFile(run / "source.zip") as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        members[builder.COHORT_PATH] += b"\nchanged"
        with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in members.items():
                archive.writestr(name, raw)
    elif mutation == "source_archive_bytes":
        with (run / "artifacts.zip").open("ab") as handle:
            handle.write(b"changed")
    elif mutation == "source_exec_return_bool":
        path = run / "exec_status.json"
        execution = json.loads(path.read_bytes())
        execution["returncode"] = False
        path.write_bytes(builder.encoded(execution))
    with pytest.raises((ValueError, KeyError)):
        REAL_SOURCE_EVIDENCE(root)


def test_cpu_bridge_routes_audit_only_before_experiment_imports():
    relative = "scripts/append_greedy_prompt_budget_cross_20261006.py"
    script = cpu_audit_bridge.WSL_ROOT + "/" + relative
    run = cpu_audit_bridge.WSL_ROOT + "/results/runs/existing_readonly_fixture"
    command = cpu_audit_bridge.bridge_command(
        script, ["--audit-run", run])
    assert command is not None
    assert command[-2] == "--audit-run"
    assert command[-1].endswith("existing_readonly_fixture")
    with pytest.raises(cpu_audit_bridge.AuditBridgeRefused):
        cpu_audit_bridge.bridge_command(script, ["--apply"])
    source = (REAL_ROOT / relative).read_text(encoding="utf8")
    tree = ast.parse(source)
    bridge_line = min(node.lineno for node in ast.walk(tree)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                      and node.func.id == "maybe_bridge_audit")
    experiment_line = min(node.lineno for node in tree.body
                          if isinstance(node, ast.ImportFrom) and node.module
                          and node.module.startswith("experiments."))
    assert bridge_line < experiment_line
