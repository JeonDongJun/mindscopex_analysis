"""CPU-only fixed protocol, causal-claim limits and FULL matrix audit regressions."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tomllib
import zipfile
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import greedy_counterfactual_behavior as behavior
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis import pinned_qwen35_9b as pinned
from mindscopex_analysis import pinned_weight_provenance as provenance
from mindscopex_analysis.generation import (
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts import append_greedy_counterfactual_behavior_20261006 as builder
from scripts.build_greedy_type_screen_20261006 import SOURCE_PATH, build_inputs


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def model_proof():
    source = {
        "verified": True,
        "authority": "pypi_release_wheel",
        "transformers_version": "5.18.0",
        "transitive_dependencies_verified": False,
        "transformers_commit": None,
        "wheel_sha256": provenance.PYPI_WHEEL_SHA256,
        "source_sha256": copy.deepcopy(provenance.PYPI_SOURCE_SHA256),
    }
    receipt = {
        "weights_revision_established": True,
        "resolution_calls": 1,
        "load_calls": 1,
        "actual_consumed_files_exact": True,
        "loading_policy_passed": True,
        "file_stats_unchanged_after_load": True,
        "observer_restored": True,
        "native_loader_signature_variant": "pypi_5_18_0",
        "source_proof": source,
        "actual_loading_seam_binding_verified": True,
        "repo_id": behavior.MODEL,
        "requested_revision": behavior.REVISION,
        "manifest_sha256": pinned._canonical_hash(pinned.pinned_weight_manifest()),
        "failure_reason": None,
        "forward_calls": 0,
        "generation_calls": 0,
        "weight_cast_calls": 0,
        "scientific_pass": False,
        "loading_info": {
            "missing_keys": [],
            "unexpected_keys": [],
            "allowed_unexpected_keys": sorted(pinned.IGNORED_MTP_KEYS),
            "mismatched_count": 0,
            "error_count": 0,
            "conversion_error_count": 0,
        },
        "index": {
            "verified": True,
            "filename": "model.safetensors.index.json",
            "size": 79657,
            "snapshot_revision": behavior.REVISION,
            "sha256": pinned.MODEL_INDEX_SHA256,
            "git_blob_sha1": pinned.MODEL_INDEX_GIT_BLOB_SHA1,
        },
        "shards": [
            {
                "verified": True,
                "filename": name,
                "size": size,
                "sha256": digest,
                "snapshot_revision": behavior.REVISION,
            }
            for name, size, digest in pinned.SHARDS
        ],
    }
    return {
        "repo_id": behavior.MODEL,
        "model_id": behavior.MODEL,
        "revision": behavior.REVISION,
        "config_sha256": behavior.CONFIG_SHA,
        "weights_revision_established": True,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "all_parameters_frozen": True,
        "transformers_version": "5.18.0",
        "source_package_verified": True,
        "source_package_proof": source,
        "weight_observer_receipt": receipt,
        "loader_policy_passed": True,
        "scientific_pass": False,
        "forced_fp32_output_head": False,
        "head_shape": list(pinned.HEAD_SHAPE),
        "model_class": provenance.MODEL_CLASS,
        "attn_implementation_actual": "sdpa",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "requested_config_proof": pinned.loader_recipe(),
        "weight_manifest": pinned.pinned_weight_manifest(),
        "forward_calls": 0,
        "generation_calls": 0,
        "weight_cast_calls": 0,
        "generation_config_observation": {
            "renormalize_logits_effective_enabled": False,
            "actual_method_binding_verified": True,
            "configuration_mutated": False,
            "source_sha256": pinned.GENERATION_SOURCE_SHA256,
            "renormalize_logits_attribute_present": True,
            "renormalize_logits": None,
            "renormalize_logits_type": "NoneType",
            "renormalize_logits_source_condition": "generation_config.renormalize_logits is True",
            "watermarking_config_attribute_present": True,
            "watermarking_config": None,
        },
        "raw_config_metadata": {
            stage: {
                kind: {"attribute_present": False, "value": None, "status": "missing"}
                for kind in ("outer_commit", "text_commit")
            }
            for stage in ("before_model", "after_AutoConfig", "actual_model")
        },
    }


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def cohort():
    return json.loads(build_inputs()[0])


@pytest.fixture
def cases(cohort):
    return behavior.inventory(cohort)


@pytest.fixture
def proposal_root(tmp_path):
    path = tmp_path / SOURCE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((builder.ROOT / SOURCE_PATH).read_bytes())
    for name in (builder.JOB_PATH, builder.LOADER_PATH):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((builder.ROOT / name).read_bytes())
    return tmp_path


def test_pure_build_preserves_raw_asset_math_and_fixed_conditions(proposal_root, cohort):
    before = {p: p.read_bytes() for p in proposal_root.rglob("*") if p.is_file()}
    files, jobs = builder.build_inputs(proposal_root)
    assert (files, jobs) == builder.build_inputs(proposal_root)
    assert before == {p: p.read_bytes() for p in proposal_root.rglob("*") if p.is_file()}
    assert len(files) == 2 and len(jobs) == 1
    assert hashlib.sha256(files[builder.ASSET_PATH]).hexdigest() == behavior.ASSET_SHA
    assert json.loads(files[builder.ASSET_PATH]) == cohort
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    behavior.validate_config(config)
    assert config["probe"]["split_recipe"] == behavior.SPLIT_RECIPE
    assert config["probe"]["pair_split_manifest"] == behavior.split_manifest(cohort)
    assert jobs[0]["expected_generations"] == 136 and jobs[0]["max_attempts"] == 1
    assert jobs[0]["timeout_seconds"] == 7200 and "depends_on" not in jobs[0]
    assert "sae" not in config and config["diagnostic"]["feature_selection_allowed"] is False


def test_byte_deterministic_under_distinct_python_hash_seeds():
    code = (
        "import hashlib,json;from scripts.append_greedy_counterfactual_behavior_20261006 "
        "import build_inputs;f,j=build_inputs();print(hashlib.sha256(b''.join(k.encode()+v "
        "for k,v in f.items())+json.dumps(j).encode()).hexdigest())"
    )
    outputs = [
        subprocess.check_output(
            [sys.executable, "-B", "-c", code],
            cwd=builder.ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        ).strip()
        for seed in ("17", "491")
    ]
    assert outputs[0] == outputs[1]


def test_preregistered_split_has_16_8_10_pairs_and_no_family_independence(cases, cohort):
    assert Counter(case["split"] for case in cases) == {
        "discovery": 32,
        "internal_heldout_development": 16,
        "safety_only": 20,
    }
    assert len({case["template_id"] for case in cases}) == 8
    assert len({case["semantic_group"] for case in cases}) == 7
    assert behavior.split_manifest(cohort) == builder.split_manifest(cohort)
    assert behavior.SPLIT_RECIPE["semantic_family_independent_split"] is False
    for scope in ("discovery", "internal_heldout_development"):
        assert {case["primary_type"] for case in cases if case["split"] == scope} == {
            "relation",
            "role",
            "premise",
            "familiar",
        }
    for case in cases:
        assert case["source_split"] == "discovery"
        assert case["designated_foil_is_behaviorally_validated_lure"] is False
        assert case["prompt"] == case["question"] + behavior.RUNTIME_SUFFIX


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("generation", "num_beams", True),
        ("generation", "seeds", [42.0]),
        ("generation", "max_retries", False),
        ("generation", "thinking_modes", [0, 1]),
        ("generation", "do_sample", 0),
        ("generation", "non_thinking_max_new_tokens", 64.0),
        ("probe", "layers", [15.0, 23, 27, 31]),
        ("diagnostic", "feature_selection_allowed", True),
    ],
)
def test_fixed_config_rejects_typed_and_claim_drift(cohort, section, key, value):
    config = builder.config_recipe(cohort)
    config[section][key] = value
    with pytest.raises(ValueError):
        behavior.validate_config(config)


class ToyProcessor:
    pad_token_id = 0
    eos_token_id = 9

    def __init__(self, decoded="100<|im_end|>"):
        self.decoded, self.messages = decoded, None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = copy.deepcopy(messages)
        assert kwargs["tokenize"] is True and kwargs["add_generation_prompt"] is True
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }

    def decode(self, _ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return self.decoded

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [5] if text == "</think>" else [4]


class ToyModel(torch.nn.Module):
    def __init__(self, *, tokens=(7, 9), fail=False):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(32)]
        )
        self.head = torch.nn.Linear(4096, 2, bias=False, dtype=torch.bfloat16)
        self.generation_config = SimpleNamespace(eos_token_id=[9])
        self.tokens, self.fail, self.generate_calls, self.kwargs = tokens, fail, 0, None
        self.eval().requires_grad_(False)

    def get_output_embeddings(self):
        return self.head

    def generate(self, *, input_ids, attention_mask, **kwargs):
        self.generate_calls += 1
        self.kwargs = kwargs
        assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
        assert kwargs["use_cache"] is True and "logits_processor" not in kwargs
        hidden = torch.ones((1, input_ids.shape[-1], 4096), dtype=torch.bfloat16)
        for layer in self.model.language_model.layers:
            hidden = layer(hidden)
        # A decode call must neither overwrite h0 nor add a second capture.
        for layer in self.model.language_model.layers:
            layer(torch.zeros((1, 1, 4096), dtype=torch.bfloat16))
        if self.fail:
            raise RuntimeError("synthetic failure; must never escape job exception text")
        return torch.cat((input_ids, torch.tensor([self.tokens])), dim=-1)


def test_actual_OFF_generate_captures_four_layers_once_and_cleans_hooks(cases):
    model, processor = ToyModel(), ToyProcessor()
    row, states = behavior.generate_case(model, processor, cases[0], False)
    assert model.generate_calls == 1 and model.kwargs["max_new_tokens"] == 64
    assert row["generated_token_ids"] == [7, 9] and row["ended_with_eos"] is True
    assert row["behavior_label"] == "hypothesized_foil" and row["reasoning_tokens"] == 0
    assert row["designated_foil_is_behaviorally_validated_lure"] is False
    assert set(states) == set(behavior.LAYERS) and set(row["prefill_calls"].values()) == {1}
    assert all(
        vector.dtype == torch.bfloat16 and tuple(vector.shape) == (4096,) and vector.eq(1).all()
        for vector in states.values()
    )
    assert not any(block._forward_hooks for block in model.model.language_model.layers)
    assert processor.messages == [
        {"role": "system", "content": behavior.MAIN_SYSTEM},
        {"role": "user", "content": cases[0]["prompt"]},
    ]
    assert "facts" not in processor.messages[-1]["content"]


def test_ON_only_behavior_reconstructs_prompt_think_tag_without_capture(cases):
    row, states = behavior.generate_case(
        ToyModel(tokens=(6, 5, 7, 9)), ToyProcessor("reason</think>\n96<|im_end|>"), cases[0], True
    )
    assert row["behavior_label"] == "correct" and row["answer"] == "96"
    assert row["thinking_open_tag_synthesized_from_prompt"] is True
    assert row["reasoning_tokens"] == 1 and row["captured_layers"] == [] and states == {}
    assert row["effective_generation_policy"]["max_new_tokens"] == 4096


def test_native_template_error_never_adds_legacy_think_fallback(cases):
    class UnsupportedTemplate(ToyProcessor):
        def apply_chat_template(self, *_args, **_kwargs):
            raise TypeError("unsupported template")

    model = ToyModel()
    with pytest.raises(TypeError):
        behavior.generate_case(model, UnsupportedTemplate(), cases[0], False)
    assert model.generate_calls == 0


def test_multimodal_processor_receives_only_two_text_messages(cases):
    processor = ToyProcessor()
    processor.image_processor = object()
    row, _ = behavior.generate_case(ToyModel(), processor, cases[0], False)
    assert row["multimodal_text_content"] is True
    assert processor.messages == [
        {"role": "system", "content": [{"type": "text", "text": behavior.MAIN_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": cases[0]["prompt"]}]},
    ]
    assert row["legacy_textual_thinking_fallback_used"] is False


def test_budget_truncation_preserved_and_not_counted_as_foil(cases):
    row, _ = behavior.generate_case(
        ToyModel(tokens=(7,) * 64), ToyProcessor("100"), cases[0], False
    )
    assert row["hit_max_tokens"] is True and row["behavior_label"] == "truncated"
    assert row["hypothesized_foil_observed_this_run"] is False


def test_external_hook_API_uses_one_generate_without_own_capture(cases):
    model = ToyModel()
    with behavior.prefill_state_hook(
        model, [15], prompt_length=3, block_path_template=behavior.BLOCK
    ) as trace:
        row = behavior.generate_record(model, ToyProcessor(), cases[0])
    assert trace.calls == {15: 1} and row["captured_layers"] == []
    assert model.generate_calls == 1 and not any(
        block._forward_hooks for block in model.model.language_model.layers
    )


def test_reused_response_metadata_cannot_overwrite_actual_new_generation(cases):
    case = {
        **cases[0],
        "raw_text": "96",
        "answer_label": "correct",
        "valid_complete_answer": False,
        "elapsed_seconds": -1,
        "generated_token_ids": [999],
    }
    row = behavior.generate_record(ToyModel(), ToyProcessor(), case)
    assert row["raw_text"] == "100<|im_end|>" and row["answer_label"] == "lure"
    assert row["generated_token_ids"] == [7, 9] and row["valid_complete_answer"] is True
    assert row["elapsed_seconds"] >= 0


@pytest.mark.parametrize(
    "kwargs", [{"enable_thinking": True}, {"seed": 43}, {"seed": True}, {"max_new_tokens": 64.0}]
)
def test_reused_API_cannot_change_protocol(cases, kwargs):
    model = ToyModel()
    with pytest.raises(ValueError):
        behavior.generate_record(model, ToyProcessor(), cases[0], **kwargs)
    assert model.generate_calls == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("weights_revision_established", False),
        ("weights_revision_established", 1),
        ("head_dtype", "torch.float32"),
        ("source_package_verified", False),
        ("model_training", True),
        ("revision", "unknown"),
        ("all_parameters_frozen", False),
    ],
)
def test_unverified_model_proof_fails_before_generation(key, value):
    model, proof = ToyModel(), model_proof()
    proof[key] = value
    with pytest.raises(ValueError):
        behavior.require_model_proof(model, proof)
    assert model.generate_calls == 0


def test_missing_HF_metadata_is_preserved_not_invented_as_revision():
    proof = model_proof()
    behavior.require_model_proof(ToyModel(), proof)
    assert proof["raw_config_metadata"]["actual_model"]["outer_commit"]["value"] is None
    proof["weight_observer_receipt"]["load_calls"] = True
    with pytest.raises(ValueError):
        behavior.validate_model_proof(proof)


def scored_fixture_row(case, thinking, states):
    output = (
        case["lure_answer"]
        if case["condition"] == "trap" and not thinking
        else case["correct_answer"]
    )
    decoded = ("reason</think>\n" if thinking else "") + output + "<|im_end|>"
    raw = "<think>\n" + decoded if thinking else decoded
    reason, answer = split_qwen_thinking(raw)
    generated = [6, 5, 7, 9] if thinking else [7, 9]
    response = QwenTextResponse(
        model_id=behavior.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(
            answer,
            behavior.LureCase(
                case_id=case["case_id"],
                family=case["primary_type"],
                prompt=case["prompt"],
                correct_answer=case["correct_answer"],
                lure_answer=case["lure_answer"],
            ),
        ),
        input_tokens=3,
        output_tokens=len(generated),
        elapsed_seconds=0.01,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=1 if thinking else 0,
    )
    scored = numeric_behavior_row(response)
    observed = scored["valid_complete_answer"] and scored["answer_label"] == "lure"
    row = {
        **scored,
        **case,
        "enable_thinking": thinking,
        "target_type": case["primary_type"],
        "decoded_generated_text": decoded,
        "thinking_open_tag_synthesized_from_prompt": thinking,
        "prompt_token_ids": [1, 2, 3],
        "chat_template_messages": [
            {"role": "system", "content": behavior.MAIN_SYSTEM},
            {"role": "user", "content": case["prompt"]},
        ],
        "multimodal_text_content": False,
        "legacy_textual_thinking_fallback_used": False,
        "generated_token_ids": generated,
        "eos_token_ids": [9],
        "ended_with_eos": True,
        "effective_generation_policy": behavior.policy(thinking),
        "hypothesized_foil_observed_this_run": observed,
        "behavior_label": "hypothesized_foil" if observed else scored["answer_label"],
        "captured_layers": [] if thinking else list(behavior.LAYERS),
        "prefill_calls": {} if thinking else {str(layer): 1 for layer in behavior.LAYERS},
        "prefill_state_sha256": {}
        if thinking
        else {str(layer): behavior.tensor_sha256(states[layer]) for layer in behavior.LAYERS},
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
    }
    return json.loads(json.dumps(row))


def test_behavior_candidates_only_discovery_not_heldout_or_safety(cases):
    states = {layer: torch.ones(4096, dtype=torch.bfloat16) for layer in behavior.LAYERS}
    rows = [
        scored_fixture_row(case, thinking, states) for thinking in (False, True) for case in cases
    ]
    summary = behavior.behavior_summary(rows, cases, complete=True)
    assert summary["qualified_development_pairs"] == 16 and len(summary["paired_behavior"]) == 34
    assert all(
        pair["split"] == "discovery"
        for pair in summary["paired_behavior"]
        if pair["qualified_development_pair"]
    )
    assert summary["feature_selection_allowed"] is False
    with pytest.raises(ValueError, match="Duplicate"):
        behavior.behavior_summary(rows + [rows[0]], cases, complete=False)


def pack(run, values):
    artifacts = run / "artifacts"
    raw = {
        path.name: path.read_bytes()
        for path in artifacts.iterdir()
        if path.is_file() and not path.name.endswith(".json")
    }
    raw.update(
        {name: encode(value) for name, value in values.items() if name != "artifact_manifest.json"}
    )
    manifest = {
        "run_name": behavior.NAME,
        "job": behavior.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + behavior.NAME,
        "files": [
            {"name": name, "size": len(content), "sha256": builder.sha256(content)}
            for name, content in raw.items()
        ],
    }
    values["artifact_manifest.json"] = manifest
    raw["artifact_manifest.json"] = encode(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in raw.items():
            archive.writestr(name, content)
            (artifacts / name).write_bytes(content)
    digest = builder.sha256((run / "artifacts.zip").read_bytes())
    receipt = {
        "scope": "full",
        "archive_sha256": digest,
        "archive_bytes": (run / "artifacts.zip").stat().st_size,
        "baseline_rows": 136,
        "intervention_rows": 0,
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "json_files": {
            name: {"size": len(content), "sha256": builder.sha256(content)}
            for name, content in raw.items()
            if name.endswith(".json")
        },
    }
    (run / "collection_receipt.json").write_bytes(encode(receipt))
    (run / "collection_status.json").write_bytes(
        encode({"status": "collected", "compute_status": "validated_complete"})
    )
    (run / "exec_status.json").write_bytes(
        encode(
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": digest,
            }
        )
    )


@pytest.fixture
def full_run(proposal_root):
    files, _ = builder.build_inputs(proposal_root)
    cohort = json.loads(files[builder.ASSET_PATH])
    cases = behavior.inventory(cohort)
    run = proposal_root / "results/runs/target"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    (artifacts / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    with zipfile.ZipFile(run / "source.zip", "w") as source:
        for name, content in files.items():
            source.writestr(name, content)
        source.writestr(builder.JOB_PATH, (builder.ROOT / builder.JOB_PATH).read_bytes())
        source.writestr(builder.LOADER_PATH, (builder.ROOT / builder.LOADER_PATH).read_bytes())
    states = {
        case["case_id"]: {
            layer: torch.ones(4096, dtype=torch.bfloat16) for layer in behavior.LAYERS
        }
        for case in cases
    }
    torch.save(states, artifacts / "off_prefill_states.pt")
    rows = [
        scored_fixture_row(case, thinking, states[case["case_id"]])
        for thinking in (False, True)
        for case in cases
    ]
    proof = model_proof()
    values = {
        "config_snapshot.json": tomllib.loads(files[builder.CONFIG_PATH].decode()),
        "cohort.json": cohort,
        "case_metadata.json": cases,
        "model_proof.json": proof,
        "runtime.json": {
            "model_id": behavior.MODEL,
            "revision": behavior.REVISION,
            "model_config_sha256": behavior.CONFIG_SHA,
            "model_proof": proof,
            "head_dtype": "torch.bfloat16",
            "model_training": False,
            "layers": list(behavior.LAYERS),
            "hidden_width": 4096,
            "block_path": behavior.BLOCK,
            "modes": [False, True],
            "seeds": [42],
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
            "feature_selection_allowed": False,
            "job_source_sha256": builder.sha256((builder.ROOT / builder.JOB_PATH).read_bytes()),
            "model_loader_source_sha256": builder.sha256(
                (builder.ROOT / builder.LOADER_PATH).read_bytes()
            ),
            "actual_prefill_inside_generate": True,
            "additional_standalone_forward": False,
        },
        "baselines.json": rows,
        "responses.json": [],
        "prompt_token_ids.json": {
            row["case_id"] + ("::ON" if row["enable_thinking"] else "::OFF"): row[
                "prompt_token_ids"
            ]
            for row in rows
        },
        "summary.json": behavior.behavior_summary(rows, cases, complete=True),
        "progress.json": {
            "stage": "complete",
            "completed": 136,
            "total": 136,
            "complete": True,
            "failed": False,
            "n_baselines": 136,
            "n_responses": 0,
            "off_captured_cases": 68,
            "elapsed_seconds": 1.36,
        },
    }
    (artifacts / "job.log").write_text("DONE counterfactual behavior: 136 actual generations\n")
    pack(run, values)
    return run, values, states, proposal_root


def test_FULL_complete_136_matrix_and_tensors_is_only_behavioral(full_run):
    run, _values, _states, root = full_run
    result = builder.audit_run(run, root=root)
    assert result["summary"]["qualified_development_pairs"] == 16
    assert result["status"] == "verified_complete_development_behavior_screen"
    assert result["feature_selection_allowed"] is False
    assert (
        result["model_proof"]["raw_config_metadata"]["actual_model"]["outer_commit"]["value"]
        is None
    )
    assert not (run / "analysis.json").exists()
    report = builder.analyze_run(run, root=root)
    assert report["counts"]["baselines"] == 136 and report["counts"]["interventions"] == 0
    assert report["signals"]["feature_candidates"] == report["signals"]["causal_rescues"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 42.0),
        ("enable_thinking", 0),
        ("generation_attempts", True),
        ("generation_reused_noop", True),
        ("reasoning_tokens", 0.0),
        ("elapsed_seconds", -1),
        ("elapsed_seconds", float("nan")),
        ("ended_with_eos", False),
        ("generated_token_ids", [7, True]),
        ("eos_token_ids", [9, 9]),
        ("prefill_calls", {"15": True, "23": 1, "27": 1, "31": 1}),
        ("prompt", "Foreign prompt"),
        ("split", "internal_heldout_development"),
        ("source_split", "heldout"),
        ("target_type", "premise"),
        ("hypothesized_foil_observed_this_run", False),
        ("designated_foil_is_behaviorally_validated_lure", True),
        ("behavior_label", "lure"),
        ("raw_text", "unrelated 999"),
        ("valid_complete_answer", False),
    ],
)
def test_FULL_typed_protocol_semantic_and_completion_drift_rejected(full_run, field, value):
    run, values, _states, root = full_run
    values["baselines.json"][0][field] = value
    pack(run, values)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize(
    "target,key,value",
    [
        ("progress.json", "completed", 136.0),
        ("progress.json", "complete", 1),
        ("runtime.json", "hidden_width", 4096.0),
        ("runtime.json", "head_dtype", "torch.float32"),
        ("model_proof.json", "weights_revision_established", False),
        ("summary.json", "qualified_development_pairs", 24),
    ],
)
def test_FULL_summary_runtime_and_proof_drift_rejected(full_run, target, key, value):
    run, values, _states, root = full_run
    values[target][key] = value
    pack(run, values)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_FULL_duplicate_136_responses_does_not_hide_missing_case(full_run):
    run, values, _states, root = full_run
    values["baselines.json"][-1] = copy.deepcopy(values["baselines.json"][0])
    pack(run, values)
    with pytest.raises(ValueError, match="Duplicate"):
        builder.audit_run(run, root=root)


def test_FULL_states_wrong_dtype_fails_even_after_cryptographic_repack(full_run):
    run, values, states, root = full_run
    states[next(iter(states))][15] = torch.ones(4096, dtype=torch.float32)
    torch.save(states, run / "artifacts/off_prefill_states.pt")
    pack(run, values)
    with pytest.raises(ValueError, match="BF16"):
        builder.audit_run(run, root=root)


def test_source_zip_rendering_or_asset_change_fails(full_run):
    run, _values, _states, root = full_run
    with zipfile.ZipFile(run / "source.zip") as source:
        raw = {name: source.read(name) for name in source.namelist()}
    raw[builder.CONFIG_PATH] += b"# tamper\n"
    with zipfile.ZipFile(run / "source.zip", "w") as source:
        for name, content in raw.items():
            source.writestr(name, content)
    with pytest.raises(ValueError, match="Uploaded"):
        builder.audit_run(run, root=root)


def test_zero_generation_failed_loader_keeps_checkpoint_no_fallback(proposal_root, monkeypatch):
    files, _ = builder.build_inputs(proposal_root)
    for name, content in files.items():
        path = proposal_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(behavior, "ROOT", proposal_root)
    model, proof = ToyModel(), model_proof()
    proof["weights_revision_established"] = False
    helper = SimpleNamespace(
        load_verified_model=lambda config, **kwargs: (model, ToyProcessor(), proof),
        validate_model_proof=pinned.validate_model_proof,
    )
    monkeypatch.setitem(sys.modules, "mindscopex_analysis.pinned_qwen35_9b", helper)
    with pytest.raises(RuntimeError, match="load_verified_model"):
        behavior.run(proposal_root / builder.CONFIG_PATH, proposal_root / "outputs")
    output = proposal_root / "outputs" / behavior.NAME
    assert json.loads((output / "baselines.json").read_bytes()) == []
    assert json.loads((output / "progress.json").read_bytes())["completed"] == 0
    assert json.loads((output / "summary.json").read_bytes())["planned_generations"] == 136
    assert torch.load(output / "off_prefill_states.pt", weights_only=True) == {}
    assert model.generate_calls == 0 and not (output / "runtime.json").exists()


def test_partial_OFF_captures_and_rows_remain_atomic_before_next_failure(
    proposal_root, monkeypatch
):
    files, _ = builder.build_inputs(proposal_root)
    for name, content in files.items():
        path = proposal_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(behavior, "ROOT", proposal_root)
    model, proof = ToyModel(), model_proof()
    monkeypatch.setitem(
        sys.modules,
        "mindscopex_analysis.pinned_qwen35_9b",
        SimpleNamespace(
            load_verified_model=lambda config, **kwargs: (model, ToyProcessor(), proof),
            validate_model_proof=pinned.validate_model_proof,
        ),
    )
    original = behavior.generate_case
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("secret-like arbitrary body must not be recorded")
        return original(*args, **kwargs)

    monkeypatch.setattr(behavior, "generate_case", fail_second)
    with pytest.raises(RuntimeError, match="OFF_four_layer_capture_ValueError"):
        behavior.run(proposal_root / builder.CONFIG_PATH, proposal_root / "outputs")
    output = proposal_root / "outputs" / behavior.NAME
    assert len(json.loads((output / "baselines.json").read_bytes())) == 1
    assert len(torch.load(output / "off_prefill_states.pt", weights_only=True)) == 1
    assert not list(output.glob("*.tmp"))
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["failure_reason_code"] == "ValueError" and summary["status"].startswith("failed")
    with pytest.raises(ValueError, match="overwrite"):
        behavior.run(proposal_root / builder.CONFIG_PATH, proposal_root / "outputs")


def queue_fixture(root):
    existing = root / "experiments/configs/existing.toml"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('[run]\nname="existing"\n')
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00",
        "session_prefix": "fixture-cf",
        "sessions": ["fixture-cf-a"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml"}],
        "unknown": {"preserved": True},
    }
    path = root / "queue.json"
    path.write_bytes(encode(plan))
    return path, plan


def test_prepare_is_readonly_default_and_explicit_append_is_idempotent(proposal_root):
    queue, old = queue_fixture(proposal_root)
    before = {p: p.read_bytes() for p in proposal_root.rglob("*") if p.is_file()}
    assert builder.prepare(queue, root=proposal_root)["applied"] is False
    assert before == {p: p.read_bytes() for p in proposal_root.rglob("*") if p.is_file()}
    result = builder.prepare(queue, root=proposal_root, apply=True)
    assert result["resulting_jobs"] == 2
    after = queue.read_bytes()
    new = json.loads(after)
    assert new["jobs"][:1] == old["jobs"] and new["unknown"] == old["unknown"]
    builder.prepare(queue, root=proposal_root, apply=True)
    assert queue.read_bytes() == after


def test_existing_input_mismatch_is_not_overwritten(proposal_root):
    files, _ = builder.build_inputs(proposal_root)
    path = proposal_root / builder.CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(files[builder.CONFIG_PATH] + b"# incompatible\n")
    with pytest.raises(ValueError, match="Existing_same_name"):
        builder.build_inputs(proposal_root)
