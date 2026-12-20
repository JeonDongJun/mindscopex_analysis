"""Pure source preparation, immutable four jobs and real FULL fixture audits."""

import copy
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs import greedy_structural_numeric_screen_27b as probe
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.generation import (
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts import append_greedy_structural_numeric_screen_27b_20261006 as builder

ORIGINAL_BRIDGE_EVIDENCE = builder.bridge_evidence


@pytest.mark.parametrize("option,function_name", [
    ("--audit-run", "audit_run"),
    ("--analyze-run", "analyze_run"),
])
def test_cli_analysis_uses_explicit_independent_queue_and_state(
    tmp_path, monkeypatch, capsys, option, function_name
):
    queue, state_path = tmp_path / "new_queue.json", tmp_path / "new_state.json"
    plan = {"jobs": [{"id": "new_bridge"}], "deadline": "2026-10-08T00:00:00+09:00"}
    state = {"jobs": {"new_bridge": {"status": "succeeded"}}}
    queue.write_text(json.dumps(plan), encoding="utf8")
    state_path.write_text(json.dumps(state), encoding="utf8")
    calls = []

    def inspect(run, *, plan, state):
        calls.append((run, plan, state))
        return {"selected_independent_queue": True}

    monkeypatch.setattr(builder, function_name, inspect)
    monkeypatch.setattr(sys, "argv", [
        "builder", "--queue", str(queue), "--state", str(state_path), option, "new_run"
    ])
    builder.main()
    assert calls == [("new_run", plan, state)]
    assert json.loads(capsys.readouterr().out) == {"selected_independent_queue": True}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf8")


@pytest.fixture(scope="module")
def actual_source():
    plan = json.loads((builder.ROOT / builder.QUEUE_PATH).read_bytes())
    state = json.loads((builder.ROOT / builder.STATE_PATH).read_bytes())
    return builder.source_inputs(builder.ROOT, plan, state)


@pytest.fixture
def root(tmp_path, monkeypatch, actual_source):
    root = tmp_path / "repo"
    for path in builder.SOURCE_PATHS.values():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    entries = [
        {"id": name, "config": "experiments/configs/" + name + ".toml"}
        for name in (builder.SOURCE_MAIN, builder.SOURCE_CURVE)
    ]
    plan = {"schema_version": 1, "deadline": "2026-10-06T23:00:00+09:00", "jobs": entries}
    state = {
        "deadline": plan["deadline"],
        "jobs": {
            entry["id"]: {
                "status": "succeeded",
                "config": entry["config"],
                "fingerprint": builder.fingerprint(entry),
                "run_dir": "original_source",
            }
            for entry in entries
        },
    }
    write_json(root / builder.QUEUE_PATH, plan)
    write_json(root / builder.STATE_PATH, state)
    monkeypatch.setattr(builder, "source_inputs", lambda *args: copy.deepcopy(actual_source))
    return root


def synthetic_row(case, thinking, own):
    decoded = ("calculation</think>\n" if thinking else "") + case["correct_answer"] + "<|im_end|>"
    raw = "<think>\n" + decoded if thinking else decoded
    reason, answer = split_qwen_thinking(raw)
    ids, generated, eos = [11, 12, 13], [19, 20], [20]
    response = QwenTextResponse(
        model_id=probe.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label="correct",
        input_tokens=3,
        output_tokens=2,
        elapsed_seconds=0.2,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=1 if thinking else 0,
    )
    return {
        **case,
        **json.loads(json.dumps(numeric_behavior_row(response))),
        "target_type": case["primary_type"],
        "decoded_generated_text": decoded,
        "thinking_open_tag_synthesized_from_prompt": thinking,
        "prompt_token_ids": ids,
        "generated_token_ids": generated,
        "eos_token_ids": eos,
        "ended_with_eos": True,
        "effective_generation_policy": builder.native.policy(thinking),
        "multimodal_text_content": False,
        "chat_template_messages": [
            {"role": "system", "content": probe.MAIN_SYSTEM},
            {"role": "user", "content": case["prompt"]},
        ],
        "legacy_textual_thinking_fallback_used": False,
        "hypothesized_foil_observed_this_run": False,
        "behavior_label": "correct",
        "captured_layers": [] if thinking else list(probe.LAYERS),
        "prefill_calls": {} if thinking else {str(k): 1 for k in own},
        "prefill_state_sha256": {}
        if thinking
        else {str(k): builder.native.tensor_sha256(v) for k, v in own.items()},
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
        "legacy_helper_truncated_flag": False,
        "truncation_policy": "actual_model_generation_config_EOS_no_token_changes",
        "applied_l55_sha256": None if thinking else builder.tensor_digest(own[55]),
    }


def collection(run, config, files, root):
    artifacts = run / "artifacts"
    contents = {
        p.name: p.read_bytes() for p in artifacts.iterdir() if p.name != "artifact_manifest.json"
    }
    name = config["run"]["name"]
    manifest = {
        "run_name": name,
        "job": probe.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {"name": k, "size": len(v), "sha256": builder.sha256(v)} for k, v in contents.items()
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    contents["artifact_manifest.json"] = (artifacts / "artifact_manifest.json").read_bytes()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for path, raw in contents.items():
            archive.writestr(path, raw)
    raw_archive = (run / "artifacts.zip").read_bytes()
    count = len(json.loads(contents["baselines.json"]))
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": builder.sha256(raw_archive),
            "archive_bytes": len(raw_archive),
            "json_files": {
                k: {"size": len(v), "sha256": builder.sha256(v)}
                for k, v in contents.items()
                if k.endswith(".json")
            },
            "baseline_rows": count,
            "intervention_rows": 0,
            "remote_file_manifest_available": True,
            "not_collected_from_full_manifest": [],
        },
    )
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete"},
    )
    write_json(
        run / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": True,
            "archive_sha256": builder.sha256(raw_archive),
        },
    )
    if not (run / "source.zip").exists():
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for path, raw in files.items():
                archive.writestr(path, raw)
            for path in builder.SOURCE_PATHS.values():
                archive.writestr(path, (root / path).read_bytes())


@pytest.fixture
def complete(root, monkeypatch):
    files, _ = builder.build_inputs(root)
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    source = json.loads(files[builder.BRIDGE_ASSET_PATH])
    config = builder.config_recipe(1, source, files[builder.ANCHOR_PATH], root)
    cases = probe.chunk_cases(probe.dataset(), 1)
    run = root / "results/runs" / ("20261006-180000_" + builder.name_for(1))
    (run / "artifacts").mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.config_path(1)])
    states = {
        c["case_id"]: {
            layer: torch.full((5120,), float(index + 1), dtype=torch.bfloat16)
            for layer in probe.LAYERS
        }
        for index, c in enumerate(cases)
    }
    rows = [synthetic_row(c, mode, states[c["case_id"]]) for mode in (False, True) for c in cases]
    expected = source["expected_weight_snapshot"]
    proof = {
        "model_id": probe.MODEL,
        "source_checkpoint_parameter_continuity_established": True,
        "named_parameter_snapshot": expected,
        "final_named_parameter_snapshot": copy.deepcopy(expected),
        "named_parameters_unchanged_after_generation": True,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "all_parameters_frozen": True,
        "raw_config_commit_hash": None,
        "HF_metadata_alone_used_as_weight_proof": False,
        "SAE_loaded": False,
    }
    values = {
        "startup_validation.json": builder.science.validate_startup_directory(run / "artifacts"),
        "config_snapshot.json": config,
        "cohort.json": probe.dataset(),
        "case_metadata.json": cases,
        "source_checkpoint.json": source,
        "model_proof.json": proof,
        "runtime.json": builder.runtime_recipe(config, proof),
        "baselines.json": rows,
        "responses.json": [],
        "summary.json": probe.behavior_summary(rows, cases, complete=True),
        "prompt_token_ids.json": {
            r["case_id"] + ("::ON" if r["enable_thinking"] else "::OFF"): r["prompt_token_ids"]
            for r in rows
        },
        "progress.json": {
            "stage": "complete",
            "completed": 64,
            "total": 64,
            "complete": True,
            "failed": False,
            "n_baselines": 64,
            "n_responses": 0,
            "off_captured_cases": 32,
            "elapsed_seconds": 1.0,
        },
    }
    for path, data in values.items():
        write_json(run / "artifacts" / path, data)
    (run / "artifacts/source_anchors.pt").write_bytes(files[builder.ANCHOR_PATH])
    torch.save(states, run / "artifacts/off_prefill_states.pt")
    torch.save({}, run / "artifacts/identity_states.pt")
    (run / "artifacts/job.log").write_text("DONE structural 27B screen: behavior 64/64\n")
    collection(run, config, files, root)
    monkeypatch.setattr(
        builder, "bridge_evidence", lambda *args: {"source_model_continuity_gate": True}
    )
    return root, run, config, files


def test_actual_readonly_source_chain_has_exact_four_and_parameter_snapshot(actual_source):
    source, anchors = actual_source
    assert [c["case_id"] for c in source["cases"]] == list(builder.CASE_IDS)
    assert source["expected_weight_snapshot"]["head_dtype"] == "torch.bfloat16"
    assert source["source_provenance"]["MAIN"]["archive_sha256"] == builder.MAIN_ARCHIVE
    assert source["source_provenance"]["strength"]["archive_sha256"] == builder.CURVE_ARCHIVE
    assert source["anchor_sha256"] == builder.sha256(anchors)


def test_actual_proposal_hashseed_independent_without_input_writes():
    command = (
        "import hashlib,json; "
        "from scripts import append_greedy_structural_numeric_screen_27b_20261006 as b; "
        "files,jobs=b.build_inputs(); "
        "print(hashlib.sha256(b.encoded({'files':{k:b.sha256(v) for k,v in files.items()},"
        "'jobs':jobs})).hexdigest())"
    )
    outputs = []
    for seed in (1, 97):
        task_environment = {
            **os.environ, "PYTHONHASHSEED": str(seed), "PYTHONDONTWRITEBYTECODE": "1"
        }
        result = subprocess.run(
            [sys.executable, "-B", "-c", command],
            cwd=builder.ROOT,
            env=task_environment,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        outputs.append(result.stdout.strip())
    assert outputs[0] == outputs[1] and len(outputs[0]) == 64


def test_pure_four_jobs_separate_eight_bridge_192_behavior(root):
    before = {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    files, jobs = builder.build_inputs(root)
    assert len(files) == 7 and len(jobs) == 4
    assert files[probe.ASSET_PATH] == probe.asset_bytes()
    assert [j["expected_generations"] for j in jobs] == [8, 64, 64, 64]
    assert sum(j["expected_generations"] for j in jobs) == 200
    assert jobs[0]["depends_on"] == [builder.SOURCE_MAIN, builder.SOURCE_CURVE]
    for chunk, entry in enumerate(jobs):
        config = tomllib.loads(files[builder.config_path(chunk)].decode())
        assert config["model"]["id"] == "Qwen/Qwen3.5-27B"
        assert "revision" not in config["model"]
        assert config["generation"]["thinking_modes"] == ([False] if chunk == 0 else [False, True])
        assert config["generation"]["seeds"] == [42] and config["generation"]["do_sample"] is False
        assert config["probe"]["layers"] == [47, 55, 63]
        assert config["probe"]["split_recipe"] == probe.SPLIT_RECIPE
        assert entry["max_attempts"] == 1
        assert entry["analysis"][0]["argv"][0] == builder.CPU_PYTHON
        if chunk:
            assert entry["depends_on"] == [probe.BRIDGE_NAME]
            assert entry["when"]["json_key"] == "signals.source_model_continuity_gate"
            assert entry["when"]["value"] == 1
    assert before == {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_prepare_default_pure_apply_append_idempotent_olddefinitions(root, monkeypatch):
    monkeypatch.setattr(builder, "validate_plan", lambda *args: None)
    queue = root / builder.QUEUE_PATH
    original = queue.read_bytes()
    assert builder.prepare(queue, root=root)["applied"] is False
    assert queue.read_bytes() == original and not (root / builder.BRIDGE_ASSET_PATH).exists()
    assert builder.prepare(queue, root=root, apply=True)["resulting_jobs"] == 6
    after = queue.read_bytes()
    builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == after
    assert json.loads(after)["jobs"][:2] == json.loads(original)["jobs"]
    path = root / builder.config_path(1)
    path.write_bytes(path.read_bytes() + b"# changed\n")
    with pytest.raises(ValueError, match="same_name"):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == after


def test_full_actual_json_PT_CRC_audit_and_descriptive_analysis(complete):
    root, run, _, _ = complete
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == "verified_complete_27B_structural_screen"
    assert proof["source_model_continuity_gate"] is True
    assert proof["feature_selection_allowed"] is False
    analysis = builder.analyze_run(run, root=root)
    assert analysis["counts"]["generated_responses"] == 64
    assert analysis["signals"]["feature_candidates"] == analysis["signals"]["causal_rescues"] == 0


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("progress.json", "completed", 64.0),
        ("progress.json", "complete", False),
        ("progress.json", "total", 63),
        ("runtime.json", "hidden_width", 4096),
        ("runtime.json", "layers", [15, 23, 27, 31]),
        ("runtime.json", "model_id", "Qwen/Qwen3.5-9B"),
        ("runtime.json", "feature_selection_allowed", True),
        ("summary.json", "qualified_development_pairs", 99),
        ("model_proof.json", "named_parameters_unchanged_after_generation", 1),
        ("model_proof.json", "source_checkpoint_parameter_continuity_established", False),
        ("model_proof.json", "HF_metadata_alone_used_as_weight_proof", True),
        ("model_proof.json", "head_dtype", "torch.float32"),
        ("model_proof.json", "raw_config_commit_hash", "https://private.invalid/token"),
    ],
)
def test_full_crypto_rehashed_semantic_mutations_rejected(complete, file, key, value):
    root, run, config, files = complete
    path = run / "artifacts" / file
    body = json.loads(path.read_bytes())
    body[key] = value
    write_json(path, body)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize(
    "key,value",
    [
        ("condition", "clean"),
        ("split", "discovery"),
        ("correct_answer", "999"),
        ("model_id", "Qwen/Qwen3.5-9B"),
        ("seed", True),
        ("reasoning_tokens", 0.0),
        ("elapsed_seconds", -1),
        ("elapsed_seconds", float("nan")),
        ("captured_layers", []),
        ("prefill_calls", {"47": True, "55": 1, "63": 1}),
        ("generated_token_ids", [20, 19]),
        ("ended_with_eos", False),
        ("legacy_textual_thinking_fallback_used", True),
        ("generation_reused_noop", True),
        ("applied_l55_sha256", "wrong"),
        ("legacy_helper_truncated_flag", 0),
    ],
)
def test_actual_row_policy_state_raw_numeric_mutations_rejected(complete, key, value):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    rows[0][key] = value
    write_json(path, rows)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "dtype", "shape", "foreign"])
def test_exact_actual_32_OFF_three_layers_and_64_matrix(complete, mutation):
    root, run, config, files = complete
    if mutation in ("missing", "duplicate"):
        path = run / "artifacts/baselines.json"
        rows = json.loads(path.read_bytes())
        rows.pop() if mutation == "missing" else rows.__setitem__(-1, copy.deepcopy(rows[0]))
        write_json(path, rows)
    else:
        path = run / "artifacts/off_prefill_states.pt"
        states = torch.load(path, weights_only=True)
        cid = next(iter(states))
        if mutation == "dtype":
            states[cid][55] = states[cid][55].float()
        elif mutation == "shape":
            states[cid][55] = states[cid][55][:4096]
        else:
            states[cid][15] = states[cid].pop(47)
        torch.save(states, path)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize(
    "key,value",
    [
        ("scope", "critical"),
        ("archive_bytes", 1.0),
        ("baseline_rows", 64.0),
        ("intervention_rows", False),
    ],
)
def test_full_receipt_typed_raw_denominator_required(complete, key, value):
    root, run, _, _ = complete
    path = run / "collection_receipt.json"
    receipt = json.loads(path.read_bytes())
    receipt[key] = value
    write_json(path, receipt)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_missing_or_false_source_bridge_refuses_behavior_full(complete, monkeypatch):
    root, run, _, _ = complete
    monkeypatch.setattr(
        builder,
        "bridge_evidence",
        lambda *args: (_ for _ in ()).throw(ValueError("missing bridge")),
    )
    with pytest.raises(ValueError, match="missing bridge"):
        builder.audit_run(run, root=root)


def test_source_checkpoint_parameter_hash_tamper_after_receipt_rehash(complete):
    root, run, config, files = complete
    path = run / "artifacts/model_proof.json"
    proof = json.loads(path.read_bytes())
    proof["named_parameter_snapshot"]["non_head_weights_sha256"] = "0" * 64
    write_json(path, proof)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_pending_completed_source_gate_rejected_in_real_helper(root):
    plan = json.loads((root / builder.QUEUE_PATH).read_bytes())
    state = json.loads((root / builder.STATE_PATH).read_bytes())
    state["jobs"][builder.SOURCE_MAIN]["status"] = "running"
    with pytest.raises(ValueError, match="completed_frozen"):
        builder.completed_source(root, plan, state, builder.SOURCE_MAIN, builder.MAIN_RUN)


@pytest.fixture
def complete_bridge(complete):
    root, run, _, files = complete
    source = json.loads(files[builder.BRIDGE_ASSET_PATH])
    config = builder.config_recipe(0, source, files[builder.ANCHOR_PATH], root)
    anchors = torch.load(root / builder.ANCHOR_PATH, weights_only=True)
    proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    # Build a separate complete original-source matrix, not a behavior subset.
    run = root / "results/runs" / ("20261006-180001_" + probe.BRIDGE_NAME)
    (run / "artifacts").mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.config_path(0)])
    states = {
        case["case_id"]: {
            layer: anchors["states"][case["case_id"]].clone() for layer in probe.LAYERS
        }
        for case in source["cases"]
    }
    rows = []
    for case in source["cases"]:
        for arm in ("baseline", "identity"):
            row = synthetic_row(case, False, states[case["case_id"]])
            raw = case["source_raw_text"]
            reason, answer = split_qwen_thinking(raw)
            lure_case = builder.native.LureCase(
                case["case_id"],
                case["primary_type"],
                case["prompt"],
                case["correct_answer"],
                case["lure_answer"],
            )
            ids = case["source_prompt_token_ids"]
            response = QwenTextResponse(
                model_id=probe.MODEL,
                case_id=case["case_id"],
                family=case["primary_type"],
                enable_thinking=False,
                prompt=case["prompt"],
                correct_answer=case["correct_answer"],
                lure_answer=case["lure_answer"],
                raw_text=raw,
                thinking=reason,
                answer=answer,
                answer_label=classify_lure_answer(answer, lure_case),
                input_tokens=len(ids),
                output_tokens=2,
                elapsed_seconds=0.2,
                seed=42,
                hit_max_tokens=False,
                reasoning_tokens=0,
            )
            row.update(json.loads(json.dumps(numeric_behavior_row(response))))
            observed = row["valid_complete_answer"] and row["answer_label"] == "lure"
            row.update(
                arm=arm,
                source_continuity_matched=True,
                source_first_token_logits=case["source_first_token_logits"],
                raw_text=raw,
                decoded_generated_text=raw,
                prompt_token_ids=ids,
                hypothesized_foil_observed_this_run=observed,
                behavior_label="hypothesized_foil" if observed else row["answer_label"],
            )
            rows.append(row)
    values = {
        "startup_validation.json": builder.science.validate_startup_directory(run / "artifacts"),
        "config_snapshot.json": config,
        "cohort.json": probe.dataset(),
        "case_metadata.json": source["cases"],
        "source_checkpoint.json": source,
        "model_proof.json": proof,
        "runtime.json": builder.runtime_recipe(config, proof),
        "baselines.json": rows,
        "responses.json": [],
        "summary.json": builder.bridge_summary(rows, complete=True, source_gate=True),
        "prompt_token_ids.json": {
            r["case_id"] + "::" + r["arm"]: r["prompt_token_ids"] for r in rows
        },
        "progress.json": {
            "stage": "complete",
            "completed": 8,
            "total": 8,
            "complete": True,
            "failed": False,
            "n_baselines": 8,
            "n_responses": 0,
            "off_captured_cases": 4,
            "elapsed_seconds": 1.0,
        },
    }
    for path, value in values.items():
        write_json(run / "artifacts" / path, value)
    (run / "artifacts/source_anchors.pt").write_bytes(files[builder.ANCHOR_PATH])
    torch.save(states, run / "artifacts/off_prefill_states.pt")
    torch.save(copy.deepcopy(states), run / "artifacts/identity_states.pt")
    (run / "artifacts/job.log").write_text("DONE structural 27B screen: source bridge 8/8\n")
    collection(run, config, files, root)
    return root, run, config, files


def test_full_source_bridge_has_exact8_originalprefix_h0_raw_logit_gate(complete_bridge):
    root, run, _, _ = complete_bridge
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == "verified_complete_source_model_continuity_bridge"
    assert proof["summary"]["source_model_continuity_gate"] is True
    analysis = builder.analyze_run(run, root=root)
    assert analysis["counts"]["generated_responses"] == 8
    assert analysis["signals"]["source_model_continuity_gate"] == 1
    assert analysis["signals"]["feature_candidates"] == analysis["signals"]["causal_rescues"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "raw", "prefix", "first_logits", "h0", "identity", "arm", "thinking", "gate",
        "duplicate", "identity_generated_ids", "identity_EOS",
    ],
)
def test_original_source_bridge_cannot_promote_wrong_prefix_state_or_outputs(
    complete_bridge, mutation
):
    root, run, config, files = complete_bridge
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    if mutation == "raw":
        rows[0]["raw_text"] = "999"
    elif mutation == "prefix":
        rows[0]["prompt_token_ids"][0] += 1
    elif mutation == "first_logits":
        rows[0]["source_first_token_logits"]["correct_first_logit"] += 1
    elif mutation in ("h0", "identity"):
        tensor_path = (
            run
            / "artifacts"
            / ("off_prefill_states.pt" if mutation == "h0" else "identity_states.pt")
        )
        states = torch.load(tensor_path, weights_only=True)
        states[rows[0]["case_id"]][55][0] += 1
        torch.save(states, tensor_path)
    elif mutation == "arm":
        rows[0]["arm"] = "fixed_alpha1"
    elif mutation == "thinking":
        rows[0]["enable_thinking"] = True
    elif mutation == "gate":
        rows[0]["source_continuity_matched"] = 1
    elif mutation == "identity_generated_ids":
        rows[1]["generated_token_ids"][0] += 1
    elif mutation == "identity_EOS":
        rows[1]["eos_token_ids"].append(99)
    else:
        rows[-1] = copy.deepcopy(rows[0])
    write_json(path, rows)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_actual_bridge_dependency_requires_FULL_gate_and_fingerprint(complete_bridge, monkeypatch):
    root, run, config, _ = complete_bridge
    # Restore the real reader after the behavior fixture's dependency mock.
    function = ORIGINAL_BRIDGE_EVIDENCE
    entry = {"id": probe.BRIDGE_NAME, "config": builder.config_path(0)}
    plan = json.loads((root / builder.QUEUE_PATH).read_bytes())
    plan["jobs"].append(entry)
    state = json.loads((root / builder.STATE_PATH).read_bytes())
    state["jobs"][probe.BRIDGE_NAME] = {
        "status": "succeeded",
        "fingerprint": builder.fingerprint(entry),
        "config": builder.config_path(0),
        "run_dir": str(run),
    }
    proof = function(root, plan, state)
    assert proof["source_model_continuity_gate"] is True
    state["jobs"][probe.BRIDGE_NAME]["status"] = "pending"
    with pytest.raises(ValueError, match="Completed_27B"):
        function(root, plan, state)


def test_queue_and_completed_source_cas_fail_before_writes(root, monkeypatch):
    queue = root / builder.QUEUE_PATH
    original = builder.build_inputs
    calls = 0

    def changed(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        if calls == 2:
            state = json.loads((root / builder.STATE_PATH).read_bytes())
            state["jobs"][builder.SOURCE_MAIN]["fingerprint"] = "changed"
            write_json(root / builder.STATE_PATH, state)
        return result

    monkeypatch.setattr(builder, "build_inputs", changed)
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="source identity changed"):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before
    assert not (root / builder.BRIDGE_ASSET_PATH).exists()
