"""Frozen proposal/CAS and full typed artifact audit, using temporary CPU fixtures."""

import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs import greedy_structural_numeric_screen_v2 as screen
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.generation import QwenTextResponse, split_qwen_thinking
from scripts import append_greedy_structural_numeric_screen_v2_20261006 as builder


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf8")


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "repo"
    for path in (
        builder.JOB_PATH,
        builder.BUILDER_PATH,
        builder.NATIVE_HELPER_PATH,
        builder.LOADER_PATH,
        screen.SCIENCE_JOB_PATH,
        screen.SCIENCE_BUILDER_PATH,
        screen.BOOTSTRAP_PATH,
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    queue = root / builder.QUEUE_PATH
    write_json(queue, {"schema_version": 1, "jobs": []})
    return root


def test_proposal_is_pure_four_files_three_chunks_exact_global_inventory(root):
    before = {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    files, jobs = builder.build_inputs(root)
    assert len(files) == 4 and len(jobs) == 3
    assert files[screen.ASSET_PATH] == screen.asset_bytes()
    all_ids = []
    for chunk, job in enumerate(jobs, 1):
        config = tomllib.loads(files[builder.config_path(chunk)].decode())
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["seeds"] == [42]
        assert config["generation"]["thinking_modes"] == [False, True]
        assert config["probe"]["split_recipe"] == screen.SPLIT_RECIPE
        assert job["expected_generations"] == 64
        assert job["max_attempts"] == 1
        assert job["analysis"][0]["argv"][0] == builder.CPU_PYTHON
        assert "--audit-run" in job["analysis"][0]["argv"]
        assert "--analyze-run" in job["analysis"][1]["argv"]
        assert "depends_on" not in job
        all_ids.extend(c["case_id"] for c in screen.chunk_cases(screen.dataset(), chunk))
    assert len(all_ids) == len(set(all_ids)) == 96
    assert sum(j["expected_generations"] for j in jobs) == 192
    assert before == {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_prepare_default_pure_and_apply_append_immutable(root, monkeypatch):
    monkeypatch.setattr(builder, "validate_plan", lambda *a: None)
    queue = root / builder.QUEUE_PATH
    before = queue.read_bytes()
    assert builder.prepare(queue, root=root)["applied"] is False
    assert queue.read_bytes() == before
    assert not (root / screen.ASSET_PATH).exists()
    result = builder.prepare(queue, root=root, apply=True)
    assert result["resulting_jobs"] == 3
    old = queue.read_bytes()
    builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == old
    config = root / builder.config_path(1)
    config.write_bytes(config.read_bytes() + b"# drift\n")
    with pytest.raises(ValueError, match="Existing_same_name"):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == old


def test_queue_cas_mutation_refused(root, monkeypatch):
    queue = root / builder.QUEUE_PATH
    original = builder.build_inputs
    calls = 0

    def changed(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        if calls == 2:
            queue.write_text('{"jobs": [], "new_owner": true}')
        return result

    monkeypatch.setattr(builder, "build_inputs", changed)
    with pytest.raises(ValueError, match="CAS_changed"):
        builder.prepare(queue, root=root, apply=True)
    assert not (root / screen.ASSET_PATH).exists()


def synthetic_row(case, thinking, own):
    decoded = ("calculation</think>\n" if thinking else "") + case["correct_answer"] + "<|im_end|>"
    raw = "<think>\n" + decoded if thinking else decoded
    reasoning, answer = split_qwen_thinking(raw)
    ids, generated, eos = [11, 12, 13], [19, 20], [20]
    response = QwenTextResponse(
        model_id=builder.native.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reasoning,
        answer=answer,
        answer_label="correct",
        input_tokens=3,
        output_tokens=2,
        elapsed_seconds=0.2,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=1 if thinking else 0,
    )
    scored = json.loads(json.dumps(numeric_behavior_row(response)))
    return {
        **case,
        **scored,
        "enable_thinking": thinking,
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
            {"role": "system", "content": screen.MAIN_SYSTEM},
            {"role": "user", "content": case["prompt"]},
        ],
        "legacy_textual_thinking_fallback_used": False,
        "hypothesized_foil_observed_this_run": False,
        "behavior_label": "correct",
        "captured_layers": [] if thinking else list(builder.native.LAYERS),
        "prefill_calls": {} if thinking else {str(k): 1 for k in own},
        "prefill_state_sha256": {}
        if thinking
        else {str(k): builder.native.tensor_sha256(v) for k, v in own.items()},
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
    }


def collection(run, config, files, root):
    artifacts = run / "artifacts"
    contents = {
        p.name: p.read_bytes() for p in artifacts.iterdir() if p.name != "artifact_manifest.json"
    }
    name = config["run"]["name"]
    manifest = {
        "run_name": name,
        "job": screen.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {"name": k, "size": len(v), "sha256": builder.sha256(v)} for k, v in contents.items()
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    contents["artifact_manifest.json"] = (artifacts / "artifact_manifest.json").read_bytes()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for path, data in contents.items():
            archive.writestr(path, data)
    archive = (run / "artifacts.zip").read_bytes()
    json_proofs = {
        k: {"size": len(v), "sha256": builder.sha256(v)}
        for k, v in contents.items()
        if k.endswith(".json")
    }
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": builder.sha256(archive),
            "archive_bytes": len(archive),
            "json_files": json_proofs,
            "baseline_rows": 64,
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
            "archive_sha256": builder.sha256(archive),
        },
    )
    if not (run / "source.zip").exists():
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for path, data in files.items():
                archive.writestr(path, data)
            for path in (
                builder.JOB_PATH,
                builder.BUILDER_PATH,
                builder.NATIVE_HELPER_PATH,
                builder.LOADER_PATH,
                screen.SCIENCE_JOB_PATH,
                screen.SCIENCE_BUILDER_PATH,
                screen.BOOTSTRAP_PATH,
            ):
                archive.writestr(path, (root / path).read_bytes())


@pytest.fixture
def complete(root, monkeypatch):
    files, _ = builder.build_inputs(root)
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    config = builder.config_recipe(1, root)
    run = root / "results/runs" / ("20261006-170000_" + builder.name_for(1))
    (run / "artifacts").mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.config_path(1)])
    cases = screen.chunk_cases(screen.dataset(), 1)
    states = {
        c["case_id"]: {
            layer: torch.full((4096,), float(i + 1), dtype=torch.bfloat16)
            for layer in builder.native.LAYERS
        }
        for i, c in enumerate(cases)
    }
    rows = [
        synthetic_row(c, thinking, states[c["case_id"]])
        for thinking in (False, True)
        for c in cases
    ]
    values = {
        "startup_validation.json": screen.validate_startup_directory(run / "artifacts"),
        "config_snapshot.json": config,
        "cohort.json": screen.dataset(),
        "case_metadata.json": cases,
        "model_proof.json": {"fixture_verified_proof": True},
        "runtime.json": builder.runtime_recipe(config, {"fixture_verified_proof": True}),
        "baselines.json": rows,
        "responses.json": [],
        "summary.json": screen.summary(rows, cases, complete=True),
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
    torch.save(states, run / "artifacts/off_prefill_states.pt")
    (run / "artifacts/job.log").write_text(
        "DONE structural numeric screen: 64 actual generations; 32 OFF four-layer captures\n"
    )
    collection(run, config, files, root)
    monkeypatch.setattr(
        builder.native,
        "validate_model_proof",
        lambda proof: (
            proof == {"fixture_verified_proof": True} or (_ for _ in ()).throw(ValueError("proof"))
        ),
    )
    return root, run, config, files


def test_full_archive_audit_and_analysis_descriptive(complete):
    root, run, _, _ = complete
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == "verified_complete_development_structural_screen"
    assert proof["feature_selection_allowed"] is False
    result = builder.analyze_run(run, root=root)
    assert result["counts"]["generated_responses"] == 64
    assert result["signals"]["feature_candidates"] == 0
    assert result["signals"]["behavior_discovery_qualified_pairs"] == 0
    assert (run / "analysis.json").exists()


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("progress.json", "completed", 64.0),
        ("progress.json", "complete", False),
        ("progress.json", "total", 63),
        ("runtime.json", "head_dtype", "torch.float32"),
        ("runtime.json", "modes", [False]),
        ("runtime.json", "feature_selection_allowed", True),
        ("runtime.json", "seeds", [True]),
        ("model_proof.json", "fixture_verified_proof", False),
        ("summary.json", "qualified_development_pairs", 99),
    ],
)
def test_semantic_typed_metadata_tamper_rejected_after_rehash(complete, file, key, value):
    root, run, config, files = complete
    path = run / "artifacts" / file
    data = json.loads(path.read_bytes())
    data[key] = value
    write_json(path, data)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize(
    "key,value",
    [
        ("condition", "clean"),
        ("split", "discovery"),
        ("correct_answer", "999"),
        ("seed", True),
        ("reasoning_tokens", 0.0),
        ("elapsed_seconds", -1),
        ("elapsed_seconds", float("nan")),
        ("captured_layers", []),
        ("prefill_calls", {"15": True, "23": 1, "27": 1, "31": 1}),
        ("generated_token_ids", [20, 19]),
        ("ended_with_eos", False),
        ("effective_generation_policy", {"do_sample": True}),
        ("hypothesized_foil_observed_this_run", True),
        ("raw_text", "0"),
        ("generation_reused_noop", True),
        ("designated_foil_is_behaviorally_validated_lure", True),
    ],
)
def test_row_mutation_rejected_all_denominators_preserved(complete, key, value):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    rows[0][key] = value
    write_json(path, rows)
    collection(run, config, files, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_missing_duplicate_or_foreign_matrix_rows_rejected(complete):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    rows[-1] = copy.deepcopy(rows[0])
    write_json(path, rows)
    collection(run, config, files, root)
    with pytest.raises(ValueError, match="duplicate"):
        builder.audit_run(run, root=root)


def test_wrong_actual_hidden_tensor_rejected_even_rehashed(complete):
    root, run, config, files = complete
    path = run / "artifacts/off_prefill_states.pt"
    states = torch.load(path, weights_only=True)
    first = next(iter(states))
    states[first][15] = states[first][15].float()
    torch.save(states, path)
    collection(run, config, files, root)
    with pytest.raises(ValueError, match="BF16_actual"):
        builder.audit_run(run, root=root)


def test_changed_archive_crc_sha_and_source_input_rejected(complete):
    root, run, config, files = complete
    with zipfile.ZipFile(run / "source.zip", "a") as source:
        source.writestr("foreign.txt", "extra")
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(run / "source.zip", "a") as source:
            source.writestr(screen.ASSET_PATH, b"changed")
    with pytest.raises(ValueError, match="Uploaded"):
        builder.audit_run(run, root=root)


def test_loader_unverified_before_generation_blocks_all_later_stages(root, monkeypatch):
    from mindscopex_analysis import pinned_qwen35_9b

    files, _ = builder.build_inputs(root)
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.setattr(screen, "ROOT", root)
    monkeypatch.setattr(pinned_qwen35_9b, "load_verified_model", lambda *a, **k: (None, None, {}))
    monkeypatch.setattr(
        builder.native, "generate_case", lambda *a, **k: pytest.fail("Generation forbidden")
    )
    with pytest.raises(ValueError):
        screen.run(root / builder.config_path(1), root / "outputs")
    result = json.loads((root / "outputs" / builder.name_for(1) / "summary.json").read_bytes())
    assert result["status"] == "failed_structural_numeric_screen"
    assert result["total_generated_responses"] == 0 and result["planned_generations"] == 64


@pytest.mark.parametrize(
    "key,value",
    [
        ("scope", "critical"),
        ("archive_bytes", 1.0),
        ("baseline_rows", 64.0),
        ("intervention_rows", False),
        ("remote_file_manifest_available", False),
    ],
)
def test_full_receipt_typed_denominator_mutation_refused(complete, key, value):
    root, run, _, _ = complete
    path = run / "collection_receipt.json"
    data = json.loads(path.read_bytes())
    data[key] = value
    write_json(path, data)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize("value", [None, [], "not a row", True])
def test_nonobject_response_refused_as_safe_value_error(complete, value):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    rows[0] = value
    write_json(path, rows)
    collection(run, config, files, root)
    with pytest.raises(ValueError, match="row_object"):
        builder.audit_run(run, root=root)


def test_complete_invalid_final_answer_kept_in_denominator(complete):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    row = rows[0]
    case = {c["case_id"]: c for c in screen.chunk_cases(screen.dataset(), 1)}[row["case_id"]]
    decoded = case["correct_answer"] + " bananas<|im_end|>"
    reason, answer = split_qwen_thinking(decoded)
    response = QwenTextResponse(
        model_id=builder.native.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=False,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=decoded,
        thinking=reason,
        answer=answer,
        answer_label=builder.classify_lure_answer(
            answer,
            builder.native.LureCase(
                case_id=case["case_id"],
                family=case["primary_type"],
                prompt=case["prompt"],
                correct_answer=case["correct_answer"],
                lure_answer=case["lure_answer"],
            ),
        ),
        input_tokens=3,
        output_tokens=2,
        elapsed_seconds=0.2,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=0,
    )
    rescored = json.loads(json.dumps(numeric_behavior_row(response)))
    row.update(rescored, decoded_generated_text=decoded, behavior_label=rescored["answer_label"])
    assert row["valid_complete_answer"] is False
    write_json(path, rows)
    write_json(
        run / "artifacts/summary.json",
        screen.summary(rows, screen.chunk_cases(screen.dataset(), 1), complete=True),
    )
    collection(run, config, files, root)
    proof = builder.audit_run(run, root=root)
    assert proof["summary"]["total_generated_responses"] == 64
    assert proof["summary"]["invalid_numeric"] == 1


def test_complete_truncated_ON_response_is_not_silent_success_or_removed(complete):
    root, run, config, files = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    row = rows[32]
    case = {c["case_id"]: c for c in screen.chunk_cases(screen.dataset(), 1)}[row["case_id"]]
    decoded = "still calculating"
    raw = "<think>\n" + decoded
    reason, answer = split_qwen_thinking(raw)
    response = QwenTextResponse(
        model_id=builder.native.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=True,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=builder.classify_lure_answer(
            answer,
            builder.native.LureCase(
                case_id=case["case_id"],
                family=case["primary_type"],
                prompt=case["prompt"],
                correct_answer=case["correct_answer"],
                lure_answer=case["lure_answer"],
            ),
        ),
        input_tokens=3,
        output_tokens=4096,
        elapsed_seconds=0.2,
        seed=42,
        hit_max_tokens=True,
        reasoning_tokens=4096,
    )
    rescored = json.loads(json.dumps(numeric_behavior_row(response)))
    row.update(
        rescored,
        decoded_generated_text=decoded,
        behavior_label=rescored["answer_label"],
        generated_token_ids=[19] * 4096,
        ended_with_eos=False,
    )
    write_json(path, rows)
    write_json(
        run / "artifacts/summary.json",
        screen.summary(rows, screen.chunk_cases(screen.dataset(), 1), complete=True),
    )
    collection(run, config, files, root)
    proof = builder.audit_run(run, root=root)
    assert proof["summary"]["total_generated_responses"] == 64
    assert proof["summary"]["truncated"] == 1
    assert proof["summary"]["invalid_numeric"] == 1
    assert proof["summary"]["qualified_development_pairs"] == 0


def test_v2_recipe_changes_only_startup_identity_and_source_provenance():
    from scripts import append_greedy_structural_numeric_screen_20261006 as original

    before = original.config_recipe(1)
    current = builder.config_recipe(1)
    for section in ("model", "generation", "probe", "diagnostic", "colab", "remote"):
        assert current[section] == before[section]
    assert current["provenance"]["cohort_sha256"] == before["provenance"]["cohort_sha256"]
    assert current["run"]["name"] != before["run"]["name"]
    assert current["run"]["job"] == screen.JOB
    assert current["startup"] == screen.STARTUP_CONTRACT


def test_original_scientific_source_tamper_blocks_proposal(root):
    path = root / screen.SCIENCE_JOB_PATH
    path.write_bytes(path.read_bytes() + b"# science changed\n")
    with pytest.raises(ValueError, match="scientific_source_or_bootstrap"):
        builder.build_inputs(root)


def test_bootstrap_source_tamper_blocks_proposal(root):
    path = root / screen.BOOTSTRAP_PATH
    path.write_bytes(path.read_bytes() + b"# startup changed\n")
    with pytest.raises(ValueError, match="scientific_source_or_bootstrap"):
        builder.build_inputs(root)


@pytest.mark.parametrize("mutation", ["reused", "size", "allowed", "unknown"])
def test_startup_receipt_tamper_rejected_after_full_rehash(complete, mutation):
    root, run, config, files = complete
    path = run / "artifacts/startup_validation.json"
    receipt = json.loads(path.read_bytes())
    if mutation == "reused":
        receipt["existing_scientific_checkpoint_reused"] = True
    elif mutation == "size":
        receipt["preexisting_files"] = [
            {"name": "job.log", "size_bytes": 0.0, "sha256": screen.EMPTY_SHA}
        ]
    elif mutation == "allowed":
        receipt["contract"]["allowed_preexisting_regular_files"] = ["baselines.json"]
    else:
        receipt["preexisting_files"] = [
            {"name": "baselines.json", "size_bytes": 0, "sha256": screen.EMPTY_SHA}
        ]
    write_json(path, receipt)
    collection(run, config, files, root)
    with pytest.raises(ValueError, match="startup_only_receipt"):
        builder.audit_run(run, root=root)


def test_actual_bootstrap_empty_log_reaches_loader_not_overwrite_guard(root, monkeypatch):
    from mindscopex_analysis import pinned_qwen35_9b

    files, _ = builder.build_inputs(root)
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.setattr(screen, "ROOT", root)
    output = root / "outputs" / builder.name_for(1)
    output.mkdir(parents=True)
    (output / "job.log").write_bytes(b"")
    reached = []

    def loader(*args, **kwargs):
        reached.append(True)
        raise ValueError("Deliberate_CPU_only_loader_stop")

    monkeypatch.setattr(pinned_qwen35_9b, "load_verified_model", loader)
    with pytest.raises(ValueError, match="CPU_only_loader_stop"):
        screen.run(root / builder.config_path(1), root / "outputs")
    assert reached == [True]
    receipt = json.loads((output / "startup_validation.json").read_bytes())
    assert receipt["preexisting_files"] == [
        {"name": "job.log", "size_bytes": 0, "sha256": screen.EMPTY_SHA}
    ]
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["total_generated_responses"] == 0
    assert summary["job"] == screen.JOB
