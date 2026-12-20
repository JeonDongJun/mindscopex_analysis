"""CPU-only budget adapter and full artifact protocol tests; no GPU evidence."""

import json
import shutil
import zipfile
from copy import deepcopy

import pytest

from experiments.jobs import targeted_multimodel_behavior_v2 as original
from experiments.jobs import trap_readability_behavior_20261031 as worker
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from experiments.runners.collect_artifacts import make_source_archive
from mindscopex_analysis.generation import QwenTextResponse
from scripts import prepare_trap_readability_jobs_20261031 as prepare
from scripts import report_trap_readability_pilot_20261031 as report


def test_budget_adapter_changes_validator_and_actual_policy_without_mutating_original():
    assert original.JOB == "targeted_multimodel_behavior_v2"
    assert original.native.policy(True)["max_new_tokens"] == 4096
    assert worker.private.native.policy(True)["max_new_tokens"] == 512
    assert worker.private.native.policy(False)["max_new_tokens"] == 64
    assert prepare.SYSTEM == worker.SYSTEM and prepare.SUFFIX == worker.SUFFIX
    assert prepare.FROZEN_SOURCES == worker.FROZEN_SOURCES


def test_all_real_model_configs_validate_same_frozen_inputs_and_on512():
    asset = json.loads((prepare.ROOT / prepare.asset_path(0)).read_bytes())
    signatures = []
    for size in prepare.MODELS:
        for chunk in (1, 2):
            config = prepare.build_config(size, chunk)
            cases = worker.config_contract(config, asset)
            assert len(cases) == 32
            assert len({c["pair_id"] for c in cases}) == 16
            signatures.append((chunk, config["provenance"]["cohort_sha256"]))
            config["generation"]["thinking_max_new_tokens"] = 4096
            with pytest.raises(ValueError, match="OFF64_ON512"):
                worker.config_contract(config, asset)
    assert len(set(signatures)) == 2


def test_real_behavior_job_runs_each_chunk_case_once_in_each_mode_without_retry(
    tmp_path, monkeypatch
):
    """Only HF/model generation boundaries are replaced; original job loop persists."""
    config = prepare.build_config("2b", 1)
    config_path = tmp_path / "CPU_fixture.toml"
    config_path.write_text(prepare.render(config), encoding="utf-8")
    calls = []

    def generate(model, processor, case, model_id, layers):
        raise AssertionError("Wrong_fake_generation_signature")

    def actual_boundary(model, processor, case, thinking, model_id, layers):
        calls.append(
            (case["case_id"], thinking, worker.private.native.policy(thinking)["max_new_tokens"])
        )
        return response(case, thinking, model_id), {}

    monkeypatch.setattr(worker.private, "generate_case", actual_boundary)
    monkeypatch.setattr(
        worker.private,
        "load_model",
        lambda *args: (object(), object(), {"CPU_TEST_ONLY_NOT_REAL_MODEL_PROOF": True}),
    )
    worker.run(config_path, tmp_path / "outputs")
    assert len(calls) == len(set((cid, mode) for cid, mode, _ in calls)) == 64
    assert [budget for _, mode, budget in calls if mode] == [512] * 32
    assert [budget for _, mode, budget in calls if not mode] == [64] * 32
    destination = tmp_path / "outputs" / config["run"]["name"]
    assert json.loads((destination / "progress.json").read_bytes())["complete"] is True
    assert len(json.loads((destination / "baselines.json").read_bytes())) == 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def response(case, mode, model_id, *, truncate=False):
    label = (
        case["lure_answer"] if not mode and case["condition"] == "trap" else case["correct_answer"]
    )
    raw = "<think>Compute the specified relation.</think>\n" + label if mode else label
    raw += "<|im_end|>"
    thinking, answer = report.split_thinking(raw)
    generated = list(range(1, 513)) if truncate else [1, 2, 3, 999]
    answer_label = "lure" if not mode and case["condition"] == "trap" else "correct"
    value = QwenTextResponse(
        model_id=model_id,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=mode,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=thinking,
        answer=answer,
        answer_label=answer_label,
        input_tokens=3,
        output_tokens=len(generated),
        elapsed_seconds=0.25,
        seed=42,
        hit_max_tokens=truncate,
        reasoning_tokens=1 if mode else 0,
    )
    scored = numeric_behavior_row(value)
    row = {
        **case,
        **scored,
        "decoded_generated_text": raw,
        "prompt_token_ids": [50, 51, 52],
        "generated_token_ids": generated,
        "eos_token_ids": [999],
        "ended_with_eos": not truncate,
        "thinking_open_tag_synthesized_from_prompt": False,
        "legacy_textual_thinking_fallback_used": False,
        "effective_generation_policy": worker.private.native.policy(mode),
        "behavior_label": "hypothesized_foil" if answer_label == "lure" else scored["answer_label"],
        "hypothesized_foil_observed_this_run": answer_label == "lure" and not truncate,
        "first_head_logits": {
            "capture_count": 1,
            "head_logits_dtype": "torch.bfloat16",
            "correct_first_logit": 0.1,
            "lure_first_logit": 0.2,
            "global_max_logit": 0.2,
        },
        "first_head_input_sha256": "a" * 64,
        "first_head_input_capture_count": 1,
        "generation_calls": 1,
        "captured_residual_layers": [],
        "residual_sha256": {},
        "generation_reused_noop": False,
        "use_cache": True,
        "max_retries": 0,
    }
    return json.loads(json.dumps(row))


def test_independent_on_and_off_score_rejects_budget_pollution_and_keeps_truncation():
    asset = json.loads((prepare.ROOT / prepare.asset_path(0)).read_bytes())
    case = worker.chunk_cases(asset, 1)[0]
    for mode in (False, True):
        row = response(case, mode, "Qwen/Qwen3.5-2B")
        report.score_row(row, case)
        row["effective_generation_policy"]["max_new_tokens"] = 4096
        with pytest.raises(ValueError, match="OFF64_ON512"):
            report.score_row(row, case)
    row = response(case, True, "Qwen/Qwen3.5-2B", truncate=True)
    assert report.score_row(row, case) == "truncated"


def full_protocol_fixture(tmp_path):
    """Fake transport/model receipts stay inside tmp_path; never production results."""
    root = tmp_path / "CPU_TEST_ONLY_NOT_REAL_GPU"
    config = prepare.build_config("2b", 1)
    relative_files = [
        prepare.asset_path(0),
        prepare.MANIFEST,
        prepare.BUILDER,
        config["provenance"]["job_source_path"],
        *prepare.FROZEN_SOURCES,
    ]
    for relative in relative_files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prepare.ROOT / relative, path)
    config_path = root / "experiments/configs" / (config["run"]["name"] + ".toml")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(prepare.render(config), encoding="utf-8")
    run = root / "results/runs" / ("CPU_TEST_" + config["run"]["name"])
    run.mkdir(parents=True)
    shutil.copyfile(config_path, run / "config.toml")
    source = make_source_archive(
        root,
        run / "source.zip",
        scoped_asset_directory="experiments/assets",
        required_scoped_assets=[prepare.asset_path(0), prepare.MANIFEST],
        asset_scope_job=prepare.JOB,
    )
    write_json(
        run / "source_upload_receipt.json",
        {
            "status": "verified_complete_source_upload",
            "source_sha256": report.sha(source.read_bytes()),
            "source_size_bytes": source.stat().st_size,
            "LOCAL_TEST_FIXTURE_NOT_REMOTE_UPLOAD": True,
            "remote_uploaded": False,
        },
    )
    asset = json.loads((root / prepare.asset_path(0)).read_bytes())
    cases = worker.config_contract(config, asset)
    model = json.loads((root / prepare.MANIFEST).read_bytes())["models"][config["model"]["id"]]
    rows = [response(c, mode, model["id"]) for mode in (False, True) for c in cases]
    proof = {
        "model_id": model["id"],
        "requested_revision": model["revision"],
        "config_sha256": model["config_sha256"],
        "verified_snapshot_shards": model["shards"],
        "head_dtype": "torch.bfloat16",
        "model_eval": True,
        "parameters_frozen": True,
        "quantization_applied": False,
        "CPU_or_disk_offload": False,
        "parameter_devices": {"cuda:0": 1},
        "gpu": [{"name": "CPU_TEST_FIXTURE_NOT_REAL_GPU"}],
        "torch_version": "TEST_ONLY",
        "native_consumed_files_attested": False,
    }
    values = {
        "config_snapshot.json": config,
        "cohort.json": asset,
        "case_metadata.json": cases,
        "model_manifest.json": model,
        "model_proof.json": proof,
        "responses.json": [],
        "baselines.json": rows,
        "summary.json": worker.behavior_summary(rows, cases, True),
        "progress.json": {
            "complete": True,
            "failed": False,
            "stage": "complete",
            "completed": 64,
            "total": 64,
        },
        "runtime.json": {
            "model_proof": proof,
            "generation": config["generation"],
            "generation_retries": 0,
            "feature_selection_performed": False,
        },
        "startup_validation.json": {"CPU_TEST_ONLY": True},
        "provenance_validation.json": {
            "cohort": {
                "sha256": report.sha((root / prepare.asset_path(0)).read_bytes()),
                "size_bytes": (root / prepare.asset_path(0)).stat().st_size,
            }
        },
        "prompt_token_ids.json": {
            r["case_id"] + ("::ON" if r["enable_thinking"] else "::OFF"): r["prompt_token_ids"]
            for r in rows
        },
    }
    for name, value in values.items():
        write_json(run / "artifacts" / name, value)
    (run / "artifacts/prefill_states.pt").write_bytes(b"CPU_FIXTURE_NOT_REAL_MODEL_STATES")
    (run / "artifacts/job.log").write_text("CPU protocol fixture only", encoding="utf-8")
    seal_full(run, config)
    return root, run


def seal_full(run, config):
    out = run / "artifacts"
    manifest = {
        "run_name": config["run"]["name"],
        "job": prepare.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + config["run"]["name"],
        "files": [
            {"name": p.name, "size": p.stat().st_size, "sha256": report.sha(p.read_bytes())}
            for p in out.iterdir()
            if p.name != "artifact_manifest.json"
        ],
    }
    write_json(out / "artifact_manifest.json", manifest)
    archive = run / "artifacts.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in out.iterdir():
            zipped.write(path, path.name)
    digest = report.sha(archive.read_bytes())
    write_json(
        run / "collection_status.json",
        {
            "status": "collected",
            "compute_status": "validated_complete",
            "scope": "full",
            "crc_verified": True,
            "remote_sha256_verified": True,
            "sha256": digest,
            "remote_run_dir": manifest["remote_run_dir"],
        },
    )
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": digest,
            "archive_bytes": archive.stat().st_size,
            "not_collected_from_full_manifest": [],
            "json_files": {
                p.name: {"size": p.stat().st_size, "sha256": report.sha(p.read_bytes())}
                for p in out.glob("*.json")
            },
        },
    )
    write_json(
        run / "exec_status.json",
        {"returncode": 0, "failure_codes": [], "done_marker_seen": True, "archive_sha256": digest},
    )


def test_full_cpu_protocol_fixture_verifies_and_budget_contamination_is_rejected(tmp_path):
    root, run = full_protocol_fixture(tmp_path)
    result = report.audit_run(run, root=root)
    assert result["verified"], result
    assert result["metrics"]["OFF_lure_clean_correct"] == 16
    assert result["metrics"]["ON_recovered_pairs"] == 16
    assert result["whole_weight_continuity_verified"] is False
    assert result["causal_feature_proof"] is False
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    rows[-1]["effective_generation_policy"]["max_new_tokens"] = 4096
    write_json(run / "artifacts/baselines.json", rows)
    config = json.loads((run / "artifacts/config_snapshot.json").read_bytes())
    seal_full(run, config)
    broken = report.audit_run(run, root=root)
    assert not broken["verified"]
    assert broken["error_code"] == "Once_only_actual_OFF64_ON512_greedy_pilot"


def test_different_hardware_chunks_complete_operationally_but_never_pool_metrics(
    tmp_path, monkeypatch
):
    root, run = full_protocol_fixture(tmp_path)
    first = report.audit_run(run, root=root)
    assert first["verified"]
    second = deepcopy(first)
    second["chunk"] = 2
    second["hardware_stratum"] = {"gpu": [{"name": "OTHER_CPU_TEST_GPU"}], "torch": "TEST_ONLY"}
    one = "research_20261031_trap_readability_b00_c01_2b"
    two = "research_20261031_trap_readability_b00_c02_2b"
    entries = {"one": first, "two": second}
    monkeypatch.setattr(report, "audit_run", lambda path, **kwargs: entries[path])
    summary = report.summarize_batch(
        {"jobs": {one: {"run_dir": "one"}, two: {"run_dir": "two"}}}, batch_index=0
    )
    model = next(m for m in summary["models"] if m["model_id"] == first["model_id"])
    assert model["completed"] is True and model["completed_chunks"] == [1, 2]
    assert model["metrics"] is None and model["hardware_mixed_no_pool"] is True
    assert len(model["hardware_strata"]) == 2
