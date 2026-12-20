"""Pure proposals and CPU transport/matrix mutations; no live queue or GPU."""

from __future__ import annotations

import copy
import io
import json
import tomllib
import types
import zipfile
from pathlib import Path

import pytest
import torch
from test_sae_cached_type_preflight import sample_inputs

from experiments.jobs import sae_cached_type_preflight as job
from scripts import append_greedy_cached_type_preflight_20261006 as builder


def files_snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    _, asset, states = sample_inputs()
    stream = io.BytesIO()
    torch.save(states, stream)
    anchors = stream.getvalue()
    asset["anchor_sha256"] = job.digest(anchors)
    for name, source in (
        (builder.JOB_PATH, job.__file__),
        (builder.HELPER_PATH, job.original.__file__),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(source).read_bytes())
    source_cfg = "experiments/configs/source.toml"
    path = tmp_path / source_cfg
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'[run]\nname="source"\n')
    source_entry = {"id": job.SOURCE_JOB, "config": source_cfg}
    plan = {"jobs": [source_entry]}
    state = {
        "jobs": {
            job.SOURCE_JOB: {
                "status": "succeeded",
                "fingerprint": builder.fingerprint(source_entry),
                "config": source_cfg,
                "run_dir": "dummy",
                "finished_at": "2026-10-06T15:00:00+09:00",
            }
        }
    }
    monkeypatch.setattr(builder, "verified_source", lambda *_args: (copy.deepcopy(asset), anchors))
    return types.SimpleNamespace(
        root=tmp_path, asset=asset, states=states, anchors=anchors, plan=plan, state=state
    )


def test_four_layers_same68_source_freeze_no_writes_and_no_outcome_layer_selection(fixture):
    data = fixture
    before = files_snapshot(data.root)
    files, jobs = builder.build_inputs(data.root, data.plan, data.state)
    assert files_snapshot(data.root) == before
    assert len(files) == 6 and len(jobs) == 4
    assert [entry["prespecified_layer"] for entry in jobs] == [15, 23, 27, 31]
    assert files[builder.ANCHOR_PATH] == data.anchors
    for entry in jobs:
        assert entry["depends_on"] == [job.SOURCE_JOB]
        assert entry["timeout_seconds"] == 1800 and entry["min_remaining_seconds"] == 600
        assert entry["max_attempts"] == 1
        assert entry["expected_total_generated_responses"] == 136
        assert entry["expected_generated_baseline_responses"] == 0
        assert [step["timeout_seconds"] for step in entry["analysis"]] == [180, 180]
        config = tomllib.loads(files[entry["config"]].decode())
        assert config["generation"]["max_new_tokens"] == 64
        assert config["diagnostic"]["automatic_reuse_allowed"] is False
        assert config["sae"]["repo_id"] == job.original.SAE_REPO
        assert config["sae"]["revision"] == job.original.SAE_REVISION
    assert builder.build_inputs(data.root, data.plan, data.state)[0] == files


def test_default_prepare_does_not_write_assets_or_queue(fixture):
    data = fixture
    queue, state = data.root / "queue.json", data.root / "state.json"
    queue.write_bytes(builder.encoded(data.plan))
    state.write_bytes(builder.encoded(data.state))
    before = files_snapshot(data.root)
    result = builder.prepare(queue, state, root=data.root)
    assert result["applied"] is False and result["proposed_files"] == 6
    assert files_snapshot(data.root) == before


def test_existing_same_name_changed_asset_cannot_be_replaced(fixture):
    data = fixture
    target = data.root / builder.ASSET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed_existing"):
        builder.build_inputs(data.root, data.plan, data.state)
    assert target.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p, s: s["jobs"][job.SOURCE_JOB].update(status="running"),
        lambda p, s: s["jobs"][job.SOURCE_JOB].update(fingerprint="0" * 64),
        lambda p, s: s["jobs"][job.SOURCE_JOB].update(config="other.toml"),
        lambda p, s: p["jobs"].clear(),
        lambda p, s: p["jobs"].append(copy.deepcopy(p["jobs"][0])),
    ],
)
def test_source_cannot_be_partial_or_wrong_identity_before_full_audit(
    fixture,
    monkeypatch,
    mutation,
):
    data = fixture
    monkeypatch.undo()
    mutation(data.plan, data.state)
    with pytest.raises(ValueError, match="completed_source"):
        builder.verified_source(data.root, data.plan, data.state)


def test_source136_exact_full_proof_and_original_pt_bytes_are_reused(fixture, monkeypatch):
    data = fixture
    monkeypatch.undo()
    directory = data.root / "results/runs" / ("20261006-150000_" + job.SOURCE_JOB)
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True)
    directory.joinpath("config.toml").write_bytes(
        (data.root / data.plan["jobs"][0]["config"]).read_bytes()
    )
    directory.joinpath("collection_receipt.json").write_bytes(b'{"scope":"full"}')
    data.state["jobs"][job.SOURCE_JOB]["run_dir"] = directory.as_posix()
    for filename, value in {
        "case_metadata.json": data.asset["cases"],
        "baselines.json": data.asset["cached_baselines"]
        + [{**row, "enable_thinking": True} for row in data.asset["cached_baselines"]],
        "cohort.json": {"pairs": []},
        "runtime.json": {"frozen": True},
    }.items():
        artifacts.joinpath(filename).write_bytes(builder.encoded(value))
    artifacts.joinpath("off_prefill_states.pt").write_bytes(data.anchors)
    calls = []
    proof = {
        "model_proof": data.asset["source_model_proof"],
        "off_states_sha256": job.digest(data.anchors),
        "archive_sha256": "a" * 64,
        "source_zip_sha256": "b" * 64,
        "file_sha256": {"baselines.json": "c" * 64},
    }
    monkeypatch.setattr(
        builder.source_module,
        "audit_run",
        lambda *_a, **_k: calls.append(directory) or copy.deepcopy(proof),
    )
    monkeypatch.setattr(builder, "validate_model_proof", lambda _: True)
    source, raw = builder.verified_source(data.root, data.plan, data.state)
    assert calls == [directory]
    assert raw == data.anchors and source["cached_baselines"] == data.asset["cached_baselines"]
    assert source["source_provenance"]["source_archive_sha256"] == "a" * 64
    assert source["source_job_id"] == job.SOURCE_JOB


def test_actual_response_strict_parser_and_token_completion_recomputed():
    _, asset, _ = sample_inputs()
    case = asset["cases"][0]
    baseline = asset["cached_baselines"][0]
    from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
    from mindscopex_analysis.generation import QwenTextResponse

    response = QwenTextResponse(
        model_id=job.behavior.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=False,
        prompt=case["prompt"],
        correct_answer="1",
        lure_answer="2",
        raw_text="1",
        thinking="",
        answer="1",
        answer_label="correct",
        input_tokens=2,
        output_tokens=2,
        elapsed_seconds=1.0,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=0,
    )
    row = {
        **json.loads(json.dumps(numeric_behavior_row(response))),
        **case,
        "prompt_token_ids": [3, 4],
        "generated_token_ids": [1, 99],
        "eos_token_ids": [99],
        "effective_generation_policy": job.behavior.policy(False),
        "use_cache": True,
        "generation_reused_noop": False,
        "layer": 15,
        "evaluation_role": job.ROLE,
        "prefill_patch_count": 1,
        "applied_prefill_count": 1,
        "decoded_generated_text": "1",
        "ended_with_eos": True,
    }
    builder.validate_response(row, case, baseline, 15)
    for key, value in (
        ("answer_label", "lure"),
        ("valid_complete_answer", 1),
        ("hit_max_tokens", True),
        ("seed", True),
        ("prefill_patch_count", True),
        ("generated_token_ids", [99, 1]),
        ("reasoning_tokens", False),
    ):
        mutated = {**row, key: value}
        with pytest.raises(ValueError):
            builder.validate_response(mutated, case, baseline, 15)


@pytest.mark.parametrize(
    "actual,expected,passed",
    [
        ({"r2": 0.123456789000001}, {"r2": 0.123456789}, True),
        ({"r2": 0.1}, {"r2": 0.2}, False),
        ({"n": True}, {"n": 1}, False),
        ({"zero": 0}, {"zero": False}, False),
        ({"cos": None}, {"cos": None}, True),
        ({"cos": float("nan")}, {"cos": 0.1}, False),
    ],
)
def test_metric_roundoff_is_not_label_boolean_or_quality_acceptance(actual, expected, passed):
    assert builder.numeric_equal(actual, expected) is passed


def test_source_state_dtype_differences_not_hidden_by_torch_equal():
    first = torch.zeros(4096, dtype=torch.bfloat16)
    second = first.float()
    assert torch.equal(first, second)
    assert job.same_tensor(first, second) is False


@pytest.fixture
def complete_target(fixture, monkeypatch):
    """Real ZIP/manifest/JSON/PT bytes; only the external source/model proof is fake."""
    data = fixture
    from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
    from mindscopex_analysis.generation import QwenTextResponse

    run = data.root / "results/runs" / ("20261006-160000_" + job.name_for_layer(15))
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    source_run = data.root / "results/runs" / ("20261006-150000_" + job.SOURCE_JOB)
    source_artifacts = source_run / "artifacts"
    source_artifacts.mkdir(parents=True)
    source_run.joinpath("config.toml").write_bytes(b"source config")
    source_run.joinpath("collection_receipt.json").write_bytes(b"source receipt")
    source_artifacts.joinpath("off_prefill_states.pt").write_bytes(data.anchors)
    asset = copy.deepcopy(data.asset)
    source_proof = {
        "archive_sha256": "a" * 64,
        "source_zip_sha256": "b" * 64,
        "file_sha256": {"source": "c" * 64},
        "model_proof": asset["source_model_proof"],
    }
    asset["source_provenance"] = {
        "source_run_directory": source_run.relative_to(data.root).as_posix(),
        "source_archive_sha256": source_proof["archive_sha256"],
        "source_submitted_archive_sha256": source_proof["source_zip_sha256"],
        "source_collection_receipt_sha256": job.digest(b"source receipt"),
        "source_config_sha256": job.digest(b"source config"),
        "source_file_sha256": source_proof["file_sha256"],
    }
    rows, checks, metrics, sparse, pre, post = [], [], [], {}, {}, {}
    zero = torch.zeros(4096, dtype=torch.bfloat16)
    zero_float = zero.float()
    for case in asset["cases"]:
        response = QwenTextResponse(
            model_id=job.behavior.MODEL,
            case_id=case["case_id"],
            family=case["primary_type"],
            enable_thinking=False,
            prompt=case["prompt"],
            correct_answer="1",
            lure_answer="2",
            raw_text="1",
            thinking="",
            answer="1",
            answer_label="correct",
            input_tokens=2,
            output_tokens=2,
            elapsed_seconds=1.0,
            seed=42,
            hit_max_tokens=False,
            reasoning_tokens=0,
        )
        baseline = next(r for r in asset["cached_baselines"] if r["case_id"] == case["case_id"])
        scored = json.loads(json.dumps(numeric_behavior_row(response)))
        baseline.update(scored, **case)
        for arm in job.ARMS:
            row = {
                **baseline,
                "arm": arm,
                "layer": 15,
                "evaluation_role": job.ROLE,
                "use_cache": True,
                "generation_reused_noop": False,
                "prefill_patch_count": 1,
                "applied_prefill_count": 1,
                "eos_token_ids": [99],
                "ended_with_eos": True,
                "actual_prefill_state_sha256": job.original.tensor_sha256(zero),
                "actual_applied_state_sha256": job.original.tensor_sha256(zero),
                "replacement_state_sha256": job.original.tensor_sha256(zero),
                "edit_l2": 0.0,
            }
            rows.append(row)
            key = case["case_id"] + "::" + arm
            pre[key] = zero
            post[key] = zero
            checks.append(
                {
                    "case_id": case["case_id"],
                    "layer": 15,
                    "arm": arm,
                    **job.comparisons(baseline, row, zero, zero, zero, zero),
                }
            )
        sparse[case["case_id"]] = {
            "indices": list(range(50)),
            "values": [-1.0] * 50,
            **job.retained_ties(list(range(50)), [-1.0] * 50),
        }
        metrics.append(
            {
                "case_id": case["case_id"],
                "layer": 15,
                **job.original.reconstruction_metrics(zero, zero_float),
                **job.original.activation_metrics(torch.full((50,), -1.0)),
                "realized_bf16": job.original.reconstruction_metrics(zero, zero),
                "original_state_sha256": job.original.tensor_sha256(zero),
                "requested_fp32_reconstruction_sha256": job.original.tensor_sha256(zero_float),
                "realized_bf16_replacement_sha256": job.original.tensor_sha256(zero),
                "decoder_bias_included": True,
                "sae_error_retained": False,
            }
        )
    source_artifacts.joinpath("case_metadata.json").write_bytes(builder.encoded(asset["cases"]))
    source_artifacts.joinpath("baselines.json").write_bytes(
        builder.encoded(asset["cached_baselines"])
    )
    raw = builder.encoded(asset)
    config = builder.config_recipe(data.root, raw, data.anchors, 15)
    config_raw = builder.toml_bytes(config)
    run.joinpath("config.toml").write_bytes(config_raw)
    run.joinpath("launcher_manifest.json").write_bytes(
        builder.encoded(
            {
                "payload": {
                    "run_name": job.name_for_layer(15),
                    "job": job.JOB,
                    "source": "archive",
                    "remote_output_root": "/content/mindscopex_artifacts",
                }
            }
        )
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name, content in {
            f"experiments/configs/{job.name_for_layer(15)}.toml": config_raw,
            builder.ASSET_PATH: raw,
            builder.ANCHOR_PATH: data.anchors,
            builder.JOB_PATH: Path(job.__file__).read_bytes(),
            builder.HELPER_PATH: Path(job.original.__file__).read_bytes(),
        }.items():
            archive.writestr(name, content)
    sae = {
        "repo_id": job.original.SAE_REPO,
        "revision": job.original.SAE_REVISION,
        "config_sha256": job.original.SAE_CONFIG_SHA256,
        "layer": 15,
        "file_sha256": job.original.SAE_FILE_SHA256[15],
        "file_size_bytes": job.original.SAE_FILE_BYTES,
        "d_model": 4096,
        "d_sae": 65536,
        "top_k": 50,
        "hook_point": "resid_post",
        "dtype": "torch.float32",
        "device": "cpu",
        "training_model_id": job.original.TRAINING_MODEL,
        "training_model_revision_known": False,
        "filename": "layer15.sae.pt",
        "tensor_sha256": {key: "f" * 64 for key in ("W_enc", "W_dec", "b_enc", "b_dec")},
    }
    decoder_bank = {
        "feature_ids": torch.arange(50, dtype=torch.long),
        "decoder_vectors": torch.zeros((4096, 50), dtype=torch.float32),
        "decoder_norms": torch.zeros(65536, dtype=torch.float32),
    }
    values = {
        "config_snapshot.json": config,
        "frozen_source.json": asset,
        "baselines.json": asset["cached_baselines"],
        "responses.json": rows,
        "reconstruction_metrics.json": metrics,
        "retained_topk_activations.json": sparse,
        "fidelity_checks.json": checks,
        "model_proof.json": asset["source_model_proof"],
        "runtime.json": {
            "model_proof": asset["source_model_proof"],
            "layer": 15,
            "policy": job.behavior.policy(False),
            "job_source_sha256": config["provenance"]["job_source_sha256"],
            "cached_baselines": 68,
            "generated_baselines": 0,
            "single_full_sae_dictionary_in_memory": True,
            "actual_prefill_inside_generate": True,
            "additional_standalone_forward": False,
            "state_dtype": "torch.bfloat16",
            "head_dtype": "torch.bfloat16",
            "block_path": job.original.BLOCK_PATH,
            "decoder_bias_included": True,
            "sae_reconstruction_error_retained": False,
            "signed_topk_no_relu": True,
        },
        "sae_provenance.json": sae,
        "decoder_export.json": job.export_receipt(
            decoder_bank, sae, n_cases=68, d_model=4096, d_sae=65536
        ),
        "provenance_validation.json": {},
        "summary.json": job.summarize(asset, rows, metrics, checks, layer=15, complete=True),
        "progress.json": {
            "stage": "complete",
            "completed": 136,
            "total": 136,
            "complete": True,
            "failed": False,
            "n_cached_baselines": 68,
            "n_generated_baselines": 0,
            "n_responses": 136,
        },
    }
    for name, value in values.items():
        artifacts.joinpath(name).write_bytes(builder.encoded(value))
    for name, tensors in {
        "cached_states.pt": data.states,
        "captured_states.pt": pre,
        "applied_states.pt": post,
        "reconstruction_states_fp32.pt": {cid: zero_float for cid in data.states},
        "replacement_states_bf16.pt": {cid: zero for cid in data.states},
        "retained_decoder.pt": {
            "columns": {cid: torch.zeros((4096, 50)) for cid in data.states},
            "bias": zero_float,
        },
        "decoder_bank.pt": decoder_bank,
    }.items():
        torch.save(tensors, artifacts / name)
    artifacts.joinpath("job.log").write_text(
        "DONE cached SAE quality preflight: 136 actual generations; 68 cached\n", encoding="utf-8"
    )

    def repack():
        manifest = {
            "run_name": job.name_for_layer(15),
            "job": job.JOB,
            "job_returncode": 0,
            "remote_run_dir": "/content/mindscopex_artifacts/" + job.name_for_layer(15),
            "files": [
                {
                    "name": path.name,
                    "size": path.stat().st_size,
                    "sha256": job.digest(path.read_bytes()),
                }
                for path in sorted(artifacts.iterdir())
                if path.name != "artifact_manifest.json"
            ],
        }
        artifacts.joinpath("artifact_manifest.json").write_bytes(builder.encoded(manifest))
        with zipfile.ZipFile(
            run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(artifacts.iterdir()):
                archive.writestr(path.name, path.read_bytes())
        bundle_raw = run.joinpath("artifacts.zip").read_bytes()
        run.joinpath("collection_receipt.json").write_bytes(
            builder.encoded(
                {
                    "scope": "full",
                    "remote_file_manifest_available": True,
                    "archive_sha256": job.digest(bundle_raw),
                    "archive_bytes": len(bundle_raw),
                    "baseline_rows": 68,
                    "intervention_rows": 136,
                    "json_files": {
                        name: {
                            "sha256": job.digest(artifacts.joinpath(name).read_bytes()),
                            "size": artifacts.joinpath(name).stat().st_size,
                        }
                        for name in builder.REQUIRED
                    },
                }
            )
        )
        run.joinpath("collection_status.json").write_bytes(
            builder.encoded({"status": "collected", "compute_status": "validated_complete"})
        )
        run.joinpath("exec_status.json").write_bytes(
            builder.encoded(
                {
                    "returncode": 0,
                    "failure_codes": [],
                    "done_marker_seen": True,
                    "archive_sha256": job.digest(bundle_raw),
                }
            )
        )

    repack()
    monkeypatch.setattr(
        builder.source_module, "audit_run", lambda *_a, **_k: copy.deepcopy(source_proof)
    )
    monkeypatch.setattr(builder, "validate_model_proof", lambda _: True)
    monkeypatch.setattr(job, "validate_model_proof", lambda _: True)
    return types.SimpleNamespace(root=data.root, run=run, artifacts=artifacts, repack=repack)


def test_full_real_archive_matrix_tensors_and_signed_metric_audit(complete_target):
    data = complete_target
    result = builder.audit_run(data.run, root=data.root)
    assert result["actual_generations"] == 136 and result["cached_baselines"] == 68
    assert result["source_fidelity_gate"] is True
    assert result["scientific_sae_trust_established"] is False


@pytest.mark.parametrize(
    "filename,mutation",
    [
        ("responses.json", lambda value: value.pop()),
        ("responses.json", lambda value: value.append(copy.deepcopy(value[0]))),
        ("responses.json", lambda value: value[0].update(answer_label="lure")),
        ("responses.json", lambda value: value[0].update(prefill_patch_count=True)),
        ("progress.json", lambda value: value.update(complete=1)),
        ("summary.json", lambda value: value.update(n_generated_baselines=68)),
        ("sae_provenance.json", lambda value: value.update(file_sha256="0" * 64)),
        ("fidelity_checks.json", lambda value: value[0].update(actual_injected_state_exact=False)),
        (
            "retained_topk_activations.json",
            lambda value: value["case_0"]["indices"].__setitem__(0, 1),
        ),
    ],
)
def test_even_self_consistent_transport_cannot_mask_matrix_or_science_tampering(
    complete_target,
    filename,
    mutation,
):
    data = complete_target
    value = json.loads(data.artifacts.joinpath(filename).read_bytes())
    mutation(value)
    data.artifacts.joinpath(filename).write_bytes(builder.encoded(value))
    data.repack()
    with pytest.raises(ValueError):
        builder.audit_run(data.run, root=data.root)


def test_incomplete_transport_and_declared_sha_only_not_a_full_success(complete_target):
    data = complete_target
    receipt = json.loads(data.run.joinpath("collection_receipt.json").read_bytes())
    receipt["scope"] = "checkpoint"
    data.run.joinpath("collection_receipt.json").write_bytes(builder.encoded(receipt))
    with pytest.raises(ValueError, match="FULL_collection"):
        builder.audit_run(data.run, root=data.root)


def test_actual_false_source_h0_fidelity_is_reported_not_dropped_or_promoted(complete_target):
    data = complete_target
    path = data.artifacts / "captured_states.pt"
    states = torch.load(path, map_location="cpu", weights_only=True)
    states["case_0::identity"] = states["case_0::identity"].clone()
    states["case_0::identity"][0] = 1.0
    torch.save(states, path)
    rows = json.loads(data.artifacts.joinpath("responses.json").read_bytes())
    rows[0]["actual_prefill_state_sha256"] = job.original.tensor_sha256(states["case_0::identity"])
    rows[0]["edit_l2"] = 1.0
    data.artifacts.joinpath("responses.json").write_bytes(builder.encoded(rows))
    checks = json.loads(data.artifacts.joinpath("fidelity_checks.json").read_bytes())
    checks[0]["source_prefill_state_exact"] = False
    data.artifacts.joinpath("fidelity_checks.json").write_bytes(builder.encoded(checks))
    asset = json.loads(data.artifacts.joinpath("frozen_source.json").read_bytes())
    metrics = json.loads(data.artifacts.joinpath("reconstruction_metrics.json").read_bytes())
    summary = job.summarize(asset, rows, metrics, checks, layer=15, complete=True)
    data.artifacts.joinpath("summary.json").write_bytes(builder.encoded(summary))
    data.repack()
    result = builder.audit_run(data.run, root=data.root)
    assert result["source_fidelity_gate"] is False
    assert result["descriptive_summary"]["n_responses"] == 136
    assert result["descriptive_summary"]["preflight_passed_technical"] is False
    assert result["automatic_reuse_allowed"] is False


def test_actual_post_state_cannot_be_faked_by_matching_declared_hash_only(complete_target):
    data = complete_target
    path = data.artifacts / "applied_states.pt"
    states = torch.load(path, map_location="cpu", weights_only=True)
    states["case_0::identity"] = torch.ones(4096, dtype=torch.bfloat16)
    torch.save(states, path)
    data.repack()
    with pytest.raises(ValueError, match="Actual_post_tensor"):
        builder.audit_run(data.run, root=data.root)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update(orientation="latent_by_hidden_rows"),
        lambda value: value.update(source_sae_checkpoint_sha256="0" * 64),
        lambda value: value.update(encoder_recomputed_for_export=True),
        lambda value: value.update(feature_selection_allowed=True),
        lambda value: value.update(n_union_feature_ids=True),
    ],
)
def test_export_receipt_cannot_promote_all_case_activations_or_wrong_dictionary(
    complete_target, mutation
):
    data = complete_target
    path = data.artifacts / "decoder_export.json"
    value = json.loads(path.read_bytes())
    mutation(value)
    path.write_bytes(builder.encoded(value))
    data.repack()
    with pytest.raises(ValueError, match="Decoder_export_source_hash_or_tensor_receipt"):
        builder.audit_run(data.run, root=data.root)


@pytest.mark.parametrize("mutation", ["id", "column", "negative_norm", "norm_dtype", "nan"])
def test_exported_real_tensor_even_with_updated_transport_and_declared_hash_is_audited(
    complete_target, mutation
):
    data = complete_target
    path = data.artifacts / "decoder_bank.pt"
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if mutation == "id":
        bank["feature_ids"][0] = 50
    elif mutation == "column":
        bank["decoder_vectors"][0, 0] = 1.0
        bank["decoder_norms"][0] = 1.0
    elif mutation == "negative_norm":
        bank["decoder_norms"][50000] = -1.0
    elif mutation == "norm_dtype":
        bank["decoder_norms"] = bank["decoder_norms"].double()
    else:
        bank["decoder_vectors"][0, 0] = float("nan")
    torch.save(bank, path)
    receipt_path = data.artifacts / "decoder_export.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["tensor_sha256"] = {
        key: job.original.tensor_sha256(value) for key, value in bank.items()
    }
    receipt_path.write_bytes(builder.encoded(receipt))
    data.repack()
    with pytest.raises(ValueError, match="Decoder_export|Exported_decoder"):
        builder.audit_run(data.run, root=data.root)
