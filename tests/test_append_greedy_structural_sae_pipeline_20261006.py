"""Independent CPU frozen recipe/FULL ledger checks. No real queue/model/API access."""

from __future__ import annotations

import copy
import io
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_greedy_structural_sae_pipeline import pooled_fixture

from experiments.jobs import greedy_structural_sae_pipeline as pipeline
from experiments.jobs import sae_cached_type_causal as causal
from experiments.jobs import sae_domain_transfer_preflight as original
from scripts import append_greedy_structural_sae_pipeline_20261006 as builder


@pytest.fixture(autouse=True)
def cpu_only_small_fixtures(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield
    torch.set_num_threads(previous)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def tensor_bytes(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


@pytest.fixture
def source(tmp_path, monkeypatch):
    (tmp_path / "empty_startup").mkdir()
    for relative in (builder.JOB_PATH, builder.BUILDER_PATH, *builder.HELPERS):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((builder.ROOT / relative).read_bytes())
    asset, states, reuse, sparse, decoder = pooled_fixture()

    def pooled(_root, _plan, _state, layer):
        own = copy.deepcopy(asset)
        own["layer"] = own["sae_provenance"]["layer"] = layer
        own["sae_provenance"]["file_sha256"] = original.SAE_FILE_SHA256[layer]
        return own, states, reuse

    monkeypatch.setattr(builder, "pooled_source", pooled)
    return SimpleNamespace(
        root=tmp_path, asset=asset, states=states, reuse=reuse, sparse=sparse, decoder=decoder
    )


def test_encode_three_prespecified_layers_372each_no_writes_or_source_flags_changed(source):
    before = snapshot(source.root)
    files, jobs = builder.build_encode_inputs(source.root, {"jobs": []}, {"jobs": {}})
    assert snapshot(source.root) == before
    assert len(files) == 12 and len(jobs) == 3
    assert [j["id"] for j in jobs] == [pipeline.name_for("encode", layer) for layer in (15, 23, 27)]
    assert all(j["max_attempts"] == 1 and j["min_remaining_seconds"] == 600 for j in jobs)
    assert all(j["analysis"][0]["argv"][0] == builder.CPU_PYTHON for j in jobs)
    assert all(j["analysis"][0]["timeout_seconds"] == 900 for j in jobs)
    for layer in pipeline.LAYERS:
        config = tomllib.loads(files[builder.paths("encode", layer)["config"]].decode())
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["seeds"] == [42]
        assert config["generation"]["max_new_tokens"] == 64
        assert config["model"]["revision"] == builder.behavior.REVISION
    assert builder.build_encode_inputs(source.root, {"jobs": []}, {"jobs": {}}) == (files, jobs)


def test_existing_canonical_tensor_bytes_preserved_only_with_exact_typed_payload(tmp_path):
    path = tmp_path / "prior.pt"
    original_value = {
        "h0": torch.ones(4096, dtype=torch.bfloat16),
        "indices": [1, 2],
        "signed": -2.0,
    }
    raw = tensor_bytes(original_value)
    path.write_bytes(raw)
    before = snapshot(tmp_path)
    assert builder.tensor_bytes(copy.deepcopy(original_value), path) == raw
    assert snapshot(tmp_path) == before
    for wrong in (
        {**original_value, "h0": original_value["h0"].float()},
        {**original_value, "signed": 2.0},
        {**original_value, "indices": [True, 2]},
    ):
        with pytest.raises(ValueError, match="payload_changed"):
            builder.tensor_bytes(wrong, path)


@pytest.mark.parametrize("phase", ["encode", "causal"])
def test_missing_prerequisites_never_use_partial_source(source, phase):
    if phase == "encode":
        with pytest.raises(ValueError, match="completed_source"):
            builder.completed(source.root, {"jobs": []}, {"jobs": {}}, "source", lambda *_: {})
    else:
        files, jobs, skipped = builder.build_causal_inputs(source.root, {"jobs": []}, {"jobs": {}})
        assert files == {} and jobs == [] and len(skipped) == 3


@pytest.mark.parametrize("preexisting", ["empty_log", "nonempty_log", "checkpoint"])
def test_actual_run_startup_reaches_loader_only_from_empty_bootstrap_log(
    source, monkeypatch, preexisting
):
    files, _ = builder.build_encode_inputs(source.root, {"jobs": []}, {"jobs": {}})
    for relative, raw in files.items():
        destination = source.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    monkeypatch.setattr(pipeline, "ROOT", source.root)
    observed = []

    def never_load(*args, **kwargs):
        observed.append(True)
        raise RuntimeError("CPU_test_loader_boundary_only")

    monkeypatch.setattr(pipeline, "load_verified_model", never_load)
    output = source.root / "outputs"
    destination = output / pipeline.name_for("encode", 15)
    destination.mkdir(parents=True)
    if preexisting == "checkpoint":
        pipeline.write_json(destination / "responses.json", {"old": "preserve"})
    else:
        (destination / "job.log").touch()
        if preexisting == "nonempty_log":
            pipeline.write_json(destination / "job.log", {"old": "preserve"})
    original = snapshot(destination)
    expected = RuntimeError if preexisting == "empty_log" else ValueError
    with pytest.raises(expected):
        pipeline.run(source.root / builder.paths("encode", 15)["config"], output)
    assert bool(observed) is (preexisting == "empty_log")
    if preexisting == "empty_log":
        receipt = builder.json.loads((destination / "startup_validation.json").read_bytes())
        assert pipeline.validate_startup_receipt(receipt)
        progress = builder.json.loads((destination / "progress.json").read_bytes())
        assert progress["failed"] is True and progress["actual_generations"] == 0
        assert (destination / "job.log").read_bytes() == b""
    else:
        assert snapshot(destination) == original


@pytest.mark.parametrize(
    "mutation",
    [
        "model",
        "revision",
        "layer",
        "do_sample",
        "thinking",
        "seed",
        "source_flags",
        "head",
        "phase",
    ],
)
def test_fixed_config_coordinates_and_science_guard(source, mutation):
    paths = builder.paths("encode", 15)
    raw, states_raw, data_raw = (
        builder.encoded(source.asset),
        tensor_bytes(source.states),
        tensor_bytes(source.reuse),
    )
    config = builder.config_recipe(source.root, raw, states_raw, data_raw, "encode", 15)
    if mutation == "model":
        config["model"]["id"] = "Qwen/Qwen3.5-27B"
    elif mutation == "revision":
        config["sae"]["revision"] = "wrong"
    elif mutation == "layer":
        config["sae"]["layer"] = 31
    elif mutation == "do_sample":
        config["generation"]["do_sample"] = True
    elif mutation == "thinking":
        config["generation"]["enable_thinking"] = True
    elif mutation == "seed":
        config["generation"]["seeds"] = [42, 43]
    elif mutation == "source_flags":
        config["diagnostic"]["original_source_flags_changed"] = True
    elif mutation == "head":
        config["model"]["dtype"] = "float32"
    else:
        config["probe"]["phase"] = "unknown"
    with pytest.raises(ValueError):
        builder.validate_inputs(
            config, source.asset, source.states, source.reuse, root=source.root, check_files=False
        )
    assert paths["config"].endswith("_l15_encode.toml")


def test_fourbank_partition_preserves_allbanks_no_highestscore_selection(source):
    selected = pipeline.fit_banks(source.asset, source.sparse, source.decoder["decoder_norms"])
    canonical = selected["banks"][0]
    selected["banks"] = [{**canonical, "bank_id": "bank" + str(j)} for j in range(9)]
    for chunk in (0, 1, 2):
        asset = {
            **source.asset,
            "retained_topk": source.sparse,
            "selection_parent": selected,
            "selection": {**selected, "banks": selected["banks"][chunk * 4 : (chunk + 1) * 4]},
            "encode_source_fidelity_gate": True,
        }
        config = builder.config_recipe(
            source.root,
            builder.encoded(asset),
            tensor_bytes(source.states),
            tensor_bytes(source.decoder),
            "causal",
            15,
            chunk,
        )
        assert builder.validate_inputs(
            config, asset, source.states, source.decoder, root=source.root, check_files=False
        ) == ("causal", 15)
        asset["selection"]["banks"] = asset["selection"]["banks"][::-1]
        if chunk != 2:
            with pytest.raises(ValueError, match="partition"):
                builder.validate_inputs(
                    config,
                    asset,
                    source.states,
                    source.decoder,
                    root=source.root,
                    check_files=False,
                )


def repack(run, content):
    artifacts = run / "artifacts"
    raw = {
        path.name: path.read_bytes()
        for path in artifacts.iterdir()
        if path.is_file() and not path.name.endswith(".json")
    }
    raw.update(
        {
            name: builder.encoded(value)
            for name, value in content.items()
            if name != "artifact_manifest.json"
        }
    )
    config = content["config_snapshot.json"]
    name = config["run"]["name"]
    manifest = {
        "run_name": name,
        "job": pipeline.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {"name": path, "size": len(value), "sha256": builder.sha(value)}
            for path, value in raw.items()
        ],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    content["artifact_manifest.json"] = manifest
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, data in raw.items():
            (artifacts / filename).write_bytes(data)
            archive.writestr(filename, data)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.sha(archive_raw),
        "archive_bytes": len(archive_raw),
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "json_files": {
            path: {"sha256": builder.sha(value), "size": len(value)}
            for path, value in raw.items()
            if path.endswith(".json")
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
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": builder.sha(archive_raw),
            }
        )
    )


@pytest.fixture
def full_encode(source, monkeypatch):
    asset, states, reuse, sparse, decoder = (
        source.asset,
        source.states,
        source.reuse,
        source.sparse,
        source.decoder,
    )
    root, path = source.root, builder.paths("encode", 15)
    for j, closure in enumerate(asset["source_closure"]):
        ancestor = root / f"results/runs/ancestor{j}"
        ancestor.mkdir(parents=True)
        closure["run_directory"] = ancestor.relative_to(root).as_posix()
        for filename, field in (
            ("artifacts.zip", "archive_sha256"),
            ("source.zip", "source_zip_sha256"),
            ("config.toml", "config_sha256"),
            ("collection_receipt.json", "collection_receipt_sha256"),
        ):
            raw = f"fake ancestor {j} {filename}".encode()
            (ancestor / filename).write_bytes(raw)
            closure[field] = builder.sha(raw)
    raw, states_raw, data_raw = builder.encoded(asset), tensor_bytes(states), tensor_bytes(reuse)
    config = builder.config_recipe(root, raw, states_raw, data_raw, "encode", 15)
    files = {
        path["cohort"]: raw,
        path["anchor"]: states_raw,
        path["data"]: data_raw,
        path["config"]: builder.toml_bytes(config),
    }
    for relative, data in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    run = root / "results/runs/target"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[path["config"]])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, data in files.items():
            archive.writestr(relative, data)
        for relative in (builder.JOB_PATH, builder.BUILDER_PATH, *builder.HELPERS):
            archive.writestr(relative, (root / relative).read_bytes())
    reconstruction = {
        cid: decoder["decoder_vectors"] @ torch.tensor(record["values"])
        for cid, record in sparse.items()
    }
    replacements = {cid: y.to(torch.bfloat16) for cid, y in reconstruction.items()}
    errors = {cid: states[cid].float() - y for cid, y in reconstruction.items()}
    rows, checks, pre, post, metrics = [], [], {}, {}, []
    for arm in ("identity", "reconstruction_only"):
        for baseline in asset["cached_baselines"]:
            cid = baseline["case_id"]
            replacement = states[cid] if arm == "identity" else replacements[cid]
            key = arm + "::" + cid
            pre[key], post[key] = states[cid], replacement
            row = {
                **baseline,
                "arm": arm,
                "status": "generated",
                "layer": 15,
                "evaluation_role": pipeline.ENCODE_ROLE,
                "generation_reused_noop": False,
                "prefill_patch_count": 1,
                "applied_prefill_count": 1,
                "actual_prefill_state_sha256": original.tensor_sha256(states[cid]),
                "actual_applied_state_sha256": original.tensor_sha256(replacement),
                "actual_edit_l2": float((replacement.float() - states[cid].float()).norm()),
            }
            rows.append(row)
            checks.append(
                {
                    "case_id": cid,
                    "arm": arm,
                    "key": key,
                    **builder.old_preflight.comparisons(
                        baseline,
                        row,
                        states[cid],
                        states[cid],
                        replacement,
                        replacement,
                    ),
                }
            )
    for cid, y in reconstruction.items():
        metrics.append(
            {
                "case_id": cid,
                **original.reconstruction_metrics(states[cid], y),
                **original.activation_metrics(torch.tensor(sparse[cid]["values"])),
                "realized_bf16": original.reconstruction_metrics(states[cid], y.to(torch.bfloat16)),
                "state_sha256": original.tensor_sha256(states[cid]),
                "reconstruction_sha256": original.tensor_sha256(y),
                "error_sha256": original.tensor_sha256(errors[cid]),
            }
        )
    summary = pipeline.summarize(asset, rows, [], checks, phase="encode", complete=True)
    content = {
        "startup_validation.json": pipeline.validate_startup_directory(
            source.root / "empty_startup"
        ),
        "config_snapshot.json": config,
        "frozen_source.json": asset,
        "baselines.json": asset["cached_baselines"],
        "responses.json": rows,
        "identity.json": [],
        "fidelity_checks.json": checks,
        "reconstruction_metrics.json": metrics,
        "retained_topk_activations.json": sparse,
        "summary.json": summary,
        "provenance_validation.json": {
            "cohort": {
                "path": config["remote"]["repo_dir"] + "/" + config["probe"]["cohort_path"],
                "sha256": builder.sha(raw),
                "size_bytes": len(raw),
            }
        },
        "model_proof.json": asset["source_model_proof"],
        "sae_provenance.json": asset["sae_provenance"],
        "runtime.json": {
            "phase": "encode",
            "layer": 15,
            "model_proof": asset["source_model_proof"],
            "policy": builder.behavior.policy(False),
            "block_path": original.BLOCK_PATH,
            "source_baselines": 186,
            "model_training": False,
            "signed_topk_preserved": True,
            "reconstruction_error_retained": False,
            "head_dtype": "torch.bfloat16",
            "actual_prefill_inside_generate": True,
        },
        "progress.json": {
            "stage": "complete",
            "complete": True,
            "failed": False,
            "completed": 372,
            "total": 372,
            "n_cached_baselines": 186,
            "n_identity": 186,
            "actual_generations": 372,
            "elapsed_seconds": 4.0,
        },
    }
    for filename, payload in {
        "cached_states.pt": states,
        "cached_data.pt": reuse,
        "captured_states.pt": pre,
        "applied_states.pt": post,
        "decoder_bank.pt": decoder,
        "reconstruction_states_fp32.pt": reconstruction,
        "reconstruction_error_fp32.pt": errors,
        "replacement_states_bf16.pt": replacements,
    }.items():
        (artifacts / filename).write_bytes(tensor_bytes(payload))
    (artifacts / "job.log").write_text("DONE structural SAE pipeline encode: 372 complete slots\n")
    monkeypatch.setattr(builder, "verified_parent_recipe", lambda *_: (asset, states, reuse))
    repack(run, content)
    return SimpleNamespace(**vars(source), run=run, content=content)


def test_FULL_encode_372_actual_rows_186cache_complete_crypto_and_physical_gates(full_encode):
    proof = builder.audit_run(full_encode.run, root=full_encode.root)
    assert proof["technical_audit"] == "passed" and proof["source_fidelity_gate"] is True
    assert proof["summary"]["total_actual_generations"] == 372
    assert proof["summary"]["n_cached_baselines"] == 186
    assert proof["scientific_sae_trust_established"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_row",
        "duplicate_row",
        "role",
        "output_label",
        "truncated_correct",
        "dtype",
        "wrong_post",
        "metric",
        "sparse",
        "runtime_head",
        "progress_bool",
        "source_hash",
        "startup_bool",
    ],
)
def test_FULL_target_tampering_rejected_without_weakening_thresholds(full_encode, mutation):
    data, content = full_encode, full_encode.content
    if mutation == "missing_row":
        content["responses.json"].pop()
    elif mutation == "duplicate_row":
        content["responses.json"][-1] = content["responses.json"][0]
    elif mutation == "role":
        content["responses.json"][0]["evaluation_role"] = "independent_final_test"
    elif mutation == "output_label":
        content["responses.json"][0]["answer_label"] = "correct"
    elif mutation == "truncated_correct":
        content["responses.json"][0]["hit_max_tokens"] = True
    elif mutation in ("dtype", "wrong_post"):
        path = data.run / "artifacts/applied_states.pt"
        payload = torch.load(path, weights_only=True)
        key = next(iter(payload))
        payload[key] = payload[key].float() if mutation == "dtype" else payload[key] + 1
        path.write_bytes(tensor_bytes(payload))
    elif mutation == "metric":
        content["reconstruction_metrics.json"][0]["cosine_similarity"] = 0.999
    elif mutation == "sparse":
        cid = data.asset["reused_case_ids"][0]
        content["retained_topk_activations.json"][cid]["values"][0] = 999.0
    elif mutation == "runtime_head":
        content["runtime.json"]["head_dtype"] = "torch.float32"
    elif mutation == "progress_bool":
        content["progress.json"]["n_identity"] = True
    elif mutation == "startup_bool":
        content["startup_validation.json"]["schema_version"] = True
    else:
        ancestor = data.root / data.asset["source_closure"][0]["run_directory"]
        (ancestor / "artifacts.zip").write_bytes(b"changed source")
    repack(data.run, content)
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(data.run, root=data.root)


def test_ancestral_gate_false_prevents_causal_freeze_no_alternative_layer_forcing(
    source, monkeypatch
):
    name = pipeline.name_for("encode", 15)
    monkeypatch.setattr(
        builder, "completed", lambda *_: (Path("unused"), {"source_fidelity_gate": False}, {})
    )
    files, jobs, skipped = builder.build_causal_inputs(
        source.root,
        {"jobs": []},
        {"jobs": {name: {"status": "succeeded"}}},
    )
    assert files == {} and jobs == []
    assert skipped[0] == {"layer": 15, "reason": "encode_identity_fidelity_false"}
    assert len(skipped) == 3


@pytest.fixture
def full_causal(full_encode, monkeypatch):
    data = full_encode
    selection = pipeline.fit_banks(data.asset, data.sparse, data.decoder["decoder_norms"])
    # One-bank trusted upstream fixture; production verified_parent_recipe independently
    # recomputes the complete parent list and forbids dropping any real bank.
    selection = {**selection, "banks": selection["banks"][:1]}
    own = {
        **data.asset,
        "retained_topk": data.sparse,
        "selection_parent": selection,
        "selection": selection,
        "encode_source_fidelity_gate": True,
        "bank_chunk": 0,
        "bank_chunks": 1,
        "bank_partition_recipe": "all_frozen_banks_in_contiguous_chunks_of_at_most_four",
        "encode_source": copy.deepcopy(data.asset["source_closure"][0]),
    }
    path = builder.paths("causal", 15, 0)
    raw, states_raw, decoder_raw = (
        builder.encoded(own),
        tensor_bytes(data.states),
        tensor_bytes(data.decoder),
    )
    config = builder.config_recipe(data.root, raw, states_raw, decoder_raw, "causal", 15)
    inputs = {
        path["cohort"]: raw,
        path["anchor"]: states_raw,
        path["data"]: decoder_raw,
        path["config"]: builder.toml_bytes(config),
    }
    for relative, content in inputs.items():
        target = data.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    run = data.root / "results/runs/causal_target"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(inputs[path["config"]])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, content in inputs.items():
            archive.writestr(relative, content)
        for relative in (builder.JOB_PATH, builder.BUILDER_PATH, *builder.HELPERS):
            archive.writestr(relative, (data.root / relative).read_bytes())
    directions = pipeline.validate_decoder(data.decoder, data.sparse)
    coefficients = {cid: causal.sparse_values(record) for cid, record in data.sparse.items()}
    before = {r["case_id"]: r for r in own["cached_baselines"]}
    pre, post, checks, identity, rows = {}, {}, [], [], []

    def actual(cid, replacement, key, arm):
        h0 = data.states[cid]
        pre[key], post[key] = h0, replacement
        row = {
            **before[cid],
            "arm": arm,
            "status": "generated",
            "layer": 15,
            "evaluation_role": pipeline.CAUSAL_ROLE,
            "generation_reused_noop": False,
            "prefill_patch_count": 1,
            "applied_prefill_count": 1,
            "actual_prefill_state_sha256": original.tensor_sha256(h0),
            "actual_applied_state_sha256": original.tensor_sha256(replacement),
            "actual_edit_l2": float((replacement.float() - h0.float()).norm()),
        }
        checks.append(
            {
                "case_id": cid,
                "arm": arm,
                "key": key,
                **builder.old_preflight.comparisons(
                    before[cid], row, h0, h0, replacement, replacement
                ),
            }
        )
        return row

    for cid in before:
        identity.append(actual(cid, data.states[cid], "identity::" + cid, "identity"))
    bank = selection["banks"][0]
    for entry in pipeline.matrix(own["cases"], selection["banks"]):
        cid, h0 = entry["case_id"], data.states[entry["case_id"]]
        main, edit = causal.positive_edit(
            h0, coefficients[cid], directions, bank["ordered_feature_ids"], entry["fraction"]
        )
        replacement, control = main, {"status": "main", "matched": True}
        if entry["arm"] == "random_direction":
            replacement, control = causal.random_direction(h0, main, seed=entry["control_seed"])
        elif entry["arm"] == "random_active":
            replacement, control = causal.random_active(
                h0,
                coefficients[cid],
                directions,
                bank["ordered_feature_ids"],
                main,
                seed=entry["control_seed"],
            )
        if replacement is None:
            row = {
                **entry,
                "evaluation_role": pipeline.CAUSAL_ROLE,
                "status": "unavailable",
                "edit": edit,
                "control": control,
                "generation_reused_noop": False,
            }
        elif builder.old_preflight.same_tensor(h0, replacement):
            row = {
                **before[cid],
                **entry,
                "evaluation_role": pipeline.CAUSAL_ROLE,
                "status": "noop_reused",
                "edit": edit,
                "control": control,
                "generation_reused_noop": True,
                "actual_edit_l2": 0.0,
                "prefill_patch_count": 0,
                "applied_prefill_count": 0,
                "actual_prefill_state_sha256": original.tensor_sha256(h0),
                "actual_applied_state_sha256": original.tensor_sha256(h0),
            }
        else:
            row = {
                **actual(cid, replacement, causal.ledger_key(entry), entry["arm"]),
                **entry,
                "status": "generated",
                "edit": edit,
                "control": control,
            }
        rows.append(row)
    summary = pipeline.summarize(
        own, rows, identity, checks, phase="causal", complete=True, selection=selection
    )
    content = {
        "startup_validation.json": data.content["startup_validation.json"],
        "config_snapshot.json": config,
        "frozen_source.json": own,
        "baselines.json": own["cached_baselines"],
        "responses.json": rows,
        "identity.json": identity,
        "fidelity_checks.json": checks,
        "reconstruction_metrics.json": [],
        "retained_topk_activations.json": data.sparse,
        "selection.json": selection,
        "summary.json": summary,
        "provenance_validation.json": {
            "cohort": {
                "path": config["remote"]["repo_dir"] + "/" + config["probe"]["cohort_path"],
                "sha256": builder.sha(builder.encoded(own)),
                "size_bytes": len(builder.encoded(own)),
            }
        },
        "model_proof.json": own["source_model_proof"],
        "runtime.json": {
            **data.content["runtime.json"],
            "phase": "causal",
            "reconstruction_error_retained": True,
        },
        "progress.json": {
            "stage": "complete",
            "complete": True,
            "failed": False,
            "completed": 2604,
            "total": 2604,
            "n_cached_baselines": 186,
            "n_identity": 186,
            "actual_generations": summary["total_actual_generations"],
            "elapsed_seconds": 8.0,
        },
    }
    for filename, payload in {
        "cached_states.pt": data.states,
        "cached_data.pt": data.decoder,
        "captured_states.pt": pre,
        "applied_states.pt": post,
    }.items():
        (artifacts / filename).write_bytes(tensor_bytes(payload))
    (artifacts / "job.log").write_text("DONE structural SAE pipeline causal: 2604 complete slots\n")
    monkeypatch.setattr(
        builder, "verified_parent_recipe", lambda *_: (own, data.states, data.decoder)
    )
    repack(run, content)
    return SimpleNamespace(root=data.root, run=run, asset=own, content=content)


def test_FULL_causal_2604slots_identity186_noops_and_random_denominators(full_causal):
    proof = builder.audit_run(full_causal.run, root=full_causal.root)
    summary = proof["summary"]
    assert summary["all_planned_slots_complete"] is True
    assert summary["planned_interventions"] == 2604 and summary["n_identity"] == 186
    assert summary["n_generated_baselines"] == 0
    assert summary["n_noop_reused"] > 0
    assert summary["n_generated_interventions"] > 0
    assert sum(g["planned"] for g in summary["groups"]) == 2604
    assert all(g["evaluation_partition"] in pipeline.PARTITIONS for g in summary["groups"])
    assert summary["paired_active_controls"]


@pytest.mark.parametrize(
    "mutation",
    ["noop_generated", "noop_label", "control_receipt", "main_receipt", "post", "missing_identity"],
)
def test_causal_actual_geometry_and_reuse_receipts_cannot_be_forged(full_causal, mutation):
    data, content = full_causal, full_causal.content
    if mutation.startswith("noop"):
        row = next(r for r in content["responses.json"] if r["status"] == "noop_reused")
        row["status"] = "generated" if mutation == "noop_generated" else row["status"]
        if mutation == "noop_label":
            row["answer_label"] = "other" if row["answer_label"] != "other" else "correct"
    elif mutation == "control_receipt":
        row = next(r for r in content["responses.json"] if r["arm"] == "random_active")
        row["control"]["matched"] = not row["control"]["matched"]
    elif mutation == "main_receipt":
        content["responses.json"][0]["edit"]["active_feature_count"] = 999
    elif mutation == "post":
        path = data.run / "artifacts/applied_states.pt"
        payload = torch.load(path, weights_only=True)
        key = next(k for k in payload if not k.startswith("identity::"))
        payload[key] = payload[key] + 1
        path.write_bytes(tensor_bytes(payload))
    else:
        content["identity.json"].pop()
    repack(data.run, content)
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(data.run, root=data.root)
