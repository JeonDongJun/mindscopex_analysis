"""CPU-only pure bank freeze, scope, source CAS and target ledger tests."""

from __future__ import annotations

import copy
import io
import json
import shutil
import tomllib
import zipfile
from types import SimpleNamespace

import pytest
import torch
from test_greedy_counterfactual_behavior import model_proof, scored_fixture_row

from experiments.jobs import greedy_counterfactual_behavior as behavior
from experiments.jobs import sae_cached_type_causal as causal
from scripts import append_greedy_cached_type_causal_20261006 as builder
from scripts.build_greedy_type_screen_20261006 import build_inputs as raw_inputs


def tensor_bytes(value):
    handle = io.BytesIO()
    torch.save(value, handle)
    return handle.getvalue()


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def sample_asset(layer=15):
    cohort = json.loads(raw_inputs()[0])
    cases = behavior.inventory(cohort)
    states = {
        case["case_id"]: {own: torch.ones(4096, dtype=torch.bfloat16) for own in causal.LAYERS}
        for case in cases
    }
    rows = [
        scored_fixture_row(case, mode, states[case["case_id"]])
        for case in cases
        for mode in (False, True)
    ]
    sparse = {
        case["case_id"]: {
            "indices": list(range(50)),
            "values": [
                2.0 if case["condition"] == "trap" and f < 3 else 0.0 if f < 3 else -0.1
                for f in range(50)
            ],
        }
        for case in cases
    }
    decoder = {
        "feature_ids": torch.arange(50),
        "decoder_vectors": torch.eye(4096, 50),
        "decoder_norms": torch.ones(65536),
    }
    selection = causal.select_banks(
        cases,
        rows,
        {cid: causal.sparse_values(value) for cid, value in sparse.items()},
        decoder["decoder_norms"],
        layer=layer,
    )
    sae = {
        "repo_id": builder.original.SAE_REPO,
        "revision": builder.original.SAE_REVISION,
        "layer": layer,
        "file_sha256": "a" * 64,
        "tensor_sha256": {},
        "d_model": 4096,
        "d_sae": 65536,
        "top_k": 50,
        "training_model_id": builder.original.TRAINING_MODEL,
    }
    asset = {
        "schema_version": 1,
        "evaluation_role": causal.ROLE,
        "layer": layer,
        "cases": cases + causal.arithmetic_cases(),
        "cached_baselines": [row for row in rows if row["enable_thinking"] is False],
        "behavior_rows": rows,
        "retained_topk": sparse,
        "selection": selection,
        "source_model_proof": model_proof(),
        "sae_provenance": sae,
        "decoder_export": {},
        "source_fidelity_gate": True,
        "source_system_prompt": behavior.MAIN_SYSTEM,
        "source_split_recipe": behavior.SPLIT_RECIPE,
        "feature_selection_split": "discovery",
        "n_cases": 74,
        "n_cached_baselines": 68,
        "independent_final_test": False,
        "whole_reconstruction_quality_threshold": None,
        "source_provenance": {},
        "interpretation_limit": causal.LIMITATION,
    }
    return asset, states, decoder


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    asset, states, decoder = sample_asset()
    for relative in builder.SOURCE_PATHS.values():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((builder.ROOT / relative).read_bytes())
    entries = [
        {
            "id": builder.preflight.name_for_layer(layer),
            "config": f"experiments/configs/source{layer}.toml",
        }
        for layer in causal.LAYERS
    ]
    entries.append({"id": behavior.NAME, "config": "source_behavior.toml"})
    plan = {"jobs": entries}
    state = {
        "jobs": {
            entry["id"]: {
                "status": "succeeded",
                "fingerprint": builder.fingerprint(entry),
                "config": entry["config"],
                "run_dir": "dummy",
            }
            for entry in entries
        }
    }
    anchor_raw, decoder_raw = tensor_bytes(states), tensor_bytes(decoder)

    def source(_root, _plan, _state, layer):
        actual = copy.deepcopy(asset)
        actual["layer"] = layer
        actual["sae_provenance"]["layer"] = layer
        actual["selection"]["layer"] = layer
        for bank in actual["selection"]["banks"]:
            bank["layer"] = layer
        return (actual, anchor_raw, decoder_raw), None

    monkeypatch.setattr(builder, "layer_source", source)
    return SimpleNamespace(
        root=tmp_path,
        asset=asset,
        states=states,
        decoder=decoder,
        plan=plan,
        state=state,
        anchor=anchor_raw,
        dictionary=decoder_raw,
    )


def test_four_prespecified_layers_all_banks_all74_no_outcome_selection_writes0(fixture):
    data = fixture
    before = snapshot(data.root)
    files, jobs, skipped = builder.build_inputs(data.root, data.plan, data.state)
    assert snapshot(data.root) == before and skipped == []
    assert len(files) == 16 and len(jobs) == 4
    assert [entry["prespecified_layer"] for entry in jobs] == list(causal.LAYERS)
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode())
        layer = entry["prespecified_layer"]
        assert files[builder.paths(layer)["anchor"]] == data.anchor
        assert files[builder.paths(layer)["decoder"]] == data.dictionary
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["seeds"] == [42]
        assert config["generation"]["system_prompt"] == behavior.MAIN_SYSTEM
        assert config["probe"]["fractions"] == [0.5, 1.0]
        assert config["probe"]["random_seeds"] == [9701, 9702, 9703]
        assert config["diagnostic"]["reencode_original_cases"] is False
        assert config["diagnostic"]["negative_retained_values_edited"] is False
        assert entry["depends_on"] == [builder.preflight.name_for_layer(layer), behavior.NAME]
        assert entry["expected_generated_baseline_responses"] == 6
        assert entry["expected_identity_responses"] == 74
        assert entry["expected_intervention_responses"] == 1036 * entry["expected_frozen_banks"]
        assert entry["max_attempts"] == 1 and entry["min_remaining_seconds"] == 900
    assert builder.build_inputs(data.root, data.plan, data.state)[0] == files


def test_default_prepare_no_source_asset_queue_mutation(fixture):
    data = fixture
    queue, state = data.root / "queue.json", data.root / "state.json"
    queue.write_bytes(builder.source_module.encoded(data.plan))
    state.write_bytes(builder.source_module.encoded(data.state))
    before = snapshot(data.root)
    result = builder.prepare(queue, state, root=data.root)
    assert result["applied"] is False and result["proposed_files"] == 16
    assert snapshot(data.root) == before


def test_existing_sameid_changed_asset_is_immutable(fixture):
    data = fixture
    path = data.root / builder.paths(15)["asset"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"changed user data")
    with pytest.raises(ValueError, match="Changed_existing_frozen"):
        builder.build_inputs(data.root, data.plan, data.state)
    assert path.read_bytes() == b"changed user data"


def test_pending_layer_explicitly_skips_no_partial_audit(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(builder.source_module, "audit_run", lambda *args, **kw: called.append(args))
    payload, skip = builder.layer_source(tmp_path, {"jobs": []}, {"jobs": {}}, 15)
    assert payload is None and skip["reason"] == "preflight_not_full_completed"
    assert called == []


@pytest.mark.parametrize(
    "change",
    [
        lambda p, s: s["jobs"][builder.preflight.name_for_layer(15)].update(fingerprint="0" * 64),
        lambda p, s: s["jobs"][builder.preflight.name_for_layer(15)].update(config="other.toml"),
        lambda p, s: p["jobs"].pop(0),
        lambda p, s: p["jobs"].append(copy.deepcopy(p["jobs"][0])),
    ],
)
def test_completed_wrong_source_identity_refuses_before_audit(fixture, monkeypatch, change):
    data = fixture
    monkeypatch.undo()
    change(data.plan, data.state)
    with pytest.raises(ValueError, match="completed_preflight_fingerprint"):
        builder.layer_source(data.root, data.plan, data.state, 15)


def test_config_asset_model_scope_and_compiler_replay_before_generation(fixture):
    data = fixture
    config = builder.config_recipe(
        data.root, builder.source_module.encoded(data.asset), data.anchor, data.dictionary, 15
    )
    assert (
        builder.validate_inputs(
            config, data.asset, data.states, data.decoder, root=data.root, check_files=False
        )
        == 15
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda a, s, d: a.update(source_fidelity_gate=False),
        lambda a, s, d: a.update(source_fidelity_gate=1),
        lambda a, s, d: a.update(n_cases=74.0),
        lambda a, s, d: a.update(layer=15.0),
        lambda a, s, d: a.update(feature_selection_split="internal_heldout_development"),
        lambda a, s, d: a.update(independent_final_test=True),
        lambda a, s, d: a.update(whole_reconstruction_quality_threshold=0.8),
        lambda a, s, d: a["cases"].pop(),
        lambda a, s, d: a["cases"][-1].update(prompt="changed math"),
        lambda a, s, d: a["retained_topk"][next(iter(s))]["values"].__setitem__(0, True),
        lambda a, s, d: a["selection"]["banks"][0]["ordered_feature_ids"].append(80014),
        lambda a, s, d: s[next(iter(s))].update({15: torch.ones(4096, dtype=torch.float32)}),
        lambda a, s, d: s[next(iter(s))].update({15: torch.ones(5120, dtype=torch.bfloat16)}),
        lambda a, s, d: d.update(decoder_norms=torch.ones(81920)),
        lambda a, s, d: d.update(decoder_vectors=d["decoder_vectors"].to(torch.bfloat16)),
        lambda a, s, d: d["feature_ids"].__setitem__(0, 80014),
        lambda a, s, d: a["cached_baselines"][0]["prefill_state_sha256"].update({"15": "0" * 64}),
        lambda a, s, d: a["behavior_rows"].pop(),
    ],
)
def test_typed_protocol_coordinate_and_no_rank_mutation_rejected(fixture, change):
    data = fixture
    config = builder.config_recipe(
        data.root, builder.source_module.encoded(data.asset), data.anchor, data.dictionary, 15
    )
    change(data.asset, data.states, data.decoder)
    with pytest.raises((ValueError, KeyError)):
        builder.validate_inputs(
            config, data.asset, data.states, data.decoder, root=data.root, check_files=False
        )


def test_full_input_source_bytes_hash_guard_before_model_load(fixture):
    data = fixture
    files, jobs, _ = builder.build_inputs(data.root, data.plan, data.state)
    for relative, raw in files.items():
        path = data.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    assert (
        builder.validate_inputs(config, data.asset, data.states, data.decoder, root=data.root) == 15
    )
    (data.root / builder.SAE_HELPER_PATH).write_bytes(b"changed helper")
    with pytest.raises(ValueError, match="recipe_or_source_files_changed"):
        builder.validate_inputs(config, data.asset, data.states, data.decoder, root=data.root)


def test_no_eligible_bank_layer_skipped_not_force_empty_generation(fixture, monkeypatch):
    data = fixture
    monkeypatch.setattr(
        builder,
        "layer_source",
        lambda *args: (None, {"layer": args[-1], "reason": "no_discovery_qualified_positive_bank"}),
    )
    files, jobs, skipped = builder.build_inputs(data.root, data.plan, data.state)
    assert files == {} and jobs == [] and len(skipped) == 4


def test_false_source_fidelity_is_not_a_trusted_bank_even_if_full_completed(fixture, monkeypatch):
    data = fixture
    monkeypatch.undo()
    entry = data.plan["jobs"][0]
    config = data.root / entry["config"]
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(b'[run]\nname="preflight"\n')
    run = data.root / "results/runs" / ("20261006-000000_" + entry["id"])
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(config.read_bytes())
    data.state["jobs"][entry["id"]]["run_dir"] = run.as_posix()
    calls = []
    monkeypatch.setattr(
        builder.source_module,
        "audit_run",
        lambda *args, **kw: (
            calls.append(args) or {"source_fidelity_gate": False, "archive_sha256": "a" * 64}
        ),
    )
    payload, skip = builder.layer_source(data.root, data.plan, data.state, 15)
    assert payload is None and skip["reason"] == "preflight_source_fidelity_false"
    assert len(calls) == 1


def test_apply_is_append_only_idempotent_and_preserves_original_sources(fixture, monkeypatch):
    data = fixture
    monkeypatch.setattr(builder, "validate_plan", lambda *_: None)
    queue, state = data.root / "queue.json", data.root / "state.json"
    queue.write_bytes(builder.source_module.encoded(data.plan))
    state.write_bytes(builder.source_module.encoded(data.state))
    result = builder.prepare(queue, state, root=data.root, apply=True)
    assert result["applied"] is True
    actual = json.loads(queue.read_bytes())
    assert actual["jobs"][: len(data.plan["jobs"])] == data.plan["jobs"]
    assert len(actual["jobs"]) == len(data.plan["jobs"]) + 4
    before = snapshot(data.root)
    again = builder.prepare(queue, state, root=data.root, apply=True)
    assert again["resulting_jobs"] == result["resulting_jobs"]
    assert snapshot(data.root) == before


def test_queue_CAS_refuses_other_writer_before_asset_or_queue_write(fixture, monkeypatch):
    data = fixture
    queue, state = data.root / "queue.json", data.root / "state.json"
    queue.write_bytes(builder.source_module.encoded(data.plan))
    state.write_bytes(builder.source_module.encoded(data.state))
    original = builder.build_inputs

    def race(*args):
        values = original(*args)
        queue.write_bytes(b"user changed queue")
        return values

    monkeypatch.setattr(builder, "build_inputs", race)
    with pytest.raises(ValueError, match="Queue_changed_during"):
        builder.prepare(queue, state, root=data.root, apply=True)
    assert queue.read_bytes() == b"user changed queue"
    assert not (data.root / builder.paths(15)["asset"]).exists()


def pack_target(run):
    artifacts = run / "artifacts"
    raws = {
        path.name: path.read_bytes()
        for path in artifacts.iterdir()
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    run_name = config["run"]["name"]
    manifest = {
        "schema_version": 1,
        "run_name": run_name,
        "job": causal.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + run_name,
        "files": [
            {"name": name, "size": len(raw), "sha256": builder.preflight.digest(raw)}
            for name, raw in raws.items()
        ],
    }
    raws["artifact_manifest.json"] = builder.source_module.encoded(manifest)
    artifacts.joinpath("artifact_manifest.json").write_bytes(raws["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in raws.items():
            archive.writestr(name, raw)
    archive_raw = (run / "artifacts.zip").read_bytes()
    rows = json.loads(raws["responses.json"])
    receipt = {
        "scope": "full",
        "archive_sha256": builder.preflight.digest(archive_raw),
        "archive_bytes": len(archive_raw),
        "baseline_rows": 74,
        "intervention_rows": len(rows),
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "json_files": {
            name: {"size": len(raw), "sha256": builder.preflight.digest(raw)}
            for name, raw in raws.items()
            if name.endswith(".json")
        },
    }
    for name, value in {
        "collection_receipt.json": receipt,
        "collection_status.json": {"status": "collected", "compute_status": "validated_complete"},
        "exec_status.json": {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": True,
            "archive_sha256": receipt["archive_sha256"],
        },
        "launcher_manifest.json": {
            "payload": {
                "run_name": run_name,
                "job": causal.JOB,
                "source": "archive",
                "remote_output_root": "/content/mindscopex_artifacts",
            }
        },
    }.items():
        (run / name).write_bytes(builder.source_module.encoded(value))


@pytest.fixture
def complete_run(fixture, monkeypatch, request):
    """Actual 80 toy generates, 4144 true BF16 noops; real FULL target transport."""
    data = fixture
    # A genuinely positive FP32 contribution can quantize to zero. No-op reuse
    # must not fabricate another greedy repeat, even for random control slots.
    data.decoder["decoder_vectors"] *= getattr(request, "param", 1e-10)
    data.decoder["decoder_norms"][:50] = data.decoder["decoder_vectors"].norm(dim=0)
    data.dictionary = tensor_bytes(data.decoder)
    data.asset["selection"] = causal.select_banks(
        data.asset["cases"][:68],
        data.asset["behavior_rows"],
        {cid: causal.sparse_values(value) for cid, value in data.asset["retained_topk"].items()},
        data.decoder["decoder_norms"],
        layer=15,
    )
    source = (
        data.root / "results/runs" / ("20261006-000000_" + builder.preflight.name_for_layer(15))
    )
    source_art = source / "artifacts"
    source_art.mkdir(parents=True)
    behavior_run = data.root / "results/runs" / ("20261006-000001_" + behavior.NAME)
    (behavior_run / "artifacts").mkdir(parents=True)
    source_frozen = {
        "cases": data.asset["cases"][:68],
        "cached_baselines": data.asset["cached_baselines"],
        "source_provenance": {
            "source_run_directory": behavior_run.relative_to(data.root).as_posix()
        },
    }
    for path, raw in {
        source / "config.toml": b"source config",
        source / "source.zip": b"source archive stub verified by source-auditor injection",
        source / "collection_receipt.json": b"source receipt",
        source_art / "frozen_source.json": builder.source_module.encoded(source_frozen),
        source_art / "retained_topk_activations.json": builder.source_module.encoded(
            data.asset["retained_topk"]
        ),
        source_art / "cached_states.pt": data.anchor,
        source_art / "decoder_bank.pt": data.dictionary,
        behavior_run / "artifacts/baselines.json": builder.source_module.encoded(
            data.asset["behavior_rows"]
        ),
    }.items():
        path.write_bytes(raw)
    source_proof = {
        "source_fidelity_gate": True,
        "archive_sha256": "a" * 64,
        "file_sha256": {},
        "tensor_sha256": {},
        "model_proof": data.asset["source_model_proof"],
        "sae_provenance": data.asset["sae_provenance"],
        "decoder_export": {},
    }
    data.asset["source_provenance"] = {
        "preflight_run_directory": source.relative_to(data.root).as_posix(),
        "preflight_archive_sha256": source_proof["archive_sha256"],
        "preflight_file_sha256": {},
        "preflight_tensor_sha256": {},
        "preflight_config_sha256": builder.preflight.digest((source / "config.toml").read_bytes()),
        "preflight_source_zip_sha256": builder.preflight.digest(
            (source / "source.zip").read_bytes()
        ),
        "preflight_receipt_sha256": builder.preflight.digest(
            (source / "collection_receipt.json").read_bytes()
        ),
        "behavior": source_frozen["source_provenance"],
    }
    monkeypatch.setattr(
        builder.source_module, "audit_run", lambda *a, **kw: copy.deepcopy(source_proof)
    )
    monkeypatch.setattr(
        builder,
        "layer_source",
        lambda root, plan, state, layer: (
            ((copy.deepcopy(data.asset), data.anchor, data.dictionary), None)
            if layer == 15
            else (None, {"layer": layer, "reason": "not_ready"})
        ),
    )
    files, jobs, _ = builder.build_inputs(data.root, data.plan, data.state)
    for relative, raw in files.items():
        path = data.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    blocks = [torch.nn.Identity() for _ in range(32)]
    model = SimpleNamespace(
        training=False,
        parameters=lambda: [],
        get_output_embeddings=lambda: SimpleNamespace(weight=torch.ones(1, dtype=torch.bfloat16)),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=blocks)),
    )
    import experiments.jobs.sae_domain_transfer_preflight as original
    import mindscopex_analysis.pinned_qwen35_9b as pinned

    monkeypatch.setattr(
        pinned,
        "load_verified_model",
        lambda config, receipt_path: (
            receipt_path.write_bytes(
                builder.source_module.encoded(data.asset["source_model_proof"])
            )
            and (model, SimpleNamespace(), copy.deepcopy(data.asset["source_model_proof"]))
        ),
    )
    monkeypatch.setattr(
        behavior,
        "strict_chat_inputs",
        lambda *a: ({"input_ids": torch.tensor([[1, 2, 3]])}, [], False),
    )
    calls = []

    def generate(_model, _processor, case):
        calls.append(case["case_id"])
        blocks[15](torch.ones(1, 3, 4096, dtype=torch.bfloat16))
        source_states = {layer: torch.ones(4096, dtype=torch.bfloat16) for layer in causal.LAYERS}
        return scored_fixture_row(case, False, source_states)

    monkeypatch.setattr(behavior, "generate_record", generate)
    sae = SimpleNamespace(W_dec=data.decoder["decoder_vectors"])
    monkeypatch.setattr(
        original,
        "load_pinned_sae",
        lambda layer: (sae, copy.deepcopy(data.asset["sae_provenance"])),
    )
    encoded_sizes = []

    def encode_new(batch, _sae):
        encoded_sizes.append(batch.shape[0])
        return (
            torch.zeros(6, 4096),
            torch.full((6, 50), -0.1),
            torch.arange(50).expand(6, 50).clone(),
        )

    monkeypatch.setattr(original, "reconstruct_signed_topk", encode_new)
    monkeypatch.setattr(causal, "ROOT", data.root)
    output = causal.run(data.root / jobs[0]["config"], data.root / "output")
    run = data.root / "results/runs" / ("20261006-000002_" + causal.name_for_layer(15))
    run.mkdir()
    shutil.copytree(output, run / "artifacts")
    (run / "config.toml").write_bytes(files[jobs[0]["config"]])
    n = len(json.loads((run / "artifacts/responses.json").read_bytes()))
    (run / "artifacts/job.log").write_text(
        f"DONE frozen cached type causal: {n} complete planned slots\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative, raw in files.items():
            archive.writestr(relative, raw)
        for relative in builder.SOURCE_PATHS.values():
            archive.writestr(relative, (data.root / relative).read_bytes())
    pack_target(run)
    return SimpleNamespace(run=run, root=data.root, calls=calls, encoded_sizes=encoded_sizes)


def test_actual_toy_generate_native_hooks_no_reencoding_and_true_noop_ledger(complete_run):
    data = complete_run
    proof = builder.audit_run(data.run, root=data.root)
    summary = proof["descriptive_summary"]
    assert data.encoded_sizes == [6] and len(data.calls) == 80
    assert summary["n_identity"] == 74 and summary["identity_gate"] is True
    assert summary["n_generated_interventions"] == 0
    assert summary["n_noop_reused"] == summary["planned_interventions"] == 4144
    assert summary["total_actual_generations"] == 80
    assert proof["scientific_sae_trust_established"] is False
    assert all(
        not row["random_draws_are_independent_questions"]
        for row in summary["paired_active_controls"]
    )


def test_FULL_target_typed_scoring_edit_identity_matrix_and_hash_mutation_sweep(complete_run):
    data = complete_run
    artifacts = data.run / "artifacts"
    originals = {
        name: (artifacts / name).read_bytes()
        for name in builder.REQUIRED
        if name != "artifact_manifest.json"
    }
    mutations = [
        ("summary.json", lambda v: v.update(n_noop_reused=False)),
        ("progress.json", lambda v: v.update(total=float(v["total"]))),
        ("runtime.json", lambda v: v.update(reencoded_original_cases=False)),
        ("selection.json", lambda v: v["banks"][0]["ordered_feature_ids"].append(80014)),
        ("identity.json", lambda v: v[0].update(identity_exact=1)),
        ("identity.json", lambda v: v[0].update(prefill_patch_count=True)),
        ("identity.json", lambda v: v[0].update(actual_prefill_state_sha256="0" * 64)),
        ("responses.json", lambda v: v[0].update(status="generated")),
        ("responses.json", lambda v: v[0].update(layer=15.0)),
        ("responses.json", lambda v: v[0].update(control_seed=9701)),
        ("responses.json", lambda v: v[0]["edit"].update(active_feature_count=True)),
        ("responses.json", lambda v: v[0].update(raw_text="unjustified answer")),
        ("responses.json", lambda v: v.pop()),
        ("responses.json", lambda v: v.__setitem__(1, copy.deepcopy(v[0]))),
        ("frozen_source.json", lambda v: v["behavior_rows"][0].update(behavior_label="other")),
    ]
    for filename, mutate in mutations:
        value = json.loads(originals[filename])
        mutate(value)
        (artifacts / filename).write_bytes(builder.source_module.encoded(value))
        pack_target(data.run)
        with pytest.raises((ValueError, KeyError)):
            builder.audit_run(data.run, root=data.root)
        (artifacts / filename).write_bytes(originals[filename])
    pack_target(data.run)
    receipt = json.loads((data.run / "collection_receipt.json").read_bytes())
    for field in ("baseline_rows", "intervention_rows", "archive_bytes"):
        prior = receipt[field]
        receipt[field] = float(prior)
        (data.run / "collection_receipt.json").write_bytes(builder.source_module.encoded(receipt))
        with pytest.raises(ValueError):
            builder.audit_run(data.run, root=data.root)
        receipt[field] = prior
    (data.run / "collection_receipt.json").write_bytes(builder.source_module.encoded(receipt))
    archive_raw = (data.run / "artifacts.zip").read_bytes()
    (data.run / "artifacts.zip").write_bytes(archive_raw[:-10])
    with pytest.raises(ValueError, match="FULL_archive"):
        builder.audit_run(data.run, root=data.root)
    (data.run / "artifacts.zip").write_bytes(archive_raw)
    assert builder.audit_run(data.run, root=data.root)["technical_audit"] == "passed"


@pytest.mark.parametrize("complete_run", [1.0], indirect=True)
def test_actual_nonzero_generation_and_matched_RD_unavailable_RA_full_denominator(complete_run):
    data = complete_run
    proof = builder.audit_run(data.run, root=data.root)
    summary = proof["descriptive_summary"]
    assert summary["n_generated_interventions"] > 0
    assert summary["n_unavailable_controls"] > 0
    assert len(data.calls) == summary["total_actual_generations"]
    assert (
        (
            summary["n_generated_interventions"]
            + summary["n_unavailable_controls"]
            + summary["n_noop_reused"]
        )
        == summary["planned_interventions"]
        == 4144
    )
    rd = [
        row for row in summary["paired_active_controls"] if row["control_arm"] == "random_direction"
    ]
    ra = [row for row in summary["paired_active_controls"] if row["control_arm"] == "random_active"]
    assert all(row["active_matched_control_slots"] > 0 for row in rd)
    assert all(row["active_unavailable_control_slots"] > 0 for row in ra)
    assert all(row["active_matched_control_slots"] == 0 for row in ra)
