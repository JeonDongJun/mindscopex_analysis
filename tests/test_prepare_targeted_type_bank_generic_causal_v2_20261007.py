"""Pure generic source guards and actual native CPU FULL alias fixture.

All upstream model/SAE/source authorities in the FULL fixture are explicitly tiny
test doubles. ZIP/CRC/member hashes, generation hooks, row grading and ledger audits
are real. The fixture is not evidence about the real Qwen checkpoint.
"""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_type_bank_generic_causal_v2 import banks, cases
from test_targeted_type_bank_layer_causal import Model, Processor

from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as builder

ROOT = builder.ROOT


def test_family_boundary_is_explicit_projection_without_source_mutation():
    case = cases()[0]
    original = copy.deepcopy(case)
    row = {"family": case["primary_type"], "evaluation_role": builder.science.ROLE}
    projected = builder.execution_case(case, row)
    assert projected["family"] == "role" and projected["evaluation_role"] == builder.science.ROLE
    assert case == original and case["family"] == "original_semantic_template"
    for field in ("prompt", "correct_answer", "lure_answer", "semantic_group", "split"):
        assert projected[field] == case[field]
    with pytest.raises(ValueError):
        builder.execution_case(case, {"family": case["family"]})


def repack(run):
    artifacts = run / "artifacts"
    raw = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": config["run"]["name"],
        "job": builder.science.JOB,
        "job_returncode": 0,
        "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
        "files": [
            {"name": name, "size": len(value), "sha256": builder.planner.digest(value)}
            for name, value in raw.items()
        ],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, value in raw.items():
            archive.writestr(name, value)
    payload = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.planner.digest(payload),
        "archive_bytes": len(payload),
        "baseline_rows": len(json.loads(raw["baselines.json"])),
        "intervention_rows": len(json.loads(raw["responses.json"])),
        "json_files": {
            name: {"size": len(value), "sha256": builder.planner.digest(value)}
            for name, value in raw.items()
            if name.endswith(".json")
        },
    }
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(
        builder.encoded({"status": "collected", "compute_status": "validated_complete"})
    )
    (run / "exec_status.json").write_bytes(
        builder.encoded(
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": receipt["archive_sha256"],
            }
        )
    )


class ContextModel(Model):
    def generate(self, **kwargs):
        assert kwargs["use_cache"] is True and kwargs["do_sample"] is False
        assert kwargs["num_beams"] == 1 and kwargs["max_new_tokens"] == 64
        self.actual_generation_calls += 1
        ids = kwargs["input_ids"]
        initial = 2.0 if ids[0, 0] == 14 else -3.0
        hidden = torch.full((1, ids.shape[1], 5120), initial, dtype=torch.bfloat16)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        answer = int(self.lm_head(hidden)[0, -1].argmax())
        return torch.cat([ids, torch.tensor([[answer, 99]])], dim=1)


class ContextProcessor(Processor):
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        user = messages[-1]["content"]
        if isinstance(user, list):
            user = user[0]["text"]
        return {"input_ids": torch.tensor([[14 if "FIXTURE_TRAP" in user else 13, 11, 12]])}


def make_recipe(root, layer=55):
    source_cases = cases()
    for case in source_cases:
        case["question"] = "FIXTURE_TRAP" if case["condition"] == "trap" else "FIXTURE_OTHER"
        case["prompt"] = case["question"] + builder.science.base.native.SUFFIX
    encoder, decoder = torch.zeros(64, 5120), torch.zeros(5120, 64)
    encoder[0, 0], encoder[1, 0], decoder[0, 0] = 1.0, 1.0, 1.0
    sae = QwenScopeSAE(
        "cpu_toy_only", layer, encoder, decoder, torch.zeros(64), torch.zeros(5120), 50
    )
    model, processor = ContextModel(), ContextProcessor()
    rows, h0s, heads, encodings = {}, {}, {}, {}
    for case in source_cases:
        row, captured = builder.science.generate_native(
            model, processor, case, layer=layer, arm="baseline"
        )
        row["evaluation_role"] = case["evaluation_role"]
        cid = case["case_id"]
        rows[cid] = json.loads(json.dumps(row))
        h0s[cid], heads[cid] = captured["h0"], captured["head_input"]
        encodings[cid] = builder.own.canonical_layer_encode(captured["h0"], sae)
    manifest = builder.own.load_manifest(ROOT)
    official = next(row for row in manifest["layers"] if row["layer"] == layer)
    pin = {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "filename": official["filename"],
        "file_sha256": official["lfs_sha256"],
        "layer_zero_based": layer,
    }
    model_manifest = json.loads((ROOT / builder.base_builder.MODEL_MANIFEST_PATH).read_bytes())[
        "models"
    ][builder.core.MODEL]
    proof = {
        "model_id": builder.core.MODEL,
        "requested_revision": model_manifest["revision"],
        "config_sha256": model_manifest["config_sha256"],
        "verified_snapshot_shards": model_manifest["shards"],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    selected = banks()
    for bank in selected:
        bank.update(
            bank_id=f"L{layer}_" + bank["bank_id"],
            layer_zero_based=layer,
            eligible_pair_ids=["not_transport02"],
            feature_IDs_copied_from_other_layer=False,
            primary_type="role",
            gate="B_OTHER",
            scope="family_exploratory_candidate",
        )
    protocol = builder.own.encoder_protocol(layer, root=root)
    source_runs = [
        {
            "job": builder.planner.TARGETED_JOB,
            "run_directory": "results/runs/CPU_fake_source_" + str(i),
            "run_name": "CPU_fake_source_" + str(i),
        }
        for i in range(3)
    ]
    asset = {
        "run_name": builder.science.PREFIX + f"L{layer}_CPU_fixture",
        "evaluation_role": builder.science.ROLE,
        "metadata_family_protocol": builder.science.FAMILY_PROTOCOL,
        "stage": "discovery_causal",
        "layer_zero_based": layer,
        "banks": selected,
        "bank_scope": "family_exploratory_candidate",
        "primary_type": "role",
        "behavior_gate": "B_OTHER",
        "alpha": 1.25,
        "encoder_algorithm": protocol["algorithm"],
        "encoder_protocol": protocol,
        "cases": source_cases,
        "source_OFF_rows": rows,
        "source_fit_encodings": {
            cid: enc for cid, enc in encodings.items() if not cid.endswith("counterfactual")
        },
        "source_h0_sha256": {cid: builder.tensor_digest(h0) for cid, h0 in h0s.items()},
        "source_model_regime": {
            "key": "snapshot_bytes:CPU_fixture",
            "cross_regime_pooling_allowed": False,
            "model_proof": proof,
        },
        "source_named_weight_snapshot": None,
        "historical_named_snapshot_claimed": False,
        "model_manifest": model_manifest,
        "sae_checkpoint_receipt": pin,
        "source_code_sha256": {p: builder.core.file_sha(root / p) for p in builder.SOURCE_CLOSURE},
        "decoder_sha256": builder.tensor_digest(decoder[:, :2].contiguous()),
        "source_runs": source_runs,
        "tested_pair_ids": ["not_transport02"],
        "original_DISC_pair_ids": ["not_transport02"],
        "bundle_id": "CPU_fake_bundle",
        "scanner_provenance": {"scanner_directory": "CPU_fake_scanner"},
        "feature_selection_allowed": False,
        "heldout_reranking_allowed": False,
        "whole96_FULL_required": True,
        "all_cohort_cases_FULL_verified": True,
        "asset_path": builder.ASSET_PATH,
        "dataset_sha256": builder.ASSET_SHA,
    }
    anchors = {
        "layer_zero_based": layer,
        "h0_by_case": h0s,
        "head_input_by_case": heads,
        "feature_ids": torch.arange(2),
        "decoder_vectors": decoder[:, :2].contiguous(),
        "decoder_bias": sae.b_dec,
        "RD_directions": builder.science.base.frozen_random_directions(),
    }
    return asset, anchors, sae, model, processor, proof


@pytest.fixture(scope="module")
def temp_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("genericpure")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.base_builder.MODEL_MANIFEST_PATH,
        builder.ASSET_PATH,
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    return root


@pytest.fixture(scope="module")
def actual_full(temp_root):
    root = temp_root
    asset, anchors, sae, _, processor, proof = make_recipe(root)
    model = ContextModel()
    ap, pp = "experiments/assets/CPU_fixture.json", "experiments/assets/CPU_fixture.pt"
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    pt = buffer.getvalue()
    (root / ap).write_bytes(raw)
    (root / pp).write_bytes(pt)
    config = builder.config_for(asset, ap, raw, pp, pt)
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    (root / cp).parent.mkdir(parents=True, exist_ok=True)
    (root / cp).write_text(builder.render_toml(config))
    patch = pytest.MonkeyPatch()
    import huggingface_hub

    patch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "CPU_toy_only")
    patch.setattr(builder.science, "ROOT", root)
    patch.setattr(builder.science.base.native, "load_model", lambda *a: (model, processor, proof))
    patch.setattr(
        builder.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    patch.setattr(
        builder,
        "source_cases",
        lambda *a, **k: (
            {c["case_id"]: c for c in asset["cases"]},
            asset["source_OFF_rows"],
            anchors["h0_by_case"],
            anchors["head_input_by_case"],
        ),
    )
    patch.setattr(builder, "verify_scanner_link", lambda *a, **k: True)
    patch.setattr(builder, "verify_candidate_bundle", lambda *a, **k: True)
    patch.setattr(
        builder.base_builder,
        "read_scanner_bundle",
        lambda *a, **k: (
            {"bundles": [{"bundle_id": asset["bundle_id"]}]},
            {},
            asset["scanner_provenance"],
        ),
    )
    destination = builder.science.run(root / cp, root / "outputs")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(destination), run / "artifacts")
    (run / "config.toml").write_bytes((root / cp).read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], ap, pp, cp):
            archive.write(root / path, path)
    (run / "artifacts/job.log").write_text(
        "DONE generic own-layer native causal L55: CPU fixture\n"
    )
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_native_FULL_three_input_seven_slots_and_zero_aliases(actual_full):
    root, run, model = actual_full
    proof = builder.audit_run(run, root=root, checkpoint="CPU_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["counts"]["cases"] == 3 and proof["counts"]["planned_conditions"] == 21
    assert proof["n_aliased_conditions"] >= 6
    assert proof["n_generated_conditions"] == model.actual_generation_calls
    assert proof["historical_named_snapshot_claimed"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "partial",
        "wrong_job",
        "named",
        "wrong_asset",
        "pooled",
        "duplicate_shard",
        "heldout",
        "missing_head",
        "layer_float",
        "CF_fit",
        "source_logit_missing",
    ],
)
def test_generic_input_proof_or_selection_boundary_rejected(temp_root, mutation):
    asset, anchors, *_ = make_recipe(temp_root)
    if mutation == "partial":
        asset["all_cohort_cases_FULL_verified"] = False
    elif mutation == "wrong_job":
        asset["source_runs"][0]["job"] = "targeted_multimodel_behavior_v2"
    elif mutation == "named":
        asset["source_named_weight_snapshot"] = {"invented": True}
    elif mutation == "wrong_asset":
        asset["dataset_sha256"] = "0" * 64
    elif mutation == "pooled":
        asset["source_model_regime"]["cross_regime_pooling_allowed"] = True
    elif mutation == "duplicate_shard":
        asset["source_runs"][1] = copy.deepcopy(asset["source_runs"][0])
    elif mutation == "heldout":
        asset["cases"][0]["split"] = "internal_heldout_development"
    elif mutation == "missing_head":
        anchors["head_input_by_case"].pop(asset["cases"][0]["case_id"])
    elif mutation == "layer_float":
        asset["layer_zero_based"] = 55.0
    elif mutation == "CF_fit":
        asset["source_fit_encodings"][asset["cases"][2]["case_id"]] = {}
    else:
        asset["source_OFF_rows"][asset["cases"][0]["case_id"]].pop("first_head_logits")
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)


@pytest.mark.parametrize(
    "mutation",
    [
        "alias_raw",
        "alias_calls",
        "alias_source",
        "head",
        "h0",
        "physical_post",
        "role",
        "float_progress",
        "done",
        "uploaded_config",
        "snapshot",
        "regime",
        "receipt_float",
    ],
)
def test_FULL_target_mutation_refused_even_with_new_crypto(actual_full, tmp_path, mutation):
    source_root, source_run, _ = actual_full
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.base_builder.MODEL_MANIFEST_PATH,
        builder.ASSET_PATH,
        "experiments/assets/CPU_fixture.json",
        "experiments/assets/CPU_fixture.pt",
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, target)
    run = tmp_path / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    alias = next(row for row in rows if row["generation_calls"] == 0)
    if mutation == "alias_raw":
        alias["raw_text"] = "changed"
    elif mutation == "alias_calls":
        alias["generation_calls"] = 1
    elif mutation == "alias_source":
        alias["alias_of_condition_key"] = "foreign:baseline"
    elif mutation in {"head", "h0", "physical_post"}:
        name = {"head": "head_inputs", "h0": "captured_states", "physical_post": "applied_states"}[
            mutation
        ]
        tensors = torch.load(artifacts / (name + ".pt"), weights_only=True)
        tensors[alias["condition_key"]][0] += 1
        torch.save(tensors, artifacts / (name + ".pt"))
    elif mutation == "role":
        rows[0]["evaluation_role"] = "source_role"
    elif mutation == "float_progress":
        progress = json.loads((artifacts / "progress.json").read_bytes())
        progress["completed"] = float(progress["completed"])
        (artifacts / "progress.json").write_bytes(builder.encoded(progress))
    elif mutation in {"snapshot", "regime"}:
        runtime = json.loads((artifacts / "runtime.json").read_bytes())
        if mutation == "snapshot":
            runtime["final_weight_snapshot"]["head_dtype"] = "torch.float32"
        else:
            runtime["fresh_named_weights_continuity_scope"] = "historical_proof_invented"
        (artifacts / "runtime.json").write_bytes(builder.encoded(runtime))
    elif mutation == "uploaded_config":
        with zipfile.ZipFile(run / "source.zip") as archive:
            uploaded = {name: archive.read(name) for name in archive.namelist()}
        cp = "experiments/configs/" + source_run.name + ".toml"
        uploaded[cp] = b"foreign config"
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for name, value in uploaded.items():
                archive.writestr(name, value)
    (artifacts / "response_ledger.json").write_bytes(builder.encoded(rows))
    (artifacts / "baselines.json").write_bytes(
        builder.encoded([r for r in rows if r["arm"] == "baseline"])
    )
    (artifacts / "responses.json").write_bytes(
        builder.encoded([r for r in rows if r["arm"] != "baseline"])
    )
    repack(run)
    if mutation == "done":
        status = json.loads((run / "exec_status.json").read_bytes())
        status["done_marker_seen"] = False
        (run / "exec_status.json").write_bytes(builder.encoded(status))
    elif mutation == "receipt_float":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["baseline_rows"] = 3.0
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    with pytest.raises(ValueError):
        builder.audit_run(run, root=tmp_path, checkpoint="CPU_toy_only")


def test_default_pure_waiting_never_creates_files(temp_root, monkeypatch):
    monkeypatch.setattr(
        builder.base_builder,
        "read_scanner_bundle",
        lambda *a, **k: (None, None, {"status": "waiting"}),
    )
    before = set(temp_root.rglob("*"))
    files, jobs, status = builder.build_inputs("missing", root=temp_root)
    assert files == {} and jobs == [] and status["proposals"] == 0
    assert before == set(temp_root.rglob("*"))


@pytest.fixture
def proposal_authorities(temp_root, monkeypatch):
    """Actual 96 literal inventory; upstream weights/scanner proof is a CPU double."""
    asset, anchors, sae, _, _, _ = make_recipe(temp_root)
    raw = json.loads((temp_root / builder.ASSET_PATH).read_bytes())
    source_cases = {c["case_id"]: copy.deepcopy(c) for c in raw["cases"]}
    for case in source_cases.values():
        case["prompt"] = case["question"] + builder.science.base.native.SUFFIX
    pid = next(
        c["pair_id"]
        for c in source_cases.values()
        if c["split"] == "discovery" and c["condition"] == "trap"
    )
    kind = next(c["primary_type"] for c in source_cases.values() if c["pair_id"] == pid)
    source_h0 = {cid: torch.ones(5120, dtype=torch.bfloat16) for cid in source_cases}
    heads = {cid: v.clone() for cid, v in source_h0.items()}
    rows = {
        cid: {
            "case_id": cid,
            "enable_thinking": False,
            "generation_calls": 1,
            "first_head_input_sha256": builder.tensor_digest(heads[cid]),
            "first_head_logits": {"capture_count": 1, "head_logits_dtype": "torch.bfloat16"},
        }
        for cid in source_cases
    }
    selected = copy.deepcopy(asset["banks"])
    for bank in selected:
        bank["eligible_pair_ids"], bank["primary_type"] = [pid], kind
    fit = {
        cid: builder.own.canonical_layer_encode(v, sae)
        for cid, v in source_h0.items()
        if source_cases[cid]["pair_id"] == pid
        and source_cases[cid]["condition"] in {"trap", "clean"}
    }
    bundle = {
        "layer_zero_based": 55,
        "asset_path": builder.ASSET_PATH,
        "dataset_sha256": builder.ASSET_SHA,
        "native_named_weight_snapshot": None,
        "model_regime": asset["source_model_regime"],
        "source_runs": asset["source_runs"],
        "all_cohort_cases_FULL_verified": True,
        "selection": {"banks": selected},
        "bundle_id": "CPU_pure_proposal",
        "encoder_protocol": asset["encoder_protocol"],
        "encoder_algorithm": asset["encoder_algorithm"],
    }
    receipt = {"manifest_sha256": "f" * 64, "scanner_directory": "CPU_fake"}
    checkpoint = temp_root / "CPU_fake_checkpoint"
    checkpoint.write_bytes(b"not_a_real_SAE")
    monkeypatch.setattr(
        builder.base_builder,
        "read_scanner_bundle",
        lambda *a, **k: ({"bundles": [bundle]}, {"fixture": True}, receipt),
    )
    monkeypatch.setattr(
        builder.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    values = source_cases, rows, source_h0, heads, fit
    monkeypatch.setattr(builder, "verify_candidate_bundle", lambda *a, **k: values)
    monkeypatch.setattr(builder, "source_cases", lambda *a, **k: values[:4])
    return bundle, checkpoint


def test_pure_full_generic_proposals_are_three_input_and_deterministic(
    temp_root,
    proposal_authorities,
):
    _, checkpoint = proposal_authorities
    before = set(temp_root.rglob("*"))
    first = builder.build_inputs(
        "CPU_fake", checkpoint_paths={55: checkpoint}, layers=(55,), root=temp_root
    )
    second = builder.build_inputs(
        "CPU_fake", checkpoint_paths={55: checkpoint}, layers=(55,), root=temp_root
    )
    assert first == second and set(temp_root.rglob("*")) == before
    files, jobs, status = first
    assert len(files) == 3 and len(jobs) == status["proposals"] == 1
    assert jobs[0]["expected_unique_inputs"] == 3
    assert jobs[0]["expected_condition_slots"] == 21
    assert jobs[0]["analysis"][0]["argv"][0] == builder.base_builder.NATIVE_PYTHON
    assert jobs[0].get("depends_on", []) == []
    assert jobs[0]["source_full_preconditions_validated_at_prepare"] is True
    assert jobs[0]["original_failed_workflow_not_promoted"] is True
    assert len(jobs[0]["original_source_job_ids"]) == 3
    proposal = json.loads(next(value for path, value in files.items() if path.endswith(".json")))
    assert proposal["source_named_weight_snapshot"] is None
    assert proposal["historical_named_snapshot_claimed"] is False
    assert {c["condition"] for c in proposal["cases"]} == {"trap", "clean", "counterfactual"}


def test_partial_source_bundle_never_generates_a_proposal(temp_root, proposal_authorities):
    bundle, checkpoint = proposal_authorities
    bundle["all_cohort_cases_FULL_verified"] = False
    files, jobs, status = builder.build_inputs(
        "CPU_fake", checkpoint_paths={55: checkpoint}, layers=(55,), root=temp_root
    )
    assert files == {} and jobs == []
    assert status["layers"][0]["status"] == "waiting_whole96_FULL"


def test_existing_changed_generic_proposal_fails_closed(temp_root, proposal_authorities):
    _, checkpoint = proposal_authorities
    files, _, _ = builder.build_inputs(
        "CPU_fake", checkpoint_paths={55: checkpoint}, layers=(55,), root=temp_root
    )
    path = next(p for p in files if p.endswith(".json"))
    (temp_root / path).write_bytes(b"immutable_collision")
    try:
        with pytest.raises(ValueError, match="immutable"):
            builder.build_inputs(
                "CPU_fake", checkpoint_paths={55: checkpoint}, layers=(55,), root=temp_root
            )
    finally:
        (temp_root / path).unlink()
