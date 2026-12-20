"""CPU-native FULL transfer fixture; upstream authorities are explicit test doubles.

The fixture validates actual hook/generation/ledger/ZIP behavior, not Qwen weights.
"""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_fixed_bank_transfer import cases
from test_targeted_type_bank_layer_causal import Model, Processor

from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_fixed_bank_transfer_20261007 as builder

ROOT = builder.ROOT


def test_transfer_family_boundary_preserves_authoritative_template_and_stratum():
    case = cases()[0]
    original = copy.deepcopy(case)
    projected = builder.execution_case(case, {"family": case["primary_type"]})
    assert projected["family"] == "role"
    assert projected["transfer_scope"] == case["transfer_scope"]
    assert case == original and case["family"] == "original_held_semantic_template"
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


def make_recipe(root):
    source_cases = cases()
    for case in source_cases:
        case["question"] = "FIXTURE_TRAP" if case["condition"] == "trap" else "FIXTURE_OTHER"
        case["prompt"] = case["question"] + builder.science.base.native.SUFFIX
    encoder, decoder = torch.zeros(64, 5120), torch.zeros(5120, 64)
    encoder[0, 0], encoder[1, 0], decoder[0, 0] = 1.0, 1.0, 1.0
    sae = QwenScopeSAE("cpu_toy_only", 55, encoder, decoder, torch.zeros(64), torch.zeros(5120), 50)
    model, processor = ContextModel(), ContextProcessor()
    rows, h0s, heads = {}, {}, {}
    for case in source_cases:
        row, captured = builder.science.generate_native(
            model, processor, case, layer=55, arm="baseline"
        )
        row["evaluation_role"] = case["evaluation_role"]
        cid = case["case_id"]
        rows[cid] = json.loads(json.dumps(row))
        h0s[cid], heads[cid] = captured["h0"], captured["head_input"]
    manifest = builder.own.load_manifest(ROOT)
    official = next(row for row in manifest["layers"] if row["layer"] == 55)
    pin = {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "filename": official["filename"],
        "file_sha256": official["lfs_sha256"],
        "layer_zero_based": 55,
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
    selected = {
        "feature_ids": [0, 1],
        "requested_widths": [8, 24],
        "bank_id": "L55_sealed",
        "layer_zero_based": 55,
        "eligible_pair_ids": ["different_DISC_pair"],
        "feature_IDs_copied_from_other_layer": False,
        "primary_type": "role",
        "gate": "B_OTHER",
        "scope": "family_exploratory_candidate",
    }
    protocol = builder.own.encoder_protocol(55, root=root)
    authority = {
        "kind": "FULL_all_generic_DISC_bank_chunks",
        "receipt": {"rule": builder.GENERIC_RULE},
        "source_run_directories": ["results/runs/CPU_fake_DISC"],
        "source_run_proofs": [{"run_name": "CPU_fake_DISC", "FULL": True}],
        "fixed_bank": selected,
        "selected_alpha": 1.25,
        "layer_zero_based": 55,
        "source_named_weight_snapshot": None,
        "source_model_regime": {
            "key": "snapshot_bytes:CPU_fixture",
            "cross_regime_pooling_allowed": False,
            "model_proof": proof,
        },
        "fit_semantic_groups": ["different_DISC_family"],
        "fit_pair_ids": ["different_DISC_pair"],
        "bank_primary_type": "role",
        "scope": "family_exploratory_candidate",
        "sae_checkpoint_receipt": pin,
        "encoder_protocol": protocol,
        "decoder_sha256": builder.tensor_digest(decoder[:, :2].contiguous()),
        "heldout_CF_math_used_for_selection": False,
    }
    recipient_source = {
        "kind": "generic_V1_whole96_FULL_internal_family_held",
        "source_runs": [],
        "source_job": builder.planner.TARGETED_JOB,
        "dataset_sha256": builder.generic.ASSET_SHA,
    }
    asset = {
        "schema_version": 1,
        "run_name": builder.science.PREFIX + "CPU_fixture",
        "evaluation_role": builder.science.ROLE,
        "metadata_family_protocol": builder.science.FAMILY_PROTOCOL,
        "stage": "fixed_sealed_bank_transfer",
        "layer_zero_based": 55,
        "fixed_bank": selected,
        "bank_authority": authority,
        "bank_primary_type": "role",
        "alpha": 1.25,
        "encoder_algorithm": protocol["algorithm"],
        "encoder_protocol": protocol,
        "cases": source_cases,
        "source_OFF_rows": rows,
        "source_h0_sha256": {cid: builder.tensor_digest(h0) for cid, h0 in h0s.items()},
        "source_model_regime": authority["source_model_regime"],
        "source_named_weight_snapshot": None,
        "model_manifest": model_manifest,
        "recipient_model_proofs": [proof],
        "recipient_source": recipient_source,
        "sae_checkpoint_receipt": pin,
        "source_code_sha256": {p: builder.core.file_sha(root / p) for p in builder.SOURCE_CLOSURE},
        "decoder_sha256": authority["decoder_sha256"],
        "feature_selection_allowed": False,
        "heldout_reranking_allowed": False,
    }
    anchors = {
        "layer_zero_based": 55,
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
    root = tmp_path_factory.mktemp("transferpure")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.base_builder.MODEL_MANIFEST_PATH,
        builder.generic.ASSET_PATH,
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
    ap, pp = "experiments/assets/CPU_transfer.json", "experiments/assets/CPU_transfer.pt"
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
        "replay_authority",
        lambda *a, **k: (
            asset["bank_authority"],
            {key: anchors[key] for key in ("feature_ids", "decoder_vectors", "decoder_bias")},
        ),
    )
    patch.setattr(
        builder,
        "recheck_recipient_source",
        lambda *a, **k: (
            asset["recipient_source"],
            {c["case_id"]: c for c in asset["cases"]},
            asset["source_OFF_rows"],
            anchors["h0_by_case"],
            anchors["head_input_by_case"],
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
    (run / "artifacts/job.log").write_text("DONE fixed-bank native transfer L55: CPU fixture\n")
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_FULL_transfer_native_identity_alias_all_denominators(actual_full):
    root, run, model = actual_full
    proof = builder.audit_run(run, root=root, checkpoint="CPU_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["counts"]["cases"] == 3
    assert proof["counts"]["planned_conditions"] == 18
    assert proof["counts"]["actual_generations"] == model.actual_generation_calls
    assert proof["n_aliased_conditions"] >= 8
    assert any(r["foil_to_correct_active"] for r in proof["strata"])
    assert all(
        r["correct_to_noncorrect"] == 0
        for r in proof["strata"]
        if r["condition"] in {"clean", "counterfactual"}
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "alpha",
        "int_alpha",
        "bank",
        "authority_selection",
        "layer_float",
        "missing_head",
        "firstlogit_missing",
        "SHA",
        "mixed_scope",
        "decoder",
        "namespace",
        "rerank",
    ],
)
def test_frozen_asset_mutations_refused(temp_root, mutation):
    asset, anchors, *_ = make_recipe(temp_root)
    if mutation == "alpha":
        asset["alpha"] = 2.0
    elif mutation == "int_alpha":
        asset["alpha"] = 1
    elif mutation == "bank":
        asset["fixed_bank"] = {**asset["fixed_bank"], "feature_ids": [1]}
    elif mutation == "authority_selection":
        asset["bank_authority"]["heldout_CF_math_used_for_selection"] = True
    elif mutation == "layer_float":
        asset["layer_zero_based"] = 55.0
    elif mutation == "missing_head":
        anchors["head_input_by_case"].pop(asset["cases"][0]["case_id"])
    elif mutation == "firstlogit_missing":
        asset["source_OFF_rows"][asset["cases"][0]["case_id"]].pop("first_head_logits")
    elif mutation == "SHA":
        asset["source_h0_sha256"][asset["cases"][0]["case_id"]] = "0" * 64
    elif mutation == "mixed_scope":
        asset["cases"][0]["transfer_scope"] = "normal_math"
    elif mutation == "decoder":
        anchors["decoder_vectors"][0, 0] += 1
    elif mutation == "namespace":
        asset["sae_checkpoint_receipt"]["layer_zero_based"] = 47
    else:
        asset["heldout_reranking_allowed"] = True
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)


def test_DISC_K8_first_clean_preserved_CF_ignored():
    banks = [
        {"feature_ids": [0], "requested_widths": [8], "bank_id": "K8"},
        {"feature_ids": [0, 1], "requested_widths": [24], "bank_id": "K24"},
    ]
    disc = [{**c, "split": "discovery"} for c in cases()]
    rows = [
        {
            "case_id": c["case_id"],
            "arm": a,
            "answer_label": (
                "other"
                if a == "baseline" and c["condition"] == "trap"
                else "invalid"
                if c["condition"] == "counterfactual"
                else "correct"
            ),
            "actual_edit_l2": 1.0,
        }
        for c in disc
        for a in ("baseline", "K8", "K24")
    ]
    chosen = builder.select_generic_arm(rows, disc, banks)
    assert chosen["arm"] == "K8"
    assert chosen["CF_math_heldout_used"] is False
    next(r for r in rows if r["case_id"].endswith("clean") and r["arm"] == "K8")["answer_label"] = (
        "invalid"
    )
    assert builder.select_generic_arm(rows, disc, banks)["arm"] == "K24"
    next(r for r in rows if r["case_id"].endswith("clean") and r["arm"] == "K24")[
        "answer_label"
    ] = "other"
    assert builder.select_generic_arm(rows, disc, banks) is None


def test_only_heldout_cannot_choose_bank():
    with pytest.raises(ValueError):
        builder.select_generic_arm([], cases(), [])


def test_short_K8_K24_alias_selects_logical8_without_fake_K8_generation():
    bank = [{"feature_ids": [0], "requested_widths": [8, 24], "bank_id": "short"}]
    disc = [{**c, "split": "discovery"} for c in cases()]
    rows = [
        {
            "case_id": c["case_id"],
            "arm": arm,
            "answer_label": "other"
            if arm == "baseline" and c["condition"] == "trap"
            else "correct",
            "actual_edit_l2": 1.0,
        }
        for c in disc
        for arm in ("baseline", "K24")
    ]
    choice = builder.select_generic_arm(rows, disc, bank)
    assert choice["arm"] == "K24" and choice["requested_width_selected"] == 8
    assert choice["physical_width_aliases"] == [8, 24]


def test_default_pure_no_authority_proposes_zero_and_writes_nothing(temp_root):
    before = {p.relative_to(temp_root): p.read_bytes() for p in temp_root.rglob("*") if p.is_file()}
    files, jobs, status = builder.build_inputs(root=temp_root)
    assert files == {} and jobs == [] and status["proposals"] == 0
    assert {
        p.relative_to(temp_root): p.read_bytes() for p in temp_root.rglob("*") if p.is_file()
    } == before


def test_pure_proposal_and_minimum_remaining_are_fixed(temp_root, monkeypatch):
    asset, anchors, *_ = make_recipe(temp_root)
    decoder = {k: anchors[k] for k in ("feature_ids", "decoder_vectors", "decoder_bias")}
    run = temp_root / "results/runs/CPU_dose"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_text("")
    monkeypatch.setattr(
        builder, "dose_authority", lambda *a, **k: (asset["bank_authority"], decoder)
    )
    monkeypatch.setattr(
        builder,
        "recipients",
        lambda *a, **k: [
            (
                asset["recipient_source"],
                asset["cases"],
                asset["source_OFF_rows"],
                anchors["h0_by_case"],
                anchors["head_input_by_case"],
            )
        ],
    )
    monkeypatch.setattr(
        builder, "recipient_model_proofs", lambda *a, **k: asset["recipient_model_proofs"]
    )
    before = {p.relative_to(temp_root): p.read_bytes() for p in temp_root.rglob("*") if p.is_file()}
    files, jobs, status = builder.build_inputs(root=temp_root, dose_run=run)
    again, again_jobs, _ = builder.build_inputs(root=temp_root, dose_run=run)
    assert files == again and jobs == again_jobs
    assert len(files) == 3 and len(jobs) == 1
    assert jobs[0]["expected_condition_slots"] == 18
    assert jobs[0]["min_remaining_seconds"] == 1200
    assert jobs[0]["max_attempts"] == 1
    assert jobs[0]["analysis"][0]["argv"][0] == builder.base_builder.NATIVE_PYTHON
    assert {
        p.relative_to(temp_root): p.read_bytes() for p in temp_root.rglob("*") if p.is_file()
    } == before
    path = next(p for p in files if p.endswith(".json"))
    (temp_root / path).write_bytes(b"collision")
    with pytest.raises(ValueError):
        builder.build_inputs(root=temp_root, dose_run=run)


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
        builder.generic.ASSET_PATH,
        "experiments/assets/CPU_transfer.json",
        "experiments/assets/CPU_transfer.pt",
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


@pytest.mark.parametrize("kind", ["missing_revision", "wrong_pin", "head", "class", "consumed"])
def test_recipient_model_protocol_cannot_be_silently_changed(temp_root, kind):
    asset, _, _, _, _, proof = make_recipe(temp_root)
    proof = copy.deepcopy(proof)
    if kind == "missing_revision":
        proof["requested_revision"] = None
    elif kind == "wrong_pin":
        proof["config_sha256"] = "0" * 64
    elif kind == "head":
        proof["head_dtype"] = "torch.float32"
    elif kind == "class":
        asset["recipient_model_proofs"][0]["processor_class"] = "historical_missing"
    else:
        proof["native_consumed_files_attested"] = True
    with pytest.raises(ValueError):
        builder.verify_model_continuity(proof, asset)


def test_generic_partial_DISC_chunks_create_no_authority(temp_root, monkeypatch):
    asset, anchors, *_ = make_recipe(temp_root)
    source = temp_root / "results/runs/partial_DISC"
    source.mkdir(parents=True, exist_ok=True)
    (source / "config.toml").write_text("")
    old = {
        "layer_zero_based": 55,
        "bundle_id": "same",
        "primary_type": "role",
        "behavior_gate": "B_OTHER",
        "bank_scope": "family_exploratory",
        "tested_pair_ids": ["pair1"],
        "original_DISC_pair_ids": ["pair1", "pair2"],
    }
    monkeypatch.setattr(builder.generic, "audit_run", lambda *a, **k: {"verified": True})
    monkeypatch.setattr(builder, "read_asset", lambda *a, **k: (source, {}, old, anchors))
    assert builder.generic_authorities([source], root=temp_root) == []


def test_none_selected_dose_returns_no_authority_not_forced_bank(temp_root, monkeypatch):
    sealed = {
        "before_any_CF_math_heldout_transfer": True,
        "selection": {
            "DISC_only": True,
            "CF_math_heldout_used": False,
            "baseline_trap_wrong_clean_correct": False,
            "selected_alpha": None,
        },
    }
    monkeypatch.setattr(
        builder.dose,
        "audit_run",
        lambda *a, **k: {"causal_protocol_gate": True, "sealed_receipt": sealed},
    )
    assert builder.dose_authority("unused", root=temp_root) is None


@pytest.mark.parametrize("mutation", ["CF_used", "not_DISC", "unverified", "outside_grid"])
def test_dose_authority_cannot_select_from_transfer(temp_root, monkeypatch, mutation):
    sealed = {
        "before_any_CF_math_heldout_transfer": True,
        "selection": {
            "DISC_only": True,
            "CF_math_heldout_used": False,
            "baseline_trap_wrong_clean_correct": True,
            "selected_alpha": 1.0,
        },
    }
    proof = {"causal_protocol_gate": True, "sealed_receipt": sealed}
    if mutation == "CF_used":
        sealed["selection"]["CF_math_heldout_used"] = True
    elif mutation == "not_DISC":
        sealed["selection"]["DISC_only"] = False
    elif mutation == "unverified":
        proof["causal_protocol_gate"] = False
    else:
        sealed["selection"]["selected_alpha"] = 1.25
    monkeypatch.setattr(builder.dose, "audit_run", lambda *a, **k: proof)
    with pytest.raises(ValueError):
        builder.dose_authority("unused", root=temp_root)


def test_explicit_V2_adapter_rejects_V1_even_with_same_model(tmp_path):
    run = tmp_path / "results/runs/wrong_V1"
    run.mkdir(parents=True)
    (run / "config.toml").write_text(
        '[run]\njob="targeted_multimodel_behavior"\n[model]\nid="Qwen/Qwen3.5-27B"\n'
        '[probe]\ncohort_path="wrong"\n[provenance]\ncohort_sha256="wrong"\n'
    )
    with pytest.raises(ValueError):
        builder.math_source(run, root=tmp_path)


def test_generic_DISC_CF_replay_avoided():
    authority = {"kind": "FULL_all_generic_DISC_bank_chunks"}
    assert builder.known_CF_source(authority) is None


def test_dose_known_CF_uses_exact_reference_condition_names(temp_root, monkeypatch):
    source = temp_root / "results/runs/dose_reference"
    source.mkdir(parents=True)
    cases = [
        {"case_id": f"cf{n}", "pair_id": "fit_pair", "condition": f"counterfactual_{n}"}
        for n in (1, 2)
    ]
    rows = [{"case_id": c["case_id"], "arm": "baseline"} for c in cases]
    states = {c["case_id"] + ":baseline": torch.zeros(5120) for c in cases}
    proof = {"verified": True}
    monkeypatch.setattr(
        builder,
        "read_asset",
        lambda *a, **k: (source, {}, {"reference_FULL": {"run_directory": "J_FULL"}}, {}),
    )
    monkeypatch.setattr(
        builder.dose,
        "read_reference",
        lambda *a, **k: (
            proof,
            {"cases": cases},
            {},
            rows,
            {"captured_states": states, "head_inputs": states},
        ),
    )
    authority = {
        "kind": "FULL_sealed_DISC_fixed_grid_dose",
        "source_run_directories": [str(source)],
        "fit_pair_ids": ["fit_pair"],
    }
    record, selected, off, h0s, heads = builder.known_CF_source(authority, root=temp_root)
    assert record["proof"] == proof
    assert selected == cases
    assert set(off) == set(h0s) == set(heads) == {"cf1", "cf2"}
    cases[1]["condition"] = "counterfactual_1"
    with pytest.raises(ValueError, match="Exactly_two_known_development_CF"):
        builder.known_CF_source(authority, root=temp_root)


def test_missing_whole96_recipients_are_waiting_not_partial():
    assert builder.held_source([]) is None
    with pytest.raises(ValueError):
        builder.held_source(["one"])
