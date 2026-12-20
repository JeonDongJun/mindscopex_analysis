"""Pure proposal/config/source guard regressions; no model or remote calls."""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_type_bank_layer_causal_20261007 as builder

ROOT = builder.ROOT


def vector(value=0.0, dtype=torch.bfloat16):
    result = torch.zeros(5120, dtype=dtype)
    result[0] = value
    return result


def sae_for(layer):
    encoder = torch.zeros(64, 5120, dtype=torch.float32)
    decoder = torch.zeros(5120, 64, dtype=torch.float32)
    encoder[0, 0], encoder[1, 0] = 1.0, -1.0
    decoder[0, 0], decoder[0, 1] = 1.0, 2.0
    return QwenScopeSAE("toy_only", layer, encoder, decoder, torch.zeros(64), torch.zeros(5120), 50)


def recipe(root, layer=47):
    manifest = builder.own.load_manifest(ROOT)
    official = next(row for row in manifest["layers"] if row["layer"] == layer)
    pin = {"repo_id": manifest["repo_id"], "revision": manifest["revision"],
           "filename": official["filename"], "file_sha256": official["lfs_sha256"],
           "layer_zero_based": layer}
    conditions = ("trap", "clean", "counterfactual_1", "counterfactual_2")
    cases = [{"case_id": builder.science.PAIR_ID + "_" + condition,
              "pair_id": builder.science.PAIR_ID, "condition": condition,
              "split": "discovery" if condition in {"trap", "clean"} else "safety_only",
              "question": "Fixture only", "prompt": "Fixture only\nAnswer:",
              "correct_answer": "1", "lure_answer": "0", "primary_type": "premise",
              "semantic_group": "goal_object_transport", "template_id": "fixture"}
             for condition in conditions]
    banks = [{"bank_id": f"L{layer}_fixture{width}", "feature_ids": ids,
              "requested_widths": [width], "actual_width": len(ids),
              "layer_zero_based": layer, "feature_IDs_copied_from_other_layer": False,
              "eligible_pair_ids": [builder.science.PAIR_ID], "primary_type": "premise",
              "gate": "B_OTHER", "scope": "family_exploratory_candidate"}
             for width, ids in ((8, [0]), (24, [0, 1]))]
    sae = sae_for(layer)
    anchors = {"layer_zero_based": layer,
               "h0_by_case": {case["case_id"]: vector(2) for case in cases},
               "head_input_by_case": {}, "feature_ids": torch.tensor([0, 1]),
               "decoder_vectors": sae.W_dec[:, [0, 1]].contiguous(),
               "decoder_bias": sae.b_dec.clone(),
               "RD_directions": builder.science.base.frozen_random_directions()}
    code_sha = {path: builder.core.file_sha(root / path) for path in builder.SOURCE_CLOSURE}
    model_manifest = json.loads((root / builder.base_builder.MODEL_MANIFEST_PATH).read_bytes())[
        "models"][builder.core.MODEL]
    protocol = builder.own.encoder_protocol(layer, root=root)
    asset = {"schema_version": 1, "run_name": builder.science.PREFIX + f"L{layer}_fixture",
             "evaluation_role": builder.science.ROLE, "stage": "discovery_causal",
             "layer_zero_based": layer, "bundle_id": f"L{layer}_fixture",
             "banks": banks, "bank_scope": "family_exploratory_candidate",
             "primary_type": "premise", "behavior_gate": "B_OTHER", "alpha": 1.25,
             "encoder_algorithm": protocol["algorithm"], "encoder_protocol": protocol,
             "cases": cases, "source_OFF_rows": {
                 case["case_id"]: {"case_id": case["case_id"], "enable_thinking": False,
                                   "generation_calls": 1, "raw_text": "1",
                                   "prompt_token_ids": [10], "generated_token_ids": [1, 99]}
                 for case in cases},
             "source_h0_sha256": {cid: builder.tensor_digest(h0)
                                   for cid, h0 in anchors["h0_by_case"].items()},
             "source_fit_encodings": {
                 case["case_id"]: builder.own.canonical_layer_encode(vector(2), sae)
                 for case in cases if case["condition"] in {"trap", "clean"}},
             "source_model_regime": {"key": "toy_known_named_weights", "model_proof": {}},
             "source_named_weight_snapshot": {"head_dtype": "torch.bfloat16", "hash": "fixture"},
             "model_manifest": model_manifest, "sae_checkpoint_receipt": pin,
             "decoder_sha256": builder.tensor_digest(anchors["decoder_vectors"]),
             "source_code_sha256": code_sha, "scanner_provenance": {}, "source_runs": [],
             "original_DISC_pair_ids": [builder.science.PAIR_ID],
             "feature_selection_allowed": False, "heldout_reranking_allowed": False}
    return asset, anchors


@pytest.fixture
def temp_root(tmp_path):
    for relative in (*builder.SOURCE_CLOSURE, builder.base_builder.MODEL_MANIFEST_PATH):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


def install_recipe(root, asset, anchors):
    asset_path = "experiments/assets/fixture.json"
    anchor_path = "experiments/assets/fixture.pt"
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    (root / asset_path).write_bytes(raw)
    (root / anchor_path).write_bytes(anchor_raw)
    return builder.config_for(asset, asset_path, raw, anchor_path, anchor_raw)


@pytest.mark.parametrize("layer", [47, 55, 63])
def test_load_exact_own_layer_recipe_and_real_source_sha(temp_root, layer):
    asset, anchors = recipe(temp_root, layer)
    config = install_recipe(temp_root, asset, anchors)
    actual, saved = builder.load_inputs(config, root=temp_root)
    assert actual == asset
    assert builder.tensor_tree_equal(saved, anchors)
    assert config["run"]["job"] == builder.science.JOB
    assert config["probe"]["layer_zero_based"] == layer
    assert config["generation"]["use_cache"] is True
    assert len(builder.science.base.planned_attempts(asset["cases"], asset["banks"])) == 28


@pytest.mark.parametrize("mutation", [
    "layer_float", "layer_bool", "wrong_namespace", "wrong_SAE", "bank_layer", "copied_ID",
    "source_h0", "head_fp32", "decoder_fp16", "negative_ID", "bool_ID", "heldout_fit",
    "missing_CF", "wrong_pair", "changed_alpha", "zero_width", "random_bytes", "partial_source",
])
def test_actual_asset_coordinate_or_scope_mutation_refused(temp_root, mutation):
    asset, anchors = recipe(temp_root)
    if mutation == "layer_float":
        asset["layer_zero_based"] = 47.0
    elif mutation == "layer_bool":
        asset["layer_zero_based"] = True
    elif mutation == "wrong_namespace":
        asset["banks"][0]["bank_id"] = "L55_wrong"
    elif mutation == "wrong_SAE":
        asset["sae_checkpoint_receipt"]["filename"] = "layer55.sae.pt"
    elif mutation == "bank_layer":
        asset["banks"][0]["layer_zero_based"] = 55
    elif mutation == "copied_ID":
        asset["banks"][0]["feature_IDs_copied_from_other_layer"] = True
    elif mutation == "source_h0":
        anchors["h0_by_case"][asset["cases"][0]["case_id"]][0] = 3
    elif mutation == "head_fp32":
        anchors["head_input_by_case"][asset["cases"][0]["case_id"]] = vector(dtype=torch.float32)
    elif mutation == "decoder_fp16":
        anchors["decoder_vectors"] = anchors["decoder_vectors"].half()
    elif mutation == "negative_ID":
        asset["banks"][0]["feature_ids"] = [-1]
    elif mutation == "bool_ID":
        asset["banks"][0]["feature_ids"] = [False]
    elif mutation == "heldout_fit":
        asset["cases"][0]["split"] = "internal_heldout_development"
    elif mutation == "missing_CF":
        asset["cases"].pop()
    elif mutation == "wrong_pair":
        asset["cases"][0]["pair_id"] = "different"
    elif mutation == "changed_alpha":
        asset["alpha"] = 1.5
    elif mutation == "zero_width":
        asset["banks"][0]["requested_widths"] = []
    elif mutation == "random_bytes":
        anchors["RD_directions"][builder.science.SEEDS[0]][0] += 1
    elif mutation == "partial_source":
        del asset["source_OFF_rows"][asset["cases"][0]["case_id"]]
    with pytest.raises((ValueError, KeyError)):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)


def test_immutable_frozen_L55_imports_not_changed():
    builder.verify_frozen_support(ROOT)


def test_changed_imported_source_fails_before_reading_asset(temp_root):
    (temp_root / builder.base_builder.JOB_PATH).write_text("changed fixture source")
    with pytest.raises(ValueError, match="frozen_L55"):
        builder.load_inputs({}, root=temp_root)


def test_config_greedy_layer_or_budget_changes_rejected(temp_root):
    asset, anchors = recipe(temp_root)
    config = install_recipe(temp_root, asset, anchors)
    config["probe"]["layer_zero_based"] = 55
    with pytest.raises(ValueError, match="config_required"):
        builder.load_inputs(config, root=temp_root)


def test_exact_L55_physical_preset_skip_despite_new_bundle_provenance(temp_root, monkeypatch):
    asset, anchors = recipe(temp_root, 55)
    previous, old = copy.deepcopy(asset), copy.deepcopy(anchors)
    previous["bundle_id"] = "old_partial_provenance"
    previous["scanner_provenance"] = {"old_SHA": "not_outcome"}
    reference = temp_root / "reference.toml"
    reference.write_text("[run]\nname='fixture'\n")
    monkeypatch.setattr(builder.base_builder, "load_inputs", lambda *a, **k: (previous, old))
    assert builder.skip_identical_l55(asset, anchors, [reference], root=temp_root)
    previous["banks"][0]["feature_ids"] = [1]
    assert not builder.skip_identical_l55(asset, anchors, [reference], root=temp_root)


def test_L55_requires_explicit_reference_but_other_layers_do_not(temp_root):
    asset, anchors = recipe(temp_root, 55)
    with pytest.raises(ValueError, match="preset_reference"):
        builder.skip_identical_l55(asset, anchors, [], root=temp_root)
    asset["layer_zero_based"] = 47
    assert not builder.skip_identical_l55(asset, anchors, [], root=temp_root)


@pytest.mark.parametrize("mutation", [None, "layer", "feature_IDs", "regime", "fit_CF",
                                     "decoder", "receipt", "fit_h0"])
def test_frozen_scanner_link_is_checked_independently(temp_root, monkeypatch, mutation):
    asset, anchors = recipe(temp_root)
    receipt = {"scanner_directory": "results/analysis/targeted_20261007/toy",
               "manifest_sha256": "f" * 64}
    asset["scanner_provenance"] = copy.deepcopy(receipt)
    bundle = {"bundle_id": asset["bundle_id"], "layer_zero_based": 47,
              "encoder_protocol": asset["encoder_protocol"],
              "model_regime": asset["source_model_regime"],
              "native_named_weight_snapshot": asset["source_named_weight_snapshot"],
              "source_runs": asset["source_runs"], "selection": {"banks": asset["banks"]},
              "signed_topk50_encodings": asset["source_fit_encodings"],
              "tensor_bundle_key": "fixture"}
    bundle, saved = copy.deepcopy(bundle), copy.deepcopy(anchors)
    monkeypatch.setattr(builder.base_builder, "read_scanner_bundle", lambda *args, **kwargs: (
        {"bundles": [bundle]}, {"fixture": saved}, receipt))
    if mutation == "layer":
        bundle["layer_zero_based"] = 55
    elif mutation == "feature_IDs":
        bundle["selection"]["banks"][0]["feature_ids"] = [1]
    elif mutation == "regime":
        bundle["model_regime"]["key"] = "other_checkpoint"
    elif mutation == "fit_CF":
        asset["source_fit_encodings"][asset["cases"][2]["case_id"]] = copy.deepcopy(
            next(iter(asset["source_fit_encodings"].values())))
    elif mutation == "decoder":
        saved["decoder_vectors"][0, 0] += 1
    elif mutation == "receipt":
        receipt["manifest_sha256"] = "e" * 64
    elif mutation == "fit_h0":
        saved["h0_by_case"][asset["cases"][0]["case_id"]][0] += 1
    if mutation is None:
        assert builder.verify_scanner_link(asset, anchors, root=temp_root)
    else:
        with pytest.raises(ValueError):
            builder.verify_scanner_link(asset, anchors, root=temp_root)


def test_default_no_bundle_is_waiting_and_writes_nothing(temp_root):
    directory = temp_root / "results/analysis/targeted_20261007/missing"
    before = set(temp_root.rglob("*"))
    files, jobs, status = builder.build_inputs(directory, root=temp_root)
    assert files == {} and jobs == []
    assert status["GPU_calls"] == status["queue_writes"] == 0
    assert set(temp_root.rglob("*")) == before


def test_pure_proposals_keep_own_IDs_cf_and_native_audit_argv(temp_root, monkeypatch):
    recipes = {layer: recipe(temp_root, layer) for layer in (47, 63)}
    bundles, tensors = [], {}
    for layer, (asset, anchors) in recipes.items():
        bundle = {"layer_zero_based": layer, "tensor_bundle_key": f"L{layer}",
                  "bundle_id": f"L{layer}_fixture", "selection": {"banks": asset["banks"]},
                  "encoder_protocol": asset["encoder_protocol"],
                  "encoder_algorithm": asset["encoder_algorithm"],
                  "model_regime": asset["source_model_regime"],
                  "native_named_weight_snapshot": asset["source_named_weight_snapshot"],
                  "source_runs": [{"run_name": "source_actual"}]}
        bundles.append(bundle)
        tensors[f"L{layer}"] = anchors
    monkeypatch.setattr(builder.base_builder, "read_scanner_bundle", lambda *a, **k: (
        {"bundles": bundles}, tensors, {"manifest_sha256": "f" * 64}))
    monkeypatch.setattr(builder.own, "load_local_layer_sae", lambda path, layer, manifest: (
        sae_for(layer), recipes[layer][0]["sae_checkpoint_receipt"]))

    def verified(bundle, *args, **kwargs):
        asset, anchors = recipes[bundle["layer_zero_based"]]
        cases = {c["case_id"]: c for c in asset["cases"]}
        return (cases, asset["source_OFF_rows"], anchors["h0_by_case"],
                anchors["head_input_by_case"], asset["source_fit_encodings"])

    monkeypatch.setattr(builder, "verify_candidate_bundle", verified)
    paths = {}
    for layer in (47, 63):
        paths[layer] = temp_root / f"fixture{layer}.pt"
        paths[layer].write_bytes(b"mock existing checkpoint; no official SHA claim")
    before = {p: p.read_bytes() for p in temp_root.rglob("*") if p.is_file()}
    first, jobs, status = builder.build_inputs("unused", checkpoint_paths=paths, root=temp_root)
    second, second_jobs, _ = builder.build_inputs("unused", checkpoint_paths=paths, root=temp_root)
    assert first == second and jobs == second_jobs
    assert len(first) == 6 and len(jobs) == 2
    assert [j["layer_zero_based"] for j in jobs] == [47, 63]
    assert all(j["expected_condition_slots"] == 28 and j["expected_unique_inputs"] == 4
               for j in jobs)
    assert all(j["depends_on"] == ["source_actual"] for j in jobs)
    assert all(j["analysis"][0]["argv"][0] == builder.base_builder.NATIVE_PYTHON for j in jobs)
    assert all(j["analysis"][0]["argv"][1] == builder.SCRIPT_PATH for j in jobs)
    for job in jobs:
        config = tomllib.loads(first[job["config"]].decode())
        asset = json.loads(first[config["probe"]["cohort_path"]])
        assert len(asset["cases"]) == 4
        assert all(b["layer_zero_based"] == job["layer_zero_based"] for b in asset["banks"])
        assert config["generation"]["use_cache"] is True
    assert status["queue_writes"] == status["GPU_calls"] == 0
    assert {p: p.read_bytes() for p in temp_root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("bad_layers", [(True,), (47.0,), (47, 47), (0,), ()])
def test_unknown_layer_never_becomes_silent_L55_fallback(temp_root, bad_layers):
    with pytest.raises(ValueError):
        builder.build_inputs("unused", layers=bad_layers, root=temp_root)


def repack(run):
    """Real CRC/SHA/FULL manifest fixture, never bypassing the bundle verifier."""
    artifacts = run / "artifacts"
    raw = {path.name: path.read_bytes() for path in artifacts.iterdir()
           if path.is_file() and path.name != "artifact_manifest.json"}
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {"run_name": config["run"]["name"], "job": builder.science.JOB,
                "job_returncode": 0,
                "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
                "files": [{"name": name, "size": len(value),
                           "sha256": builder.planner.digest(value)}
                          for name, value in raw.items()]}
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, value in raw.items():
            archive.writestr(name, value)
    zipped = (run / "artifacts.zip").read_bytes()
    baselines = json.loads(raw["baselines.json"])
    responses = json.loads(raw["responses.json"])
    receipt = {"scope": "full", "archive_sha256": builder.planner.digest(zipped),
               "archive_bytes": len(zipped), "baseline_rows": len(baselines),
               "intervention_rows": len(responses),
               "json_files": {name: {"size": len(value), "sha256": builder.planner.digest(value)}
                              for name, value in raw.items() if name.endswith(".json")}}
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(builder.encoded({
        "status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.encoded({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"]}))


@pytest.fixture(scope="module")
def actual_generated_full_fixture(tmp_path_factory):
    """Actual tiny CPU generation; only upstream source/official-weight loading are fakes."""
    root = tmp_path_factory.mktemp("ownlayerfull")
    for relative in (*builder.SOURCE_CLOSURE, builder.base_builder.MODEL_MANIFEST_PATH):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    patch = pytest.MonkeyPatch()
    asset, anchors = recipe(root, 47)
    original_path = ROOT / "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"
    original = json.loads(original_path.read_bytes())
    cases = builder.science.base.native.cases_from_asset({
        "cases": [c for c in original["cases"] if c["pair_id"] == builder.science.PAIR_ID]})
    for case in cases:
        case["evaluation_role"] = "posthoc_development_structural_numeric_behavior_screen"
    asset["cases"] = cases
    model, processor, sae = Model(), Processor(), sae_for(47)
    source_rows, source_h0s, source_heads = {}, {}, {}
    for case in cases:
        row, captured = builder.science.base.native.generate_case(
            model, processor, case, False, builder.core.MODEL, layers=[47])
        cid = case["case_id"]
        # Real source inputs are JSON-loaded artifacts (integer map keys become strings).
        source_rows[cid], source_h0s[cid] = json.loads(json.dumps(row)), captured["residuals"][47]
        source_heads[cid] = captured["head_input"]
    snapshot = builder.science.PrecisionController(model).snapshot()
    asset["source_named_weight_snapshot"] = snapshot
    asset["source_OFF_rows"] = source_rows
    asset["source_h0_sha256"] = {cid: builder.tensor_digest(h0) for cid, h0 in source_h0s.items()}
    anchors["h0_by_case"], anchors["head_input_by_case"] = source_h0s, source_heads
    asset["source_fit_encodings"] = {
        case["case_id"]: builder.own.canonical_layer_encode(source_h0s[case["case_id"]], sae)
        for case in cases if case["condition"] in {"trap", "clean"}}
    config = install_recipe(root, asset, anchors)
    config_path = root / "fixture.toml"
    config_path.write_text(builder.render_toml(config))
    pin = asset["model_manifest"]
    proof = {"model_id": builder.core.MODEL, "requested_revision": pin["revision"],
             "config_sha256": pin["config_sha256"], "verified_snapshot_shards": pin["shards"],
             "native_consumed_files_attested": False, "head_dtype": "torch.bfloat16"}
    import huggingface_hub

    patch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: "cpu_toy_only")
    patch.setattr(builder.science, "ROOT", root)
    patch.setattr(builder.science.base.native, "load_model",
                  lambda *args: (model, processor, proof))
    patch.setattr(builder.own, "load_local_layer_sae", lambda *args: (
        sae, asset["sae_checkpoint_receipt"]))
    patch.setattr(builder, "source_cases", lambda *args, **kwargs: (
        {c["case_id"]: c for c in cases}, source_rows, source_h0s, source_heads))
    patch.setattr(builder, "verify_scanner_link", lambda *args, **kwargs: True)
    output = builder.science.run(config_path, root / "cpu_output")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(output), run / "artifacts")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], config["provenance"]["cohort_path"],
                     config["provenance"]["anchor_path"]):
            archive.write(root / path, path)
    (run / "artifacts/job.log").write_text("DONE own-layer native causal L47: fixture\n")
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_full28_audit_original_case_role_and_causal_row_role_boundary(
        actual_generated_full_fixture):
    root, run, model = actual_generated_full_fixture
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root, checkpoint="cpu_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["layer_zero_based"] == 47
    assert proof["counts"]["baselines"] == 4 and proof["counts"]["planned_conditions"] == 28
    assert model.actual_generation_calls == 32  # Four upstream baselines + 28 actual target calls.
    assert proof["FULL_all_member_hashes_verified"] is True
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("mutation", ["row_role", "case_role", "layer_float", "DONE_missing",
                                     "progress_float", "receipt_scope", "source_byte",
                                     "duplicate_row", "identity_raw", "wrong_head", "wrong_post"])
def test_full_audit_refuses_semantic_and_physical_tamper(
        actual_generated_full_fixture, tmp_path, mutation):
    source_root, source_run, _ = actual_generated_full_fixture
    root = tmp_path
    for relative in (*builder.SOURCE_CLOSURE, builder.base_builder.MODEL_MANIFEST_PATH,
                     "experiments/assets/fixture.json", "experiments/assets/fixture.pt"):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / relative, target)
    run = root / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    values = {p.name: json.loads(p.read_bytes()) for p in (run / "artifacts").glob("*.json")}
    if mutation == "row_role":
        values["response_ledger.json"][0]["evaluation_role"] = "source_role_not_execution_role"
    elif mutation == "case_role":
        values["case_metadata.json"][0]["evaluation_role"] = builder.science.ROLE
    elif mutation == "layer_float":
        values["response_ledger.json"][0]["layer_zero_based"] = 47.0
    elif mutation == "progress_float":
        values["progress.json"]["completed"] = 28.0
    elif mutation == "duplicate_row":
        values["response_ledger.json"].append(copy.deepcopy(values["response_ledger.json"][0]))
    elif mutation == "identity_raw":
        next(row for row in values["response_ledger.json"] if row["arm"] == "identity")[
            "raw_text"] = "changed"
    elif mutation in {"wrong_head", "wrong_post"}:
        name = "head_inputs.pt" if mutation == "wrong_head" else "applied_states.pt"
        tensors = torch.load(run / "artifacts" / name, map_location="cpu", weights_only=True)
        tensors[next(iter(tensors))][0] += 1
        torch.save(tensors, run / "artifacts" / name)
    for name, value in values.items():
        (run / "artifacts" / name).write_bytes(builder.encoded(value))
    repack(run)
    if mutation == "DONE_missing":
        execution = json.loads((run / "exec_status.json").read_bytes())
        execution["done_marker_seen"] = False
        (run / "exec_status.json").write_bytes(builder.encoded(execution))
    elif mutation == "receipt_scope":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["scope"] = "critical"
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    elif mutation == "source_byte":
        with pytest.warns(UserWarning, match="Duplicate name"):
            with zipfile.ZipFile(run / "source.zip", "a") as archive:
                archive.writestr(builder.JOB_PATH, b"changed source fixture")
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, checkpoint="cpu_toy_only")
