"""Actual CPU native transfer/FULL; upstream model/source/SAE are explicit doubles."""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import test_targeted_route_temporal_causal as old_fixture
import torch

from experiments.jobs import targeted_route_temporal_transfer as science
from scripts import prepare_targeted_route_temporal_transfer_20261007 as builder


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def toy_authority(template):
    ids = {c["condition"]: c["case_id"] for c in template["cases"]}
    rows = [{"case_id": ids["trap"], "arm": "baseline", "answer_label": "other"},
            {"case_id": ids["clean"], "arm": "baseline", "answer_label": "correct",
             "valid_complete_answer": True},
            {"case_id": ids["trap"], "arm": "decode_only:K24", "answer_label": "correct",
             "valid_complete_answer": True, "nonzero_edit_steps": 1},
            {"case_id": ids["clean"], "arm": "decode_only:K24", "answer_label": "correct",
             "valid_complete_answer": True}]
    proof = {"status": "verified_FULL_fixed_K24_temporal_coverage_diagnostic",
             "causal_protocol_gate": True, "transfer_authority_granted": False,
             "n_planned_conditions": 30}
    record = {"archive_sha256": "a" * 64, "run_directory": builder.SOURCE_RUN}
    return builder.seal_authority(proof, template, rows, record), proof, rows, record


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    target = tmp_path_factory.mktemp("decode_transfer")
    for path in (*builder.SOURCE_CLOSURE,
                 builder.frozen.source_builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.frozen.source_builder.ASSET_PATH):
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    return target


def recipe(root, monkeypatch):
    files, _, _, sae, proof, _, _ = old_fixture.proposal(root, monkeypatch)
    template = json.loads(next(raw for p, raw in files.items() if p.endswith(".json")))
    bank_anchors = torch.load(io.BytesIO(next(raw for p, raw in files.items()
                                           if p.endswith(".pt"))), weights_only=True)
    authority, _, _, _ = toy_authority(template)
    cases, rows, h0s, heads = [], {}, {}, {}
    for index, cid in enumerate(builder.recipients.MATH_IDS):
        original = template["cases"][index % 3]
        case = {**original, "case_id": cid, "pair_id": "unpaired_" + cid,
                "condition": "control", "split": "control",
                "semantic_group": "numeric_control", "family": "original_numeric_family",
                "primary_type": "relation"}
        cases.append(case)
        row = {**template["source_baselines"][original["case_id"]],
               **{key: case[key] for key in ("case_id", "pair_id", "condition", "split",
                                              "semantic_group", "primary_type")}}
        rows[cid] = row
        h0s[cid] = bank_anchors["h0_by_case"][original["case_id"]]
        heads[cid] = bank_anchors["head_input_by_case"][original["case_id"]]
    record = {"kind": "explicit_runner_V2_normal_math", "run_directory": "results/runs/math"}
    monkeypatch.setattr(builder.recipients, "recipient_model_proofs", lambda *a, **k: [proof])
    asset, anchors = builder.recipe_asset(template, bank_anchors, authority, "normal_math",
                                          record, cases, rows, h0s, heads, 1, root=root)
    builder.validate_asset(asset, anchors, root=root)
    raw = builder.encoded(asset)
    pt = io.BytesIO()
    torch.save(anchors, pt)
    asset_path = "experiments/assets/" + asset["run_name"] + ".json"
    anchor_path = "experiments/assets/" + asset["run_name"] + ".pt"
    config = builder.config_for(asset, asset_path, raw, anchor_path, pt.getvalue())
    config_path = "experiments/configs/" + asset["run_name"] + ".toml"
    files = {asset_path: raw, anchor_path: pt.getvalue(),
             config_path: builder.render_toml(config).encode()}
    return asset, anchors, config, config_path, files, sae, proof


def test_private_native_binding_no_original_global_or_numerical_change():
    assert science.ROLE != science.frozen.ROLE and science.PHASES == ("decode_only",)
    assert science.ALPHA == 1.25 and science.LAYER == 55
    assert science.frozen.PHASES == ("decode_only", "prefill_and_decode")
    assert science.generate_temporal.__globals__ is not vars(science.frozen)
    assert science.run.__globals__["planned_attempts"] is science.planned_attempts
    assert science.run.__globals__["evaluate"] is science.evaluate
    inner = science._BOUND["trajectory_hook"].__wrapped__
    assert inner.__globals__ is science._BOUND
    assert inner.__globals__["PHASES"] == ("decode_only",)
    assert inner.__globals__["step_post"] is science.step_post
    assert inner is not science.frozen.trajectory_hook.__wrapped__
    assert builder.verify_support()


def test_all30_recipients_have_180_slots_without_bank_or_outcome_selection():
    cases = [{"case_id": "fixed_" + str(i)} for i in range(30)]
    matrix = science.planned_attempts(cases)
    assert len(matrix) == len({(a["case_id"], a["arm"]) for a in matrix}) == 180
    assert {a["arm"] for a in matrix} == {
        "baseline", "identity", "decode_only:K24", "decode_only:RD_19101",
        "decode_only:RD_19102", "decode_only:RD_19103"}
    assert science.evaluate([], matrix, complete=False, identity=False, source_parity=False,
                            weights=False, restoration=False)["n_unique_inputs"] == 30


@pytest.mark.parametrize("change", [
    lambda p, r: p.update(transfer_authority_granted=True),
    lambda p, r: p.update(n_planned_conditions=30.0),
    lambda p, r: p.update(causal_protocol_gate=False),
])
def test_original_false_flag_or_actual_full_source_cannot_be_replaced(root, monkeypatch, change):
    asset, *_ = recipe(root, monkeypatch)
    _, proof, rows, record = toy_authority(asset["source_template"])
    change(proof, rows)
    with pytest.raises(ValueError):
        builder.seal_authority(proof, asset["source_template"], rows, record)


@pytest.mark.parametrize("change", [
    lambda r: r[2].update(answer_label="other"),
    lambda r: r[2].update(nonzero_edit_steps=0),
    lambda r: r[2].update(nonzero_edit_steps=True),
    lambda r: r[3].update(answer_label="other"),
    lambda r: r[2].update(valid_complete_answer=False),
])
def test_no_active_disc_rescue_or_clean_preservation_is_zero_authority(root, monkeypatch, change):
    asset, *_ = recipe(root, monkeypatch)
    _, proof, rows, record = toy_authority(asset["source_template"])
    change(rows)
    assert builder.seal_authority(proof, asset["source_template"], rows, record) is None


@pytest.mark.parametrize("field,value", [
    ("alpha", 1.5), ("layer_zero_based", 55.0),
    ("phases", ["prefill_and_decode"]), ("expected_condition_slots", 36.0),
    ("recipient_outcomes_used_for_selection", True), ("old_transfer_authority_flag_modified", True),
])
def test_frozen_surface_timing_layer_and_permission_cannot_drift(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset[field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


@pytest.mark.parametrize("field,value", [
    ("layer_zero_based", 55.0), ("alpha", 1.5), ("timing", "prefill_and_decode"),
    ("bank_rankings_changed", True), ("CF_HELD_math_used_for_selection", True),
])
def test_resealed_posthoc_authority_still_has_fixed_scientific_scope(
    root, monkeypatch, field, value,
):
    asset, anchors, *_ = recipe(root, monkeypatch)
    authority = asset["bank_authority"]
    authority[field] = value
    authority["authority_sha256"] = builder.digest(builder.encoded(
        {k: v for k, v in authority.items() if k != "authority_sha256"}))
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


@pytest.mark.parametrize("field", [
    "requested_revision", "config_sha256", "verified_snapshot_shards", "head_dtype",
    "model_class", "processor_class", "tokenizer_class", "chat_template_sha256",
])
def test_actual_recipient_model_proof_cannot_be_assumed_from_bank(root, monkeypatch, field):
    asset, _, _, _, _, _, proof = recipe(root, monkeypatch)
    asset["recipient_model_proofs"][0] = copy.deepcopy(proof)
    asset["recipient_model_proofs"][0][field] = "different_actual_proof"
    with pytest.raises(ValueError):
        builder.verify_model_continuity(proof, asset)


def test_unmodified_prefill_checks_head_and_first_decode_input_not_only_h0():
    sae, bank, directions, rd, processor = old_fixture.tiny()
    case = old_fixture.fixture.route_cases()[0]
    model = old_fixture.CachedModel()
    baseline, bevents, btensors = science.generate_temporal(
        model, processor, case, phase="baseline", arm="identity", sae=sae, bank=bank,
        directions=directions, random_directions=rd)
    row, events, tensors = science.generate_temporal(
        model, processor, case, phase="decode_only", arm="K24", sae=sae, bank=bank,
        directions=directions, random_directions=rd)
    assert builder.verify_unmodified_prefill(row, events, tensors, baseline, bevents, btensors)
    bad = copy.deepcopy(tensors)
    bad[0]["raw_head_logits"][0] += 1
    with pytest.raises(ValueError):
        builder.verify_unmodified_prefill(row, events, bad, baseline, bevents, btensors)
    bad = copy.deepcopy(tensors)
    bad[1]["h0"][0] += 1
    with pytest.raises(ValueError):
        builder.verify_unmodified_prefill(row, events, bad, baseline, bevents, btensors)


def test_runtime_sealed_inputs_without_any_source_history(root, monkeypatch, tmp_path):
    asset, _, config, _, files, *_ = recipe(root, monkeypatch)
    remote = tmp_path / "remote"
    for path in (*builder.SOURCE_CLOSURE,
                 builder.frozen.source_builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.frozen.source_builder.ASSET_PATH):
        destination = remote / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((root / path).read_bytes())
    for path, raw in files.items():
        destination = remote / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    assert not (remote / "results").exists()
    monkeypatch.setattr(builder, "read_source", lambda *a, **k: pytest.fail("History access"))
    current, _ = builder.load_inputs(config, root=remote)
    assert current["run_name"] == asset["run_name"] and not (remote / "results").exists()


def repack(run):
    artifact = run / "artifacts"
    config = tomllib.loads((run / "config.toml").read_text())
    raw = {p.name: p.read_bytes() for p in artifact.iterdir()
           if p.is_file() and p.name != "artifact_manifest.json"}
    manifest = {"run_name": config["run"]["name"], "job": science.JOB, "job_returncode": 0,
                "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
                "files": [{"name": p, "size": len(b), "sha256": builder.digest(b)}
                          for p, b in raw.items()]}
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifact / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as z:
        for path, contents in raw.items():
            z.writestr(path, contents)
    payload = (run / "artifacts.zip").read_bytes()
    receipt = {"scope": "full", "archive_sha256": builder.digest(payload),
               "archive_bytes": len(payload),
               "baseline_rows": len(json.loads(raw["baselines.json"])),
               "intervention_rows": len(json.loads(raw["responses.json"])),
               "json_files": {p: {"size": len(b), "sha256": builder.digest(b)}
                              for p, b in raw.items() if p.endswith(".json")}}
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(builder.encoded(
        {"status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.encoded(
        {"returncode": 0, "failure_codes": [], "done_marker_seen": True,
         "archive_sha256": receipt["archive_sha256"]}))


@pytest.fixture(scope="module")
def full_run(root):
    monkeypatch = pytest.MonkeyPatch()
    asset, anchors, config, config_path, files, sae, proof = recipe(root, monkeypatch)
    for path, raw in files.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    monkeypatch.setitem(science.run.__globals__, "ROOT", root)
    monkeypatch.setattr(science.base.native, "load_model", lambda *a: (
        old_fixture.CachedModel(), old_fixture.ContextProcessor(), proof))
    monkeypatch.setattr(science.own, "load_local_layer_sae", lambda *a: (
        sae, asset["sae_checkpoint_receipt"]))
    monkeypatch.setattr(builder, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setitem(builder._AUDIT.__globals__, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "tiny_SAE")
    # Sealed runtime must execute, not merely load, with no historical source runs.
    if (root / "results").exists():
        shutil.rmtree(root / "results")
    monkeypatch.setattr(builder, "read_source", lambda *a, **k: pytest.fail("Runtime history"))
    run = root / "results/runs/CPU_transfer"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_bytes(files[config_path])
    output = science.run(root / config_path, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    summary = json.loads((run / "artifacts/summary.json").read_bytes())
    (run / "artifacts/job.log").write_text(
        f"DONE route decode transfer: 36/36 actual generations; {summary['forward_calls']} "
        "native forwards\n")
    with zipfile.ZipFile(run / "source.zip", "w") as z:
        for path in (*asset["source_code_sha256"], *files):
            z.writestr(path, (root / path).read_bytes())
    repack(run)
    yield run
    monkeypatch.undo()


def fixed_180_proposal(root, monkeypatch):
    asset, anchors, _, _, _, sae, proof = recipe(root, monkeypatch)
    source = root / builder.SOURCE_RUN
    source.mkdir(parents=True, exist_ok=True)
    (source / "artifacts.zip").write_bytes(b"explicit CPU source authority double")
    monkeypatch.setattr(builder, "read_source", lambda *a, **k: (
        asset["source_template"], anchors["bank_source_anchors"], asset["bank_authority"]))
    normal = ("normal_math", asset["recipient_source"], asset["cases"],
              asset["source_baselines"], anchors["h0_by_case"], anchors["head_input_by_case"])
    cases, rows, h0s, heads = [], {}, {}, {}
    for index in range(24):
        original = asset["cases"][index % 6]
        cid = "HELD_cpu_" + str(index).zfill(2)
        case = {**original, "case_id": cid, "pair_id": "HELD_pair_" + str(index // 3),
                "condition": ("trap", "clean", "counterfactual")[index % 3],
                "split": "internal_heldout_development" if index % 3 != 2 else "safety_only",
                "semantic_group": "whole_HELD_family_" + str(index // 6)}
        cases.append(case)
        rows[cid] = {**asset["source_baselines"][original["case_id"]], **case}
        h0s[cid] = anchors["h0_by_case"][original["case_id"]]
        heads[cid] = anchors["head_input_by_case"][original["case_id"]]
    held = ("whole_family_HELD_development", {"source_runs": []}, cases, rows, h0s, heads)
    monkeypatch.setattr(builder, "recipient_groups", lambda **k: [normal, held])
    files, jobs, status = builder.build_inputs(root=root, typepilot_runs=["one", "two", "three"])
    return files, jobs, status, sae, proof


def test_all_four_proposals_pure_fixed_inventory180(root, monkeypatch):
    files, jobs, status, *_ = fixed_180_proposal(root, monkeypatch)
    assert len(files) == 12 and len(jobs) == 4 and status["planned_conditions"] == 180
    assert [j["expected_unique_inputs"] for j in jobs] == [6, 8, 8, 8]
    assert all(j["depends_on"] == [] and j["min_remaining_seconds"] >= 1200 for j in jobs)
    assert all(j["max_attempts"] == 1 and j["feature_selection_allowed"] is False for j in jobs)
    assert all(j["analysis"][0]["argv"][0] == builder.CPU_PYTHON for j in jobs)
    assert all(len(j["id"]) <= 70 for j in jobs)
    assert all(not (root / j["config"]).exists() for j in jobs)


def test_pending_or_ineligible_source_creates_zero_proposals(tmp_path, monkeypatch):
    files, jobs, status = builder.build_inputs(root=tmp_path)
    assert files == {} and jobs == [] and status["status"].startswith("waiting_actual_FULL")
    source = tmp_path / builder.SOURCE_RUN
    source.mkdir(parents=True)
    (source / "artifacts.zip").write_bytes(b"CPU upstream only")
    monkeypatch.setattr(builder, "read_source", lambda *a, **k: ({}, {}, None))
    files, jobs, status = builder.build_inputs(root=tmp_path)
    assert files == {} and jobs == [] and status["new_jobs"] == 0


def test_all180_actual_native_historyless_conditions_across_four_chunks(
    root, monkeypatch, tmp_path,
):
    files, jobs, status, sae, proof = fixed_180_proposal(root, monkeypatch)
    remote = tmp_path / "r"
    for path in (*builder.SOURCE_CLOSURE,
                 builder.frozen.source_builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.frozen.source_builder.ASSET_PATH):
        destination = remote / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((root / path).read_bytes())
    for path, raw in files.items():
        destination = remote / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    assert not (remote / "results").exists()
    monkeypatch.setitem(science.run.__globals__, "ROOT", remote)
    monkeypatch.setattr(builder, "read_source", lambda *a, **k: pytest.fail("Runtime history"))
    monkeypatch.setitem(builder._AUDIT.__globals__, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setattr(science.base.native, "load_model", lambda *a: (
        old_fixture.CachedModel(), old_fixture.ContextProcessor(), proof))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "tiny_SAE")
    monkeypatch.setattr(science.own, "load_local_layer_sae", lambda *a: (
        sae, json.loads(files[next(p for p in files if p.endswith(".json"))])[
            "sae_checkpoint_receipt"]))
    all_counts = 0
    for index, entry in enumerate(jobs):
        config_path = remote / entry["config"]
        config = tomllib.loads(config_path.read_text())
        run = remote / "results/runs" / f"cpu{index}"
        run.mkdir(parents=True)
        (run / "config.toml").write_bytes(config_path.read_bytes())
        # Capture the real DONE emission, not a fixture-invented success marker.
        import contextlib

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            output = science.run(config_path, run / "temporary")
        shutil.move(str(output), str(run / "artifacts"))
        shutil.rmtree(run / "temporary")
        (run / "artifacts/job.log").write_text(stdout.getvalue())
        asset = json.loads(files[config["provenance"]["cohort_path"]])
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for path in (*asset["source_code_sha256"], *files):
                archive.writestr(path, (remote / path).read_bytes())
        repack(run)
        result = builder.audit_run(run, root=remote, checkpoint="tiny_SAE")
        assert result["causal_protocol_gate"] is True
        assert result["n_completed_generations"] == entry["expected_condition_slots"]
        assert result["n_aliased_conditions"] == result["n_unavailable_conditions"] == 0
        assert result["forward_calls"] == entry["expected_condition_slots"] * 3
        all_counts += result["n_completed_generations"]
    assert all_counts == status["planned_conditions"] == 180


def test_actual_native_6case_36full_counts_source_role_family_boundary(full_run, root):
    result = builder.audit_run(full_run, root=root, checkpoint="tiny_SAE")
    assert result["status"] == builder.STATUS and result["job"] == science.JOB
    assert result["n_unique_inputs"] == result["counts"]["baselines"] == 6
    assert result["n_planned_conditions"] == result["n_completed_generations"] == 36
    assert result["forward_calls"] == 108 and result["counts"]["interventions"] == 30
    assert result["causal_protocol_gate"] is True and result["recipient_scope"] == "normal_math"
    assert result["recipient_outcomes_used_for_selection"] is False
    assert result["historical_recipient_named_snapshot_claimed"] is False
    assert len(result["recipient_type_strata"]) == 4
    assert all(group["inputs"] == 6 and group["primary_type"] == "relation"
               for group in result["recipient_type_strata"])
    rows = json.loads((full_run / "artifacts/response_ledger.json").read_bytes())
    assert all(r["family"] == "relation" and r["evaluation_role"] == science.ROLE for r in rows)
    assert all(r["first_token_value_used_to_trigger"] is False for r in rows)


@pytest.mark.parametrize("change", [
    "missing_step", "wrong_post", "head", "role", "family", "phase", "restoration",
    "raw", "duplicate", "receipt_float", "DONE",
])
def test_resealed_full_crypto_cannot_hide_scientific_mutations(full_run, root, tmp_path, change):
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifact = run / "artifacts"
    rows = json.loads((artifact / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if change == "missing_step":
        traces = json.loads((artifact / "trajectory_ledger.json").read_bytes())
        traces[key].pop()
        (artifact / "trajectory_ledger.json").write_bytes(builder.encoded(traces))
    elif change in ("wrong_post", "head"):
        states = torch.load(artifact / "trajectory_states.pt", weights_only=True)
        states[key][1]["post" if change == "wrong_post" else "head_input"][0] += 1
        torch.save(states, artifact / "trajectory_states.pt")
    elif change == "restoration":
        runtime = json.loads((artifact / "runtime.json").read_bytes())
        runtime["restoration"]["passed"] = False
        (artifact / "runtime.json").write_bytes(builder.encoded(runtime))
    elif change == "DONE":
        (artifact / "job.log").write_text("compute incomplete\n")
    else:
        if change == "role":
            rows[2]["evaluation_role"] = "source_role"
        if change == "family":
            rows[2]["family"] = "original_numeric_family"
        if change == "phase":
            rows[2]["temporal_phase"] = "prefill_and_decode"
        if change == "raw":
            rows[2]["raw_text"] = "The answer is one"
        if change == "duplicate":
            rows[2] = copy.deepcopy(rows[1])
        (artifact / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    if change == "receipt_float":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["baseline_rows"] = 6.0
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, checkpoint="tiny_SAE")
