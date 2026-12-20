"""Remote roots contain only transported code/assets, never native results/runs."""

import copy
import io
import json
import shutil
import zipfile

import pytest
import torch
from test_prepare_targeted_cat_v4_leave_one_out_20261007 import repack
from test_targeted_type_bank_layer_causal import Model, Processor

from scripts import prepare_targeted_cat_v4_leave_one_out_v2_20261007 as builder


@pytest.fixture
def original_asset():
    path = builder.ROOT / "experiments/assets/research_20261007_cat_v4_lofo_150f80ab79d5.json"
    return json.loads(path.read_bytes())


def copy_code(root):
    for path in builder.SOURCE_CLOSURE:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)


def transport_files(root, original, anchor_raw):
    asset = builder.transport_asset(original, root=root)
    ap = "experiments/assets/" + asset["run_name"] + ".json"
    pp = "experiments/assets/" + asset["run_name"] + ".pt"
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    raw = builder.encoded(asset)
    config = builder.config_for(asset, ap, raw, pp, anchor_raw)
    files = {ap: raw, pp: anchor_raw, cp: builder.frozen.render_toml(config).encode()}
    for path, payload in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return asset, config, files, cp


def test_exact_real_transport_static_load_without_any_native_run_directory(
    tmp_path, original_asset, monkeypatch
):
    copy_code(tmp_path)
    pp = builder.ROOT / "experiments/assets/research_20261007_cat_v4_lofo_150f80ab79d5.pt"
    asset, config, _, _ = transport_files(tmp_path, original_asset, pp.read_bytes())
    assert not (tmp_path / "results").exists()
    # Native source functions must not be called by generation-side validation.
    monkeypatch.setattr(
        builder.frozen, "build_inputs", lambda **kwargs: pytest.fail("native source access")
    )
    returned, anchors = builder.load_inputs(config, root=tmp_path)
    assert returned == asset
    assert set(anchors["states"]) == set(builder.frozen.science.v4.CASE_IDS)
    assert returned["remote_source_FULL_reaudit_performed"] is False
    assert returned["native_source_FULL_required_at_prepare_and_completion"] is True


@pytest.mark.parametrize("kind", ["source_asset", "anchor", "policy", "code", "plan"])
def test_runtime_forgery_still_rejected_with_resealed_config(tmp_path, original_asset, kind):
    copy_code(tmp_path)
    anchor_raw = (
        builder.ROOT / "experiments/assets/research_20261007_cat_v4_lofo_150f80ab79d5.pt"
    ).read_bytes()
    asset, config, files, _ = transport_files(tmp_path, original_asset, anchor_raw)
    if kind == "source_asset":
        asset["original_prepared_asset"]["alpha"] = 2.0
    elif kind == "plan":
        asset["planned_execution"][-1]["planned_execution"] = "archived_reference"
    elif kind == "anchor":
        anchor_raw += b"tampered"
    elif kind == "policy":
        config["generation"]["max_new_tokens"] = 128
    elif kind == "code":
        (tmp_path / builder.JOB_PATH).write_bytes(b"tampered")
    raw = builder.encoded(asset)
    ap, pp = config["probe"]["cohort_path"], config["probe"]["anchor_path"]
    (tmp_path / ap).write_bytes(raw)
    (tmp_path / pp).write_bytes(anchor_raw)
    config["provenance"]["cohort_sha256"] = builder.digest(raw)
    config["provenance"]["anchor_sha256"] = builder.digest(anchor_raw)
    with pytest.raises(ValueError):
        builder.load_inputs(config, root=tmp_path)


def test_AST_private_boundary_original_globals_unchanged():
    original = builder.frozen.science.run
    original_globals = original.__globals__.copy()
    bound = builder.science.bound_run(root=builder.ROOT)
    assert original.__globals__ == original_globals
    assert bound.__globals__ is not original.__globals__
    assert "prepare_targeted_cat_v4_leave_one_out_v2_20261007" in bound.__code__.co_names
    assert original is builder.frozen.science.run


@pytest.fixture
def toy_remote(tmp_path, original_asset, monkeypatch):
    """Generate real CPU hook/cache/head ledgers with a new-only toy authority."""
    science = builder.frozen.science
    model, processor = Model(), Processor()
    cases = copy.deepcopy(original_asset["cases"])
    baseline, states, archive_rows = {}, {}, {}
    for case in cases:
        row, trace = science.generate_actual(model, processor, case, "baseline")
        baseline[case["case_id"]], states[case["case_id"]] = (
            json.loads(builder.encoded(row)),
            trace["h0"],
        )
    directions = {}
    for index, fid in enumerate(science.FEATURES):
        vector = torch.zeros(5120)
        vector[index] = 1
        directions[fid] = vector
    sparse = {cid: {str(science.FEATURES[0]): 4.0, "35159": 2.0} for cid in states}
    rd = science.v4.frozen_random_directions()
    trap = science.TRAP
    archived_posts, _ = science.v4.make_posts(
        states[trap], {int(f): a for f, a in sparse[trap].items()}, directions, rd
    )
    for arm, post in archived_posts.items():
        row, _ = science.generate_actual(model, processor, cases[0], arm, post)
        row.update(phase=science.v4.PHASES[0], condition_key=science.source_key(arm))
        archive_rows[arm] = json.loads(builder.encoded(row))
    anchors = {
        "states": states,
        "directions": directions,
        "RD_directions": rd,
        "encoding_reference_case_ids": ["toy" + str(i) for i in range(14)],
        "encoding_reference_states": torch.stack([states[trap]] * 14),
        "archive_posts": archived_posts,
    }
    stream = io.BytesIO()
    torch.save(anchors, stream)
    anchor_raw = stream.getvalue()
    posts, receipts = science.make_posts(
        states[trap], science.own_sparse({"own_positive_sparse": sparse}, trap), directions, rd
    )
    original = {
        **original_asset,
        "source_baselines": baseline,
        "source_archive_rows": archive_rows,
        "own_positive_sparse": sparse,
        "source_named_weight_snapshot": science.v4.PrecisionController(model).snapshot(),
        "planned_execution": science.scheduling_plan(cases, posts, receipts, archived_posts),
        "source_evidence": {"CPU_fixture_not_scientific_authority": True},
    }
    monkeypatch.setattr(builder, "ORIGINAL_ASSET_SHA", builder.digest(builder.encoded(original)))
    monkeypatch.setattr(builder, "ORIGINAL_ANCHOR_SHA", builder.digest(anchor_raw))
    original["max_actual_current_generations"] = sum(
        s["planned_execution"] == "actual_current_generation" for s in original["planned_execution"]
    )
    original["planned_archived_references"] = sum(
        s["planned_execution"] == "archived_reference" for s in original["planned_execution"]
    )
    original["planned_current_exact_aliases"] = sum(
        s["planned_execution"] == "current_exact_alias" for s in original["planned_execution"]
    )
    monkeypatch.setattr(builder, "ORIGINAL_ASSET_SHA", builder.digest(builder.encoded(original)))
    copy_code(tmp_path)
    asset, config, files, cp = transport_files(tmp_path, original, anchor_raw)
    before = model.actual_generation_calls
    remote = builder.science.bound_run(root=tmp_path, loader=lambda: (model, processor))(
        tmp_path / cp, tmp_path / "remote"
    )
    assert not (tmp_path / "results/runs").exists()
    assert model.actual_generation_calls - before == asset["max_actual_current_generations"]
    # Package the actual CPU execution as a FULL artifact; this is NOT real model evidence.
    run = tmp_path / "returned"
    run.mkdir()
    shutil.copytree(remote, run / "artifacts")
    (run / "config.toml").write_bytes(files[cp])
    n = len(json.loads((run / "artifacts/response_ledger.json").read_bytes()))
    (run / "artifacts/job.log").write_text(f"DONE native cat-v4 LOFO24: {n} collected conditions\n")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*builder.SOURCE_CLOSURE, *files):
            archive.write(tmp_path / path, path)
    repack(run)
    # repack is an old-only generic test fixture; set the new manifest identity explicitly.
    path = run / "artifacts/artifact_manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["job"] = builder.science.JOB
    reseal(run, manifest)
    return tmp_path, run, asset, anchors, original


def reseal(run, manifest=None):
    """FULL packaging in a test directory only; real historical files are never edited."""
    artifacts = run / "artifacts"
    if manifest is None:
        manifest = json.loads((artifacts / "artifact_manifest.json").read_bytes())
    raw = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    manifest["files"] = [
        {"name": n, "size": len(v), "sha256": builder.digest(v)} for n, v in raw.items()
    ]
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, data in raw.items():
            archive.writestr(name, data)
    full_raw = (run / "artifacts.zip").read_bytes()
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    receipt.update(
        archive_sha256=builder.digest(full_raw),
        archive_bytes=len(full_raw),
        json_files={
            n: {"size": len(v), "sha256": builder.digest(v)}
            for n, v in raw.items()
            if n.endswith(".json")
        },
    )
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    status = json.loads((run / "exec_status.json").read_bytes())
    status["archive_sha256"] = receipt["archive_sha256"]
    (run / "exec_status.json").write_bytes(builder.encoded(status))


def test_actual_remote_CPU_generate_complete_then_NATIVE_source_audit_separate(
    toy_remote, monkeypatch
):
    root, run, asset, anchors, original = toy_remote
    # New-only local source stub: completion, not generation, invokes fresh audit.
    calls = []

    def native(asset_arg, anchors_arg, *, root):
        calls.append(root)
        assert asset_arg == asset
        assert builder.frozen.tensor_tree_equal(anchors_arg, anchors)
        assert asset_arg["original_prepared_asset"] == original
        return True

    monkeypatch.setattr(builder, "verify_native_source", native)
    proof = builder.audit_run(run, root=root)
    assert len(calls) == 1
    assert proof["status"].endswith("transport_v2")
    assert proof["native_original_source_FULL_reaudited_at_completion"] is True
    assert proof["remote_source_FULL_reaudit_claimed"] is False
    assert proof["n_planned_conditions"] == 127
    assert proof["source_historical_head_available"] is False


@pytest.mark.parametrize(
    "field,value", [("job", "wrong"), ("job_returncode", False), ("remote_run_dir", "/wrong")]
)
def test_resealed_FULL_wrong_job_identity_rejected(toy_remote, monkeypatch, field, value):
    root, run, _, _, _ = toy_remote
    monkeypatch.setattr(builder, "verify_native_source", lambda *args, **kwargs: True)
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    manifest[field] = value
    reseal(run, manifest)
    with pytest.raises(ValueError, match="Exact_actual_v2_LOFO"):
        builder.audit_run(run, root=root)
