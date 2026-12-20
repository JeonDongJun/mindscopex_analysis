"""All12 historyless native cached CPU generation/FULL; upstream sources are doubles."""

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

import pytest
import test_targeted_route_temporal_transfer as support_fixture
import torch

from experiments.jobs import targeted_route_family_decode_transfer as science
from scripts import prepare_targeted_route_family_decode_transfer_20261007 as builder


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    target = tmp_path_factory.mktemp("route12")
    for path in (*builder.SOURCE_CLOSURE,
                 builder.frozen.source_builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.frozen.source_builder.ASSET_PATH):
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    return target


def recipe(root, monkeypatch):
    original, old_anchors, _, _, _, sae, proof = support_fixture.recipe(root, monkeypatch)
    template, bank_anchors = original["source_template"], old_anchors["bank_source_anchors"]
    authority = original["bank_authority"]
    cases = sorted(builder.behavior.probe.cases_from_asset(json.loads(
        (root / builder.ASSET_PATH).read_bytes())), key=lambda c: c["case_id"])
    h0s, heads, rows = {}, {}, {}
    directions = {fid: sae.W_dec[:, fid] for fid in template["bank"]["feature_ids"]}
    model = support_fixture.old_fixture.CachedModel()
    processor = support_fixture.old_fixture.ContextProcessor()
    for case in cases:
        row, _, tensors = science.generate_temporal(
            model, processor, case, phase="baseline", arm="identity", sae=sae,
            bank=template["bank"], directions=directions,
            random_directions=bank_anchors["RD_directions"])
        cid = case["case_id"]
        rows[cid], h0s[cid], heads[cid] = row, tensors[0]["h0"], tensors[0]["head_input"]
    record = {"kind": "explicit_generic_V1_known_route_family_all12",
              "run_directory": "results/runs/route12", "all12_recipients_used": True,
              "dataset_sha256": builder.ASSET_SHA, "behavior_or_CF_selection": False,
              "known_same_family_not_independent": True, "new_feature_fit": False}
    monkeypatch.setattr(builder.support.recipients, "recipient_model_proofs",
                        lambda *a, **k: [proof])
    asset, anchors = builder.recipe_asset(template, bank_anchors, authority, builder.SCOPE,
        record, cases, rows, h0s, heads, 1, root=root)
    builder.validate_asset(asset, anchors, root=root)
    raw, pt = builder.encoded(asset), io.BytesIO()
    torch.save(anchors, pt)
    asset_path = "experiments/assets/" + asset["run_name"] + ".json"
    anchor_path = "experiments/assets/" + asset["run_name"] + ".pt"
    config = builder.config_for(asset, asset_path, raw, anchor_path, pt.getvalue())
    config_path = "experiments/configs/" + asset["run_name"] + ".toml"
    files = {asset_path: raw, anchor_path: pt.getvalue(),
             config_path: builder.support.render_toml(config).encode()}
    return asset, anchors, config, config_path, files, sae, proof


def test_private_numerical_binding_all12_fixed72():
    cases = [{"case_id": str(i)} for i in range(12)]
    matrix = science.planned_attempts(cases)
    assert len(matrix) == len({(r["case_id"], r["arm"]) for r in matrix}) == 72
    assert science.LAYER == 55 and science.ALPHA == 1.25
    assert science.PHASES == ("decode_only",)
    assert science._BOUND["trajectory_hook"].__wrapped__.__globals__ is science._BOUND
    assert science.support.PHASES == ("decode_only",)
    assert builder.verify_support()


def test_pending_recipient_full_proposes_nothing(tmp_path):
    assert builder.build_inputs(root=tmp_path)[:2] == ({}, [])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("field,value", [
    ("alpha", 1.5), ("layer_zero_based", 55.0),
    ("expected_condition_slots", 72.0), ("recipient_scope", "normal_math"),
    ("recipient_outcomes_used_for_selection", True),
    ("phases", ["prefill_and_decode"]),
])
def test_fixed_numerical_scope_and_counts(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset[field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


@pytest.mark.parametrize("field,value", [
    ("all12_recipients_used", False), ("behavior_or_CF_selection", True),
    ("known_same_family_not_independent", False), ("new_feature_fit", True),
    ("dataset_sha256", "f" * 64),
])
def test_no_wrong_only_or_new_fit_scope(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset["recipient_source"][field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


@pytest.mark.parametrize("field,value", [
    ("question", "altered facts"), ("correct_answer", "99"), ("family", "other"),
    ("condition", "trap"), ("semantic_group", "independent_new_family"),
    ("split", "discovery"), ("prompt", "intermediate answer is 8"),
])
def test_frozen12_literal_metadata_and_source_labels(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset["cases"][0][field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


def test_single_pure_proposal_unselected12_no_files_created(root, monkeypatch):
    asset, anchors, _, _, _, _, proof = recipe(root, monkeypatch)
    recipient = root / "results/runs/future_route12"
    recipient.mkdir(parents=True, exist_ok=True)
    (recipient / "artifacts.zip").write_bytes(b"explicit upstream test double")
    monkeypatch.setattr(builder.support, "read_source", lambda **k: (
        asset["source_template"], anchors["bank_source_anchors"], asset["bank_authority"]))
    monkeypatch.setattr(builder, "recipient_source", lambda *a, **k: (
        asset["recipient_source"], asset["cases"], asset["source_baselines"],
        anchors["h0_by_case"], anchors["head_input_by_case"]))
    monkeypatch.setattr(builder.support.recipients, "recipient_model_proofs",
                        lambda *a, **k: [proof])
    before = set(root.rglob("*"))
    files, jobs, status = builder.build_inputs(recipient_run=recipient, root=root)
    assert len(files) == 3 and len(jobs) == status["proposals"] == 1
    assert status["actual_planned_conditions"] == 72 and set(root.rglob("*")) == before
    entry = jobs[0]
    assert entry["min_remaining_seconds"] >= 1200 and len(entry["id"]) <= 70
    assert entry["depends_on"] == [] and entry["recipient_outcome_selection"] is False
    assert entry["analysis"][0]["argv"][:3] == [builder.CPU_PYTHON, "-X", (
        "pycache_prefix=/home/jdj98/mindscopex_supervision/"
        "targeted_validation_20261007/cpu_pycache")]


# Re-use only transport serialization fixture code in an isolated namespace.
repack = science.support._clone(support_fixture.repack, {**vars(support_fixture),
                                                      "science": science, "builder": builder})


@pytest.fixture(scope="module")
def full_run(root):
    patch = pytest.MonkeyPatch()
    asset, _, _, config_path, files, sae, proof = recipe(root, patch)
    for path, raw in files.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    patch.setitem(science.run.__globals__, "ROOT", root)
    patch.setattr(science.base.native, "load_model", lambda *a: (
        support_fixture.old_fixture.CachedModel(),
        support_fixture.old_fixture.ContextProcessor(), proof))
    patch.setattr(science.own, "load_local_layer_sae", lambda *a: (
        sae, asset["sae_checkpoint_receipt"]))
    patch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "tiny_SAE")
    patch.setattr(builder, "verify_source_link", lambda *a, **k: True)
    patch.setitem(builder._AUDIT.__globals__, "verify_source_link", lambda *a, **k: True)
    patch.setattr(builder.support, "read_source", lambda *a, **k: pytest.fail("Runtime history"))
    if (root / "results").exists():
        shutil.rmtree(root / "results")
    run = root / "results/runs/cpu_route12"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[config_path])
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        output = science.run(root / config_path, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(stdout.getvalue())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], *files):
            archive.writestr(path, (root / path).read_bytes())
    repack(run)
    yield run
    patch.undo()


def test_actual72_historyless_native_generations_and_full_audit(full_run, root):
    result = builder.audit_run(full_run, root=root, checkpoint="tiny_SAE")
    assert result["status"] == builder.STATUS and result["causal_protocol_gate"] is True
    assert result["n_unique_inputs"] == 12 and result["n_completed_generations"] == 72
    assert result["n_planned_conditions"] == 72 and result["forward_calls"] == 216
    assert result["counts"]["baselines"] == 12 and result["counts"]["interventions"] == 60
    assert result["n_aliased_conditions"] == result["n_unavailable_conditions"] == 0
    assert result["known_same_family_posthoc_replication"] is True
    assert result["independent_final_validation"] is result["new_feature_fit"] is False
    assert len(json.loads((full_run / "artifacts/response_ledger.json").read_bytes())) == 72
    assert "DONE route family decode: 72/72" in (full_run / "artifacts/job.log").read_text()


@pytest.mark.parametrize("change", ["role", "raw", "DONE", "wrong_post", "missing_step",
                                   "family", "duplicate", "receipt_float", "restoration"])
def test_crypto_resealing_cannot_hide_matrix_or_native_corruption(
    full_run, root, tmp_path, change,
):
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifact = run / "artifacts"
    rows = json.loads((artifact / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if change == "DONE":
        (artifact / "job.log").write_text("incomplete\n")
    elif change == "wrong_post":
        states = torch.load(artifact / "trajectory_states.pt", weights_only=True)
        states[key][1]["post"][0] += 1
        torch.save(states, artifact / "trajectory_states.pt")
    elif change == "missing_step":
        trace = json.loads((artifact / "trajectory_ledger.json").read_bytes())
        trace[key].pop()
        (artifact / "trajectory_ledger.json").write_bytes(builder.encoded(trace))
    elif change == "restoration":
        runtime = json.loads((artifact / "runtime.json").read_bytes())
        runtime["restoration"]["passed"] = False
        (artifact / "runtime.json").write_bytes(builder.encoded(runtime))
    else:
        if change == "role":
            rows[2]["evaluation_role"] = "wrong"
        if change == "raw":
            rows[2]["raw_text"] = "The answer is eight"
        if change == "family":
            rows[2]["family"] = "wrong"
        if change == "duplicate":
            rows[2] = copy.deepcopy(rows[1])
        (artifact / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    if change == "receipt_float":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["baseline_rows"] = 12.0
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, checkpoint="tiny_SAE")


@pytest.mark.parametrize("module,helper", [
    ("targeted_route_temporal_transfer", "prepare_targeted_route_temporal_transfer_20261007"),
    ("targeted_route_family_decode_transfer",
     "prepare_targeted_route_family_decode_transfer_20261007"),
])
def test_fresh_subprocess_run_imports_exact_helper_before_model_entry(module, helper, tmp_path):
    # Deliberately do NOT import either helper first: fromlist code constants matter.
    script = f'''
import importlib, inspect, sys
from pathlib import Path
m=importlib.import_module("experiments.jobs.{module}")
assert "scripts.{helper}" not in sys.modules
def sentinel(*a, **k):
    assert "scripts.{helper}" in sys.modules
    assert inspect.currentframe().f_back.f_locals["builder"].__name__ == "scripts.{helper}"
    raise RuntimeError("correct_runtime_helper_imported")
m.run.__globals__["load_toml"]=sentinel
try:
    m.run(Path("unused.toml"),Path("unused_output"))
except RuntimeError as e:
    assert str(e)=="correct_runtime_helper_imported"
else:
    raise AssertionError("sentinel not reached")
print("fresh_runtime_import_verified")
'''
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pyc"),
                             "-c", script], cwd=builder.ROOT, env=env,
                            text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "fresh_runtime_import_verified"
