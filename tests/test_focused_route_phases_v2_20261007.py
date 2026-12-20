"""Interface repair: real CPU native generations and FULL numerical audit."""

import ast
import contextlib
import copy
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

import pytest
import test_targeted_route_family_decode_transfer as family_fixture
import torch

from experiments.jobs import focused_route_phases_20261007 as v1
from experiments.jobs import focused_route_phases_v2_20261007 as job
from scripts import prepare_focused_route_phases_20261007 as builder_v1
from scripts import prepare_focused_route_phases_v2_20261007 as builder


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_complete_frozen_runtime_builder_attribute_interface_is_exported():
    tree = ast.parse(inspect.getsource(job.old.support.frozen.run))
    names = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "builder"
    }
    assert names == {"load_inputs", "source_builder", "verify_baseline", "verify_identity"}
    names |= {"verify_model_continuity", "verify_unmodified_prefill"}
    assert all(hasattr(builder, name) for name in names)
    assert builder.source_builder is builder.old.source_builder
    assert builder.source_builder.base_builder is builder.old.source_builder.base_builder
    assert callable(builder.source_builder.base_builder.verify_source_model)
    assert not hasattr(builder_v1, "source_builder")


def test_v2_is_only_execution_interface_identity_not_numeric_change():
    assert job.JOB != v1.JOB
    assert job.PREFIX == v1.PREFIX and job.ROLE == v1.ROLE and job.LIMIT == v1.LIMIT
    assert job.PHASES == v1.PHASES == ("decode_only", "prefill_and_decode")
    assert job.LAYER == v1.LAYER == 55 and job.ALPHA == v1.ALPHA == 1.25
    assert job.SEEDS == v1.SEEDS
    cases = [{"case_id": str(i)} for i in range(12)]
    assert job.planned_attempts(cases) == v1.planned_attempts(cases)
    assert len(job.planned_attempts(cases)) == 120
    assert job.step_post.__code__.co_code == v1.step_post.__code__.co_code
    assert job.generate_temporal.__code__.co_code == v1.generate_temporal.__code__.co_code
    assert builder.verify_baseline is builder_v1.verify_baseline
    assert builder.verify_identity is builder_v1.verify_identity
    assert builder.verify_model_continuity is builder_v1.verify_model_continuity
    assert builder.verify_unmodified_prefill is builder_v1.verify_unmodified_prefill


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    target = tmp_path_factory.mktemp("routephase_v2")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder_v1.JOB_PATH,
        builder_v1.SCRIPT_PATH,
        builder.source_builder.base_builder.MODEL_MANIFEST_PATH,
        builder.source_builder.ASSET_PATH,
    ):
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    return target


def recipe(root, monkeypatch):
    original, anchors, _, _, _, sae, proof = family_fixture.recipe(root, monkeypatch)
    asset = builder.expanded_asset(original, root=root)
    builder.validate_asset(asset, anchors, root=root)
    raw, buffer = builder.encoded(asset), io.BytesIO()
    torch.save(anchors, buffer)
    ap = "experiments/assets/" + asset["run_name"] + ".json"
    pp = "experiments/assets/" + asset["run_name"] + ".pt"
    config = builder.config_for(asset, ap, raw, pp, buffer.getvalue())
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    files = {ap: raw, pp: buffer.getvalue(), cp: builder.old.support.render_toml(config).encode()}
    return asset, anchors, cp, files, sae, proof


repack = job.old.support._clone(
    family_fixture.repack,
    {**family_fixture.repack.__globals__, "science": job, "builder": builder},
)


def test_separately_named_v2_asset_preserves_the_complete_v1_physical_recipe(root, monkeypatch):
    asset, anchors, *_ = recipe(root, monkeypatch)
    original = asset["original_protocol_asset"]
    prior = builder_v1.expanded_asset(original, root=root)
    changed = {key for key in set(asset) | set(prior) if asset.get(key) != prior.get(key)}
    assert changed == {"run_name", "source_code_sha256"}
    assert asset["run_name"].endswith("_all12_v2")
    assert prior["run_name"].endswith("_all12_v1")
    assert asset["bank"] == original["bank"] == prior["bank"]
    assert asset["alpha"] == prior["alpha"] and asset["cases"] == prior["cases"]
    assert asset["expected_condition_slots"] == 120
    assert builder.validate_asset(asset, anchors, root=root)


@pytest.fixture(scope="module")
def full_run(root):
    patch = pytest.MonkeyPatch()
    asset, _, cp, files, sae, proof = recipe(root, patch)
    for path, raw in files.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    patch.setitem(job.run.__globals__, "ROOT", root)
    patch.setattr(
        job.base.native,
        "load_model",
        lambda *a: (
            family_fixture.support_fixture.old_fixture.CachedModel(),
            family_fixture.support_fixture.old_fixture.ContextProcessor(),
            proof,
        ),
    )
    patch.setattr(
        job.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    patch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "tiny_SAE")
    patch.setitem(builder._AUDIT.__globals__, "verify_source_link", lambda *a, **k: True)
    # Real verify_source_model remains active; only its historical inputs are CPU doubles.
    # No old source results may be read by the native runtime.
    if (root / "results").exists():
        shutil.rmtree(root / "results")
    patch.setattr(builder, "source_context", lambda *a: pytest.fail("Runtime source history"))
    run = root / "results/runs/cpu_v2_routephases"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[cp])
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        output = job.run(root / cp, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(stream.getvalue())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], *files):
            archive.writestr(path, (root / path).read_bytes())
    repack(run)
    yield run
    patch.undo()


def test_actual_native_model_verify_prefill_120generations_and_FULL_audit(full_run, root):
    result = builder.audit_run(full_run, root=root)
    assert result["job"] == job.JOB and result["status"] == builder.STATUS
    assert result["causal_protocol_gate"] is True
    assert result["n_unique_inputs"] == result["counts"]["baselines"] == 12
    assert result["n_planned_conditions"] == result["n_completed_generations"] == 120
    assert result["n_aliased_conditions"] == result["n_unavailable_conditions"] == 0
    assert result["forward_calls"] == 360
    assert result["new_feature_fit"] is False and result["independent_final_validation"] is False
    assert "DONE focused route phases: 120/120" in (full_run / "artifacts/job.log").read_text()


@pytest.mark.parametrize(
    "change", ["role", "post", "head", "missing_step", "DONE", "duplicate", "restoration"]
)
def test_resealed_FULL_cannot_hide_native_scientific_corruption(full_run, root, tmp_path, change):
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifact = run / "artifacts"
    rows = json.loads((artifact / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if change in {"post", "head"}:
        states = torch.load(artifact / "trajectory_states.pt", weights_only=True)
        field = "post" if change == "post" else "head_input"
        states[key][0][field][0] += 1
        torch.save(states, artifact / "trajectory_states.pt")
    elif change == "missing_step":
        traces = json.loads((artifact / "trajectory_ledger.json").read_bytes())
        traces[key].pop()
        (artifact / "trajectory_ledger.json").write_bytes(builder.encoded(traces))
    elif change == "DONE":
        (artifact / "job.log").write_text("incomplete\n")
    elif change == "restoration":
        runtime = json.loads((artifact / "runtime.json").read_bytes())
        runtime["restoration"]["passed"] = False
        (artifact / "runtime.json").write_bytes(builder.encoded(runtime))
    else:
        if change == "role":
            rows[2]["evaluation_role"] = "wrong"
        elif change == "duplicate":
            rows[2] = copy.deepcopy(rows[1])
        (artifact / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_fresh_runtime_imports_exact_v2_builder(tmp_path):
    script = """
import inspect, sys
from pathlib import Path
from experiments.jobs import focused_route_phases_v2_20261007 as m
assert "scripts.prepare_focused_route_phases_v2_20261007" not in sys.modules
def sentinel(*a, **k):
    actual=inspect.currentframe().f_back.f_locals["builder"]
    assert actual.__name__=="scripts.prepare_focused_route_phases_v2_20261007"
    assert hasattr(actual,"source_builder")
    raise RuntimeError("v2_builder_export_verified")
m.run.__globals__["load_toml"]=sentinel
try:
    m.run(Path("unused"),Path("unused"))
except RuntimeError as error:
    assert str(error)=="v2_builder_export_verified"
else:
    raise AssertionError("native entry was not reached")
print("verified")
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pyc"), "-c", script],
        cwd=builder.ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "verified"
