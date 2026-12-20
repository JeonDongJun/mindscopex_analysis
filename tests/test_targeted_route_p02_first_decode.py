"""Native tiny cached generation/FULL; source proofs alone are explicit doubles."""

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
import test_targeted_route_temporal_transfer as fixture
import torch

from experiments.jobs import targeted_route_p02_first_decode as science
from scripts import prepare_targeted_route_p02_first_decode_20261007 as builder


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    target = tmp_path_factory.mktemp("p02_first_decode")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.frozen.source_builder.base_builder.MODEL_MANIFEST_PATH,
        builder.frozen.source_builder.ASSET_PATH,
    ):
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    return target


def recipe(root, patch):
    original, old_anchors, _, _, _, sae, proof = fixture.recipe(root, patch)
    template = original["source_template"]
    bank_anchors = old_anchors["bank_source_anchors"]
    authority = copy.deepcopy(original["bank_authority"])
    authority.update(
        timing="first_decode_only",
        recipient_outcomes_used_for_selection=False,
        first_decode_position_source={"run_directory": builder.POSITION_RUN},
    )
    authority["authority_sha256"] = builder.digest(
        builder.encoded({k: v for k, v in authority.items() if k != "authority_sha256"})
    )
    cases = builder.expected_cases(root)
    directions = {fid: sae.W_dec[:, fid] for fid in template["bank"]["feature_ids"]}
    rows, h0s, heads = {}, {}, {}
    for case in cases:
        row, _, tensors = science.generate_temporal(
            fixture.old_fixture.CachedModel(),
            fixture.old_fixture.ContextProcessor(),
            case,
            phase="baseline",
            arm="identity",
            sae=sae,
            bank=template["bank"],
            directions=directions,
            random_directions=bank_anchors["RD_directions"],
        )
        cid = case["case_id"]
        rows[cid], h0s[cid], heads[cid] = row, tensors[0]["h0"], tensors[0]["head_input"]
    record = {
        "run_directory": builder.RECIPIENT_RUN,
        "all_original_three_cases_without_outcome_selection": True,
    }
    patch.setattr(builder.support.recipients, "recipient_model_proofs", lambda *a, **k: [proof])
    asset, anchors = builder.recipe_asset(
        template,
        bank_anchors,
        authority,
        builder.SCOPE,
        record,
        cases,
        rows,
        h0s,
        heads,
        1,
        root=root,
    )
    builder.validate_asset(asset, anchors, root=root)
    raw, pt = builder.encoded(asset), io.BytesIO()
    torch.save(anchors, pt)
    ap = "experiments/assets/" + asset["run_name"] + ".json"
    pp = "experiments/assets/" + asset["run_name"] + ".pt"
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    config = builder.config_for(asset, ap, raw, pp, pt.getvalue())
    files = {ap: raw, pp: pt.getvalue(), cp: builder.support.render_toml(config).encode()}
    return asset, anchors, config, cp, files, sae, proof


def test_exact_original_three_inputs_fixed18_and_private_globals():
    cases = builder.expected_cases()
    assert len(cases) == 3 and {c["pair_id"] for c in cases} == {builder.PAIR}
    assert sorted(c["correct_answer"] for c in cases) == ["11", "11", "5"]
    assert len(science.planned_attempts(cases)) == 18
    assert science.PHASES == ("first_decode_only",)
    assert science._BOUND["trajectory_hook"].__wrapped__.__globals__ is science._BOUND
    assert science.step_post is science.position.step_post
    assert science.ALPHA == 1.25 and science.LAYER == 55
    assert builder.verify_support() is None


def test_missing_native_recipient_full_proposes_zero(tmp_path):
    files, jobs, result = builder.build_inputs(root=tmp_path)
    assert files == {} and jobs == [] and result["proposals"] == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("alpha", 1.5),
        ("layer_zero_based", 55.0),
        ("phases", ["decode_only"]),
        ("expected_condition_slots", 18.0),
        ("recipient_scope", "normal_math"),
        ("recipient_outcomes_used_for_selection", True),
    ],
)
def test_unchanged_scope_timing_and_typed_fixed_recipe(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset[field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "changed question"),
        ("correct_answer", "0"),
        ("family", "new_family"),
        ("semantic_group", "held_new"),
    ],
)
def test_no_recipient_refit_or_changed_facts(root, monkeypatch, field, value):
    asset, anchors, *_ = recipe(root, monkeypatch)
    asset["cases"][0][field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=root)


def test_first_ordinal_only_preserves_later_decode():
    sae, bank, directions, rd, _ = fixture.old_fixture.tiny()
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    for step in (0, 2, 3):
        post, receipt = science.step_post(
            h0,
            phase="first_decode_only",
            arm="K24",
            step=step,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=rd,
        )
        assert torch.equal(post, h0) and receipt["applied"] is False
    _, receipt = science.step_post(
        h0,
        phase="first_decode_only",
        arm="K24",
        step=1,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=rd,
    )
    assert receipt["applied"] is True


repack = science.clone(fixture.repack, {**vars(fixture), "science": science, "builder": builder})


@pytest.fixture(scope="module")
def full_run(root):
    patch = pytest.MonkeyPatch()
    asset, _, _, cp, files, sae, proof = recipe(root, patch)
    for path, raw in files.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    patch.setitem(science.run.__globals__, "ROOT", root)
    patch.setattr(
        science.base.native,
        "load_model",
        lambda *a: (
            fixture.old_fixture.CachedModel(),
            fixture.old_fixture.ContextProcessor(),
            proof,
        ),
    )
    patch.setattr(
        science.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    patch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "tiny_SAE")
    patch.setitem(builder._AUDIT.__globals__, "verify_source_link", lambda *a, **k: True)
    if (root / "results").exists():
        shutil.rmtree(root / "results")
    run = root / "results/runs/cpu_p02_first"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[cp])
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        output = science.run(root / cp, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(stdout.getvalue())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], *files):
            archive.writestr(path, (root / path).read_bytes())
    repack(run)
    yield run
    patch.undo()


def test_actual18_historyless_generation_and_full_audit(full_run, root):
    result = builder.audit_run(full_run, root=root, checkpoint="tiny_SAE")
    assert result["status"] == builder.STATUS and result["causal_protocol_gate"] is True
    assert result["n_unique_inputs"] == 3 and result["n_completed_generations"] == 18
    assert result["n_planned_conditions"] == 18
    assert result["n_aliased_conditions"] == result["n_unavailable_conditions"] == 0
    assert result["known_DISC_same_family_not_generalization"] is True
    assert result["source_p02_outcomes_used_for_selection"] is False
    assert "DONE route p02 first-decode: 18/18" in (full_run / "artifacts/job.log").read_text()


@pytest.mark.parametrize("change", ["role", "raw", "DONE", "post", "restore"])
def test_resealed_corruption_is_rejected(full_run, root, tmp_path, change):
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifact = run / "artifacts"
    rows = json.loads((artifact / "response_ledger.json").read_bytes())
    if change == "DONE":
        (artifact / "job.log").write_text("incomplete\n")
    elif change == "post":
        states = torch.load(artifact / "trajectory_states.pt", weights_only=True)
        states[rows[2]["condition_key"]][1]["post"][0] += 1
        torch.save(states, artifact / "trajectory_states.pt")
    elif change == "restore":
        summary = json.loads((artifact / "summary.json").read_bytes())
        summary["restoration_gate"] = False
        (artifact / "summary.json").write_bytes(builder.encoded(summary))
    else:
        rows[2]["evaluation_role" if change == "role" else "raw_response"] = "tampered"
        (artifact / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, checkpoint="tiny_SAE")


def test_cold_fresh_helper_import_reaches_actual_run_entry():
    code = """
import sys
from experiments.jobs import targeted_route_p02_first_decode as j
assert 'scripts.prepare_targeted_route_p02_first_decode_20261007' not in sys.modules
def sentinel(*a, **k): raise RuntimeError('COLD_ENTRY_REACHED')
j.run.__globals__['load_toml']=sentinel
try: j.run('unused','unused')
except RuntimeError as e: assert str(e)=='COLD_ENTRY_REACHED'
else: raise AssertionError('entry not called')
assert 'scripts.prepare_targeted_route_p02_first_decode_20261007' in sys.modules
"""
    env = {**os.environ, "PYTHONPATH": str(builder.ROOT) + os.pathsep + str(builder.ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=builder.ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
