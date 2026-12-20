"""Actual CPU cached FULL42 and historyless cold-runtime regressions."""

import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile

import pytest
import test_targeted_route_temporal_causal as oldtest
import test_targeted_type_bank_generic_causal_budget_v3 as fixture
import torch
from test_prepare_targeted_type_bank_generic_causal_v2_20261007 import ContextProcessor

from experiments.jobs import targeted_route_first_decode_strength as science
from experiments.jobs.sae_precision_bridge import PrecisionController
from scripts import prepare_targeted_route_first_decode_strength_20261007 as builder

repack = science.bind_body(
    oldtest, "repack", {**vars(oldtest), "science": science, "builder": builder}, counts=True
)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("phase,alpha", list(science.PHASE_ALPHA.items()))
def test_each_prespecified_alpha_edits_only_ordinal_one(phase, alpha):
    sae, bank, directions, rd, processor = oldtest.tiny()
    model = oldtest.CachedModel()
    row, events, _ = science.generate_temporal(
        model,
        processor,
        fixture.route_cases()[0],
        phase=phase,
        arm="K24",
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=rd,
    )
    assert [e["control_geometry"]["applied"] for e in events] == [False, True, False]
    assert events[1]["control_geometry"]["alpha"] == alpha
    assert len(events[1]["control_geometry"]["zero_generation_alpha125_post_sha256"]) == 64
    assert row["evaluation_role"] == science.ROLE and model.actual_generation_calls == 1
    assert row["first_token_value_used_to_trigger"] is False


@pytest.mark.parametrize(
    "phase", ["first_decode_only", "decode_only", "first_decode_a125", "first_decode_a075", True]
)
def test_grid_cannot_add_unregistered_alpha_or_token_trigger(phase):
    sae, bank, directions, rd, _ = oldtest.tiny()
    with pytest.raises(ValueError):
        science.step_post(
            torch.ones(5120, dtype=torch.bfloat16),
            phase=phase,
            arm="K24",
            step=1,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=rd,
        )


def test_counts_and_frozen_globals_unchanged():
    assert len(science.planned_attempts(fixture.route_cases())) == 42
    assert science.GRID == (0.5, 1.0, 1.25, 1.5)
    assert science.position.PHASES == ("first_decode_only", "later_decode_only")
    assert science.frozen.ALPHA == 1.25
    assert science.trajectory_hook.__wrapped__.__globals__["step_post"] is science.step_post
    assert (
        science.frozen.trajectory_hook.__wrapped__.__globals__["step_post"]
        is science.frozen.step_post
    )
    assert all(science._DOSE_STEPS[a].__globals__["ALPHA"] == a for a in science.GRID)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    result = tmp_path_factory.mktemp("first_decode42")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.source_builder.base_builder.MODEL_MANIFEST_PATH,
        builder.source_builder.ASSET_PATH,
    ):
        target = result / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    return result


@pytest.fixture(scope="module")
def full_run(root):
    monkeypatch = pytest.MonkeyPatch()
    old, anchors, sae, processor, proof = fixture.fixture_recipe(root)
    old["banks"][1].update(feature_ids=list(range(24)), actual_width=24)
    anchors["feature_ids"] = torch.arange(24)
    anchors["decoder_vectors"] = sae.W_dec[:, :24].contiguous()
    old["decoder_sha256"] = builder.tensor_digest(anchors["decoder_vectors"])
    model = oldtest.CachedModel()
    initial = PrecisionController(model).snapshot()
    rows, ledgers, refs, refevents = {}, {}, [], {}
    for case in old["cases"]:
        row, events, tensors = science.generate_temporal(
            model,
            processor,
            case,
            phase="baseline",
            arm="identity",
            sae=sae,
            bank=old["banks"][1],
            directions={i: sae.W_dec[:, i].contiguous() for i in range(24)},
            random_directions=anchors["RD_directions"],
        )
        cid = case["case_id"]
        rows[cid], ledgers[cid] = row, events
        anchors["h0_by_case"][cid], anchors["head_input_by_case"][cid] = (
            tensors[0]["h0"],
            tensors[0]["head_input"],
        )
        old["source_OFF_rows"][cid] = row
        old["source_h0_sha256"][cid] = builder.tensor_digest(tensors[0]["h0"])
        for arm in ("K24", *("RD_" + str(s) for s in science.SEEDS)):
            ref, ev, _ = science.position.generate_temporal(
                model,
                processor,
                case,
                phase="first_decode_only",
                arm=arm,
                sae=sae,
                bank=old["banks"][1],
                directions={i: sae.W_dec[:, i].contiguous() for i in range(24)},
                random_directions=anchors["RD_directions"],
            )
            refs.append(ref)
            refevents[ref["condition_key"]] = ev
    source = {
        "archive_sha256": "a" * 64,
        "run_directory": builder.SOURCE_RUN,
        "source_new_generations": 0,
        "all_decode_reference_new_generations": 0,
        "baseline_trajectory_events_by_case": ledgers,
        "all_decode_reference_rows": [{"CPU_authority_double": i} for i in range(12)],
        "alpha125_first_decode_reference_rows": refs,
        "alpha125_first_decode_reference_events": refevents,
        "alpha125_reference_new_generations": 0,
        "alpha125_reference_source_fresh_FULL_head_and_physical_proof": True,
    }
    monkeypatch.setitem(
        builder._BOUND,
        "read_source",
        lambda *a, **k: (old, anchors, rows, old["banks"][1], initial, source, []),
    )
    source_run = root / builder.SOURCE_RUN
    source_run.mkdir(parents=True)
    (source_run / "artifacts.zip").write_bytes(b"CPU upstream fresh FULL authority double")
    files, jobs, status = builder.build_inputs(root=root)
    assert len(files) == 3 and jobs[0]["expected_condition_slots"] == 42
    assert status["proposals"] == 1 and jobs[0]["archived_alpha125_new_generations"] == 0
    assert jobs[0]["analysis"][0]["argv"][1] == "-X"
    for path, raw in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    config_path = root / jobs[0]["config"]
    config = tomllib.loads(config_path.read_text())
    asset = json.loads(files[config["provenance"]["cohort_path"]])
    shutil.rmtree(source_run)
    monkeypatch.setitem(science._BOUND, "ROOT", root)
    monkeypatch.setitem(builder._BOUND, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setattr(
        science.base.native,
        "load_model",
        lambda *a: (oldtest.CachedModel(), ContextProcessor(), proof),
    )
    monkeypatch.setattr(
        science.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "CPU_fake_SAE")
    run = root / "results/runs/CPU_first_decode42"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(config_path.read_bytes())
    output = science.run(config_path, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(
        "DONE route temporal: 42/42 actual generations; 126 native forwards\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], *files):
            archive.writestr(path, (root / path).read_bytes())
    repack(run)
    yield run, config_path
    monkeypatch.undo()


def test_actual_CPU_FULL42_physical_reference_and_head_prefix(full_run, root):
    result = builder.audit_run(full_run[0], root=root, checkpoint="CPU_fake")
    assert result["causal_protocol_gate"] is True and result["n_completed_generations"] == 42
    assert result["forward_calls"] == 126 and result["archived_alpha125_new_generations"] == 0
    assert result["native_first_generated_token_and_recipient_identity_verified"] is True
    assert result["zero_replay_alpha125_actual_physical_and_archived_native_head_proof"] is True
    assert result["strength_selected"] is False


def test_cold_historyless_subprocess_without_helper_preimport_reaches_model_entry(
    full_run, root, tmp_path
):
    code = """
import sys
from pathlib import Path
from experiments.jobs import targeted_route_first_decode_strength as s
assert 'scripts.prepare_targeted_route_first_decode_strength_20261007' not in sys.modules
s._BOUND['ROOT'] = Path(sys.argv[1])
def sentinel(*args):
    raise RuntimeError('MODEL_ENTRY_WITH_ZERO_GENERATIONS')
s.base.native.load_model = sentinel
try:
    s.run(Path(sys.argv[2]), Path(sys.argv[3]))
except RuntimeError as error:
    assert str(error) == 'MODEL_ENTRY_WITH_ZERO_GENERATIONS'
else:
    raise AssertionError('sentinel did not execute')
print('COLD_HISTORYLESS_MODEL_ENTRY_PASS')
"""
    env = {**os.environ, "PYTHONPYCACHEPREFIX": str(tmp_path / "fresh_pycache")}
    result = subprocess.run(
        [sys.executable, "-c", code, str(root), str(full_run[1]), str(tmp_path / "cold")],
        cwd=builder.ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "COLD_HISTORYLESS_MODEL_ENTRY_PASS" in result.stdout


@pytest.mark.parametrize(
    "mutation", ["phase", "alpha", "reference", "head", "ROLE", "prefix", "weight", "DONE"]
)
def test_resealed_full_tampering_fails(full_run, root, tmp_path, mutation):
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(full_run[0], run)
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if mutation in ("phase", "ROLE", "prefix"):
        if mutation == "phase":
            rows[2]["temporal_phase"] = "first_decode_a125"
        elif mutation == "ROLE":
            rows[2]["evaluation_role"] = science.position.ROLE
        else:
            rows[2]["generated_token_ids"][0] += 1
        (artifacts / "response_ledger.json").write_bytes(builder.encoded(rows))
    elif mutation in ("alpha", "reference"):
        ledger = json.loads((artifacts / "trajectory_ledger.json").read_bytes())
        geometry = ledger[key][1]["control_geometry"]
        geometry["alpha" if mutation == "alpha" else "zero_generation_alpha125_post_sha256"] = (
            1.25 if mutation == "alpha" else "0" * 64
        )
        (artifacts / "trajectory_ledger.json").write_bytes(builder.encoded(ledger))
    elif mutation == "head":
        states = torch.load(artifacts / "trajectory_states.pt", weights_only=True)
        states[key][1]["raw_head_logits"][0] += 1
        torch.save(states, artifacts / "trajectory_states.pt")
    elif mutation == "weight":
        runtime = json.loads((artifacts / "runtime.json").read_bytes())
        runtime["final_weight_snapshot"]["head_weight_sha256"] = "0" * 64
        (artifacts / "runtime.json").write_bytes(builder.encoded(runtime))
    else:
        (artifacts / "job.log").write_text("partial\n")
    repack(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, checkpoint="CPU_fake")
