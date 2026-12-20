"""Real CPU cached generation/FULL30, not proof of a real 27B checkpoint."""

import json
import shutil
import tomllib
import zipfile

import pytest
import test_targeted_route_temporal_causal as oldtest
import test_targeted_type_bank_generic_causal_budget_v3 as fixture
import torch
from test_prepare_targeted_type_bank_generic_causal_v2_20261007 import ContextProcessor

from experiments.jobs import targeted_route_decode_position_causal as science
from experiments.jobs.sae_precision_bridge import PrecisionController
from scripts import prepare_targeted_route_decode_position_causal_20261007 as builder

repack = science.clone(oldtest.repack, {**vars(oldtest), "science": science, "builder": builder})


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def generated(phase="baseline", arm="identity", model=None):
    sae, bank, directions, rd, processor = oldtest.tiny()
    return science.generate_temporal(
        model or oldtest.CachedModel(), processor, fixture.route_cases()[0],
        phase=phase, arm=arm, sae=sae, bank=bank, directions=directions,
        random_directions=rd,
    )


@pytest.mark.parametrize("phase,applied", [
    ("baseline", [False, False, False]), ("identity", [False, False, False]),
    ("first_decode_only", [False, True, False]),
    ("later_decode_only", [False, False, True]),
])
def test_real_native_cached_position_is_ordinal_not_output_value(phase, applied):
    model = oldtest.CachedModel()
    hooks = science.base.hook_inventory(model)
    row, events, states = generated(phase, "identity" if phase == "baseline" else "K24", model)
    assert model.actual_generation_calls == 1
    assert row["evaluation_role"] == science.ROLE
    assert row["first_token_value_used_to_trigger"] is False
    assert [e["control_geometry"]["applied"] for e in events] == applied
    assert events[1]["input_token_ids"] == [row["generated_token_ids"][0]]
    assert events[2]["input_token_ids"] == [row["generated_token_ids"][1]]
    assert all(t["raw_head_logits"].dtype == torch.bfloat16 for t in states)
    assert science.base.hook_inventory(model) == hooks


def test_first_can_change_second_digit_later_cannot_retract_existing_numeric_prefix():
    baseline = generated()[0]
    first = generated("first_decode_only", "K24")[0]
    later = generated("later_decode_only", "K24")[0]
    assert first["generated_token_ids"][0] == baseline["generated_token_ids"][0]
    assert first["generated_token_ids"][1] != baseline["generated_token_ids"][1]
    assert later["generated_token_ids"][:2] == baseline["generated_token_ids"][:2]


@pytest.mark.parametrize("step", [True, 1.0, -1, 64, None])
def test_step_strict_before_encoding(step):
    sae, bank, directions, rd, _ = oldtest.tiny()
    with pytest.raises(ValueError):
        science.step_post(torch.ones(5120, dtype=torch.bfloat16),
                          phase="first_decode_only", arm="K24", step=step,
                          sae=sae, bank=bank, directions=directions, random_directions=rd)


def test_frozen_namespace_unchanged_and_contextmanager_inner_is_private():
    assert science.frozen.PHASES == ("decode_only", "prefill_and_decode")
    old_inner = science.frozen.trajectory_hook.__wrapped__
    assert old_inner.__globals__["step_post"] is science.frozen.step_post
    assert science.trajectory_hook.__wrapped__.__globals__["step_post"] is science.step_post
    assert science.frozen.run.__globals__["JOB"] == "targeted_route_temporal_causal"
    assert builder.frozen.audit_run.__globals__["science"] is science.frozen
    assert builder._AUDIT.__code__ is builder.frozen.audit_run.__code__
    assert science.RUNTIME_BODY_IMPORT_ONLY_REBOUND is True


def recipe(root, monkeypatch):
    old, anchors, sae, processor, proof = fixture.fixture_recipe(root)
    old["banks"][1].update(feature_ids=list(range(24)), actual_width=24)
    anchors["feature_ids"] = torch.arange(24)
    anchors["decoder_vectors"] = sae.W_dec[:, :24].contiguous()
    old["decoder_sha256"] = builder.tensor_digest(anchors["decoder_vectors"])
    model = oldtest.CachedModel()
    initial = PrecisionController(model).snapshot()
    rows, ledgers = {}, {}
    for case in old["cases"]:
        row, events, states = science.generate_temporal(
            model, processor, case, phase="baseline", arm="identity", sae=sae,
            bank=old["banks"][1], directions={i: sae.W_dec[:, i] for i in range(24)},
            random_directions=anchors["RD_directions"],
        )
        cid = case["case_id"]
        rows[cid], ledgers[cid] = row, events
        anchors["h0_by_case"][cid] = states[0]["h0"]
        anchors["head_input_by_case"][cid] = states[0]["head_input"]
        old["source_OFF_rows"][cid] = row
        old["source_h0_sha256"][cid] = builder.tensor_digest(states[0]["h0"])
    source = {"archive_sha256": "a" * 64, "run_directory": builder.SOURCE_RUN,
              "source_new_generations": 0, "all_decode_reference_new_generations": 0,
              "baseline_trajectory_events_by_case": ledgers,
              "all_decode_reference_rows": [{"CPU_authority_double": i} for i in range(12)]}
    monkeypatch.setitem(builder._BOUND, "read_source",
                        lambda *a, **k: (old, anchors, rows, old["banks"][1], initial, source, []))
    source_run = root / builder.SOURCE_RUN
    source_run.mkdir(parents=True, exist_ok=True)
    (source_run / "artifacts.zip").write_bytes(b"CPU upstream authority double")
    files, jobs, status = builder.build_inputs(root=root)
    return files, jobs, status, sae, proof, source_run


@pytest.fixture(scope="module")
def temporary(tmp_path_factory):
    root = tmp_path_factory.mktemp("decode_position30")
    for path in (*builder.SOURCE_CLOSURE,
                 builder.source_builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.source_builder.ASSET_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    return root


@pytest.fixture(scope="module")
def full_run(temporary):
    monkeypatch = pytest.MonkeyPatch()
    files, jobs, status, sae, proof, source_run = recipe(temporary, monkeypatch)
    assert status["proposals"] == 1 and len(files) == 3
    for path, raw in files.items():
        target = temporary / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    config_path = temporary / jobs[0]["config"]
    config = tomllib.loads(config_path.read_text())
    asset = json.loads(files[config["provenance"]["cohort_path"]])
    # Actual runtime now has code and sealed inputs but NO historical results.
    shutil.rmtree(source_run)
    assert not (temporary / builder.SOURCE_RUN).exists()
    monkeypatch.setitem(science._BOUND, "ROOT", temporary)
    monkeypatch.setitem(builder._BOUND, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setattr(science.base.native, "load_model",
                        lambda *a: (oldtest.CachedModel(), ContextProcessor(), proof))
    monkeypatch.setattr(science.own, "load_local_layer_sae",
                        lambda *a: (sae, asset["sae_checkpoint_receipt"]))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "CPU_fake_SAE")
    run = temporary / "results/runs/CPU_decode_position"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_bytes(config_path.read_bytes())
    output = science.run(config_path, run / "temporary")
    shutil.move(str(output), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(
        "DONE route temporal: 30/30 actual generations; 90 native forwards\n")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], *files):
            archive.writestr(path, (temporary / path).read_bytes())
    repack(run)
    yield run
    monkeypatch.undo()


def test_historyless_runtime_actual_FULL30_entire_native_chain(full_run, temporary):
    result = builder.audit_run(full_run, root=temporary, checkpoint="CPU_fake")
    assert result["causal_protocol_gate"] is True
    assert result["n_completed_generations"] == 30 and result["forward_calls"] == 90
    assert result["all_decode_reference_new_generations"] == 0
    assert result["runtime_sealed_inputs_only"] is True
    assert result["native_forward_ordinal_rules"] == {
        "first_decode_only": [1], "later_decode_only": ">=2"}
    assert result["frozen_numerical_audit_body_identical"] is True


@pytest.mark.parametrize("mutation", ["phase", "h0", "head", "step", "geometry", "ROLE",
                                    "tokens", "restoration", "weight", "DONE"])
def test_resealed_FULL_malformations_rejected(full_run, temporary, tmp_path, mutation):
    run = temporary / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if mutation in ("h0", "head"):
        states = torch.load(artifacts / "trajectory_states.pt", weights_only=True)
        states[key][1]["h0" if mutation == "h0" else "raw_head_logits"][0] += 1
        torch.save(states, artifacts / "trajectory_states.pt")
    elif mutation in ("step", "geometry"):
        ledger = json.loads((artifacts / "trajectory_ledger.json").read_bytes())
        if mutation == "step":
            ledger[key][1]["step"] = True
        else:
            ledger[key][2]["control_geometry"]["applied"] = True
        (artifacts / "trajectory_ledger.json").write_bytes(builder.encoded(ledger))
    elif mutation in ("restoration", "weight"):
        runtime = json.loads((artifacts / "runtime.json").read_bytes())
        if mutation == "restoration":
            runtime["restoration"]["passed"] = False
        else:
            runtime["final_weight_snapshot"]["head_weight_sha256"] = "0" * 64
        (artifacts / "runtime.json").write_bytes(builder.encoded(runtime))
    elif mutation == "DONE":
        (artifacts / "job.log").write_text("partial job\n")
    else:
        if mutation == "phase":
            rows[2]["temporal_phase"] = "later_decode_only"
        elif mutation == "ROLE":
            rows[2]["evaluation_role"] = science.frozen.ROLE
        else:
            rows[2]["generated_token_ids"][0] += 1
        (artifacts / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=temporary, checkpoint="CPU_fake")
