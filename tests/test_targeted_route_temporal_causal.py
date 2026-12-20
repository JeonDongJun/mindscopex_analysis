"""CPU cached native forwards/FULL30; upstream model and source proofs are doubles."""

import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import test_targeted_type_bank_generic_causal_budget_v3 as fixture
import torch
from test_prepare_targeted_type_bank_generic_causal_v2_20261007 import ContextProcessor
from test_targeted_type_bank_layer_causal import Model

from experiments.jobs import targeted_route_temporal_causal as science
from experiments.jobs.sae_precision_bridge import PrecisionController
from scripts import prepare_targeted_route_temporal_causal_20261007 as builder


class CachedModel(Model):
    def __init__(self):
        torch.manual_seed(42)
        super().__init__()

    def forward(self, input_ids, **kwargs):
        initial = 2.0 if input_ids.shape[1] == 1 or input_ids[0, 0] == 14 else -3.0
        hidden = torch.full((1, input_ids.shape[1], 5120), initial, dtype=torch.bfloat16)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        return self.lm_head(hidden)

    def generate(self, **kwargs):
        assert kwargs["use_cache"] is True and kwargs["do_sample"] is False
        assert kwargs["num_beams"] == 1 and kwargs["max_new_tokens"] == 64
        self.actual_generation_calls += 1
        prompt = kwargs["input_ids"]
        first = int(self(input_ids=prompt)[0, -1].argmax())
        second = int(
            self(input_ids=torch.tensor([[first]]), past_key_values="toy_cache")[0, -1].argmax()
        )
        self(input_ids=torch.tensor([[second]]), past_key_values="toy_cache")
        return torch.cat([prompt, torch.tensor([[first, second, 99]])], dim=1)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny():
    _, _, sae, processor, _ = fixture.fixture_recipe(builder.ROOT)
    bank = {"feature_ids": [0, 1], "bank_id": "CPU_two", "requested_widths": [24]}
    directions = {i: sae.W_dec[:, i].contiguous() for i in bank["feature_ids"]}
    return sae, bank, directions, science.base.frozen_random_directions(), processor


def generated(phase="baseline", arm="identity", model=None, random_directions=None):
    sae, bank, directions, rd, processor = tiny()
    model = model or CachedModel()
    return science.generate_temporal(
        model,
        processor,
        fixture.route_cases()[0],
        phase=phase,
        arm=arm,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=rd if random_directions is None else random_directions,
    )


def test_exact30_prespecified_slots_no_strength_token_layer_search():
    attempts = science.planned_attempts(fixture.route_cases())
    assert len(attempts) == 30 and len({(a["case_id"], a["arm"]) for a in attempts}) == 30
    assert science.PHASES == ("decode_only", "prefill_and_decode")
    assert science.ALPHA == 1.25 and science.LAYER == 55
    assert all(a["status"] == "not_run" for a in attempts)


@pytest.mark.parametrize(
    "phase,applied",
    [
        ("baseline", [False] * 3),
        ("identity", [False] * 3),
        ("decode_only", [False, True, True]),
        ("prefill_and_decode", [True] * 3),
    ],
)
def test_native_actual_cached_forwards_and_position_rule(phase, applied):
    model = CachedModel()
    hooks = science.base.hook_inventory(model)
    row, events, tensors = generated(
        phase, "identity" if phase in ("baseline", "identity") else "K24", model=model
    )
    assert model.actual_generation_calls == 1
    assert row["generated_token_ids"][-1] == 99
    assert [e["control_geometry"]["applied"] for e in events] == applied
    assert events[0]["input_token_ids"] == row["prompt_token_ids"]
    assert events[1]["input_token_ids"] == [row["generated_token_ids"][0]]
    assert events[2]["input_token_ids"] == [row["generated_token_ids"][1]]
    assert all(t["raw_head_logits"].dtype == torch.bfloat16 for t in tensors)
    assert float(tensors[0]["h0"][0]) == -2.625
    assert float(tensors[0]["head_input"][0]) == -2.125
    assert row["first_token_value_used_to_trigger"] is False
    assert row["family"] == "premise" and row["evaluation_role"] == science.ROLE
    assert science.base.hook_inventory(model) == hooks


def test_decode_only_changes_actual_later_token_without_first_token_oracle():
    baseline, _, _ = generated()
    edited, events, _ = generated("decode_only", "K24")
    assert baseline["generated_token_ids"][0] == edited["generated_token_ids"][0]
    assert baseline["generated_token_ids"][1] != edited["generated_token_ids"][1]
    assert events[1]["control_geometry"]["selected_positive_features"]
    assert events[1]["control_geometry"]["actual_l2"] > 0


@pytest.mark.parametrize("step", [-1, 64, 1.0, True, None])
def test_step_index_strict_and_bounded_before_any_encoding(step):
    sae, bank, directions, rd, _ = tiny()
    with pytest.raises(ValueError):
        science.step_post(
            torch.ones(5120, dtype=torch.bfloat16),
            phase="decode_only",
            arm="K24",
            step=step,
            sae=sae,
            bank=bank,
            directions=directions,
            random_directions=rd,
        )


def test_identity_entire_actual_trajectory_and_decoder_steps_exact():
    model = CachedModel()
    baseline = generated(model=model)
    identity = generated("identity", model=model)
    assert builder.verify_identity(*identity, *baseline)
    assert torch.equal(identity[2][1]["h0"], baseline[2][1]["h0"])


@pytest.mark.parametrize("changed", ["raw", "head", "decode_h0", "step"])
def test_identity_cannot_hide_changed_decode_or_head(changed):
    baseline = generated()
    row, events, tensors = copy.deepcopy(generated("identity"))
    if changed == "raw":
        row["raw_text"] += "other"
    elif changed == "head":
        tensors[1]["head_input"][0] += 1
    elif changed == "decode_h0":
        tensors[1]["h0"][0] += 1
    else:
        events[1]["input_token_ids"] = [98]
    with pytest.raises(ValueError):
        builder.verify_identity(row, events, tensors, *baseline)


def test_negative_selected_coefficient_is_not_relu_or_whole_reconstruction():
    sae, bank, directions, rd, _ = tiny()
    sae.b_enc.fill_(-4.0)
    h0 = torch.full((5120,), -3.0, dtype=torch.bfloat16)
    post, receipt = science.step_post(
        h0,
        phase="prefill_and_decode",
        arm="K24",
        step=0,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=rd,
    )
    assert torch.equal(post, h0) and receipt["selected_positive_features"] == []
    assert any(v < 0 for v in receipt["coefficient_encoding"]["values"])


def test_each_RD_step_uses_own_hypothetical_K24_not_main_trajectory():
    sae, bank, directions, rd, _ = tiny()
    h0 = torch.full((5120,), 2.0, dtype=torch.bfloat16)
    _, geometry = science.step_post(
        h0,
        phase="decode_only",
        arm="RD_19101",
        step=1,
        sae=sae,
        bank=bank,
        directions=directions,
        random_directions=rd,
    )
    assert geometry["available"] is True
    assert geometry["target_scope"] == "this_trajectory_current_state_not_main_trajectory"
    assert abs(geometry["actual_l2"] / geometry["hypothetical_own_K24_actual_l2"] - 1) <= 0.03


@pytest.mark.parametrize("kind", ["none", "tensor", "truthy_not_bool", "actual_zero_direction"])
def test_unavailable_dynamic_control_retains_partial_trace_and_restores_hooks(monkeypatch, kind):
    rd = science.base.frozen_random_directions()
    if kind == "actual_zero_direction":
        rd[19101].zero_()
    else:
        monkeypatch.setattr(
            science.base,
            "match_norm",
            lambda *a, **k: (
                None if kind == "none" else a[0].clone(),
                {"available": 1 if kind == "truthy_not_bool" else False},
            ),
        )
    model = CachedModel()
    original = science.base.hook_inventory(model)
    with pytest.raises(science.DynamicNormUnavailable) as caught:
        generated("decode_only", "RD_19101", model=model, random_directions=rd)
    assert len(caught.value.partial_events) == 2
    assert "h0" in caught.value.partial_tensors[1] and "post" not in caught.value.partial_tensors[1]
    assert science.base.hook_inventory(model) == original


@pytest.mark.parametrize(
    "change",
    [
        lambda r, e: e[1].update(step=True),
        lambda r, e: e[1].update(input_token_ids=[77]),
        lambda r, e: e.pop(),
        lambda r, e: r.update(generated_token_ids=[1] * 65),
    ],
)
def test_actual_cache_chain_ignores_neither_missing_EOS_forward_nor_drift(change):
    row, events, _ = generated()
    change(row, events)
    with pytest.raises(ValueError):
        science.validate_trajectory_tokens(row, events)


@pytest.fixture(scope="module")
def temp_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("temporal30")
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.source_builder.base_builder.MODEL_MANIFEST_PATH,
        builder.source_builder.ASSET_PATH,
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    return root


def proposal(root, monkeypatch):
    old, anchors, sae, processor, proof = fixture.fixture_recipe(root)
    old["banks"][1].update(feature_ids=list(range(24)), actual_width=24)
    anchors["feature_ids"] = torch.arange(24)
    anchors["decoder_vectors"] = sae.W_dec[:, :24].contiguous()
    old["decoder_sha256"] = builder.tensor_digest(anchors["decoder_vectors"])
    model = CachedModel()
    initial = PrecisionController(model).snapshot()
    rows = {}
    for case in old["cases"]:
        row, _, tensors = science.generate_temporal(
            model,
            processor,
            case,
            phase="baseline",
            arm="identity",
            sae=sae,
            bank=old["banks"][1],
            directions={i: sae.W_dec[:, i] for i in range(24)},
            random_directions=anchors["RD_directions"],
        )
        rows[case["case_id"]] = row
        anchors["h0_by_case"][case["case_id"]] = tensors[0]["h0"]
        anchors["head_input_by_case"][case["case_id"]] = tensors[0]["head_input"]
        old["source_OFF_rows"][case["case_id"]] = row
        old["source_h0_sha256"][case["case_id"]] = builder.tensor_digest(tensors[0]["h0"])
    source = {"archive_sha256": "a" * 64, "run_directory": builder.SOURCE_RUN}
    monkeypatch.setattr(
        builder,
        "read_source",
        lambda *a, **k: (old, anchors, rows, old["banks"][1], initial, source, []),
    )
    source_run = root / builder.SOURCE_RUN
    source_run.mkdir(parents=True, exist_ok=True)
    (source_run / "artifacts.zip").write_bytes(b"test double FULL authority")
    files, jobs, status = builder.build_inputs(root=root)
    return files, jobs, status, sae, proof, old, anchors


def test_pure_builder_fixed30_native_CPU_analysis_and_no_writes(temp_root, monkeypatch):
    before = set(temp_root.rglob("*"))
    files, jobs, status, *_ = proposal(temp_root, monkeypatch)
    assert len(files) == 3 and len(jobs) == status["proposals"] == 1
    assert jobs[0]["expected_condition_slots"] == 30 and jobs[0]["min_remaining_seconds"] == 1200
    assert jobs[0]["depends_on"] == [] and len(jobs[0]["id"]) <= 70
    assert jobs[0]["analysis"][0]["argv"][0] == builder.source_builder.base_builder.NATIVE_PYTHON
    added = set(temp_root.rglob("*")) - before
    assert not any(p.is_relative_to(temp_root / "experiments") for p in added)


def test_waiting_FULL_is_zero_proposals_and_not_virtual_complete(tmp_path):
    assert builder.build_inputs(root=tmp_path)[0:2] == ({}, [])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("alpha", 1.5),
        ("layer_zero_based", 55.0),
        ("output_token_trigger_allowed", True),
        ("phases", ["selected_digit16"]),
        ("expected_condition_slots", 30.0),
        ("J_direction_used", True),
        ("old_prefill_reference_new_generations", 1),
    ],
)
def test_frozen_input_position_strength_and_metadata_cannot_drift(
    temp_root, monkeypatch, field, value
):
    files, _, _, _, _, _, anchors = proposal(temp_root, monkeypatch)
    asset = json.loads(next(v for p, v in files.items() if p.endswith(".json")))
    asset[field] = value
    with pytest.raises(ValueError):
        builder.validate_asset(asset, anchors, root=temp_root)


def repack(run):
    artifact = run / "artifacts"
    raw = {
        p.name: p.read_bytes()
        for p in artifact.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    cfg = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": cfg["run"]["name"],
        "job": science.JOB,
        "job_returncode": 0,
        "remote_run_dir": cfg["remote"]["output_root"] + "/" + cfg["run"]["name"],
        "files": [{"name": n, "size": len(b), "sha256": builder.digest(b)} for n, b in raw.items()],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifact / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as z:
        for n, b in raw.items():
            z.writestr(n, b)
    payload = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.digest(payload),
        "archive_bytes": len(payload),
        "baseline_rows": 3,
        "intervention_rows": 27,
        "json_files": {
            n: {"size": len(b), "sha256": builder.digest(b)}
            for n, b in raw.items()
            if n.endswith(".json")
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


@pytest.fixture(scope="module")
def full_run(temp_root):
    monkeypatch = pytest.MonkeyPatch()
    files, jobs, _, sae, proof, old, anchors = proposal(temp_root, monkeypatch)
    for p, raw in files.items():
        (temp_root / p).parent.mkdir(parents=True, exist_ok=True)
        (temp_root / p).write_bytes(raw)
    config_path = temp_root / jobs[0]["config"]
    config = tomllib.loads(config_path.read_text())
    asset = json.loads(files[config["provenance"]["cohort_path"]])
    monkeypatch.setattr(science, "ROOT", temp_root)
    monkeypatch.setattr(builder, "ROOT", temp_root)
    monkeypatch.setattr(
        science.base.native, "load_model", lambda *a: (CachedModel(), ContextProcessor(), proof)
    )
    monkeypatch.setattr(
        science.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    monkeypatch.setattr(builder, "verify_source_link", lambda *a, **k: True)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "CPU_fake_SAE")
    run = temp_root / "results/runs/CPU_temporal"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_bytes(config_path.read_bytes())
    out = science.run(config_path, run / "temporary")
    shutil.move(str(out), str(run / "artifacts"))
    shutil.rmtree(run / "temporary")
    (run / "artifacts/job.log").write_text(
        "DONE route temporal: 30/30 actual generations; 90 native forwards\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w") as z:
        for p in (*asset["source_code_sha256"], *files):
            z.writestr(p, (temp_root / p).read_bytes())
    repack(run)
    yield run
    monkeypatch.undo()


def test_actual_native_FULL30_has_threeforwardsteps_and_no_alias(full_run, temp_root):
    result = builder.audit_run(full_run, root=temp_root, checkpoint="CPU_fake")
    assert result["causal_protocol_gate"] and result["n_completed_generations"] == 30
    assert result["forward_calls"] == 90 and result["n_aliased_conditions"] == 0
    assert result["transfer_authority_granted"] is False
    assert result["source_prefill_reference_new_generations"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_step",
        "wrong_h0",
        "wrong_post",
        "wrong_logits",
        "RD_geometry",
        "role",
        "family",
        "phase",
        "alpha",
        "duplicate",
        "timing",
        "DONE",
        "restoration",
        "source_named",
        "truncated",
        "raw",
        "receipt_count",
    ],
)
def test_crypto_resealed_scientific_mutations_fail_closed(full_run, temp_root, tmp_path, mutation):
    run = temp_root / "results/runs" / tmp_path.name
    shutil.copytree(full_run, run)
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    key = rows[3]["condition_key"]
    if mutation in {"missing_step", "RD_geometry"}:
        traces = json.loads((artifacts / "trajectory_ledger.json").read_bytes())
        if mutation == "missing_step":
            traces[key].pop()
        else:
            traces[key][1]["control_geometry"]["actual_l2"] += 1
        (artifacts / "trajectory_ledger.json").write_bytes(builder.encoded(traces))
    elif mutation in {"wrong_h0", "wrong_post", "wrong_logits"}:
        states = torch.load(artifacts / "trajectory_states.pt", weights_only=True)
        field = {"wrong_h0": "h0", "wrong_post": "post", "wrong_logits": "raw_head_logits"}[
            mutation
        ]
        states[key][1][field][0] += 1
        torch.save(states, artifacts / "trajectory_states.pt")
    elif mutation in {"restoration", "source_named"}:
        runtime = json.loads((artifacts / "runtime.json").read_bytes())
        if mutation == "restoration":
            runtime["restoration"]["passed"] = False
        else:
            runtime["loaded_initial_weight_snapshot"]["head_weight_sha256"] = "0" * 64
        (artifacts / "runtime.json").write_bytes(builder.encoded(runtime))
    elif mutation == "DONE":
        (artifacts / "job.log").write_text("partial computation\n")
    else:
        if mutation == "role":
            rows[3]["evaluation_role"] = "original_role"
        if mutation == "family":
            rows[3]["family"] = "source_template"
        if mutation == "phase":
            rows[3]["temporal_phase"] = "prefill_and_decode"
        if mutation == "alpha":
            rows[3]["first_token_value_used_to_trigger"] = True
        if mutation == "duplicate":
            rows[3] = copy.deepcopy(rows[2])
        if mutation == "timing":
            rows[3]["elapsed_seconds"] = -1
        if mutation == "truncated":
            rows[3]["hit_max_tokens"] = True
        if mutation == "raw":
            rows[3]["raw_text"] = "correct answer"
        (artifacts / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    if mutation == "receipt_count":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["baseline_rows"] = 3.0
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    with pytest.raises(ValueError):
        builder.audit_run(run, root=temp_root, checkpoint="CPU_fake")
