"""CPU regressions: sign bank freeze, actual native hooks and FULL alias boundaries."""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_j_guided_bank_causal as science
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_j_guided_bank_causal_20261007 as builder

ROOT = builder.ROOT


def real_selection():
    run = ROOT / builder.DEFAULT_JACOBIAN_RUN
    original = json.loads(
        (
            ROOT / "experiments/assets/"
            "research_20261007_targeted_sae_local_jacobian_d3dff1447eb9.json"
        ).read_bytes()
    )
    diagnostic = json.loads((run / "artifacts/diagnostics.json").read_bytes())[0]
    trap = next(c["case_id"] for c in original["cases"] if c["condition"] == "trap")
    clean = next(c["case_id"] for c in original["cases"] if c["condition"] == "clean")
    return (
        diagnostic,
        original["banks"],
        original["source_fit_encodings"][trap],
        (original["source_fit_encodings"][clean]),
    )


def test_actual_saved_derivatives_partition15_9_not_rerank_original24():
    inputs = real_selection()
    untouched = copy.deepcopy(inputs)
    selected = builder.sign_selection(*inputs)
    assert [len(b["feature_ids"]) for b in selected["banks"]] == [15, 9]
    assert selected["only_DISC_trap_derivatives_used"] is True
    assert selected["CF_or_heldout_used_for_selection"] is False
    assert selected["new_generated_intervention_outcomes_read"] is False
    assert inputs == untouched
    assert all(b["feature_ids"] == sorted(b["feature_ids"]) for b in selected["banks"])


@pytest.mark.parametrize(
    "mutation",
    [
        "zero",
        "coefficient",
        "other_endpoint",
        "whole_answer",
        "collision",
        "missing",
        "duplicate",
        "no_contrast",
    ],
)
def test_bad_or_unavailable_source_cannot_select_a_bank(mutation):
    diagnostic, banks, trap, clean = copy.deepcopy(real_selection())
    if mutation == "zero":
        diagnostic["attribution"]["features"][0]["decoder_direction_derivative"] = 0
    elif mutation == "coefficient":
        diagnostic["attribution"]["features"][0]["own_signed_topk_coefficient"] += 1
    elif mutation == "other_endpoint":
        diagnostic["endpoint"]["endpoints"]["observed_wrong"]["answer"] = "3"
    elif mutation == "whole_answer":
        diagnostic["endpoint"]["whole_answer_probability"] = True
    elif mutation == "collision":
        diagnostic["endpoint"]["endpoints"]["correct"]["first_token_id"] = 16
    elif mutation == "missing":
        diagnostic["attribution"]["features"].pop()
    elif mutation == "duplicate":
        diagnostic["attribution"]["features"][1] = diagnostic["attribution"]["features"][0]
    elif mutation == "no_contrast":
        clean = copy.deepcopy(trap)
    with pytest.raises(ValueError):
        builder.sign_selection(diagnostic, banks, trap, clean)


def test_actual_tiny_native_hook_identity_and_role_cleanup():
    model, processor = Model(), Processor()
    hooks = science.base.hook_inventory(model)
    source_case = {
        "case_id": "toy",
        "pair_id": science.PAIR_ID,
        "primary_type": "premise",
        "condition": "trap",
        "split": "discovery",
        "semantic_group": "fixture_only",
        "prompt": "Toy only\nAnswer:",
        "correct_answer": "1",
        "lure_answer": "0",
        "evaluation_role": "source_role_preserved",
    }
    baseline, captured = science.generate_native(
        model, processor, source_case, layer=55, arm="baseline"
    )
    identity, replay = science.generate_native(
        model, processor, source_case, layer=55, arm="identity", replacement=captured["h0"]
    )
    assert baseline["evaluation_role"] == identity["evaluation_role"] == science.ROLE
    assert source_case["evaluation_role"] == "source_role_preserved"
    assert baseline["raw_text"] == identity["raw_text"]
    assert torch.equal(captured["head_input"], replay["head_input"])
    assert model.actual_generation_calls == 2
    assert science.base.hook_inventory(model) == hooks


@pytest.mark.parametrize("layer", [47, 63, True, 55.0, "55"])
def test_j_bank_never_silently_reused_in_other_layer(layer):
    with pytest.raises(ValueError):
        science.generate_native(Model(), Processor(), {}, layer=layer, arm="baseline")


def test_four_inputs_eight_slots_not32_independent_questions():
    selected = builder.sign_selection(*real_selection())
    cases = [{"case_id": str(i), "condition": "trap"} for i in range(4)]
    attempts = science.planned_attempts(cases, selected["banks"])
    assert len(attempts) == 32
    assert len({a["case_id"] for a in attempts}) == 4


def repack(run):
    """Real ZIP/CRC/SHA receipt, native source fake only in this local fixture."""
    artifacts = run / "artifacts"
    raw = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": config["run"]["name"],
        "job": science.JOB,
        "job_returncode": 0,
        "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
        "files": [
            {"name": n, "size": len(v), "sha256": builder.planner.digest(v)} for n, v in raw.items()
        ],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, payload in raw.items():
            archive.writestr(name, payload)
    zipped = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.planner.digest(zipped),
        "archive_bytes": len(zipped),
        "baseline_rows": len(json.loads(raw["baselines.json"])),
        "intervention_rows": len(json.loads(raw["responses.json"])),
        "json_files": {
            n: {"size": len(v), "sha256": builder.planner.digest(v)}
            for n, v in raw.items()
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


class ContextModel(Model):
    def generate(self, **kwargs):
        assert kwargs["use_cache"] is True and kwargs["do_sample"] is False
        assert kwargs["num_beams"] == 1 and kwargs["max_new_tokens"] == 64
        self.actual_generation_calls += 1
        ids = kwargs["input_ids"]
        initial = 2.0 if ids[0, 0] == 14 else 1.0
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


@pytest.fixture(scope="module")
def actual_full(tmp_path_factory):
    """Actual native CPU generation; official/J source loads mocked and never claimed real."""
    root = tmp_path_factory.mktemp("jguidedfull")
    for path in (*builder.SOURCE_CLOSURE, builder.source.MODEL_MANIFEST_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    original = json.loads(
        (
            ROOT / "experiments/assets/"
            "research_20261007_targeted_type_bank_causal_db43fa26b898_c01.json"
        ).read_bytes()
    )
    asset = copy.deepcopy(original)
    for case in asset["cases"]:
        case["question"] = "FIXTURE_TRAP" if case["condition"] == "trap" else "FIXTURE_OTHER"
        case["prompt"] = case["question"] + science.base.native.SUFFIX
    model, processor = ContextModel(), ContextProcessor()
    encoder = torch.zeros((64, 5120))
    decoder = torch.zeros((5120, 64))
    for i in range(24):
        encoder[i, i] = 1.0
        decoder[i, i] = 1.0 if i < 15 else 1e-9
    sae = QwenScopeSAE("toy_only", 55, encoder, decoder, torch.zeros(64), torch.zeros(5120), 50)
    source_rows, h0s, heads, encodings = {}, {}, {}, {}
    for case in asset["cases"]:
        row, captured = science.generate_native(model, processor, case, layer=55, arm="baseline")
        row["evaluation_role"] = case["evaluation_role"]
        cid = case["case_id"]
        source_rows[cid] = json.loads(json.dumps(row))
        h0s[cid], heads[cid] = captured["h0"], captured["head_input"]
        encodings[cid] = science.base.canonical_encode(captured["h0"], sae)
    old_banks = [
        {
            "bank_id": "L55_fixture" + str(width),
            "requested_widths": [width],
            "feature_ids": list(range(width)),
        }
        for width in (8, 24)
    ]
    diagnostic = copy.deepcopy(real_selection()[0])
    trap, clean = (
        next(c["case_id"] for c in asset["cases"] if c["condition"] == v) for v in ("trap", "clean")
    )
    trap_sparse = science.base.sparse_mapping(encodings[trap])
    diagnostic["attribution"]["features"] = [
        {
            "feature_id": i,
            "decoder_direction_derivative": 1.0 if i < 15 else -1e-9,
            "own_signed_topk_coefficient": trap_sparse[i],
        }
        for i in range(24)
    ]
    selected = builder.sign_selection(diagnostic, old_banks, encodings[trap], encodings[clean])
    snapshot = science.PrecisionController(model).snapshot()
    asset.update(
        run_name=science.PREFIX + "CPU_fixture",
        evaluation_role=science.ROLE,
        layer_zero_based=55,
        banks=selected["banks"],
        selection_role=builder.SELECTION_ROLE,
        selection_receipt=selected,
        original_activation_banks=old_banks,
        original_activation_banks_unchanged=True,
        J_source_diagnostic=diagnostic,
        J_source={"run_directory": "fixture_only"},
        J_source_baselines={cid: source_rows[cid] for cid in (trap, clean)},
        encoder_protocol={"algorithm": builder.scanner.ALGORITHM, "fixture_only": True},
        source_named_weight_snapshot=snapshot,
        source_OFF_rows=source_rows,
        source_fit_encodings={cid: encodings[cid] for cid in (trap, clean)},
        source_h0_sha256={cid: builder.tensor_digest(h0) for cid, h0 in h0s.items()},
        decoder_sha256=builder.tensor_digest(decoder[:, :24].contiguous()),
        source_code_sha256={p: builder.scanner.file_sha(root / p) for p in builder.SOURCE_CLOSURE},
        heldout_reranking_allowed=False,
    )
    anchors = {
        "layer_zero_based": 55,
        "h0_by_case": h0s,
        "head_input_by_case": heads,
        "feature_ids": torch.arange(24),
        "decoder_vectors": decoder[:, :24].contiguous(),
        "decoder_bias": sae.b_dec,
        "RD_directions": science.base.frozen_random_directions(),
    }
    asset_path, anchor_path = "experiments/assets/fixture.json", "experiments/assets/fixture.pt"
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    raw_anchors = buffer.getvalue()
    (root / asset_path).write_bytes(raw)
    (root / anchor_path).write_bytes(raw_anchors)
    config = builder.config_for(asset, asset_path, raw, anchor_path, raw_anchors)
    config_path = root / "fixture.toml"
    config_path.write_text(builder.render_toml(config))
    pin = asset["model_manifest"]
    proof = {
        "model_id": builder.scanner.MODEL,
        "requested_revision": pin["revision"],
        "config_sha256": pin["config_sha256"],
        "verified_snapshot_shards": pin["shards"],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    patch = pytest.MonkeyPatch()
    import huggingface_hub

    patch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "cpu_toy_only")
    patch.setattr(science, "ROOT", root)
    patch.setattr(science.base.native, "load_model", lambda *a: (model, processor, proof))
    patch.setattr(
        science.base, "load_local_pinned_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    patch.setattr(
        builder.scanner, "load_local_pinned_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    patch.setattr(
        builder,
        "source_cases",
        lambda *a, **k: ({c["case_id"]: c for c in asset["cases"]}, source_rows, h0s, heads),
    )
    patch.setattr(builder, "verify_J_source", lambda *a, **k: True)
    output = science.run(config_path, root / "output")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(output), run / "artifacts")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], asset_path, anchor_path):
            archive.write(root / path, path)
    (run / "artifacts/job.log").write_text("DONE own-layer native causal L55: CPU fixture\n")
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_full_native_alias_and_unavailable_denominators(actual_full):
    root, run, model = actual_full
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root, checkpoint="cpu_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["n_unique_inputs"] == 4 and proof["n_planned_conditions"] == 32
    assert proof["n_aliased_conditions"] == 4
    assert proof["n_unavailable_conditions"] == 4
    assert proof["n_generated_conditions"] == 24
    assert model.actual_generation_calls == 28  # 4 upstream + 24 new actual calls.
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "mutation",
    [
        "alias_calls",
        "alias_source",
        "alias_raw",
        "row_role",
        "post",
        "DONE",
        "scope",
        "source_byte",
    ],
)
def test_full_audit_rejects_alias_and_scientific_proof_tamper(actual_full, tmp_path, mutation):
    source_root, source_run, _ = actual_full
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.source.MODEL_MANIFEST_PATH,
        "experiments/assets/fixture.json",
        "experiments/assets/fixture.pt",
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, target)
    run = tmp_path / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    ledger = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    alias = next(r for r in ledger if r["generation_calls"] == 0)
    if mutation == "alias_calls":
        alias["generation_calls"] = 1
    elif mutation == "alias_source":
        alias["alias_of_condition_key"] = "different_case:baseline"
    elif mutation == "alias_raw":
        alias["raw_text"] = "changed"
    elif mutation == "row_role":
        ledger[0]["evaluation_role"] = "source_role"
    elif mutation == "post":
        path = run / "artifacts/applied_states.pt"
        states = torch.load(path, map_location="cpu", weights_only=True)
        states[alias["condition_key"]][0] += 1
        torch.save(states, path)
    (run / "artifacts/response_ledger.json").write_bytes(builder.encoded(ledger))
    (run / "artifacts/baselines.json").write_bytes(
        builder.encoded([r for r in ledger if r["arm"] == "baseline"])
    )
    (run / "artifacts/responses.json").write_bytes(
        builder.encoded([r for r in ledger if r["arm"] != "baseline"])
    )
    repack(run)
    if mutation == "DONE":
        path = run / "exec_status.json"
        execution = json.loads(path.read_bytes())
        execution["done_marker_seen"] = False
        path.write_bytes(builder.encoded(execution))
    elif mutation == "scope":
        path = run / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["scope"] = "critical"
        path.write_bytes(builder.encoded(receipt))
    elif mutation == "source_byte":
        with pytest.warns(UserWarning, match="Duplicate name"):
            with zipfile.ZipFile(run / "source.zip", "a") as archive:
                archive.writestr(builder.JOB_PATH, b"changed fixture")
    with pytest.raises(ValueError):
        builder.audit_run(run, root=tmp_path, checkpoint="cpu_toy_only")
