"""No history/network/GPU: actual CPU native hooks and source-complete FULL fixtures."""

import copy
import io
import json
import shutil
from types import FunctionType, SimpleNamespace

import pytest
import torch
from test_prepare_targeted_fixed_bank_transfer_20261007 import repack
from test_targeted_type_bank_layer_causal import Model, Processor

from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_warranty_fixed_bank_causal_20261007 as builder


@pytest.fixture(scope="module", autouse=True)
def small_CPU_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_original_L63_modules_unchanged_and_private_import_boundary():
    original = builder.science.frozen.run
    assert original.__globals__ is not builder.science.run.__globals__
    assert (
        "prepare_targeted_warranty_fixed_bank_causal_20261007"
        in builder.science.run.__code__.co_names
    )
    assert "prepare_targeted_fixed_bank_transfer_l63_v2_20261007" in original.__code__.co_names
    assert builder.science.checked_layer(63) == 63
    assert builder.frozen.science.ROLE != builder.science.ROLE


def test_source_not_collected_gives_no_proposals_no_SAE_or_models(monkeypatch):
    monkeypatch.setitem(
        builder._BOUND, "generic_authorities", lambda *a, **k: pytest.fail("bank load")
    )
    files, jobs, status = builder.build_inputs()
    assert files == {} and jobs == []
    assert status["logical_conditions_if_ready"] == 72
    assert status["GPU_calls"] == status["queue_writes"] == 0


@pytest.mark.parametrize("bad", [55, 47, 63.0, True, None])
def test_own63_before_generation(bad):
    with pytest.raises(ValueError):
        builder.science.generate_native(Model(), Processor(), {}, layer=bad, arm="baseline")


def test_all12_same_family_and_suffix_once_no_original_gold_or_question_changes():
    raw = builder.creator.build_asset()
    cases = builder.common.probe.cases_from_asset(raw)
    assert len(cases) == 12 and len(builder.science.planned_attempts(cases)) == 72
    assert all(c["prompt"] == c["question"] + builder.common.probe.SUFFIX for c in cases)
    assert len({c["semantic_group"] for c in cases}) == 1
    cf = next(
        c
        for c in cases
        if c["condition"] == "counterfactual"
        and c["facts"]["buyer_dropped_faulty_items"] == 7
        and c["facts"]["warranty_policy"] == "exclude_dropped"
    )
    assert cf["same_correct_answer_as_paired_trap"] is True and cf["correct_answer"] == "7"


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    root = tmp_path_factory.mktemp("warrantyhistoryless")
    for path in (*builder.SOURCE_CLOSURE, builder.frozen.base_builder.MODEL_MANIFEST_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    cases = [
        {**c, "transfer_scope": builder.science.SCOPE}
        for c in builder.common.probe.cases_from_asset(builder.creator.build_asset())
    ]
    model, processor = Model(), Processor()
    rows, h0s, heads = {}, {}, {}
    for case in cases:
        row, captured = builder.science.generate_native(
            model, processor, case, layer=63, arm="baseline"
        )
        row["evaluation_role"] = case["evaluation_role"]
        cid = case["case_id"]
        rows[cid], h0s[cid], heads[cid] = (
            json.loads(json.dumps(row)),
            captured["h0"],
            captured["head_input"],
        )
    encoder, decoder = torch.zeros(64, 5120), torch.zeros(5120, 64)
    decoder[0, 0] = 0.125
    bias = torch.zeros(64)
    bias[:8] = 1
    sae = QwenScopeSAE(
        "CPU_fixture_not_real_source", 63, encoder, decoder, bias, torch.zeros(5120), 50
    )
    own = builder.frozen.own
    manifest = own.load_manifest(builder.ROOT)
    official = next(c for c in manifest["layers"] if c["layer"] == 63)
    pin = {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "filename": official["filename"],
        "file_sha256": official["lfs_sha256"],
        "layer_zero_based": 63,
    }
    model_manifest = json.loads(
        (builder.ROOT / builder.frozen.base_builder.MODEL_MANIFEST_PATH).read_bytes()
    )["models"][builder.frozen.core.MODEL]
    proof = {
        "model_id": builder.frozen.core.MODEL,
        "requested_revision": model_manifest["revision"],
        "config_sha256": model_manifest["config_sha256"],
        "verified_snapshot_shards": model_manifest["shards"],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    bank = {
        "bank_id": "L63_CPU_fixedK8",
        "feature_ids": list(range(8)),
        "requested_widths": [8],
        "layer_zero_based": 63,
        "eligible_pair_ids": ["warranty_exclusion_precedence__p01"],
        "primary_type": "premise",
        "gate": "B_OTHER",
        "scope": "family_exploratory_candidate",
        "feature_IDs_copied_from_other_layer": False,
    }
    vectors = decoder[:, :8].contiguous()
    authority = {
        "kind": "FULL_all_generic_DISC_bank_chunks",
        "receipt": {"arm": "K8"},
        "source_run_directories": [builder.BANK_RUN],
        "source_run_proofs": [{"run_name": "CPU_fixture_not_scientific_source"}],
        "selected_alpha": 1.25,
        "fixed_bank": bank,
        "layer_zero_based": 63,
        "bank_primary_type": "premise",
        "fit_pair_ids": ["warranty_exclusion_precedence__p01"],
        "fit_semantic_groups": ["explicit_eligibility_exclusion"],
        "source_named_weight_snapshot": builder.frozen.science.PrecisionController(
            model
        ).snapshot(),
        "source_model_regime": {
            "key": "snapshot_bytes:CPU_fixture",
            "cross_regime_pooling_allowed": False,
            "model_proof": proof,
        },
        "sae_checkpoint_receipt": pin,
        "encoder_protocol": own.encoder_protocol(63, root=root),
        "decoder_sha256": builder.frozen.tensor_digest(vectors),
        "heldout_CF_math_used_for_selection": False,
    }
    record = {
        "kind": builder.KIND,
        "run_directory": "CPU_fixture_recipient",
        "proof": {"CPU_fixture_only": True},
    }
    assets = []
    for index in (0, 1):
        chunk = cases[index * 8 : (index + 1) * 8]
        cids = [c["case_id"] for c in chunk]
        asset = {
            "schema_version": 1,
            "run_name": builder.science.PREFIX + "CPU_fixture_" + str(index),
            "evaluation_role": builder.science.ROLE,
            "metadata_family_protocol": builder.science.FAMILY_PROTOCOL,
            "stage": "fixed_sealed_bank_transfer",
            "layer_zero_based": 63,
            "bank_authority": authority,
            "alpha": 1.25,
            "fixed_bank": bank,
            "bank_primary_type": "premise",
            "encoder_protocol": authority["encoder_protocol"],
            "encoder_algorithm": authority["encoder_protocol"]["algorithm"],
            "source_named_weight_snapshot": authority["source_named_weight_snapshot"],
            "source_model_regime": authority["source_model_regime"],
            "sae_checkpoint_receipt": pin,
            "decoder_sha256": authority["decoder_sha256"],
            "model_manifest": model_manifest,
            "recipient_source": record,
            "recipient_model_proofs": [proof],
            "cases": chunk,
            "source_OFF_rows": {cid: rows[cid] for cid in cids},
            "source_h0_sha256": {cid: builder.frozen.tensor_digest(h0s[cid]) for cid in cids},
            "source_code_sha256": {
                p: builder.frozen.core.file_sha(root / p) for p in builder.SOURCE_CLOSURE
            },
            "feature_selection_allowed": False,
            "heldout_reranking_allowed": False,
            "independent_final_test": False,
            "all12_original_case_ids": [c["case_id"] for c in cases],
            "all12_case_order_chunked_without_outcome_selection": True,
            "case_chunk_index": index,
        }
        anchors = {
            "layer_zero_based": 63,
            "feature_ids": torch.arange(8),
            "decoder_vectors": vectors,
            "decoder_bias": sae.b_dec,
            "RD_directions": builder.science.base.frozen_random_directions(),
            "h0_by_case": {cid: h0s[cid] for cid in cids},
            "head_input_by_case": {cid: heads[cid] for cid in cids},
        }
        builder.validate_asset_anchors(asset, anchors, root=root)
        assets.append((asset, anchors))
    return root, assets, sae, model, processor, proof, record, cases, rows, h0s, heads


@pytest.mark.parametrize(
    "kind", ["alpha", "width", "layer", "order", "question", "scope", "authority", "selection"]
)
def test_no_new_feature_strength_case_selection_or_foreign_source(packet, kind):
    root, assets, *_ = packet
    asset, anchors = copy.deepcopy(assets[0])
    if kind == "alpha":
        asset["alpha"] = asset["bank_authority"]["selected_alpha"] = 2.0
    elif kind == "width":
        asset["bank_authority"]["receipt"]["arm"] = "K24"
    elif kind == "layer":
        asset["layer_zero_based"] = 55
    elif kind == "order":
        asset["cases"] = list(reversed(asset["cases"]))
    elif kind == "question":
        asset["cases"][0]["prompt"] += " Answer7"
    elif kind == "scope":
        asset["cases"][0]["transfer_scope"] = "normal_math"
    elif kind == "authority":
        asset["bank_authority"]["fit_pair_ids"] = ["wrong_new_fit"]
    else:
        asset["all12_case_order_chunked_without_outcome_selection"] = False
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=root)


def test_historyless_STATIC_load_and_actual_CPU_whole72_then_FULL_audit(
    packet, monkeypatch, capsys
):
    root, assets, sae, model, processor, proof, record, cases, rows, h0s, heads = packet
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "CPU_fixture")
    native = SimpleNamespace(**vars(builder.science.base.native))
    native.load_model = lambda *a, **k: (model, processor, proof)
    base = SimpleNamespace(**vars(builder.science.base))
    base.native = native
    own = SimpleNamespace(**vars(builder.frozen.own))
    own.load_local_layer_sae = lambda *a, **k: (sae, assets[0][0]["sae_checkpoint_receipt"])
    monkeypatch.setitem(builder.science._BOUND, "ROOT", root)
    monkeypatch.setitem(builder.science._BOUND, "base", base)
    monkeypatch.setitem(builder.science._BOUND, "own", own)
    monkeypatch.setitem(builder._BOUND, "own", own)
    monkeypatch.setitem(
        builder._BOUND,
        "replay_authority",
        lambda authority, **k: (
            authority,
            {key: assets[0][1][key] for key in ("feature_ids", "decoder_vectors", "decoder_bias")},
        ),
    )
    monkeypatch.setitem(
        builder._BOUND,
        "recheck_recipient_source",
        lambda asset, **k: (record, {c["case_id"]: c for c in cases}, rows, h0s, heads),
    )
    assert not (root / "results/runs").exists()
    proofs = []
    for asset, anchors in assets:
        ap, pp = (
            "experiments/assets/" + asset["run_name"] + ".json",
            "experiments/assets/" + asset["run_name"] + ".pt",
        )
        raw, stream = builder.encoded(asset), io.BytesIO()
        torch.save(anchors, stream)
        pt = stream.getvalue()
        (root / ap).write_bytes(raw)
        (root / pp).write_bytes(pt)
        config = builder.config_for(asset, ap, raw, pp, pt)
        cp = "experiments/configs/" + asset["run_name"] + ".toml"
        (root / cp).parent.mkdir(parents=True, exist_ok=True)
        (root / cp).write_text(builder.frozen.render_toml(config))
        returned, _ = builder.load_inputs(config, root=root)
        assert returned == asset
        remote = builder.science.run(root / cp, root / "remote")
        # The previous chunk's newly audited output may now exist; none of the
        # native historical source directories are transported to this root.
        assert not (root / builder.BANK_RUN).exists()
        assert not (root / record["run_directory"]).exists()
        run = root / "results/runs" / asset["run_name"]
        run.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(remote, run / "artifacts")
        shutil.copyfile(root / cp, run / "config.toml")
        log = capsys.readouterr().out
        (run / "artifacts/job.log").write_text(log)
        import zipfile

        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for path in (*builder.SOURCE_CLOSURE, ap, pp, cp):
                archive.write(root / path, path)
        fixture_builder = SimpleNamespace(
            science=builder.science, planner=builder.frozen.planner, encoded=builder.encoded
        )
        fixture_repack = FunctionType(
            repack.__code__, {**repack.__globals__, "builder": fixture_builder}
        )
        fixture_repack(run)
        proofs.append(builder.audit_run(run, root=root, checkpoint="CPU_fixture"))
    assert sum(p["counts"]["planned_conditions"] for p in proofs) == 72
    assert sum(p["counts"]["cases"] for p in proofs) == 12
    assert all(p["causal_protocol_gate"] for p in proofs)
    assert all(p["layer"] == 63 for p in proofs)
    assert all(p["fit_pair_ids"] == ["warranty_exclusion_precedence__p01"] for p in proofs)
    assert all(p["transfer_scope"] == builder.science.SCOPE for p in proofs)
