"""Tiny CPU states/model only; the 9B model/SAE is never downloaded or executed."""

from __future__ import annotations

import copy
import io
import json
import types

import pytest
import torch

from experiments.jobs import sae_cached_type_preflight as job
from scripts import append_greedy_cached_type_preflight_20261006 as builder


def sample_inputs(layer=15):
    cases, baselines, states = [], [], {}
    proof = {
        key: value
        for key, value in {
            "revision": job.behavior.REVISION,
            "config_sha256": job.behavior.CONFIG_SHA,
            "source_package_proof": {"verified": True},
            "weight_manifest": {},
            "head_dtype": "torch.bfloat16",
            "head_shape": [248320, 4096],
            "attn_implementation_actual": "sdpa",
        }.items()
    }
    for index in range(68):
        cid = f"case_{index}"
        case = {
            "case_id": cid,
            "primary_type": ("relation", "role", "premise", "familiar")[index % 4],
            "condition": "clean" if index % 2 else "trap",
            "prompt": "How many?\nAnswer:",
            "question": "How many?",
            "correct_answer": "1",
            "lure_answer": "2",
            "semantic_group": "toy_family",
            "split": "discovery",
            "pair_id": str(index // 2),
        }
        h0 = torch.zeros(4096, dtype=torch.bfloat16)
        states[cid] = {own: h0.clone() for own in job.LAYERS}
        row = {
            **case,
            "raw_text": "1",
            "decoded_generated_text": "1",
            "answer_label": "correct",
            "valid_complete_answer": True,
            "hit_max_tokens": False,
            "enable_thinking": False,
            "effective_generation_policy": job.behavior.policy(False),
            "prompt_token_ids": [3, 4],
            "generated_token_ids": [1, 99],
            "prefill_state_sha256": {
                str(own): job.original.tensor_sha256(h0) for own in job.LAYERS
            },
        }
        cases.append(case)
        baselines.append(row)
    asset = {
        "evaluation_role": job.ROLE,
        "source_job_id": job.SOURCE_JOB,
        "source_system_prompt": job.behavior.MAIN_SYSTEM,
        "layers": list(job.LAYERS),
        "cases": cases,
        "cached_baselines": baselines,
        "source_model_proof": proof,
        **{
            k: False
            for k in (
                "feature_selection_allowed",
                "automatic_reuse_allowed",
                "causal_interpretation_allowed",
                "independent_validation",
            )
        },
    }
    config = {
        "run": {"name": job.name_for_layer(layer), "job": job.JOB},
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "max_new_tokens": 64,
            "system_prompt": job.behavior.MAIN_SYSTEM,
            "enable_thinking": False,
            "use_cache": True,
        },
        "sae": {
            "repo_id": job.original.SAE_REPO,
            "revision": job.original.SAE_REVISION,
            "training_model_id": job.original.TRAINING_MODEL,
            "layer": layer,
            "d_model": 4096,
            "d_sae": 65536,
            "top_k": 50,
            "dtype": "float32",
            "device": "cpu",
        },
        "probe": {"evaluation_role": job.ROLE, "token_site": "last"},
        "diagnostic": {
            k: False
            for k in (
                "feature_selection_allowed",
                "automatic_reuse_allowed",
                "causal_interpretation_allowed",
                "independent_validation",
            )
        },
    }
    return config, asset, states


@pytest.mark.parametrize("layer", [15, 23, 27, 31])
def test_exact_fixed_inventory_and_all_four_prespecified_layers(monkeypatch, layer):
    config, asset, states = sample_inputs(layer)
    monkeypatch.setattr(job, "validate_model_proof", lambda _: True)
    assert job.validate_inputs(config, asset, states) == layer


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c, a, s: c["generation"].update(do_sample=True),
        lambda c, a, s: c["generation"].update(num_beams=True),
        lambda c, a, s: c["generation"].update(seeds=[42, 42]),
        lambda c, a, s: c["sae"].update(feature_ids=[1]),
        lambda c, a, s: c["diagnostic"].update(feature_selection_allowed=0),
        lambda c, a, s: a["cases"].pop(),
        lambda c, a, s: a["cached_baselines"].pop(),
        lambda c, a, s: s["case_0"].pop(23),
        lambda c, a, s: s["case_0"].update({15: torch.zeros(4096, dtype=torch.float32)}),
        lambda c, a, s: a["cached_baselines"][0]["prefill_state_sha256"].update({"15": "0" * 64}),
    ],
)
def test_wrong_protocol_partial_case_or_false_source_not_permitted(monkeypatch, mutation):
    config, asset, states = sample_inputs()
    monkeypatch.setattr(job, "validate_model_proof", lambda _: True)
    mutation(config, asset, states)
    with pytest.raises(ValueError):
        job.validate_inputs(config, asset, states)


def test_post_observer_sees_returned_edit_after_pre_hook_and_removes_both():
    block = torch.nn.Identity()
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[block] * 32))
    )
    before = torch.zeros((1, 2, 4096), dtype=torch.bfloat16)
    replacement = torch.ones(4096, dtype=torch.bfloat16)
    with job.prefill_state_hook(
        model,
        [15],
        prompt_length=2,
        replacements={15: replacement},
        block_path_template=job.original.BLOCK_PATH,
    ) as pre:
        with job.observe_applied(model, 15, prompt_length=2) as post:
            block(before)
            block(torch.zeros((1, 1, 4096), dtype=torch.bfloat16))
    assert torch.equal(pre.vectors[15], before[0, -1])
    assert torch.equal(post["state"], replacement)
    assert pre.calls[15] == post["calls"] == 1
    assert not block._forward_hooks


def test_summary_false_fidelity_keeps_all_136_denominator_and_no_scientific_signal():
    _, asset, _ = sample_inputs()
    rows = [{**baseline, "arm": arm} for arm in job.ARMS for baseline in asset["cached_baselines"]]
    checks = [
        {
            "case_id": row["case_id"],
            "arm": row["arm"],
            **{
                k: True
                for k in (
                    "raw_output_exact",
                    "generated_token_ids_exact",
                    "prompt_token_ids_exact",
                    "source_prefill_state_exact",
                    "actual_injected_state_exact",
                )
            },
        }
        for row in rows
    ]
    metrics = [
        {
            "case_id": case["case_id"],
            **{
                k: None
                for k in (
                    "relative_l2_error",
                    "cosine_similarity",
                    "r_squared",
                    "explained_variance",
                    "positive_retained_count",
                    "negative_retained_count",
                )
            },
        }
        for case in asset["cases"]
    ]
    clean = job.summarize(asset, rows, metrics, checks, layer=15, complete=True)
    assert clean["source_fidelity_gate"] is True
    checks[0]["source_prefill_state_exact"] = False
    checks[1]["generated_token_ids_exact"] = False
    changed = job.summarize(asset, rows, metrics, checks, layer=15, complete=True)
    assert changed["n_responses"] == 136
    assert changed["n_generated_baselines"] == 0
    assert changed["source_fidelity_gate"] is False
    assert changed["scientific_sae_trust_established"] is False
    assert changed["automatic_reuse_allowed"] is False
    assert changed["shared_unique_case_layer_arm_conditions"] == 612


def test_tiny_run_generates_136_not_204_and_keeps_signed_negative_coefficients(
    tmp_path, monkeypatch
):
    config, asset, states = sample_inputs()
    stream = io.BytesIO()
    torch.save(states, stream)
    anchors = stream.getvalue()
    asset["anchor_sha256"] = job.digest(anchors)
    raw = builder.encoded(asset)
    for relative, content in {
        builder.JOB_PATH: open(job.__file__, "rb").read(),
        builder.HELPER_PATH: open(job.original.__file__, "rb").read(),
        builder.ASSET_PATH: raw,
        builder.ANCHOR_PATH: anchors,
    }.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    config = builder.config_recipe(tmp_path, raw, anchors, 15)
    cfg = tmp_path / "config.toml"
    cfg.write_bytes(builder.toml_bytes(config))
    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job, "validate_model_proof", lambda _: True)
    monkeypatch.setattr(job.behavior, "require_model_proof", lambda *_: None)
    block = torch.nn.Identity()
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[block] * 32))
    )
    monkeypatch.setattr(
        job,
        "load_verified_model",
        lambda *_a, **_k: (model, object(), copy.deepcopy(asset["source_model_proof"])),
    )
    monkeypatch.setattr(
        job, "prepare_qwen_inputs", lambda *_a, **_k: {"input_ids": torch.tensor([[3, 4]])}
    )
    from mindscopex_analysis.qwen_scope import QwenScopeSAE

    sae = QwenScopeSAE(
        repo_id="fake",
        layer=15,
        top_k=50,
        W_enc=torch.zeros((50, 4096)),
        W_dec=torch.zeros((4096, 50)),
        b_enc=torch.full((50,), -1.0),
        b_dec=torch.zeros(4096),
    )
    fake_sae_proof = {
        "repo_id": "fake",
        "revision": "fake",
        "file_sha256": "a" * 64,
        "tensor_sha256": {"W_dec": job.original.tensor_sha256(sae.W_dec)},
        "layer": 15,
    }
    monkeypatch.setattr(job.original, "load_pinned_sae", lambda _: (sae, fake_sae_proof))
    calls = []
    baseline_lookup = {row["case_id"]: row for row in asset["cached_baselines"]}

    def generate(_model, _processor, case):
        calls.append(case["case_id"])
        block(torch.zeros((1, 2, 4096), dtype=torch.bfloat16))
        return copy.deepcopy(baseline_lookup[case["case_id"]])

    monkeypatch.setattr(job.behavior, "generate_record", generate)
    destination = job.run(cfg, tmp_path / "output")
    assert len(calls) == 136
    assert json.loads((destination / "baselines.json").read_bytes()) == asset["cached_baselines"]
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["preflight_passed_technical"] is True
    assert summary["n_generated_baselines"] == 0
    metric = json.loads((destination / "reconstruction_metrics.json").read_bytes())[0]
    assert metric["negative_retained_count"] == 50 and metric["relu_applied"] is False
    sparse = json.loads((destination / "retained_topk_activations.json").read_bytes())
    assert sparse["case_0"]["minimum_retained_value"] == -1.0
    assert len(sparse["case_0"]["retained_equal_value_tie_groups"][0]["feature_ids"]) == 50
    bank = torch.load(destination / "decoder_bank.pt", weights_only=True)
    assert bank["feature_ids"].tolist() == list(range(50))
    assert bank["decoder_vectors"].shape == (4096, 50)
    assert bank["decoder_norms"].shape == (50,)
    assert (
        json.loads((destination / "decoder_export.json").read_bytes())[
            "encoder_recomputed_for_export"
        ]
        is False
    )
    assert json.loads((destination / "progress.json").read_bytes())["completed"] == 136
    assert not block._forward_hooks
    with pytest.raises(ValueError, match="overwrite"):
        job.run(cfg, tmp_path / "output")


def test_union_dictionary_export_preserves_columns_signed_ties_and_avoids_encode():
    decoder = torch.tensor([[1.0, 2.0, -3.0, 4.0], [5.0, -6.0, 7.0, 8.0]])
    sae = types.SimpleNamespace(W_dec=decoder, d_model=2, d_sae=4, top_k=3)
    sparse = {"a": {"indices": [3, 1, 2]}, "b": {"indices": [1, 2, 3]}}
    bank = job.export_dictionary(sae, sparse)
    assert bank["feature_ids"].tolist() == [1, 2, 3]
    assert torch.equal(bank["decoder_vectors"], decoder[:, [1, 2, 3]])
    assert torch.equal(bank["decoder_norms"], decoder.norm(dim=0))
    decoder[0, 1] = 100.0
    assert bank["decoder_vectors"][0, 0] == 2.0
    ties = job.retained_ties([3, 1, 2], [0.0, -1.0, -1.0])
    assert ties["zero_retained_count"] == 1
    assert ties["minimum_retained_feature_ids"] == [1, 2]
    assert ties["retained_equal_value_tie_groups"] == [{"value": -1.0, "feature_ids": [1, 2]}]
    assert ties["outside_topk_ties_examined"] is False


@pytest.mark.parametrize("failure", ["transpose", "nan", "outside_id", "duplicate_budget"])
def test_union_dictionary_export_rejects_bad_orientation_finite_and_union(failure):
    sae = types.SimpleNamespace(W_dec=torch.ones((2, 4)), d_model=2, d_sae=4, top_k=1)
    sparse = {"a": {"indices": [1]}}
    if failure == "transpose":
        sae.W_dec = sae.W_dec.T
    elif failure == "nan":
        sae.W_dec[0, 1] = float("nan")
    elif failure == "outside_id":
        sparse["a"]["indices"] = [4]
    else:
        sparse["a"]["indices"] = [1, 2]
    with pytest.raises(ValueError, match="Sparse_decoder_export"):
        job.export_dictionary(sae, sparse)
