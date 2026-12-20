"""CPU-only pooled permissions, signed algebra, denominators and fidelity tests."""

from __future__ import annotations

import copy
import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from test_greedy_counterfactual_behavior import model_proof, scored_fixture_row

from experiments.jobs import greedy_clean_clarification as clean
from experiments.jobs import greedy_counterfactual_behavior as behavior
from experiments.jobs import greedy_structural_numeric_screen as structural
from experiments.jobs import greedy_structural_sae_pipeline as pipeline
from experiments.jobs import sae_cached_type_causal as causal
from experiments.jobs import sae_domain_transfer_preflight as original
from scripts.build_greedy_type_screen_20261006 import build_inputs


def pooled_fixture(layer=15):
    original_cases = behavior.inventory(json.loads(build_inputs()[0]))
    new_clean = clean.make_cases(original_cases)[16:]
    fresh = [
        case for chunk in (1, 2, 3) for case in structural.chunk_cases(structural.dataset(), chunk)
    ]
    cases, pairs = [], []
    replacement = {c["source_case_id"]: c for c in new_clean}
    for source in original_cases:
        scope = source["split"]
        partition = (
            "original_clean_auxiliary"
            if scope == "discovery" and source["condition"] == "clean"
            else "discovery"
            if scope == "discovery"
            else "original_parameter_dev"
            if scope == "internal_heldout_development"
            else "counterfactual_safety"
        )
        case = {**source, "evaluation_partition": partition}
        cases.append(case)
        if partition == "discovery":
            normal = replacement[source["case_id"].removesuffix("__trap") + "__clean"]
            pairs.append(
                {
                    "pair_id": source["pair_id"],
                    "trap_case_id": source["case_id"],
                    "clean_case_id": normal["case_id"],
                    "semantic_group": source["semantic_group"],
                    "primary_type": source["primary_type"],
                    "fit_split": "discovery",
                    "feature_selection_allowed": True,
                }
            )
    cases += [{**c, "evaluation_partition": "discovery"} for c in new_clean]
    fresh_pairs = {}
    for source in fresh:
        partition = (
            "discovery"
            if source["split"] == "discovery"
            else (
                "new_family_dev"
                if source["split"] == "internal_heldout_development"
                else "counterfactual_safety"
            )
        )
        cases.append({**source, "evaluation_partition": partition})
        if partition == "discovery":
            fresh_pairs.setdefault(source["pair_id"], {})[source["condition"]] = source
    for pair_id, sides in fresh_pairs.items():
        trap, normal = sides["trap"], sides["clean"]
        pairs.append(
            {
                "pair_id": pair_id,
                "trap_case_id": trap["case_id"],
                "clean_case_id": normal["case_id"],
                "semantic_group": trap["semantic_group"],
                "primary_type": trap["primary_type"],
                "fit_split": "discovery",
                "feature_selection_allowed": True,
            }
        )
    cases += [{**c, "evaluation_partition": "arithmetic_safety"} for c in causal.arithmetic_cases()]
    h0 = torch.ones(4096, dtype=torch.bfloat16)
    states = {c["case_id"]: h0.clone() for c in cases}
    source_states = {own: h0 for own in behavior.LAYERS}
    rows = [scored_fixture_row(c, mode, source_states) for c in cases for mode in (False, True)]
    off = [r for r in rows if r["enable_thinking"] is False]
    sparse = {
        c["case_id"]: {
            "indices": list(range(50)),
            "values": [
                2.0 if f < 15 and c["condition"] == "trap" else 0.0 if f < 15 else -0.1
                for f in range(50)
            ],
        }
        for c in cases
    }
    decoder = {
        "feature_ids": torch.arange(50),
        "decoder_vectors": torch.eye(4096, 50),
        "decoder_norms": torch.ones(65536),
        "bias": torch.zeros(4096),
    }
    reused_ids = [c["case_id"] for c in original_cases] + [c["case_id"] for c in cases[-6:]]
    reconstruction = {
        cid: decoder["decoder_vectors"] @ torch.tensor(sparse[cid]["values"])
        for cid in reused_ids[:68]
    }
    asset = {
        "schema_version": 1,
        "layer": layer,
        "cases": cases,
        "cached_baselines": off,
        "behavior_rows": rows,
        "fit_pairs": pairs,
        "reused_case_ids": reused_ids,
        "source_model_proof": model_proof(),
        "source_closure": [{"job_id": f"source_{j}"} for j in range(7)],
        "source_feature_permissions_unchanged": {
            "original_behavior": False,
            "clean_clarification": False,
            "structural_behavior": False,
            "original_preflight": False,
        },
        "automatic_source_feature_gate_reinterpreted": False,
        "explicit_compiler_permission": "exactly_DISC32_fit_pairs_only",
        "independent_final_test": False,
        "scientific_sae_trust_established": False,
        "sae_provenance": {
            "repo_id": original.SAE_REPO,
            "revision": original.SAE_REVISION,
            "layer": layer,
            "file_sha256": original.SAE_FILE_SHA256[layer],
        },
    }
    reuse = {
        "sparse": {cid: sparse[cid] for cid in reused_ids},
        "columns": {j: decoder["decoder_vectors"][:, j].clone() for j in range(50)},
        "decoder_norms": decoder["decoder_norms"],
        "bias": decoder["bias"],
        "reconstruction": reconstruction,
    }
    return asset, states, reuse, sparse, decoder


def test_exact_186_partitions_and_DISC32_no_source_permission_reinterpretation():
    asset, states, *_ = pooled_fixture()
    assert len(pipeline.validate_asset(asset, states)) == 186
    assert Counter(c["evaluation_partition"] for c in asset["cases"]) == pipeline.PARTITIONS
    assert len(asset["fit_pairs"]) == 32
    assert all(v is False for v in asset["source_feature_permissions_unchanged"].values())
    assert len({c["case_id"] for c in asset["cases"]}) == 186


@pytest.mark.parametrize("layer", [15, 23, 27])
def test_layer_names_and_both_upfront_phases(layer):
    assert pipeline.name_for("encode", layer).endswith(f"_l{layer}_encode")
    assert pipeline.name_for("causal", layer, 2).endswith(f"_l{layer}_causal_c02")


@pytest.mark.parametrize(
    "phase,layer,chunk",
    [("encode", 31, 0), ("other", 15, 0), ("encode", 15, 1), ("causal", True, 0)],
)
def test_unsupported_layer_and_phase_rejected(phase, layer, chunk):
    with pytest.raises(ValueError):
        pipeline.name_for(phase, layer, chunk)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "gold",
        "permission",
        "permission_integer",
        "scope",
        "state_dtype",
        "state_hash",
        "policy",
        "claim",
    ],
)
def test_fixed_input_and_permission_guards(mutation):
    asset, states, *_ = pooled_fixture()
    if mutation == "duplicate":
        asset["cases"][-1] = asset["cases"][0]
    elif mutation == "gold":
        normal = asset["fit_pairs"][0]["clean_case_id"]
        next(c for c in asset["cases"] if c["case_id"] == normal)["correct_answer"] = "999"
    elif mutation == "permission":
        asset["fit_pairs"][0]["feature_selection_allowed"] = False
    elif mutation == "permission_integer":
        asset["fit_pairs"][0]["feature_selection_allowed"] = 1
    elif mutation == "scope":
        asset["fit_pairs"][0]["fit_split"] = "new_family_dev"
    elif mutation == "state_dtype":
        cid = asset["cases"][0]["case_id"]
        states[cid] = states[cid].float()
    elif mutation == "state_hash":
        states[asset["cases"][0]["case_id"]][0] = 2
    elif mutation == "policy":
        asset["cached_baselines"][0]["effective_generation_policy"]["do_sample"] = True
    else:
        asset["scientific_sae_trust_established"] = True
    with pytest.raises(ValueError):
        pipeline.validate_asset(asset, states)


def test_fit_uses_only_DISC_pairs_equal_family_support_no_output_selection():
    asset, _, _, sparse, decoder = pooled_fixture()
    result = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])
    assert result["banks"]
    assert all(b["fit_split"] == "discovery" for b in result["banks"])
    assert all(b["minimum_group_support"] == 2 for b in result["banks"])
    assert all(b["scope"] == "provisional_type_common" for b in result["banks"])
    expected = copy.deepcopy(result)
    allowed = {p[k] for p in asset["fit_pairs"] for k in ("trap_case_id", "clean_case_id")}
    for row in asset["behavior_rows"]:
        if row["case_id"] not in allowed:
            row.update(answer_label="lure", valid_complete_answer=True)
    for cid in sparse:
        if cid not in allowed:
            sparse[cid]["values"] = [1e9] * 50
    assert pipeline.fit_banks(asset, sparse, decoder["decoder_norms"]) == expected


def test_OTHER_separate_and_truncatedON_cannot_be_rescued_by_newclean():
    asset, _, _, sparse, decoder = pooled_fixture()
    for row in asset["behavior_rows"]:
        if row["condition"] == "trap" and row["enable_thinking"] is False:
            row["answer_label"] = "other"
    result = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])
    assert all(b["behavior_gate"] == "relaxed_OTHER" for b in result["banks"])
    for row in asset["behavior_rows"]:
        if row["condition"] == "trap" and row["enable_thinking"] is True:
            row.update(answer_label="correct", valid_complete_answer=False, hit_max_tokens=True)
    assert pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])["banks"] == []


def test_small_actual_width_dedup_and_empty_types_not_forced():
    asset, _, _, sparse, decoder = pooled_fixture()
    for record in sparse.values():
        record["values"][1:15] = [0.0] * 14
    result = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])
    assert all(b["actual_width"] == 1 and b["requested_widths"] == [6, 12] for b in result["banks"])
    for row in asset["behavior_rows"]:
        row["answer_label"] = "correct"
    result = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])
    assert result["banks"] == [] and len(result["skipped"]) == 8


def test_all_target_matrix_is_2604_per_bank_with_preserved_partitions():
    asset, _, _, sparse, decoder = pooled_fixture()
    bank = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])["banks"][0]
    rows = pipeline.matrix(asset["cases"], [bank])
    assert len(rows) == 2604
    assert Counter(r["arm"] for r in rows) == {
        "feature_suppress": 372,
        "random_direction": 1116,
        "random_active": 1116,
    }
    assert Counter(r["evaluation_partition"] for r in rows) == {
        key: n * 14 for key, n in pipeline.PARTITIONS.items()
    }
    assert {r["control_seed"] for r in rows} == {None, 9701, 9702, 9703}
    assert {r["generation_seed"] for r in rows} == {42}
    assert {r["fraction"] for r in rows} == {0.5, 1.0}


def test_chunk_larger_than_four_or_duplicate_ids_rejected():
    asset, _, _, sparse, decoder = pooled_fixture()
    banks = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])["banks"]
    with pytest.raises(ValueError, match="four"):
        pipeline.matrix(asset["cases"], [{**banks[0], "bank_id": str(j)} for j in range(5)])
    with pytest.raises(ValueError, match="Unique"):
        pipeline.matrix(asset["cases"], [banks[0], banks[0]])


def test_signed_negative_and_error_immutable_current_own_positive_edit():
    own = torch.tensor([10.0, 20.0], dtype=torch.bfloat16)
    sparse = {0: 2.0, 1: -4.0, 2: 0.0}
    directions = {
        0: torch.tensor([1.0, 0.0]),
        1: torch.tensor([0.0, 1.0]),
        2: torch.tensor([1.0, 1.0]),
    }
    after, receipt = causal.positive_edit(own, sparse, directions, [0, 1, 2], 0.5)
    assert after.tolist() == [9.0, 20.0] and sparse == {0: 2.0, 1: -4.0, 2: 0.0}
    assert receipt["active_feature_count"] == 1
    bias = torch.ones(2)
    prior_reconstruction = bias + 2 * directions[0] - 4 * directions[1]
    assert torch.equal(
        after.float() - (prior_reconstruction - directions[0]), own.float() - prior_reconstruction
    )


def test_encode_calls_encoder_only_new112_preserves_signed74(monkeypatch):
    asset, states, reuse, sparse, decoder = pooled_fixture()
    sae = SimpleNamespace(
        W_dec=decoder["decoder_vectors"], b_dec=decoder["bias"], d_model=4096, d_sae=50, top_k=50
    )
    called = []

    def reconstruct(batch, _sae):
        called.append(batch.shape)
        values = torch.full((len(batch), 50), -0.1)
        ids = torch.arange(50).repeat(len(batch), 1)
        return values @ sae.W_dec.T, values, ids

    monkeypatch.setattr(original, "reconstruct_signed_topk", reconstruct)
    monkeypatch.setattr(
        pipeline.preflight,
        "export_dictionary",
        lambda _sae, _sparse: {
            "feature_ids": decoder["feature_ids"],
            "decoder_vectors": decoder["decoder_vectors"],
            "decoder_norms": decoder["decoder_norms"],
        },
    )
    retained, reconstructions, bank = pipeline.encode_additions(asset, states, reuse, sae)
    assert called == [torch.Size([112, 4096])]
    assert len(retained) == len(reconstructions) == 186
    assert all(retained[cid] == sparse[cid] for cid in asset["reused_case_ids"])
    assert any(v < 0 for record in retained.values() for v in record["values"])
    assert bank["decoder_norms"].shape == (65536,)
    assert pipeline.validate_decoder(bank, retained)


@pytest.mark.parametrize("mutation", ["coefficient", "bias", "column"])
def test_encode_cached_source_mutation_rejected(mutation):
    asset, states, reuse, _, decoder = pooled_fixture()
    sae = SimpleNamespace(W_dec=decoder["decoder_vectors"], b_dec=decoder["bias"])
    if mutation == "coefficient":
        reuse["sparse"].pop(asset["reused_case_ids"][0])
    elif mutation == "bias":
        reuse["bias"] = torch.ones(4096)
    else:
        reuse["columns"][0] = torch.ones(4096)
    with pytest.raises(ValueError):
        pipeline.encode_additions(asset, states, reuse, sae)


def test_fidelity_false_kept_full_denominator_not_promoted_or_discarded():
    asset, states, *_ = pooled_fixture()
    rows, checks = [], []
    for arm in ("identity", "reconstruction_only"):
        for base in asset["cached_baselines"]:
            rows.append({**base, "arm": arm, "status": "generated"})
            checks.append(
                {
                    "case_id": base["case_id"],
                    "arm": arm,
                    "raw_output_exact": True,
                    "generated_token_ids_exact": True,
                    "prompt_token_ids_exact": True,
                    "source_prefill_state_exact": True,
                    "actual_injected_state_exact": True,
                }
            )
    checks[0]["source_prefill_state_exact"] = False
    summary = pipeline.summarize(asset, rows, [], checks, phase="encode", complete=True)
    assert summary["all_planned_slots_complete"] is True
    assert summary["source_fidelity_gate"] is False and summary["source_h0_mismatches"] == 1
    assert summary["n_identity"] == 186 and summary["total_actual_generations"] == 372
    assert summary["scientific_sae_trust_established"] is False
    assert sum(g["planned"] for g in summary["groups"]) == 372
    checks[0]["source_prefill_state_exact"] = True
    assert (
        pipeline.summarize(asset, rows, [], checks, phase="encode", complete=True)[
            "source_fidelity_gate"
        ]
        is True
    )


def test_missing_identity_check_cannot_pass_by_all_empty_true():
    asset, *_ = pooled_fixture()
    rows = [{**r, "arm": "identity"} for r in asset["cached_baselines"]]
    assert pipeline.identity_gate(asset, rows, []) is False


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf")])
def test_sparse_bad_values_rejected(bad):
    own = {str(i): 1.0 for i in range(50)}
    own["0"] = bad
    with pytest.raises(ValueError):
        pipeline.sparse_record(own)


@pytest.mark.parametrize("with_log", [False, True])
def test_bootstrap_empty_log_allowed_without_mutation(tmp_path, with_log):
    if with_log:
        # A bootstrap-owned empty log is the only allowed preexisting file.
        (tmp_path / "job.log").touch()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    receipt = pipeline.validate_startup_directory(tmp_path)
    assert pipeline.validate_startup_receipt(receipt)
    assert receipt["existing_scientific_checkpoint_reused"] is False
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("name", ["responses.json", "progress.json", "model_proof.json", "nested"])
def test_existing_checkpoint_cannot_be_overwritten(tmp_path, name):
    if name == "nested":
        (tmp_path / name).mkdir()
    else:
        pipeline.write_json(tmp_path / name, {})
    with pytest.raises(ValueError, match="overwrite_forbidden"):
        pipeline.validate_startup_directory(tmp_path)


def test_nonempty_bootstrap_log_rejected_and_preserved(tmp_path):
    pipeline.write_json(tmp_path / "job.log", {"old": "run"})
    before = (tmp_path / "job.log").read_bytes()
    with pytest.raises(ValueError, match="exact_empty"):
        pipeline.validate_startup_directory(tmp_path)
    assert (tmp_path / "job.log").read_bytes() == before


@pytest.mark.parametrize("mutation", ["schema_bool", "reused", "nonempty", "extra"])
def test_startup_receipt_typed_guard(tmp_path, mutation):
    receipt = pipeline.validate_startup_directory(tmp_path)
    if mutation == "schema_bool":
        receipt["schema_version"] = True
    elif mutation == "reused":
        receipt["existing_scientific_checkpoint_reused"] = 0
    elif mutation == "nonempty":
        receipt["preexisting_files"] = [
            {"name": "job.log", "size_bytes": 1, "sha256": pipeline.EMPTY_SHA}
        ]
    else:
        receipt["unrequested"] = True
    with pytest.raises(ValueError, match="Exact_pipeline_initial"):
        pipeline.validate_startup_receipt(receipt)


def test_actual_prefill_two_hook_order_preserves_source_and_observes_injected_state():
    block = torch.nn.Identity()
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[block] * 32))
    )
    before = torch.zeros((1, 3, 4096), dtype=torch.bfloat16)
    replacement = torch.ones(4096, dtype=torch.bfloat16)
    with pipeline.prefill_state_hook(
        model,
        [23],
        prompt_length=3,
        replacements={23: replacement},
        block_path_template=original.BLOCK_PATH,
    ) as trace:
        with pipeline.preflight.observe_applied(model, 23, prompt_length=3) as observer:
            result = block(before)
            decode = block(torch.zeros((1, 1, 4096), dtype=torch.bfloat16))
    assert torch.equal(trace.vectors[23], before[0, -1])
    assert torch.equal(observer["state"], replacement)
    assert torch.equal(result[0, -1], replacement)
    assert torch.count_nonzero(decode) == 0
    assert trace.calls[23] == observer["calls"] == 1
    assert not block._forward_hooks


def test_actual_timing_excludes_cached_baselines_and_noop_reused_generations():
    asset, *_ = pooled_fixture()
    bank = {
        "bank_id": "fixed",
        "ordered_feature_ids": [0],
        "source_type": "relation",
        "behavior_gate": "strict_foil_observed",
    }
    entries = pipeline.matrix(asset["cases"], [bank])[:7]
    prior = asset["cached_baselines"][0]
    rows = [
        {
            **prior,
            **entry,
            "status": "generated" if index == 0 else "noop_reused",
            "control": {"matched": True},
            "elapsed_seconds": 1.0 if index == 0 else 999.0,
        }
        for index, entry in enumerate(entries)
    ]
    identity = [{**prior, "arm": "identity", "elapsed_seconds": 2.0}]
    summary = pipeline.summarize(
        asset, rows, identity, [], phase="causal", complete=False, selection={"banks": [bank]}
    )
    assert summary["total_actual_generations"] == 2
    assert summary["actual_generation_seconds"] == 3.0
    assert summary["mean_actual_generation_seconds"] == 1.5
    assert summary["n_noop_reused"] == 6 and summary["n_generated_baselines"] == 0


def test_matched_opportunities_kept_separate_for_source_and_family_held_inputs():
    asset, *_ = pooled_fixture()
    selected = [
        next(c for c in asset["cases"] if c["evaluation_partition"] == scope)
        for scope in ("discovery", "new_family_dev")
    ]
    bank = {
        "bank_id": "fixed",
        "ordered_feature_ids": [0],
        "source_type": "relation",
        "behavior_gate": "strict_foil_observed",
    }
    baselines = {r["case_id"]: r for r in asset["cached_baselines"]}
    rows = [
        {
            **baselines[entry["case_id"]],
            **entry,
            "status": "generated",
            "control": {"matched": True},
        }
        for entry in pipeline.matrix(selected, [bank])
    ]
    comparisons = pipeline.stratified_matched_controls(asset["cached_baselines"], rows)
    assert {c["evaluation_partition"] for c in comparisons} == {"discovery", "new_family_dev"}
    assert all(c["planned_main_case_arms"] == 1 for c in comparisons)
    assert all(c["active_matched_control_slots"] == 3 for c in comparisons)
    assert all(c["random_draws_are_independent_questions"] is False for c in comparisons)
