"""Fail-closed physical receipts and complete synthetic3400-condition audit."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import multisize_sae_transfer_20261008 as science
from experiments.jobs.sae_precision_bridge import tensor_digest
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import audit_multisize_sae_transfer_20261008 as audit
from scripts import prepare_multisize_sae_transfer_20261008 as builder


def physical_row(h0, post, layer=23):
    delta = (post.float() - h0.float()).contiguous()
    return {
        "layer_zero_based": layer,
        "module_path": science.native.native.BLOCK.format(layer=layer),
        "token_position": "last_actual_native_prefill_token",
        "h0_sha256": tensor_digest(h0),
        "observed_post_sha256": tensor_digest(post),
        "actual_delta_sha256": tensor_digest(delta),
        "actual_edit_l2": science.physical_norm(delta),
        "prefill_capture_count": 1,
        "applied_prefill_capture_count": 1,
    }


@pytest.mark.parametrize("dimension", [2048, 4096, 5120])
def test_physical_receipts_exact_dynamic_dimensions(dimension):
    h0 = torch.ones(dimension, dtype=torch.bfloat16)
    post = torch.full((dimension,), 0.5, dtype=torch.bfloat16)
    state = {"h0": h0.clone(), "actual": post.clone(), "head_input": h0.clone()}
    audit.validate_physical_row(physical_row(h0, post), state, h0, post, 23, science, dimension)


@pytest.mark.parametrize("tamper", ["h0", "actual", "head_input", "hash", "norm", "calls", "extra"])
def test_physical_receipts_reject_tampered_state_and_hash(tamper):
    h0, post = torch.ones(2048, dtype=torch.bfloat16), torch.zeros(2048, dtype=torch.bfloat16)
    row = physical_row(h0, post)
    state = {"h0": h0.clone(), "actual": post.clone(), "head_input": h0.clone()}
    if tamper in {"h0", "actual"}:
        state[tamper][0] += 1.0
    elif tamper == "head_input":
        state["head_input"] = state["head_input"].float()
    elif tamper == "hash":
        row["observed_post_sha256"] = "0" * 64
    elif tamper == "norm":
        row["actual_edit_l2"] = 0.0
    elif tamper == "calls":
        row["prefill_capture_count"] = True
    else:
        state["undeclared"] = h0
    with pytest.raises(ValueError):
        audit.validate_physical_row(row, state, h0, post, 23, science, 2048)


@pytest.mark.parametrize(
    "actual,expected", [(True, 1), (1, 1.0), ([1], (1,)), ({"x": 1.0}, {"x": 1})]
)
def test_require_equal_is_typed_not_python_loose_equality(actual, expected):
    with pytest.raises(ValueError, match="typed"):
        audit.require_equal(actual, expected, "typed")


def test_expected_alias_exact_prior_actual_does_not_mutate_parent():
    parent = {
        "case_id": "p",
        "condition_key": "p|L23|identity",
        "generation_calls": 1,
        "raw_text": "0",
        "generated_token_ids": [1, 2],
        "first_head_logits": {"margin": 3.0},
        "nested": {"values": [1]},
        "layer_zero_based": 23,
    }
    frozen = copy.deepcopy(parent)
    attempt = {"arm": "K24", "alpha": 1.25, "key": "p|L23|a1.25|K24", "layer_zero_based": 23}
    geometry = {"available": True, "actual_l2": 0.0}
    expected = audit.expected_alias(
        parent, attempt, geometry, "direct_readout_diagnostic", science.ROLE
    )
    assert parent == frozen
    assert expected["generation_calls"] == 0 and expected["generation_reused_noop"] is True
    assert expected["alias_of_condition_key"] == frozen["condition_key"]
    assert expected["raw_text"] == parent["raw_text"]
    assert expected["generated_token_ids"] == parent["generated_token_ids"]
    expected["nested"]["values"].append(2)
    assert parent == frozen


def test_load_tensors_inventory_exact_and_missing_member_fails(tmp_path):
    artifact = tmp_path / "artifacts"
    artifact.mkdir()
    owner = SimpleNamespace(TENSORS=("one.pt", "two.pt"))
    torch.save({"vector": torch.ones(4, dtype=torch.bfloat16)}, artifact / "one.pt")
    with pytest.raises(FileNotFoundError):
        audit.load_tensors(tmp_path, owner)
    torch.save({"id": 2}, artifact / "two.pt")
    tensors = audit.load_tensors(tmp_path, owner)
    assert set(tensors) == {"one.pt", "two.pt"}
    assert tensors["one.pt"]["vector"].dtype == torch.bfloat16


@pytest.fixture(scope="module")
def complete_fixture(tmp_path_factory):
    """Real job persistence and physical math; native tokenizer/model calls are fake."""
    patch = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("multisize_full")
    run = root / "results/runs/synthetic"
    run.mkdir(parents=True)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(3, 4, dtype=torch.bfloat16)
            self.head = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
            self.head.weight = self.emb.weight

    model = Model()
    model_id, sites = science.native.MODELS["2B"], (17, 20, 23)
    cases = [
        {
            "case_id": "p_" + condition,
            "pair_id": "p",
            "condition": condition,
            "split": "DISC",
            "semantic_group": "premise_family",
            "primary_type": "premise",
            "prompt": "p",
            "correct_answer": "0",
            "lure_answer": "50",
        }
        for condition in ("trap", "clean")
    ]
    cases += [
        {
            "case_id": "control" + str(i),
            "condition": "numeric_control",
            "split": "control",
            "semantic_group": "ordinary",
            "primary_type": "relation",
            "prompt": "p",
            "correct_answer": "5",
            "lure_answer": "10",
        }
        for i in range(98)
    ]
    h0s = {
        c["case_id"]: torch.tensor(
            [1.0, 2.0, 3.0, 4.0]
            if c["condition"] == "trap"
            else [1.0] * 4
            if c["condition"] == "clean"
            else [0.0] * 4,
            dtype=torch.bfloat16,
        )
        for c in cases
    }
    source_rows = {
        c["case_id"]: {
            **c,
            "family": c["primary_type"],
            "enable_thinking": False,
            "raw_text": c["lure_answer"] if c["condition"] == "trap" else c["correct_answer"],
            "answer_label": "lure" if c["condition"] == "trap" else "correct",
            "valid_complete_answer": True,
            "generation_calls": 1,
            "generation_reused_noop": False,
            "prompt_token_ids": [1, 2],
            "generated_token_ids": [2],
            "first_head_logits": {"margin": 1.0},
            "captured_residual_layers": [],
            "residual_sha256": {},
            "first_head_input_sha256": tensor_digest(h0s[c["case_id"]]),
        }
        for c in cases
    }
    source_proof = {"model_id": model_id}
    manifest = {"id": model_id, "hidden_size": 4}
    entries = [
        {
            "layer_zero_based": layer,
            "feature_namespace": f"own2B/L{layer}",
            "sae_training_model_id": model_id + "-Base",
            "d_model": 4,
            "d_sae": 4,
        }
        for layer in sites
    ]
    snapshot = science.weight_snapshot(model, model.head)
    anchors = {"baseline_rows": source_rows, "head_inputs": h0s, "named_weight_snapshot": snapshot}
    evidence = {"whole_source_cases": 100}
    asset = {
        "run_name": "artifacts",
        "model_key": "2B",
        "sites": list(sites),
        "sae_manifest": {"sites": entries},
        "source_evidence": evidence,
        "source_model_regime": {"model_proof": source_proof},
        "dataset_sha256": "synthetic",
    }
    config = {"run": {"name": "artifacts"}, "probe": {"capture_residual_layers": list(sites)}}
    sae = QwenScopeSAE("own", 0, torch.eye(4), torch.eye(4), torch.zeros(4), torch.zeros(4), 4)
    patch.setattr(science, "load_toml", lambda _: config)
    patch.setattr(
        builder, "load_inputs", lambda *_args, **_kwargs: (asset, cases, manifest, anchors)
    )
    patch.setattr(
        builder, "load_sae", lambda e: (sae, {"feature_namespace": e["feature_namespace"]})
    )
    patch.setattr(science.native, "load_model", lambda *_args: (model, None, source_proof))
    patch.setattr(science, "find_output_head", lambda _: ("head", model.head))

    def baseline(_model, _processor, case, thinking, requested, layers):
        assert thinking is False and requested == model_id and tuple(layers) == sites
        cid, row = case["case_id"], copy.deepcopy(source_rows[case["case_id"]])
        row.update(
            captured_residual_layers=list(sites),
            residual_sha256={str(layer): tensor_digest(h0s[cid]) for layer in sites},
        )
        return row, {
            "head_input": h0s[cid].clone(),
            "residuals": {layer: h0s[cid].clone() for layer in sites},
        }

    def generated(_model, _processor, case, *, model_id, layer, hidden_size, arm, replacement):
        assert model_id == manifest["id"] and layer in sites and hidden_size == 4
        cid, row = case["case_id"], copy.deepcopy(source_rows[case["case_id"]])
        row.update(physical_row(h0s[cid], replacement, layer))
        row.update(arm=arm, evaluation_role=science.ROLE)
        return row, {
            "h0": h0s[cid].clone(),
            "actual": replacement.clone(),
            "head_input": h0s[cid].clone(),
        }

    patch.setattr(science.native, "generate_case", baseline)
    patch.setattr(science, "generate_site", generated)
    science.run("unused", run)
    values = {
        name: json.loads((run / "artifacts" / name).read_bytes())
        for name in science.REQUIRED
        if name != "artifact_manifest.json"
    }
    marker = (
        f"DONE multisize SAE transfer {model_id}: "
        f"{values['summary.json']['n_actual_generations']}/3400 actual; "
        f"{values['summary.json']['n_aliases']} aliases; "
        f"{values['summary.json']['n_unavailable']} unavailable"
    )
    (run / "artifacts/job.log").write_text(marker + "\n", encoding="utf8")
    patch.setattr(
        builder,
        "read_source",
        lambda *_args, **_kwargs: (
            evidence,
            cases,
            source_rows,
            h0s,
            source_proof,
            snapshot,
            manifest,
        ),
    )
    patch.setattr(builder.source, "check_model_proof", lambda *_args: None)
    patch.setattr(builder.source, "check_native_continuity", lambda *_args: 1.0)
    patch.setattr(audit, "audit_row", lambda *_args: None)
    yield {
        "run": run,
        "root": root,
        "config": config,
        "asset": asset,
        "cases": cases,
        "model_manifest": manifest,
        "anchors": anchors,
        "values": values,
    }
    patch.undo()


def execute_fixture(fixture, values=None):
    return audit._audit_science(
        fixture["run"],
        fixture["config"],
        fixture["asset"],
        fixture["cases"],
        fixture["model_manifest"],
        fixture["anchors"],
        fixture["values"] if values is None else values,
        {"synthetic": "hash"},
        {"archive_sha256": "synthetic"},
        science,
        builder,
        fixture["root"],
    )


def test_complete3400_fixture_passes_actual_recompute_and_has_real_aliases(complete_fixture):
    result = execute_fixture(complete_fixture)
    assert result["status"] == audit.STATUS
    assert result["n_planned_conditions"] == 3400
    assert result["n_aliases"] > 0
    assert result["causal_protocol_gate"] is True
    assert result["source_named_weight_snapshot_available"] is True


@pytest.mark.parametrize("tamper", ["alias", "bank", "calibration", "norm", "summary"])
def test_complete_fixture_rejects_alias_fit_math_and_recount_tampering(complete_fixture, tamper):
    values = copy.deepcopy(complete_fixture["values"])
    if tamper == "alias":
        row = next(r for r in values["response_ledger.json"] if r["generation_calls"] == 0)
        row["alias_of_condition_key"] = "other_case|L23|identity"
    elif tamper == "bank":
        values["feature_banks.json"]["17"]["banks"][0]["feature_ids"][0] = 0
    elif tamper == "calibration":
        values["calibration.json"]["17"]["gate"]["median_explained_energy"] = 0.123
    elif tamper == "norm":
        row = next(r for r in values["response_ledger.json"] if r["arm"] == "K24")
        row["actual_edit_l2"] += 1.0
    else:
        values["summary.json"]["n_actual_generations"] += 1
    with pytest.raises(ValueError):
        execute_fixture(complete_fixture, values)
