"""CPU regressions: new OFF-only permission, frozen native execution, no source edits."""

import ast
import copy
import importlib
import inspect
import json
import subprocess
import sys

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_opus_precedence_off_causal_20261007 as science
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_opus_precedence_off_causal_20261007 as builder


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def boundary():
    cases, rows = {}, {}
    for condition, answer, label, gold in (
        ("trap", "5", "lure", "10"),
        ("clean", "10", "correct", "10"),
        ("counterfactual", "5", "correct", "5"),
    ):
        cid = science.PAIR_ID + "__" + condition
        cases[cid] = {
            "case_id": cid,
            "pair_id": science.PAIR_ID,
            "condition": condition,
            "split": "safety_only" if condition == "counterfactual" else "discovery",
            "correct_answer": gold,
            "lure_answer": "10" if condition == "counterfactual" else "5",
            "family": "precedence_chain_vs_parallel_crews",
            "primary_type": "premise",
            "prompt": "Toy-only native unit test\nAnswer:",
            "semantic_group": "precedence_chain_vs_parallel_crews",
        }
        rows[cid] = {
            "answer": answer,
            "answer_label": label,
            "enable_thinking": False,
            "valid_complete_answer": True,
        }
    return cases, rows


def encodings(count=30, layer=55):
    return {
        science.PAIR_ID + "__trap": {
            "indices": list(range(count)),
            "values": [float(count - i) for i in range(count)],
            "layer_zero_based": layer,
        },
        science.PAIR_ID + "__clean": {
            "indices": list(range(count)),
            "values": [0.0] * count,
            "layer_zero_based": layer,
        },
    }


def test_verified_OFF_only_permission_does_not_fabricate_ON_gate():
    cases, rows = boundary()
    assert builder.verify_OFF_boundary(cases, rows)
    assert science.GATE not in {"A_designated_foil", "B_OTHER"}
    assert "truncated" in science.LIMIT and "not evidence of solvability" in science.LIMIT


@pytest.mark.parametrize(
    "condition,field,value",
    [
        ("trap", "answer", "10"),
        ("trap", "answer_label", "correct"),
        ("clean", "answer", "5"),
        ("counterfactual", "answer", "10"),
        ("trap", "enable_thinking", True),
        ("trap", "valid_complete_answer", False),
    ],
)
def test_original_OFF_boundary_cannot_be_promoted_or_changed(condition, field, value):
    cases, rows = boundary()
    rows[science.PAIR_ID + "__" + condition][field] = value
    with pytest.raises(ValueError):
        builder.verify_OFF_boundary(cases, rows)


def test_bank_rank_positive_contrast_not_CF_or_decoder_norm():
    values = encodings()
    values[science.PAIR_ID + "__clean"]["values"][0] = 40.0
    values[science.PAIR_ID + "__clean"]["values"][1] = -100.0
    actual = builder.select_banks(values, 55)
    assert actual["banks"][0]["feature_ids"] == list(range(1, 9))
    assert actual["banks"][1]["feature_ids"] == list(range(1, 25))
    assert actual["selection_recipe"]["CF_or_ON_states_used"] is False
    assert all(b["gate"] == science.GATE for b in actual["banks"])


def test_tied_contrast_rank_ascending_ID_and_short_bank_alias():
    values = encodings(count=4)
    values[science.PAIR_ID + "__trap"]["indices"] = [3, 1, 2, 0]
    values[science.PAIR_ID + "__trap"]["values"] = [2.0] * 4
    selection = builder.select_banks(values, 55)
    assert selection["banks"][0]["feature_ids"] == [0, 1, 2, 3]
    assert selection["banks"][0]["requested_widths"] == [8, 24]
    assert len(selection["banks"]) == 1
    assert (
        len(science.base.planned_attempts(list(boundary()[0].values()), selection["banks"])) == 18
    )


@pytest.mark.parametrize("mutation", ["CF", "wrong_layer", "float_layer", "duplicate_id", "nan"])
def test_no_CF_or_cross_layer_or_nonfinite_fit(mutation):
    values = encodings()
    if mutation == "CF":
        values[science.PAIR_ID + "__counterfactual"] = copy.deepcopy(next(iter(values.values())))
    if mutation == "wrong_layer":
        values[science.PAIR_ID + "__trap"]["layer_zero_based"] = 47
    if mutation == "float_layer":
        values[science.PAIR_ID + "__trap"]["layer_zero_based"] = 55.0
    if mutation == "duplicate_id":
        values[science.PAIR_ID + "__trap"]["indices"][1] = 0
    if mutation == "nan":
        values[science.PAIR_ID + "__trap"]["values"][1] = float("nan")
    with pytest.raises(ValueError):
        builder.select_banks(values, 55)


def test_all_nonpositive_contrasts_are_no_candidates_not_padded():
    values = encodings(count=3)
    values[science.PAIR_ID + "__clean"]["values"] = [100.0] * 3
    assert builder.select_banks(values, 55)["banks"] == []


@pytest.mark.parametrize("layer", [47, 55, 63])
def test_native_prefill_changes_first_token_at_requested_layer_identity_matches(layer):
    model, processor = Model(), Processor()
    original = science.base.hook_inventory(model)
    case = list(boundary()[0].values())[0]
    baseline, saved = science.generate_native(model, processor, case, layer=layer, arm="baseline")
    identity, same = science.generate_native(
        model, processor, case, layer=layer, arm="identity", replacement=saved["h0"]
    )
    edited, actual = science.generate_native(
        model,
        processor,
        case,
        layer=layer,
        arm="K24",
        replacement=torch.full((5120,), -4.0, dtype=torch.bfloat16),
    )
    assert baseline["generated_token_ids"][0] != edited["generated_token_ids"][0]
    assert baseline["raw_text"] == identity["raw_text"]
    assert torch.equal(saved["head_input"], same["head_input"])
    assert torch.equal(saved["h0"], actual["h0"])
    assert (
        baseline["evaluation_role"]
        == identity["evaluation_role"]
        == edited["evaluation_role"]
        == science.ROLE
    )
    assert (
        baseline["family"] == "premise" and case["family"] == "precedence_chain_vs_parallel_crews"
    )
    assert model.actual_generation_calls == 3 and science.base.hook_inventory(model) == original


def test_private_audit_binding_preserves_all_native_checks_and_execution_role():
    assert builder._BINDING.replacements == 1
    assert builder._AUDIT.__globals__["science"] is science
    assert builder._AUDIT.__globals__["execution_case"].__globals__ is builder._AUDIT_NS
    case = list(boundary()[0].values())[0]
    projected = builder._AUDIT_NS["execution_case"](case, {"family": "premise"})
    assert projected["evaluation_role"] == science.ROLE
    assert projected["family"] == "premise"
    original = ast.parse(inspect.getsource(builder.frozen.audit_run))
    rebound = copy.deepcopy(original)
    recipe = builder._SourceFitBinding()
    recipe.visit(rebound)
    after = {
        n.func.id
        for n in ast.walk(rebound)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {"audit_row", "verify_full_bundle", "execution_case", "typed_equal"} <= after
    assert "verify_bank_fit" in after and "verify_candidate_bundle" not in after
    assert science.frozen.ROLE != science.ROLE


def test_runtime_21_slots_actual18_with_physical_alias_and_complete_cleanup(tmp_path, monkeypatch):
    model, processor = Model(), Processor()
    cases = list(boundary()[0].values())
    layer = 55
    sae = QwenScopeSAE(
        "fixture",
        layer,
        torch.tensor([[2.0] + [0.0] * 5119, [-9.0] + [0.0] * 5119]),
        torch.tensor([[1.0, 2.0]] + [[0.0, 0.0]] * 5119),
        torch.zeros(2),
        torch.zeros(5120),
        2,
    )
    rows, h0s, heads, fit = {}, {}, {}, {}
    for case in cases:
        row, saved = science.generate_native(model, processor, case, layer=layer, arm="baseline")
        cid = case["case_id"]
        rows[cid], h0s[cid], heads[cid] = row, saved["h0"], saved["head_input"]
        if case["condition"] in {"trap", "clean"}:
            fit[cid] = builder.own.canonical_layer_encode(saved["h0"], sae)
    banks = [
        {"bank_id": "toy8", "feature_ids": [0], "requested_widths": [8]},
        {"bank_id": "toy24", "feature_ids": [0, 1], "requested_widths": [24]},
    ]
    asset = {
        "cases": cases,
        "banks": banks,
        "layer_zero_based": layer,
        "source_named_weight_snapshot": None,
        "model_manifest": {},
        "source_model_regime": {"key": "toy"},
        "encoder_algorithm": "toy",
        "encoder_protocol": {},
        "source_OFF_rows": rows,
        "source_fit_encodings": fit,
        "sae_checkpoint_receipt": {"repo_id": "toy", "filename": "toy", "revision": "toy"},
        "bank_scope": "family_exploratory_OFF_only_candidate",
        "primary_type": "premise",
        "behavior_gate": science.GATE,
        "stage": "discovery_causal",
    }
    anchors = {
        "feature_ids": torch.tensor([0, 1]),
        "decoder_vectors": sae.W_dec,
        "h0_by_case": h0s,
        "head_input_by_case": heads,
        "RD_directions": science.base.frozen_random_directions(),
    }
    monkeypatch.setitem(science.run.__globals__, "load_toml", lambda *a: {"run": {"name": "toy"}})
    monkeypatch.setitem(science.run.__globals__, "validate_provenance_assets", lambda *a: {})
    monkeypatch.setattr(builder, "load_inputs", lambda *a, **k: (asset, anchors))
    monkeypatch.setattr(builder.base_builder, "verify_source_model", lambda *a: True)
    monkeypatch.setattr(science.base.native, "load_model", lambda *a: (model, processor, {}))
    monkeypatch.setattr(
        builder.own, "load_local_layer_sae", lambda *a: (sae, asset["sae_checkpoint_receipt"])
    )
    monkeypatch.setattr(builder.own, "load_manifest", lambda *a: {})
    monkeypatch.setattr(
        importlib.import_module("huggingface_hub"), "hf_hub_download", lambda *a, **k: "toy"
    )
    model.actual_generation_calls = 0
    hooks = science.base.hook_inventory(model)
    output = science.run("toy", tmp_path)
    summary = json.loads((output / "summary.json").read_bytes())
    actual = json.loads((output / "response_ledger.json").read_bytes())
    assert summary["causal_protocol_gate"] is True
    assert summary["n_planned_conditions"] == len(actual) == 21
    assert summary["n_generated_conditions"] == model.actual_generation_calls == 18
    assert summary["n_aliased_conditions"] == 3
    assert (
        summary["reasoning_solvability_verified"] is False
        and summary["OFF_only_feature_fit"] is True
    )
    assert science.base.hook_inventory(model) == hooks


def test_fresh_runtime_imports_new_builder_without_history(tmp_path):
    script = """
import inspect, sys
from pathlib import Path
from experiments.jobs import targeted_opus_precedence_off_causal_20261007 as m
assert "scripts.prepare_opus_precedence_off_causal_20261007" not in sys.modules
def sentinel(*a, **k):
    actual = inspect.currentframe().f_back.f_locals["builder"].__name__
    assert actual == "scripts.prepare_opus_precedence_off_causal_20261007"
    raise RuntimeError("new_builder_loaded")
m.run.__globals__["load_toml"] = sentinel
try:
    m.run(Path("unused"), Path("unused"))
except RuntimeError as error:
    assert str(error) == "new_builder_loaded"
else:
    raise AssertionError("native runtime did not enter")
print("verified")
"""
    result = subprocess.run(
        [sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pyc"), "-c", script],
        cwd=builder.ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "verified"
