"""Explicit L63 fixture; native Qwen/source authorities remain test doubles."""

import ast
import copy
from pathlib import Path

import pytest
import test_prepare_targeted_fixed_bank_transfer_20261007 as fixture_support
from test_targeted_fixed_bank_transfer import cases
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_fixed_bank_transfer as old_science
from experiments.jobs import targeted_fixed_bank_transfer_l63_v2 as science
from experiments.jobs import targeted_l63_transfer_binding as binding
from scripts import prepare_targeted_fixed_bank_transfer_l63_v2_20261007 as builder

# Reuse the published CPU-native FULL fixture, explicitly rebind its own layer.
# This does not mock this consumer's generation, state, config, ZIP or FULL audit.
_FIXTURE = {**vars(fixture_support), "builder": builder, "ROOT": builder.ROOT}
_SOURCE = ast.parse(Path(fixture_support.__file__).read_text(encoding="utf8"))
for _name in ("repack", "make_recipe", "temp_root", "actual_full"):
    _node = next(node for node in _SOURCE.body if isinstance(node, ast.FunctionDef)
                 and node.name == _name)
    _tree = ast.Module(body=[copy.deepcopy(_node)], type_ignores=[])
    _tree = ast.fix_missing_locations(binding.Layer63().visit(_tree))
    exec(compile(_tree, fixture_support.__file__, "exec"), _FIXTURE)
_RECIPE = _FIXTURE["make_recipe"]


def adapted_recipe(root):
    asset, anchors, *rest = _RECIPE(root)
    asset["bank_authority"]["receipt"]["arm"] = "K8"
    asset["bank_authority"]["fit_pair_ids"] = ["warranty_exclusion_precedence__p01"]
    return asset, anchors, *rest


_FIXTURE["make_recipe"] = adapted_recipe
temp_root = _FIXTURE["temp_root"]
actual_full = _FIXTURE["actual_full"]


@pytest.mark.parametrize("bad", [True, 63.0, 55, 47, None])
def test_only_own_L63_before_generation(bad):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), cases()[0], layer=bad, arm="baseline")
    assert model.actual_generation_calls == 0


def test_original_guard_and_frozen_sources_untouched():
    binding.verify_frozen(builder.ROOT)
    assert old_science.checked_layer(55) == 55
    with pytest.raises(ValueError):
        old_science.checked_layer(63)
    assert science.checked_layer(63) == 63
    assert builder.config_for.__globals__ is vars(builder)
    assert builder._AUTHORITIES.__globals__ is vars(builder)


def test_native_identity_at_actual63_not55():
    model, processor = Model(), Processor()
    row, before = science.generate_native(model, processor, cases()[0], layer=63, arm="baseline")
    identity, same = science.generate_native(
        model, processor, cases()[0], layer=63, arm="identity", replacement=before["h0"])
    assert row["module_path"].endswith("layers.63")
    assert row["layer_zero_based"] == 63
    assert before["h0"][0].item() == 1.875
    assert identity["generated_token_ids"] == row["generated_token_ids"]
    assert same["head_input"].equal(before["head_input"])
    assert model.actual_generation_calls == 2


def test_no_authority_no_jobs_and_no_L55_dose():
    files, jobs, status = builder.build_inputs()
    assert files == {} and jobs == []
    assert status["source_RD_matches_K24_not_K8"] is True
    assert status["recipient_RD_matches_actual_fixed_K8_norm"] is True
    with pytest.raises(ValueError):
        builder.build_inputs(dose_run="not-an-L63-source")


def test_config_and_own_decoder63_namespace(temp_root):
    asset, anchors, *_ = adapted_recipe(temp_root)
    builder.validate_asset_anchors(asset, anchors, root=temp_root)
    config = builder.config_for(asset, "a.json", b"{}", "a.pt", b"test")
    assert config["run"]["job"] == science.JOB
    assert config["probe"]["layer_zero_based"] == 63
    assert config["provenance"]["builder_source_path"] == builder.SCRIPT_PATH
    assert builder.BINDING_PATH in asset["source_code_sha256"]
    with pytest.raises(ValueError):
        builder.validate_asset_anchors({**asset, "layer_zero_based": 55}, anchors, root=temp_root)


@pytest.mark.parametrize("mutation", ["kind", "width", "pair", "alpha"])
def test_only_sealed_K8_warranty_source(temp_root, mutation):
    asset, anchors, *_ = adapted_recipe(temp_root)
    asset = copy.deepcopy(asset)
    authority = asset["bank_authority"]
    if mutation == "kind":
        authority["kind"] = "FULL_sealed_DISC_fixed_grid_dose"
    elif mutation == "width":
        authority["receipt"]["arm"] = "K24"
    elif mutation == "pair":
        authority["fit_pair_ids"] = ["posthoc_other_family"]
    else:
        authority["selected_alpha"] = asset["alpha"] = 2.0
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)


def test_FULL_actual_native_hook_proof_and_all_denominators(actual_full):
    root, run, model = actual_full
    proof = builder.audit_run(run, root=root, checkpoint="CPU_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["layer"] == 63
    assert proof["counts"]["cases"] == 3
    assert proof["counts"]["planned_conditions"] == 18
    assert proof["counts"]["actual_generations"] == model.actual_generation_calls
    assert proof["n_aliased_conditions"] >= 8
    assert proof["FULL_all_member_hashes_verified"] is True
    assert any(r["foil_to_correct_active"] for r in proof["strata"])


@pytest.mark.parametrize("mutation", ["alpha", "layer_float", "firstlogit_missing", "rerank"])
def test_own_full_config_recipe_guards_retained(temp_root, mutation):
    asset, anchors, *_ = adapted_recipe(temp_root)
    if mutation == "alpha":
        asset["alpha"] = 2.0
    elif mutation == "layer_float":
        asset["layer_zero_based"] = 63.0
    elif mutation == "firstlogit_missing":
        asset["source_OFF_rows"][asset["cases"][0]["case_id"]].pop("first_head_logits")
    else:
        asset["heldout_reranking_allowed"] = True
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)
