"""CPU-only contracts for the private layer/data SAE executor and FULL auditor.

These tests never load publisher weights or run frontier/model service calls.
Tiny native-hook fixtures verify that the new adapter retains physical edits.
"""

import ast
import copy
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import layer_data_sae_intervention_20261007 as science

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "scripts/audit_layer_data_sae_intervention_20261007.py"
FROZEN_FILES = {
    science.FROZEN_JOB_PATH: science.FROZEN_JOB_SHA,
    "scripts/prepare_targeted_type_bank_generic_causal_v2_20261007.py": (
        "28e735b2d6306cb248fb5577b3a965b81e74d0b15942163c353b8fb8ed15d77f"
    ),
    "experiments/jobs/targeted_type_bank_layer_causal.py": (
        "6651d21f4103be4359b792df28d2f45e5f3afb01731ef5869122f9dd8c87187e"
    ),
}
GOOD_GATES = dict(completed=True, identity=True, source=True, weights=True, restoration=True)


def banks():
    return [
        {"feature_ids": [0], "requested_widths": [8], "bank_id": "L55_small"},
        {"feature_ids": [0, 1], "requested_widths": [24], "bank_id": "L55_large"},
    ]


def case(index=0, condition="trap"):
    return {
        "case_id": f"toy_{index}_{condition}",
        "pair_id": f"toy_pair_{index}",
        "primary_type": "premise",
        "condition": condition,
        "split": "discovery",
        "semantic_group": "one_family",
        "family": "frozen_semantic_family",
        "prompt": "CPU-only fixture\nAnswer:",
        "correct_answer": "1",
        "lure_answer": "0",
        "evaluation_role": "original_source_role",
    }


def asset(cases=None, layer=55):
    return {
        "cases": cases or [case()],
        "banks": banks(),
        "bank_scope": "DISC_frozen_exploratory",
        "primary_type": "premise",
        "behavior_gate": "OFF_other_clean_correct",
        "stage": "new_frozen_bank_check",
        "layer_zero_based": layer,
        "bank_group": "old_premise",
        "tested_pair_ids": ["toy_pair_0"],
        "fit_pair_ids": ["original_DISC_fit_pair"],
        "source_named_weight_snapshot": {"head_dtype": "torch.bfloat16"},
    }


def summary_fixture():
    return {
        "technical_completed": True,
        "causal_protocol_gate": True,
        "layer_zero_based": 55,
        "bank_group": "fresh_route",
        "n_generated_conditions": 620,
        "n_planned_conditions": 700,
        "n_unavailable_conditions": 12,
    }


def audit_namespace():
    """Extract only the new AST class, even while its builder is being written."""
    tree = ast.parse(AUDIT_PATH.read_text(encoding="utf8"))
    selected = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AuditBinding"
    ]
    namespace = {"ast": ast, "science": science}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(AUDIT_PATH), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("path,expected", list(FROZEN_FILES.items()))
def test_existing_executor_helper_and_native_layer_files_remain_frozen(path, expected):
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    assert science.verify_frozen_execution() is True


def test_pinned_executor_change_is_rejected_without_importing_or_running_weights(tmp_path):
    path = tmp_path / science.FROZEN_JOB_PATH
    path.parent.mkdir(parents=True)
    path.write_text("changed stub", encoding="utf8")
    with pytest.raises(ValueError, match="Frozen_native_SAE_executor_changed"):
        science.verify_frozen_execution(tmp_path)


def test_private_binding_never_replaces_original_roles_or_function_globals():
    assert science.frozen.ROLE != science.ROLE
    assert science.frozen.JOB != science.JOB
    assert science.frozen.generate_native.__globals__["ROLE"] == science.frozen.ROLE
    assert science.frozen.run.__globals__["ROLE"] == science.frozen.ROLE
    assert science.generate_native.__globals__ is science._BOUND
    assert science.run.__globals__ is science._BOUND
    assert science.generate_native.__code__ is science.frozen.generate_native.__code__
    assert science.run.__globals__["ROLE"] == science.ROLE
    assert science.run.__globals__["evaluate"] is science.evaluate
    assert science.run.__globals__["emit_verified_done"] is science.emit_verified_done
    assert science.base.MAX_INPUTS == 8  # No global workaround of the old builder limit.


def test_runtime_ast_changes_only_builder_import_and_descriptive_scope():
    original = inspect.getsource(science.frozen.run)
    expected = original.replace(
        "prepare_targeted_type_bank_generic_causal_v2_20261007 as builder",
        "prepare_layer_data_sae_intervention_20261007 as builder",
    ).replace("this_run_initial_to_final_not_historical", science.WEIGHT_SCOPE)
    assert ast.dump(science._TREE) == ast.dump(ast.parse(expected))
    assert (science._BINDING.imports, science._BINDING.scopes) == (1, 1)
    for name in ("generate_native", "PrecisionController", "make_posts", "canonical_layer_encode"):
        assert name in original


def test_runtime_ast_refuses_ambiguous_builder_import():
    source = (
        "from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 "
        "as builder, something_else\n"
    )
    with pytest.raises(ValueError, match="Unique_builder_import_required"):
        science.RuntimeBinding().visit(ast.parse(source))


def test_runtime_ast_does_not_change_unrelated_string_or_other_module_import():
    source = (
        "from unrelated import prepare_targeted_type_bank_generic_causal_v2_20261007 "
        "as builder\nvalue = 'unrelated_scope'\n"
    )
    binding = science.RuntimeBinding()
    result = binding.visit(ast.parse(source))
    assert (binding.imports, binding.scopes) == (0, 0)
    assert ast.dump(result) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("layer,expected", [(47, 1.125), (55, 1.375), (63, 1.875)])
def test_native_actual_hook_generation_identity_edit_role_and_cleanup(layer, expected):
    model, processor, source_case = Model(), Processor(), case()
    source_before = copy.deepcopy(source_case)
    original_hooks = science.base.hook_inventory(model)
    baseline, captured = science.generate_native(
        model, processor, source_case, layer=layer, arm="baseline"
    )
    assert captured["h0"][0].item() == expected
    identity, identity_state = science.generate_native(
        model, processor, source_case, layer=layer, arm="identity", replacement=captured["h0"]
    )
    replacement = torch.full((5120,), -4.0, dtype=torch.bfloat16)
    edited, edited_state = science.generate_native(
        model, processor, source_case, layer=layer, arm="K24", replacement=replacement
    )
    assert baseline["evaluation_role"] == identity["evaluation_role"] == science.ROLE
    assert edited["evaluation_role"] == science.ROLE
    assert source_case == source_before
    assert baseline["generated_token_ids"] == identity["generated_token_ids"]
    assert torch.equal(captured["head_input"], identity_state["head_input"])
    assert torch.equal(edited_state["actual"], replacement)
    assert torch.equal(edited_state["h0"], captured["h0"])
    assert edited["raw_text"] != baseline["raw_text"]
    assert edited["actual_edit_l2"] > 0
    assert edited["generation_calls"] == 1
    assert model.actual_generation_calls == 3
    assert science.base.hook_inventory(model) == original_hooks
    assert science.frozen.ROLE != science.ROLE


@pytest.mark.parametrize("layer", [True, 47.0, "55", None, 48])
def test_invalid_layer_rejected_before_any_actual_generation(layer):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), case(), layer=layer, arm="baseline")
    assert model.actual_generation_calls == 0


def test_dynamic100case_matrix_keeps700slots_and_aliases_not_extra_samples():
    value = asset([case(index) for index in range(100)])
    attempts = science.base.planned_attempts(value["cases"], value["banks"])
    assert len(attempts) == 700
    rows = []
    for attempt in attempts:
        alias = attempt["arm"] == "K8"
        attempt["status"] = "aliased" if alias else "completed"
        rows.append({**attempt, "answer_label": "correct", "generation_calls": 0 if alias else 1})
    before = copy.deepcopy(attempts)
    result = science.evaluate(rows, attempts, value, **GOOD_GATES)
    assert attempts == before
    assert result["technical_completed"] is True
    assert result["causal_protocol_gate"] is True
    assert result["n_unique_inputs"] == 100
    assert result["n_planned_conditions"] == 700
    assert result["n_response_conditions"] == 700
    assert result["n_generated_conditions"] == 600
    assert result["n_aliased_conditions"] == 100
    assert result["n_unavailable_conditions"] == 0
    assert result["feature_fit_pair_ids"] == ["original_DISC_fit_pair"]
    assert result["normal_arithmetic_preservation_tested"] is True
    assert result["RD_norm_reference_arm"] == "K24"
    assert result["reasoning_solvability_verified"] is False
    assert result["OFF_only_feature_fit"] is True
    assert result["counterfactual_used_for_fit"] is False
    assert result["heldout_used_for_fit"] is False
    assert result["numeric_controls_used_for_fit"] is False


def test_summary_retains_lure_other_damage_invalid_and_unavailable_denominators():
    value = asset([case(i) for i in range(5)])
    attempts = science.base.planned_attempts(value["cases"], value["banks"])
    rows = []
    baseline = ["lure", "other", "correct", "correct", "correct"]
    edited = ["correct", "correct", "other", "invalid", None]
    for attempt in attempts:
        index = int(attempt["case_id"].split("_")[1])
        arm = attempt["arm"]
        if arm == "K24" and edited[index] is None:
            attempt["status"] = "unavailable"
            continue
        attempt["status"] = "completed"
        label = edited[index] if arm == "K24" else baseline[index]
        rows.append({**attempt, "answer_label": label, "generation_calls": 1})
    result = science.evaluate(rows, attempts, value, **GOOD_GATES)
    stratum = next(s for s in result["strata"] if s["arm"] == "K24")
    assert stratum == {
        "arm": "K24", "condition": "trap", "planned_cases": 5, "available_cases": 4,
        "baseline_correct": 2, "intervention_correct": 2, "foil_to_correct": 1,
        "OTHER_to_correct": 1, "correct_to_noncorrect": 2, "invalid_or_truncated": 1,
    }
    assert result["n_planned_conditions"] == 35
    assert result["n_unavailable_conditions"] == 1
    assert result["n_response_conditions"] == 34
    assert result["causal_protocol_gate"] is True


@pytest.mark.parametrize("gate", list(GOOD_GATES))
def test_each_unpassed_scientific_gate_prevents_complete_marker(gate, capsys):
    value = asset()
    attempts = science.base.planned_attempts(value["cases"], value["banks"])
    for attempt in attempts:
        attempt["status"] = "completed"
    rows = [{**a, "answer_label": "correct", "generation_calls": 1} for a in attempts]
    result = science.evaluate(rows, attempts, value, **{**GOOD_GATES, gate: False})
    assert result["causal_protocol_gate"] is False
    with pytest.raises(ValueError, match="Complete_layer_data_SAE_protocol_required"):
        science.emit_verified_done("unused", result)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("field", ["technical_completed", "causal_protocol_gate"])
@pytest.mark.parametrize("bad", [False, None, 1, "true"])
def test_done_marker_requires_exact_true_not_truthy(field, bad, capsys):
    summary = {**summary_fixture(), field: bad}
    with pytest.raises(ValueError, match="Complete_layer_data_SAE_protocol_required"):
        science.emit_verified_done("unused", summary)
    assert capsys.readouterr().out == ""


def test_exact_own_completion_marker_and_diagnostic_layer_scope(capsys):
    summary = summary_fixture()
    assert science.emit_verified_done("destination", summary) == "destination"
    assert capsys.readouterr().out == (
        "DONE layer/data SAE L55 fresh_route: 620/700 generated; 12 unavailable\n"
    )
    attempts = science.base.planned_attempts([case()], banks())
    result = science.evaluate([], attempts, asset(layer=63), **{**GOOD_GATES, "completed": False})
    assert result["scope"] == "direct_readout_diagnostic"
    assert result["intervention_position"] == "last_actual_native_prefill_token"
    assert result["independent_final_validation"] is False
    assert "K8 has no K8-matched RD" in result["interpretation_limit"]


@pytest.mark.parametrize("present", [False, True])
def test_partial_summary_does_not_invent_missing_source_weight_snapshot(present):
    value = asset()
    if present:
        value["source_named_weight_snapshot"] = None
    else:
        value.pop("source_named_weight_snapshot")
    attempts = science.base.planned_attempts(value["cases"], value["banks"])
    summary = science.evaluate([], attempts, value, **{**GOOD_GATES, "completed": False})
    assert summary["source_named_weight_snapshot_available"] is False
    assert summary["technical_completed"] is False


def test_negative_retained_coefficients_do_not_change_current_recipient_or_error():
    h0 = torch.full((5120,), 2.0, dtype=torch.bfloat16)
    before = h0.clone()
    directions = {0: torch.ones(5120), 1: torch.ones(5120)}
    unit, active = science.base.canonical_unit(h0, {0: -3.0, 1: 0.0}, directions, [0, 1])
    assert torch.equal(h0, before)
    assert torch.equal(unit, before)
    assert active == []


def test_all_rd_controls_use_actual_k24_reference_not_k8_or_answer():
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    directions = {0: torch.zeros(5120), 1: torch.zeros(5120)}
    directions[0][0], directions[1][1] = 1, 1
    random_directions = {}
    for seed in science.SEEDS:
        vector = torch.zeros(5120)
        vector[2] = 1
        random_directions[seed] = vector
    posts, receipts = science.base.make_posts(
        h0, {"indices": [0, 1], "values": [1.0, 2.0]}, banks(), directions, random_directions
    )
    assert receipts["K24"]["actual_l2"] > receipts["K8"]["actual_l2"]
    assert torch.equal(posts["identity"], h0)
    for seed in science.SEEDS:
        receipt = receipts[f"RD_{seed}"]
        assert receipt["target_arm"] == "K24"
        assert receipt["outcomes_read"] is False
        assert receipt["frozen_direction_bytes"] is True
        assert receipt["available"] is True


def test_actual_runtime_dispatch_loads_new_helper_before_model_or_artifact_writes(monkeypatch):
    import scripts

    class Sentinel(Exception):
        pass

    module_name = "scripts.prepare_layer_data_sae_intervention_20261007"
    helper = ModuleType(module_name)
    dispatched = []

    def load_inputs(config, *, root):
        dispatched.append((config, root))
        raise Sentinel("new helper entered before model")

    helper.load_inputs = load_inputs
    monkeypatch.setitem(sys.modules, module_name, helper)
    monkeypatch.setattr(scripts, "prepare_layer_data_sae_intervention_20261007", helper,
                        raising=False)
    config = {"run": {"name": science.PREFIX + "sentinel"}}
    monkeypatch.setitem(science._BOUND, "load_toml", lambda path: config)
    monkeypatch.setitem(science._BOUND, "validate_provenance_assets", lambda cfg, root: {})
    with pytest.raises(Sentinel, match="new helper entered before model"):
        science.run(Path("unused.toml"), Path("does_not_get_created"))
    assert dispatched == [(config, science.ROOT)]
    assert science.frozen.run.__globals__["ROLE"] == science.frozen.ROLE


def test_audit_ast_changes_source_boundary_and_exactly_one_availability_guard():
    from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen

    namespace = audit_namespace()
    binding = namespace["AuditBinding"]()
    original = ast.parse(inspect.getsource(frozen.audit_run))
    rewritten = binding.visit(copy.deepcopy(original))
    assert (binding.fit_blocks, binding.scopes, binding.available_checks) == (1, 1, 1)
    calls = [n for n in ast.walk(rewritten) if isinstance(n, ast.Call)]
    assert sum(isinstance(n.func, ast.Name) and n.func.id == "verify_bank_fit" for n in calls) == 1
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "verify_candidate_bundle"
                   for n in calls)
    # Reverse only the explicitly approved changes; the rest must be AST-identical.
    original_body, actual_body = original.body[0].body, rewritten.body[0].body
    start = next(i for i, node in enumerate(original_body)
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
                 and [n.id for n in node.targets[0].elts if isinstance(n, ast.Name)]
                 == ["report", "bundle_tensors", "scanner_receipt"])
    end = next(i for i in range(start, len(original_body))
               if isinstance(original_body[i], ast.Expr)
               and isinstance(original_body[i].value, ast.Call)
               and isinstance(original_body[i].value.func, ast.Name)
               and original_body[i].value.func.id == "verify_candidate_bundle")
    replacement = next(i for i, node in enumerate(actual_body)
                       if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                       and isinstance(node.value.func, ast.Name)
                       and node.value.func.id == "verify_bank_fit")
    actual_body[replacement:replacement + 1] = copy.deepcopy(original_body[start:end + 1])
    for node in ast.walk(rewritten):
        if isinstance(node, ast.Constant) and node.value == science.WEIGHT_SCOPE:
            node.value = "this_run_initial_to_final_not_historical"
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Call):
            call = node.left
            if (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "runtime" and call.func.attr == "get"
                    and call.args and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == "source_named_weight_snapshot_available"):
                node.comparators[0].value = False
    assert ast.dump(rewritten) == ast.dump(original)


@pytest.mark.parametrize("expression", [
    "runtime.get('source_named_weight_snapshot_available') == False",
    "runtime.get('source_named_weight_snapshot_available') is False",
    "runtime.get('source_named_weight_snapshot_available') is not True",
    "runtime.get('source_named_weight_snapshot_available') is not None",
])
def test_audit_ast_refuses_modified_historical_guard(expression):
    binding = audit_namespace()["AuditBinding"]()
    with pytest.raises(ValueError, match="Unique_frozen_source_snapshot_guard_required"):
        binding.visit(ast.parse(expression, mode="eval"))


def test_audit_availability_guard_is_typed_and_scoped_not_all_false_constants():
    binding = audit_namespace()["AuditBinding"]()
    source = (
        "runtime.get('source_named_weight_snapshot_available') is not False or "
        "other.get('source_named_weight_snapshot_available') is not False or "
        "runtime.get('head_precision_cross_performed') is not False"
    )
    transformed = binding.visit(ast.parse(source, mode="eval"))
    assert binding.available_checks == 1
    code = compile(ast.fix_missing_locations(transformed), "availability", "eval")
    assert eval(code, {"runtime": {"source_named_weight_snapshot_available": True,
                                  "head_precision_cross_performed": False},
                       "other": {"source_named_weight_snapshot_available": False}}) is False
    for bad in (False, None, 1, "true"):
        assert eval(code, {"runtime": {"source_named_weight_snapshot_available": bad,
                                      "head_precision_cross_performed": False},
                           "other": {"source_named_weight_snapshot_available": False}}) is True


def audit_wrapper_namespace(verified):
    from scripts import prepare_layer_data_sae_intervention_20261007 as builder

    tree = ast.parse(AUDIT_PATH.read_text(encoding="utf8"))
    wrapper = [node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name == "audit_run"]
    namespace = {"science": science, "ROOT": ROOT, "Path": Path, "json": json,
                 "STATUS": "verified_FULL_native_layer_data_sae_intervention",
                 "_AUDIT": lambda *args, **kwargs: verified, "builder": builder}
    exec(compile(ast.Module(body=wrapper, type_ignores=[]), str(AUDIT_PATH), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("marker_kind", ["missing", "old", "substring", "wrong_group"])
def test_full_wrapper_rejects_missing_or_nonexact_own_done(tmp_path, marker_kind):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    marker = science.done_marker(summary_fixture())
    lines = {"missing": "", "old": "DONE generic own-layer native causal L55: 620/700",
             "substring": "prefix " + marker, "wrong_group": marker.replace("fresh_route", "old")}
    (artifacts / "job.log").write_text(lines[marker_kind], encoding="utf8")
    verified = {**summary_fixture(), "run_dir": str(tmp_path)}
    namespace = audit_wrapper_namespace(verified)
    with pytest.raises(ValueError, match="Exact_own_SAE_intervention_DONE_required"):
        namespace["audit_run"](tmp_path)


def test_full_wrapper_keeps_verified_denominators_and_ledgers(tmp_path):
    from scripts import prepare_layer_data_sae_intervention_20261007 as builder

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = summary_fixture()
    (artifacts / "job.log").write_text(science.done_marker(summary) + "\n", encoding="utf8")
    rows = [{"case_id": "toy", "generation_calls": 0}]
    attempts = [{"case_id": "toy", "status": "aliased"}]
    encodings = {"toy": {"indices": [0, 1], "values": [-2.0, 3.0]}}
    cohort = {"application_all100_encodings_sha256": builder.digest(builder.encoded(encodings))}
    for name, value in [("response_ledger.json", rows), ("attempt_ledger.json", attempts),
                        ("progress.json", {"elapsed_seconds": 12.5}),
                        ("sparse_activations.json", encodings), ("original_cohort.json", cohort)]:
        (artifacts / name).write_text(json.dumps(value), encoding="utf8")
    verified = {**summary, "run_dir": str(tmp_path), "artifact_file_sha256": {"file": "saved"}}
    result = audit_wrapper_namespace(verified)["audit_run"](tmp_path)
    assert result["status"] == "verified_FULL_native_layer_data_sae_intervention"
    assert result["n_planned_conditions"] == 700
    assert result["rows"] == rows and result["attempts"] == attempts
    assert result["elapsed_seconds"] == 12.5
    assert result["file_sha256"] == {"file": "saved"}
    assert result["source_named_weight_snapshot_available"] is True
    assert result["CF_or_HELD_or_numeric_used_for_fit"] is False


@pytest.mark.parametrize("tamper", ["application_encoding", "sealed_digest"])
def test_full_wrapper_rejects_changed_all100_application_encoding_digest(tmp_path, tamper):
    from scripts import prepare_layer_data_sae_intervention_20261007 as builder

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = summary_fixture()
    encodings = {
        "discovery": {"indices": [0], "values": [3.0]},
        "HELD_application_only": {"indices": [7], "values": [4.0]},
    }
    cohort = {"application_all100_encodings_sha256": builder.digest(builder.encoded(encodings))}
    if tamper == "application_encoding":
        encodings["HELD_application_only"]["values"][0] = 5.0
    else:
        cohort["application_all100_encodings_sha256"] = "0" * 64
    (artifacts / "job.log").write_text(science.done_marker(summary) + "\n", encoding="utf8")
    for name, value in [("response_ledger.json", []), ("attempt_ledger.json", []),
                        ("progress.json", {"elapsed_seconds": 0.1}),
                        ("sparse_activations.json", encodings), ("original_cohort.json", cohort)]:
        (artifacts / name).write_text(json.dumps(value), encoding="utf8")
    verified = {**summary, "run_dir": str(tmp_path), "artifact_file_sha256": {}}
    with pytest.raises(ValueError, match="Original_all100_application_encoding_SHA_changed"):
        audit_wrapper_namespace(verified)["audit_run"](tmp_path)


def test_actual_audit_private_namespace_uses_new_builder_without_frozen_global_mutation():
    assert (ROOT / "scripts/prepare_layer_data_sae_intervention_20261007.py").is_file()
    audit = importlib.import_module("scripts.audit_layer_data_sae_intervention_20261007")
    assert audit._NS is not vars(audit.frozen)
    assert audit._NS["science"] is science
    assert audit._NS["load_inputs"] is audit.builder.load_inputs
    assert audit._NS["source_cases"] is audit.builder.source_cases
    assert audit._NS["verify_bank_fit"] is audit.builder.verify_bank_fit
    assert audit.frozen.science is science.frozen
    assert audit._NS["execution_case"].__globals__ is audit._NS
    assert (audit._BINDING.fit_blocks, audit._BINDING.scopes,
            audit._BINDING.available_checks) == (1, 1, 1)
