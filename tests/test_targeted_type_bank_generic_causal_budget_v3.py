"""CPU native generation/FULL matrix tests; upstream source/SAE proofs are doubles."""

import ast
import copy
import inspect
import io
import json
import shutil
import zipfile
from types import FunctionType

import pytest
import test_prepare_targeted_type_bank_generic_causal_v2_20261007 as fixture
import torch

from experiments.jobs import targeted_type_bank_generic_causal_budget_v3 as science
from scripts import prepare_targeted_type_bank_generic_causal_budget_v3_20261007 as builder


def route_cases():
    return [{"case_id": science.PAIR_ID + "__" + condition, "pair_id": science.PAIR_ID,
             "condition": condition,
             "split": "safety_only" if condition == "counterfactual" else "discovery",
             "question": "CPU toy, not a real source question", "prompt": "CPU\nAnswer:",
             "correct_answer": "3" if condition == "counterfactual" else "10",
             "lure_answer": "10" if condition == "counterfactual" else "3",
             "primary_type": "premise", "family": "source_template",
             "semantic_group": "resource_constrained_path", "evaluation_role": "original_role"}
            for condition in ("trap", "clean", "counterfactual")]


def authority():
    pair = {"pair_id": science.PAIR_ID, "split": "discovery", "behavior_gate": None,
            "original_behavior_gate": None, "extended_behavior_gate": builder.EXTENDED_GATE,
            "fit_state_mode": "original_OFF_only", "budget_composite_candidate": True,
            "whole_family_FULL_collected": True, "original_rows_modified": False,
            "original_ON4096_retained_as_truncated": True, "source_budget": 4096,
            "followup_budget": 8192, "first_token_J_endpoint_applicable": False}
    result = {"protocol": builder.composite.PROTOCOL,
              "source_dataset_sha256": builder.ASSET_SHA,
              "source_model_regime_key": "snapshot_bytes:CPU_fixture",
              "fit_state_mode": "original_OFF_only", "original_behavior_gates_unchanged": True,
              "original_rows_modified": False, "whole96_required_before_SAE_load": True,
              "all_cohort_cases_FULL_verified": True,
              "heldout_CF_or_steering_outcomes_used_for_selection": False,
              "combine_with_ON4096_accuracy_allowed": False,
              "original_source_run_directories": ["results/runs/CPU_fake_source_" + str(i)
                                                   for i in range(3)],
              "budget_source_runs": [{"run_directory": "results/runs/CPU_budget"}],
              "composite_pairs": [pair]}
    result["authority_sha256"] = builder.digest(builder.encoded(result))
    return result


def reseal(value):
    view = {k: v for k, v in value.items() if k != "authority_sha256"}
    value["authority_sha256"] = builder.digest(builder.encoded(view))
    return value


def test_private_globals_original_recipes_and_source_files_untouched():
    assert science.ROLE != science.frozen.ROLE
    assert builder._BOUND is not vars(builder.frozen)
    assert science._EXECUTION is not vars(science.frozen)
    assert builder.frozen.science is science.frozen
    assert builder.frozen.JOB_PATH.endswith("causal_v2.py")
    assert builder._BOUND["science"] is science
    assert science._EXECUTION["ROLE"] == science.ROLE
    assert science.verify_frozen_execution()
    assert builder.verify_frozen_support()


def test_run_ast_only_rebinds_explicit_builder_import():
    original = ast.parse(inspect.getsource(science.frozen.run))
    expected = copy.deepcopy(original)
    node = next(n for n in ast.walk(expected) if isinstance(n, ast.ImportFrom)
                and n.module == "scripts")
    node.names[0].name = science.BUILDER_MODULE.rsplit(".", 1)[1]
    assert len([n for n in ast.walk(original) if isinstance(n, ast.ImportFrom)
                and n.module == "scripts"]) == 1
    assert science._EXECUTION["run"].__globals__["generate_native"] is science.generate_native
    assert science._EXECUTION["run"].__globals__["evaluate"] is science.evaluate
    assert science.frozen.run.__globals__["ROLE"] == science.frozen.ROLE


def test_native_actual_own_L55_head_and_identity_not_historical_fabrication():
    model, processor = fixture.ContextModel(), fixture.ContextProcessor()
    case = route_cases()[0]
    before = science.base.hook_inventory(model)
    row, state = science.generate_native(model, processor, case, layer=55, arm="baseline")
    identity, same = science.generate_native(model, processor, case, layer=55, arm="identity",
                                             replacement=state["h0"])
    assert row["evaluation_role"] == identity["evaluation_role"] == science.ROLE
    assert row["family"] == "premise" and case["family"] == "source_template"
    assert row["raw_text"] == identity["raw_text"]
    assert torch.equal(state["head_input"], same["head_input"])
    assert science.base.hook_inventory(model) == before


@pytest.mark.parametrize("layer", [47, 63, 55.0, True, "55", None])
def test_L55_only_before_any_native_generate(layer):
    model = fixture.ContextModel()
    with pytest.raises(ValueError):
        science.generate_native(model, fixture.ContextProcessor(), route_cases()[0],
                                layer=layer, arm="baseline")
    assert model.actual_generation_calls == 0


def test_metadata_authority_exact_original_None_and_no_input_selection_mutation():
    value = authority()
    before = copy.deepcopy(value)
    assert builder.validate_authority(value)
    fields = builder.attach_authority({}, {"budget_composite_authority": value,
        "budget_run_directories": ["results/runs/CPU_budget"],
        "source_runs": [{"run_directory": p} for p in value["original_source_run_directories"]]})
    assert fields["original_ON4096_behavior_gate"] is None
    assert fields["fit_state_mode"] == "original_OFF_only"
    assert value == before


@pytest.mark.parametrize("change", [
    lambda a: a.update(all_cohort_cases_FULL_verified=False),
    lambda a: a.update(original_rows_modified=True),
    lambda a: a.update(combine_with_ON4096_accuracy_allowed=True),
    lambda a: a.update(fit_state_mode="ON8192"),
    lambda a: a["composite_pairs"][0].update(behavior_gate="B_OTHER"),
    lambda a: a["composite_pairs"][0].update(original_behavior_gate="B_OTHER"),
    lambda a: a["composite_pairs"][0].update(split="heldout"),
    lambda a: a["composite_pairs"][0].update(pair_id="another_family"),
    lambda a: a["composite_pairs"][0].update(followup_budget=8192.0),
    lambda a: a["composite_pairs"][0].update(source_budget=True),
    lambda a: a["composite_pairs"][0].update(first_token_J_endpoint_applicable=True),
    lambda a: a["composite_pairs"][0].update(original_ON4096_retained_as_truncated=False),
    lambda a: a.update(heldout_CF_or_steering_outcomes_used_for_selection=True),
    lambda a: a.update(original_source_run_directories=[{}, "b", "c"]),
    lambda a: a.update(budget_source_runs=[None]),
    lambda a: a.update(budget_source_runs=[{"run_directory": ""}]),
])
def test_resealed_wrong_budget_or_original_protocol_is_not_authority(change):
    value = authority()
    change(value)
    reseal(value)
    with pytest.raises(ValueError):
        builder.validate_authority(value)


def test_changed_authority_hash_fails_before_fresh_scientific_lookup():
    value = authority()
    value["authority_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA"):
        builder.validate_authority(value)


def fixture_recipe(root):
    private = {**vars(fixture), "builder": builder, "cases": route_cases}
    fn = FunctionType(fixture.make_recipe.__code__, private, "make_recipe",
                      fixture.make_recipe.__defaults__)
    asset, anchors, sae, _, processor, proof = fn(root)
    asset["primary_type"] = "premise"
    asset["behavior_gate"] = builder.EXTENDED_GATE
    asset["tested_pair_ids"] = asset["original_DISC_pair_ids"] = [science.PAIR_ID]
    for bank in asset["banks"]:
        bank.update(bank_id="L55_budget8192_" + bank["bank_id"],
                    eligible_pair_ids=[science.PAIR_ID], primary_type="premise",
                    gate=builder.EXTENDED_GATE)
    asset = builder.attach_authority(asset, {"budget_composite_authority": authority(),
        "budget_run_directories": ["results/runs/CPU_budget"],
        "source_runs": asset["source_runs"]})
    return asset, anchors, sae, processor, proof


@pytest.fixture(scope="module")
def temp_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("budget_causal")
    for path in (*builder.SOURCE_CLOSURE, builder.base_builder.MODEL_MANIFEST_PATH,
                 builder.ASSET_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    return root


def test_exact_source_role_and_family_projection_only():
    case = route_cases()[0]
    before = copy.deepcopy(case)
    projected = builder.execution_case(case, {"family": "premise"})
    assert projected == {**case, "family": "premise", "evaluation_role": science.ROLE}
    assert case == before


def test_budget_recipe_old4k_source_flags_and_strength_not_changed(temp_root):
    asset, anchors, *_ = fixture_recipe(temp_root)
    assert builder.validate_asset_anchors(asset, anchors, root=temp_root) == (asset, anchors)
    config = builder.config_for(asset, "a.json", b"{}", "a.pt", b"PT")
    assert config["run"]["job"] == science.JOB
    assert config["causal"]["source_reasoning_budget_qualification"] == 8192
    assert config["causal"]["original_reasoning_budget"] == 4096
    assert config["causal"]["causal_generation_budget"] == 64
    assert asset["alpha"] == science.ALPHA == 1.25
    assert config["generation"]["max_new_tokens"] == 64
    assert config["generation"]["do_sample"] is False


@pytest.mark.parametrize("change", [
    lambda a: a.update(original_ON4096_behavior_gate="B_OTHER"),
    lambda a: a.update(original_ON4096_rows_modified=True),
    lambda a: a.update(first_token_J_endpoint_used_for_selection=True),
    lambda a: a.update(alpha=1.5),
    lambda a: a["cases"][0].update(split="heldout"),
    lambda a: a["cases"][0].update(case_id="different_family__trap"),
    lambda a: a.update(tested_pair_ids=["other_pair"]),
    lambda a: a.update(budget_run_directories=["different_actual_source"]),
])
def test_frozen_budget_input_or_fit_boundaries_cannot_change(temp_root, change):
    asset, anchors, *_ = fixture_recipe(temp_root)
    change(asset)
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=temp_root)


def test_noop_negative_activations_and_short_bank_no_padding():
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    unit, active = science.base.canonical_unit(h0, {0: -2.0}, {0: torch.ones(5120)}, [0])
    assert torch.equal(unit, h0) and not active
    assert len(science.base.planned_attempts(route_cases(), [
        {"feature_ids": [0], "requested_widths": [8], "bank_id": "small"},
        {"feature_ids": [0, 1], "requested_widths": [24], "bank_id": "large"}])) == 21
    assert len(science.base.planned_attempts(route_cases(), [
        {"feature_ids": [0], "requested_widths": [8, 24], "bank_id": "same"}])) == 18


def test_pure_waiting_no_checkpoint_no_files_or_GPU(temp_root, monkeypatch):
    monkeypatch.setattr(builder.base_builder, "read_scanner_bundle",
                        lambda *a, **k: (None, None, {}))
    before = {p for p in temp_root.rglob("*")}
    files, jobs, status = builder.build_inputs("not_ready", root=temp_root)
    assert files == {} and jobs == [] and status["proposals"] == 0
    assert before == {p for p in temp_root.rglob("*")}


def candidate_fixture(monkeypatch):
    asset, _, sae, _, _ = fixture_recipe(builder.ROOT)
    cases = {c["case_id"]: c for c in route_cases()}
    h0s = {cid: torch.full((5120,), 2.0 if c["condition"] == "trap" else 0.0,
                           dtype=torch.bfloat16) for cid, c in cases.items()}
    rows = {science.PAIR_ID + "__" + c: {"valid_complete_answer": True, "answer": a}
            for c, a in (("trap", "13"), ("clean", "10"))}
    fit = {cid: builder.own.canonical_layer_encode(h0, sae)
           for cid, h0 in h0s.items() if not cid.endswith("counterfactual")}
    auth = authority()
    pair = auth["composite_pairs"][0]
    pair.update(primary_type="premise", semantic_group="resource_constrained_path",
                trap_case_id=science.PAIR_ID + "__trap",
                clean_case_id=science.PAIR_ID + "__clean")
    reseal(auth)
    selection = builder.scanner.compile_budget_layer_banks([pair], fit, 55)
    for bank in selection["banks"]:
        bank["decoder_columns_sha256"] = builder.core.tensor_sha(
            sae.W_dec[:, bank["feature_ids"]].contiguous())
    union = sorted({fid for bank in selection["banks"] for fid in bank["feature_ids"]})
    saved = {"layer_zero_based": 55, "h0_by_case": {cid: h0s[cid] for cid in fit},
             "feature_ids": torch.tensor(union, dtype=torch.long),
             "decoder_vectors": sae.W_dec[:, union].contiguous(), "decoder_bias": sae.b_dec}
    bundle = {"layer_zero_based": 55, "encoder_protocol": asset["encoder_protocol"],
              "encoder_algorithm": asset["encoder_algorithm"],
              "sae_checkpoint_receipt": asset["sae_checkpoint_receipt"],
              "original_ON4096_gates_unchanged": True, "fit_state_mode": "original_OFF_only",
              "first_token_J_endpoint_used_for_selection": False,
              "adapter_provenance": builder.scanner.provenance(),
              "fit_case_ids": sorted(fit), "tensor_bundle_key": "CPU",
              "signed_topk50_encodings": fit, "selection": selection,
              "source_runs": asset["source_runs"], "budget_composite_authority": auth,
              "budget_run_directories": ["results/runs/CPU_budget"],
              "dataset_sha256": builder.ASSET_SHA, "model_regime": asset["source_model_regime"],
              "decoder_tensor_sha256": builder.tensor_digest(saved["decoder_vectors"])}
    monkeypatch.setitem(builder._BOUND, "recovered_source_cases",
                        lambda *a, **k: (cases, rows, h0s, h0s))
    monkeypatch.setitem(builder._BOUND, "require_complete_generic", lambda *a, **k: True)
    cohort = {"dataset_sha256": builder.ASSET_SHA, "model_regime": bundle["model_regime"],
              "budget_composite_authority": auth, "composite_pairs": [pair]}
    monkeypatch.setattr(builder.composite, "plan_runs", lambda *a, **k: {"cohorts": [cohort]})
    return bundle, {"CPU": saved}, sae, asset["sae_checkpoint_receipt"]


def test_actual_canonical_encoding_and_extended_bank_recompile_only_OFF(monkeypatch):
    bundle, tensors, sae, receipt = candidate_fixture(monkeypatch)
    before = copy.deepcopy(bundle)
    values = builder.verify_candidate_bundle(bundle, tensors, sae, receipt)
    assert set(values[4]) == {science.PAIR_ID + "__trap", science.PAIR_ID + "__clean"}
    assert bundle == before
    assert len(bundle["selection"]["banks"]) == 1  # small K8/K24 dedup, no padding
    assert bundle["selection"]["banks"][0]["requested_widths"] == [8, 24]
    assert bundle["selection"]["banks"][0]["gate"] == builder.EXTENDED_GATE


@pytest.mark.parametrize("change", [
    lambda b, t: b.update(fit_case_ids=[science.PAIR_ID + "__counterfactual"]),
    lambda b, t: b["signed_topk50_encodings"][science.PAIR_ID + "__trap"][
        "values"].__setitem__(0, 9),
    lambda b, t: b["selection"]["banks"][0].update(feature_ids=[3]),
    lambda b, t: t["CPU"]["h0_by_case"][science.PAIR_ID + "__trap"].add_(1),
    lambda b, t: t["CPU"]["decoder_vectors"].add_(1),
    lambda b, t: b.update(budget_run_directories=["foreign_budget_run"]),
])
def test_candidate_reencoding_coefficients_ids_state_and_budget_cannot_drift(monkeypatch, change):
    bundle, tensors, sae, receipt = candidate_fixture(monkeypatch)
    # Clone source tensors so mutating the saved donor cannot mutate the source double.
    tensors = copy.deepcopy(tensors)
    change(bundle, tensors)
    with pytest.raises(ValueError):
        builder.verify_candidate_bundle(bundle, tensors, sae, receipt)


@pytest.fixture
def pure_proposal(temp_root, monkeypatch):
    asset, _, sae, _, _ = fixture_recipe(temp_root)
    cases = builder.planner.validate_asset(json.loads(
        (temp_root / builder.ASSET_PATH).read_bytes()))
    for case in cases.values():
        case["prompt"] = case["question"] + science.base.native.SUFFIX
    h0s = {cid: torch.ones(5120, dtype=torch.bfloat16) for cid in cases}
    heads = {cid: h0.clone() for cid, h0 in h0s.items()}
    rows = {cid: {"case_id": cid, "first_head_input_sha256": builder.tensor_digest(heads[cid]),
                   "first_head_logits": {"capture_count": 1}} for cid in cases}
    fit = {cid: builder.own.canonical_layer_encode(h0s[cid], sae) for cid in cases
           if cases[cid]["pair_id"] == science.PAIR_ID
           and cases[cid]["condition"] in {"trap", "clean"}}
    bundle = {"layer_zero_based": 55, "asset_path": builder.ASSET_PATH,
              "dataset_sha256": builder.ASSET_SHA, "native_named_weight_snapshot": None,
              "model_regime": asset["source_model_regime"], "source_runs": asset["source_runs"],
              "all_cohort_cases_FULL_verified": True, "selection": {"banks": asset["banks"]},
              "bundle_id": "CPU_budget_pure", "encoder_protocol": asset["encoder_protocol"],
              "encoder_algorithm": asset["encoder_algorithm"],
              "budget_composite_authority": asset["budget_composite_authority"],
              "budget_run_directories": asset["budget_run_directories"]}
    receipt = {"manifest_sha256": "f" * 64, "scanner_directory": "CPU_fake"}
    checkpoint = temp_root / "CPU_fake_checkpoint"
    checkpoint.write_bytes(b"CPU test double, not a real SAE")
    monkeypatch.setattr(builder.base_builder, "read_scanner_bundle",
                        lambda *a, **k: ({"bundles": [bundle]}, {}, receipt))
    monkeypatch.setattr(builder.own, "load_local_layer_sae",
                        lambda *a: (sae, asset["sae_checkpoint_receipt"]))
    # Only upstream FULL source/SAE authorities are test doubles; frozen proposal
    # construction, 96-case count, projection, config and ledger planning are real.
    monkeypatch.setitem(builder._BUILD.__globals__, "verify_candidate_bundle",
                        lambda *a, **k: (cases, rows, h0s, heads, fit))
    monkeypatch.setitem(builder._BUILD.__globals__, "source_cases",
                        lambda *a, **k: (cases, rows, h0s, heads))
    return checkpoint


def test_pure_complete96_builder_injects_authority_before_freezing(temp_root, pure_proposal):
    before = set(temp_root.rglob("*"))
    first = builder.build_inputs("CPU_fake", checkpoint_paths={55: pure_proposal}, root=temp_root)
    second = builder.build_inputs("CPU_fake", checkpoint_paths={55: pure_proposal}, root=temp_root)
    assert first == second and before == set(temp_root.rglob("*"))
    files, jobs, status = first
    assert len(files) == 3 and len(jobs) == status["proposals"] == 1
    assert jobs[0]["expected_unique_inputs"] == 3 and jobs[0]["expected_condition_slots"] == 21
    assert jobs[0]["min_remaining_seconds"] == 1200
    assert jobs[0].get("depends_on", []) == []
    asset = json.loads(next(raw for path, raw in files.items() if path.endswith(".json")))
    assert asset["original_ON4096_behavior_gate"] is None
    assert asset["budget_composite_authority"] == authority()
    assert asset["historical_named_snapshot_claimed"] is False
    assert all(c["pair_id"] == science.PAIR_ID for c in asset["cases"])


@pytest.fixture(scope="module")
def actual_full(temp_root):
    root = temp_root
    asset, anchors, sae, processor, proof = fixture_recipe(root)
    model = fixture.ContextModel()
    ap, pp = "experiments/assets/CPU_budget.json", "experiments/assets/CPU_budget.pt"
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    pt = buffer.getvalue()
    (root / ap).write_bytes(raw)
    (root / pp).write_bytes(pt)
    config = builder.config_for(asset, ap, raw, pp, pt)
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    (root / cp).parent.mkdir(parents=True, exist_ok=True)
    (root / cp).write_text(builder.render_toml(config))
    patch = pytest.MonkeyPatch()
    import huggingface_hub

    patch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "CPU_toy_only")
    patch.setitem(science._EXECUTION, "ROOT", root)
    patch.setattr(science.base.native, "load_model", lambda *a: (model, processor, proof))
    patch.setattr(builder.own, "load_local_layer_sae",
                  lambda *a: (sae, asset["sae_checkpoint_receipt"]))
    source = ({c["case_id"]: c for c in asset["cases"]}, asset["source_OFF_rows"],
              anchors["h0_by_case"], anchors["head_input_by_case"])
    patch.setitem(builder._BOUND, "source_cases", lambda *a, **k: source)
    patch.setitem(builder._BOUND, "verify_scanner_link", lambda *a, **k: True)
    patch.setitem(builder._BOUND, "verify_candidate_bundle", lambda *a, **k: True)
    patch.setattr(builder.base_builder, "read_scanner_bundle", lambda *a, **k: (
        {"bundles": [{"bundle_id": asset["bundle_id"]}]}, {}, asset["scanner_provenance"]))
    destination = science.run(root / cp, root / "outputs")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(destination), run / "artifacts")
    (run / "config.toml").write_bytes((root / cp).read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], ap, pp, cp):
            archive.write(root / path, path)
    # A test-only transport mirror: real emit_verified_done is tested separately.
    (run / "artifacts/job.log").write_text(
        "DONE generic own-layer native causal L55: CPU fixture\n")
    private = {**vars(fixture), "builder": builder}
    repack = FunctionType(fixture.repack.__code__, private, "repack")
    repack(run)
    yield root, run, model, repack
    patch.undo()


def test_native_21_slots_FULL_archive_and_budget_metadata(actual_full):
    root, run, model, _ = actual_full
    result = builder.audit_run(run, root=root, checkpoint="CPU_toy_only")
    assert result["status"] == builder.STATUS
    assert result["causal_protocol_gate"] is True
    assert result["counts"]["planned_conditions"] == 21
    assert result["source_reasoning_budget_authority"] == 8192
    assert result["causal_generation_budget"] == 64
    assert result["original_ON4096_rows_modified"] is False
    assert model.actual_generation_calls == result["n_generated_conditions"]
    assert result["counts"]["aliases"] == 11
    assert result["n_generated_conditions"] == 10
    assert result["n_response_conditions"] == 21


@pytest.mark.parametrize("change", [
    lambda values: values["response_ledger.json"][0].update(evaluation_role="original_role"),
    lambda values: values["response_ledger.json"][0].update(family="source_template"),
    lambda values: values["progress.json"].update(total=21.0),
    lambda values: values["runtime.json"].update(head_precision_cross_performed=True),
    lambda values: values["summary.json"].update(source_reasoning_budget_authority=4096),
])
def test_FULL_recrypto_cannot_hide_protocol_or_row_role_drift(actual_full, tmp_path, change):
    root, original, _, repack = actual_full
    run = tmp_path / "mutated"
    shutil.copytree(original, run)
    values = {p.name: json.loads(p.read_bytes()) for p in (run / "artifacts").glob("*.json")}
    change(values)
    for filename, value in values.items():
        (run / "artifacts" / filename).write_bytes(builder.encoded(value))
    # Use the original allowed repository-relative run location for the audit.
    target = root / "results/runs/CPU_mutated_" / tmp_path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run, target)
    repack(target)
    with pytest.raises(ValueError):
        builder.audit_run(target, root=root, checkpoint="CPU_toy_only")


def test_success_done_marker_and_failed_gate_emit_nothing(capsys):
    summary = {"technical_completed": True, "causal_protocol_gate": True,
               "layer_zero_based": 55, "n_generated_conditions": 21,
               "n_planned_conditions": 21, "n_unavailable_conditions": 0}
    science.emit_verified_done("cpu", summary)
    assert capsys.readouterr().out.startswith("DONE generic own-layer native causal L55:")
    summary["causal_protocol_gate"] = False
    with pytest.raises(ValueError):
        science.emit_verified_done("cpu", summary)
    assert capsys.readouterr().out == ""
