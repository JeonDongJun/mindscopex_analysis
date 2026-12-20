"""CPU-only authority-boundary and unchanged numerical-compiler regressions."""

import copy
import json
from pathlib import Path

import pytest
import torch

from scripts import plan_targeted_budget_composite_20261007 as planner
from scripts import scan_targeted_budget_composite_20261007 as scanner

ROOT = Path(__file__).resolve().parents[1]


def fixture(complete=True):
    asset = json.loads((ROOT / planner.original.recovery.ASSET).read_bytes())
    chosen = [c for c in asset["cases"] if c["pair_id"] == "key_bound_shortest_route__p01"]
    cases = {c["case_id"]: {**c, "prompt": c["question"] + "\nAnswer:"} for c in chosen}
    trap = next(c for c in cases.values() if c["condition"] == "trap")
    clean = next(c for c in cases.values() if c["condition"] == "clean")
    rows = {}
    head = {"correct_first_token_id": 16, "lure_first_token_id": 18}
    for case in cases.values():
        for mode in (False, True):
            is_trap = case is trap
            row = {"case_id": case["case_id"], "valid_complete_answer": not (is_trap and mode),
                   "hit_max_tokens": is_trap and mode,
                   "answer_label": "truncated" if is_trap and mode else
                       "other" if is_trap else "correct",
                   "answer": None if is_trap and mode else "13" if is_trap else
                       case["correct_answer"],
                   "generated_token_ids": [16, 18] if is_trap else [16, 15],
                   "first_head_logits": head, "first_head_input_sha256": "head"}
            rows[case["case_id"], mode] = row
    source = {"run_directory": "results/runs/source", "archive_sha256": "oldzip",
              "source_zip_sha256": "oldsource", "source_config_sha256": "oldconfig"}
    source_evidence = {"run_dir": source["run_directory"], "archive_sha256": "oldzip",
                       "source_zip_sha256": "oldsource", "config_sha256": "oldconfig"}
    pair = {"pair_id": trap["pair_id"], "trap_case_id": trap["case_id"],
            "clean_case_id": clean["case_id"], "primary_type": "premise",
            "semantic_group": trap["semantic_group"], "split": "discovery",
            "behavior_gate": None, "discovery_candidate": False,
            "whole_family_FULL_collected": complete}
    cohort = {"paired_gates": [pair], "dataset_sha256": "dataset",
              "model_regime": {"key": "native27"}, "source_runs": [source["run_directory"]],
              "all_cohort_cases_FULL_verified": complete}
    report = {"cohorts": [cohort], "sources": [source]}
    candidate = {**trap, "source_trap_OFF64": rows[trap["case_id"], False],
                 "source_trap_ON4096": rows[trap["case_id"], True],
                 "source_clean_OFF64": rows[clean["case_id"], False],
                 "source_evidence": source_evidence}
    new = {"case_id": trap["case_id"], "followup_outcome": "recovered_correct",
           "valid_complete_answer": True, "answer_label": "correct", "answer": "10",
           "first_head_logits": head, "first_head_input_sha256": "head",
           "prefix_comparison": {"source_prefix_tokens": 4096, "compared_tokens": 4096,
                                 "prefix_bit_exact": True, "first_mismatch_index": None}}
    packet = {"asset": {"cases": [candidate]}, "rows": [new],
              "run_directory": "results/runs/new8192", "source_zip_sha256": "newsource",
              "config_sha256": "newconfig", "workflow": {"status": "succeeded"},
              "audit": {"archive_sha256": "newzip"}}
    ownership = {cid: source for cid in cases}
    return report, [packet], cases, rows, ownership


def test_original_rows_gates_and_metadata_remain_unchanged():
    args = fixture()
    before = copy.deepcopy(args)
    result = planner._compose(*args)
    assert args == before
    assert result["original_behavior_plan"] == before[0]
    pair = result["cohorts"][0]["composite_pairs"][0]
    assert pair["behavior_gate"] is None
    assert pair["original_behavior_gate"] is None
    assert pair["extended_behavior_gate"] == planner.GATES["other"]
    assert pair["budget_composite_candidate"] is True
    assert pair["first_token_J_endpoint_applicable"] is False
    assert result["eligible_composite_pairs"] == 1
    assert result["ON8192_hidden_states_used"] is False


def test_positive_waits_whole96_before_fit():
    result = planner._compose(*fixture(complete=False))
    assert result["eligible_composite_pairs"] == 0
    assert result["positive_recovered_pairs_waiting_whole96"] == 1
    view, projection = scanner.numeric_fit_view(result)
    assert view["cohorts"] == [] and projection == []


@pytest.mark.parametrize("mutation", [
    "semantic_family", "original_off", "original_on", "source_zip", "head",
    "prefix_count", "prefix_mismatch", "whole_answer", "heldout", "preexisting_gate",
])
def test_unrelated_source_or_output_mismatch_rejected(mutation):
    args = fixture()
    report, packets, _, rows, _ = args
    candidate, new = packets[0]["asset"]["cases"][0], packets[0]["rows"][0]
    if mutation == "semantic_family":
        candidate["family"] = "premise"
    elif mutation == "original_off":
        candidate["source_trap_OFF64"] = {**candidate["source_trap_OFF64"], "answer": "3"}
    elif mutation == "original_on":
        candidate["source_trap_ON4096"] = {**candidate["source_trap_ON4096"], "answer": "10"}
    elif mutation == "source_zip":
        candidate["source_evidence"]["source_zip_sha256"] = "different"
    elif mutation == "head":
        new["first_head_input_sha256"] = "different"
    elif mutation == "prefix_count":
        new["prefix_comparison"]["compared_tokens"] = 4096.0
    elif mutation == "prefix_mismatch":
        new["prefix_comparison"]["first_mismatch_index"] = 0
    elif mutation == "whole_answer":
        new["answer"] = "13"
    elif mutation == "heldout":
        candidate["split"] = "internal_heldout_development"
    else:
        report["cohorts"][0]["paired_gates"][0]["behavior_gate"] = "B_OTHER"
    assert rows
    with pytest.raises(ValueError):
        planner._compose(*args)


def test_still_truncated_is_not_zero_or_candidate():
    args = fixture()
    args[1][0]["rows"][0]["followup_outcome"] = "still_truncated"
    result = planner._compose(*args)
    assert result["eligible_composite_pairs"] == 0
    assert result["cohorts"][0]["composite_pairs"] == []


def test_repeated_followup_result_selection_forbidden():
    args = fixture()
    args[1].append(copy.deepcopy(args[1][0]))
    with pytest.raises(ValueError, match="Repeated_followup"):
        planner._compose(*args)


def test_numeric_fit_projection_is_private_and_compiler_identical():
    composite = planner._compose(*fixture())
    before = copy.deepcopy(composite)
    fit, projection = scanner.numeric_fit_view(composite)
    assert composite == before
    pair = fit["cohorts"][0]["paired_gates"][0]
    assert pair["behavior_gate"] == "B_OTHER"
    assert projection[0]["original_behavior_gate"] is None
    encodings = {pair["trap_case_id"]: {"indices": [1, 2], "values": [2.0, -1.0]},
                 pair["clean_case_id"]: {"indices": [1, 2], "values": [1.0, -2.0]}}
    from mindscopex_analysis import targeted_type_feature_scanner as core
    selection = core.compile_banks([pair], encodings)
    bundle = {"bundle_id": "L55_a", "layer_zero_based": 55, "dataset_sha256": "dataset",
              "model_regime": {"key": "native27"}, "selection": selection}
    report = {"bundles": [bundle]}
    tensor = {"L55_a": {"h0_by_case": {"trap": torch.ones(2)}}}
    actual, tensors = scanner.annotate_extended(report, tensor, composite, projection, {})
    bank = actual["bundles"][0]["selection"]["banks"][0]
    assert bank["feature_ids"] == [1]  # Negative retained activation is not selected.
    assert bank["gate"] == planner.GATES["other"]
    assert bank["original_behavior_gate"] is None
    assert bank["numeric_compiler_projected_gate"] == "B_OTHER"
    assert bank["bank_id"].startswith("L55_budget8192_")
    assert actual["behavior_gate_plan"] == composite
    assert set(tensors) == {"budget8192_L55_a"}
    assert scanner.canonical_layer_encode is scanner.frozen.canonical_layer_encode


def test_support_hashes_and_no_frozen_globals_change():
    before = dict(vars(scanner.frozen))
    proof = scanner.provenance(root=ROOT)
    assert proof["original_module_globals_modified"] is False
    assert dict(vars(scanner.frozen)) == before


def test_whole_prefix_and_head_required_even_if_no_recovery():
    args = fixture()
    args[1][0]["rows"][0]["followup_outcome"] = "still_truncated"
    args[1][0]["rows"][0]["prefix_comparison"]["prefix_bit_exact"] = False
    with pytest.raises(ValueError, match="all4096"):
        planner._compose(*args)


def test_public_layer_compile_exactly_reproduces_extended_selection():
    composite = planner._compose(*fixture())
    pairs = composite["cohorts"][0]["composite_pairs"]
    pair = pairs[0]
    encodings = {
        pair["trap_case_id"]: {"indices": [1, 2], "values": [3.0, -1.0],
                               "layer_zero_based": 55},
        pair["clean_case_id"]: {"indices": [1, 2], "values": [1.0, -2.0],
                                "layer_zero_based": 55},
    }
    expected = scanner.compile_budget_layer_banks(pairs, encodings, 55)
    view, projection = scanner.numeric_fit_view(composite)
    selected = scanner.frozen.compile_layer_banks(
        view["cohorts"][0]["paired_gates"], encodings, 55)
    report = {"bundles": [{"bundle_id": "L55_a", "layer_zero_based": 55,
                          "dataset_sha256": "dataset", "model_regime": {"key": "native27"},
                          "selection": selected}]}
    actual, _ = scanner.annotate_extended(report, None, composite, projection, {})
    assert actual["bundles"][0]["selection"] == expected
    encodings[pair["trap_case_id"]]["layer_zero_based"] = 47
    with pytest.raises(ValueError, match="own_layer"):
        scanner.compile_budget_layer_banks(pairs, encodings, 55)


def test_current_artifact_hashes_not_sidecar_are_authority(tmp_path):
    run = tmp_path / "results/runs/source"
    (run / "artifacts").mkdir(parents=True)
    case_raw, row_raw = b"[]", b"[]"
    (run / "artifacts/case_metadata.json").write_bytes(case_raw)
    (run / "artifacts/baselines.json").write_bytes(row_raw)
    record = {"run_directory": "results/runs/source",
              "status": "verified_FULL_behavior_and_cached_states",
              "asset_path": planner.original.recovery.ASSET,
              "dataset_sha256": planner.original.recovery.ASSET_SHA,
              "fresh_source_auditor_proof": {"family_collision_recovery": {
                  "FULL_all_member_sha256": {
                      "case_metadata.json": planner.digest(case_raw),
                      "baselines.json": planner.digest(row_raw)}}}}
    assert planner._source_data({"sources": [record]}, root=tmp_path) == ({}, {}, {})
    (run / "artifacts/baselines.json").write_bytes(b"[{}]")
    with pytest.raises(ValueError, match="changed_after_audit"):
        planner._source_data({"sources": [record]}, root=tmp_path)


def test_followup_requires_actual_successful_controller_fingerprint(tmp_path):
    run = tmp_path / "results/runs/source"
    run.mkdir(parents=True)
    raw = b"frozen configuration"
    (run / "config.toml").write_bytes(raw)
    config_path = tmp_path / "experiments/configs/followup.toml"
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(raw)
    entry = {"id": "followup", "config": "experiments/configs/followup.toml"}
    prior = {"status": "succeeded", "fingerprint": planner.fingerprint(entry),
             "run_dir": str(run)}
    config = {"run": {"name": "followup"}}
    plan, state = {"jobs": [entry]}, {"jobs": {"followup": prior}}
    assert planner._followup_workflow(run, config, root=tmp_path, plan=plan,
                                      state=state)["state_modified"] is False
    for field, value in (("status", "running"), ("fingerprint", "wrong"),
                         ("run_dir", "results/runs/other")):
        changed = copy.deepcopy(state)
        changed["jobs"]["followup"][field] = value
        with pytest.raises(ValueError, match="followup_routing"):
            planner._followup_workflow(run, config, root=tmp_path, plan=plan, state=changed)


def test_pinned_new_support_rejects_tampering(tmp_path):
    # Original helper checks are separately covered by their frozen suites.
    # Copying the entire closure preserves these real source pins.
    closure = set(planner.PINNED_SUPPORT) | set(planner.budget.PINNED_SUPPORT)
    closure |= set(planner.original.SOURCE_CLOSURE) | {planner.SCRIPT_PATH}
    for path in closure:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())
    planner.provenance(root=tmp_path)
    target = tmp_path / planner.budget.JOB_PATH
    target.write_bytes(target.read_bytes() + b"\n# unrelated modification\n")
    with pytest.raises(ValueError, match="composite_support"):
        planner.provenance(root=tmp_path)
