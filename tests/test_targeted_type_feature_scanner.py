"""CPU tiny encoder/support/compiler checks; no official SAE load or GPU calls."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mindscopex_analysis import targeted_type_feature_scanner as scanner
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import scan_targeted_type_features_20261007 as script


def tiny_sae():
    return QwenScopeSAE("toy", 55,
                        torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]]),
                        torch.ones(2, 4), torch.tensor([0., 0., -1., -2.]),
                        torch.tensor([9., 9.]), 3)


def pair(pid, group="g1", kind="relation", gate="A_designated_foil"):
    return {"pair_id": pid, "semantic_group": group, "primary_type": kind,
            "split": "discovery", "discovery_candidate": True,
            "whole_family_FULL_collected": True, "behavior_gate": gate,
            "trap_case_id": pid + "_trap", "clean_case_id": pid + "_clean"}


def sparse(values):
    return {"indices": list(range(len(values))), "values": values}


def test_signed_fp64_own_encoder_exact_bias_no_relu_or_decoder_bias_subtraction():
    sae = tiny_sae()
    h0 = torch.tensor([3., 2.], dtype=torch.bfloat16)
    before = h0.clone()
    result = scanner.canonical_encode(h0, sae)
    assert result["indices"] == [0, 1, 2]
    assert result["values"] == [3., 2., -1.]
    assert result["retained_positive"] == 2 and result["retained_negative"] == 1
    assert result["donor_padding"] is False
    assert torch.equal(h0, before)
    assert scanner.canonical_signed_topk is scanner.canonical_encode
    assert scanner.canonical_encode(h0.clone(), sae) == result


def test_full_boundary_ties_resolved_by_featureid_not_native_topk_unspecified_order():
    sae = tiny_sae()
    sae.W_enc.zero_()
    sae.b_enc.zero_()
    result = scanner.canonical_encode(torch.ones(2, dtype=torch.bfloat16), sae)
    assert result["indices"] == [0, 1, 2]
    assert result["values"] == [0., 0., 0.]
    assert result["boundary_tie_feature_ids"] == [0, 1, 2, 3]
    assert result["outside_K_boundary_tie_known"] is True


@pytest.mark.parametrize("mutation", ["h0_fp32", "h0_nan", "encoder_fp64", "bias_inf", "topk_bool"])
def test_encoder_native_coordinate_and_finite_guards(mutation):
    sae = tiny_sae()
    h0 = torch.ones(2, dtype=torch.bfloat16)
    if mutation == "h0_fp32":
        h0 = h0.float()
    elif mutation == "h0_nan":
        h0[0] = float("nan")
    elif mutation == "encoder_fp64":
        sae.W_enc = sae.W_enc.double()
    elif mutation == "bias_inf":
        sae.b_enc[0] = float("inf")
    else:
        sae.top_k = True
    with pytest.raises(ValueError):
        scanner.canonical_encode(h0, sae)


def test_lineage_weighting_recurrence_support_and_no_padding():
    pairs = [pair("one", "g1"), pair("two", "g1"), pair("three", "g2")]
    encodings = {}
    for pid in ("one", "two"):
        encodings[pid + "_trap"] = sparse([10., 20., -1.])
        encodings[pid + "_clean"] = sparse([0., 0., -1.])
    encodings["three_trap"] = sparse([2., 1., -1.])
    encodings["three_clean"] = sparse([0., 3., -1.])
    result = scanner.compile_banks(pairs, encodings)
    group = result["groups"][0]
    feature = group["ranked_features"][0]
    assert feature["feature_id"] == 0
    assert feature["equal_family_mean_difference"] == 6.0  # not variant-weighted 22/3
    assert feature["positive_family_support"] == 2
    assert feature["all_eligible_pairs"] == 3
    assert feature["positive_contrast_pair_fraction"] == 1.0
    assert {r["feature_id"] for r in group["ranked_features"]} == {0, 1}
    unsupported = next(r for r in group["ranked_features"] if r["feature_id"] == 1)
    assert unsupported["eligible_for_bank"] is False
    assert unsupported["positive_family_support"] == 1
    assert len(result["banks"]) == 1
    assert result["banks"][0]["feature_ids"] == [0]
    assert result["banks"][0]["actual_width"] == 1
    assert result["banks"][0]["requested_widths"] == [8, 24]
    assert result["banks"][0]["scope"] == "type_common_candidate"


def test_A_and_OTHER_families_do_not_become_type_common_when_pooled():
    pairs = [pair("one", "g1"), pair("two", "g2", gate="B_OTHER")]
    encodings = {pid + suffix: sparse([1. if suffix == "_trap" else 0.])
                 for pid in ("one", "two") for suffix in ("_trap", "_clean")}
    result = scanner.compile_banks(pairs, encodings)
    assert len(result["banks"]) == 2
    assert all(bank["scope"] == "family_exploratory_candidate" for bank in result["banks"])
    assert all(bank["all_eligible_families"] == 1 for bank in result["banks"])


def test_equal_scores_have_fixedfeatureID_order_and_exact_K8_K24_widths():
    pairs = [pair("one")]
    result = scanner.compile_banks(pairs, {
        "one_trap": sparse([1.] * 30), "one_clean": sparse([0.] * 30),
    })
    assert [bank["feature_ids"] for bank in result["banks"]] == [list(range(8)), list(range(24))]
    assert [bank["requested_widths"] for bank in result["banks"]] == [[8], [24]]


def test_negative_or_zero_trap_and_unretained_preactivation_do_not_make_candidates():
    result = scanner.compile_banks([pair("one")], {
        "one_trap": sparse([-1., 0.]), "one_clean": sparse([-5., -5.]),
    })
    assert result["status"] == "no_candidates"
    assert result["banks"] == []
    assert result["groups"][0]["positive_supported_candidates"] == 0


@pytest.mark.parametrize("mutation", ["held", "CF", "incomplete", "unknown_gate", "duplicate"])
def test_no_heldout_CF_partial_or_duplicated_fit(mutation):
    pairs = [pair("one")]
    if mutation == "held":
        pairs[0]["split"] = "internal_heldout_development"
    elif mutation == "CF":
        pairs[0]["split"] = "safety_only"
    elif mutation == "incomplete":
        pairs[0]["whole_family_FULL_collected"] = False
    elif mutation == "unknown_gate":
        pairs[0]["behavior_gate"] = "other_is_lure"
    else:
        pairs.append(copy.deepcopy(pairs[0]))
    with pytest.raises(ValueError):
        scanner.compile_banks(pairs, {"one_trap": sparse([1.]), "one_clean": sparse([0.])})


@pytest.mark.parametrize("record", [{"indices": [True], "values": [1.]},
                                    {"indices": [1, 1], "values": [1., 1.]},
                                    {"indices": [1], "values": [True]},
                                    {"indices": [1], "values": [float("nan")]},
                                    {"indices": [1], "values": []}])
def test_sparse_record_corruption(record):
    with pytest.raises(ValueError):
        scanner.sparse_mapping(record)


def test_wrong_checkpoint_rejected_before_tensor_load(tmp_path, monkeypatch):
    path = tmp_path / "fake_sae.pt"
    path.write_bytes(b"not an official checkpoint")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("must not torch.load wrong SHA"))
    with pytest.raises(ValueError, match="exact_pinned"):
        scanner.load_local_pinned_sae(path)


def test_waiting_and_no_candidates_do_not_load_SAE_or_read_model(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "load_local_pinned_sae",
                        lambda *a: pytest.fail("no eligible pairs"))
    result, tensors = script.scan_runs([], root=tmp_path, sae_path="neverload")
    assert result["status"] == "waiting_FULL_sources"
    assert tensors is None and result["SAE_loaded"] is False
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(script.planner, "plan_runs", lambda *a, **k: {
        "cohorts": [{"paired_gates": []}]})
    result, tensors = script.scan_runs([], root=tmp_path, sae_path="neverload")
    assert result["status"] == "no_candidates" and tensors is None


def test_eligible_behavior_without_checkpoint_is_explicit_waiting(tmp_path, monkeypatch):
    monkeypatch.setattr(script.planner, "plan_runs", lambda *a, **k: {
        "cohorts": [{"paired_gates": [{"discovery_candidate": True}]}]})
    result, tensors = script.scan_runs([], root=tmp_path)
    assert result["status"] == "waiting_existing_local_pinned_L55_SAE"
    assert result["SAE_loaded"] is False and tensors is None


def test_output_is_explicit_immutable_local_and_tensor_hash_manifest_complete(tmp_path):
    report, _ = script.scan_runs([], root=tmp_path)
    tensors = {"example": {"h0_by_case": {"one": torch.ones(2, dtype=torch.bfloat16)}}}
    path = "results/analysis/targeted_20261007/scanner_test"
    manifest = script.save_bundle(path, report, tensors, root=tmp_path)
    directory = tmp_path / path
    assert set(p.name for p in directory.iterdir()) == {
        "scan.json", "feature_bank.json", "feature_bank_tensors.pt", "bundle_manifest.json"}
    for name, proof in manifest["files"].items():
        assert scanner.file_sha(directory / name) == proof["sha256"]
        assert (directory / name).stat().st_size == proof["size_bytes"]
    script.save_bundle(path, report, tensors, root=tmp_path)
    changed = copy.deepcopy(report)
    changed["status"] = "different"
    with pytest.raises(ValueError, match="frozen"):
        script.save_bundle(path, changed, tensors, root=tmp_path)
    with pytest.raises(ValueError, match="Dedicated"):
        script.save_bundle("results/runs/old", report, tensors, root=tmp_path)


def test_pure_default_cli_runs_without_heavy_model_or_SAE():
    path = Path(__file__).resolve().parents[1] / "scripts/scan_targeted_type_features_20261007.py"
    completed = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                               check=True, timeout=15)
    result = json.loads(completed.stdout)
    assert result["status"] == "waiting_FULL_sources"
    assert result["model_generation_calls"] == result["queue_writes"] == 0
    assert result["causal_effect_tested"] is False


def full_proposal_fixture(tmp_path, monkeypatch):
    """A synthetic audited-source adapter fixture, not a fake real FULL claim."""
    run = tmp_path / "results/runs/20261007-000000_fixture"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    proposal_pair = pair("one")
    vectors, rows, cases, anchor_records = {}, [], [], {}
    for condition, numbers in (("trap", [3., 2.]), ("clean", [1., 1.])):
        cid = "one_" + condition
        h0 = torch.tensor(numbers, dtype=torch.bfloat16)
        vectors[cid] = {55: h0}
        row = {"case_id": cid, "enable_thinking": False, "prompt_token_ids": [1, 2],
               "generated_token_ids": [3, 4], "raw_text": "2<|im_end|>",
               "source_metadata": "all original values preserved"}
        rows.append(row)
        cases.append({"case_id": cid, "condition": condition, "split": "discovery",
                      "prompt": "question"})
        anchor_records[cid] = {"shape_dtype_and_h0_sha256": {"55": scanner.tensor_sha(h0)}}
    torch.save(vectors, artifacts / "off_prefill_states.pt")
    hashes = {}
    for name, value in (("case_metadata.json", cases), ("baselines.json", rows)):
        raw = script.planner.encoded(value)
        (artifacts / name).write_bytes(raw)
        hashes[name] = script.planner.digest(raw)
    source = {"run_directory": run.relative_to(tmp_path).as_posix(),
              "status": "verified_FULL_behavior_and_cached_states",
              "job": script.planner.STRUCTURAL_JOB, "source_audit_file_sha256": hashes,
              "cache": {"file": "off_prefill_states.pt", "file_sha256":
                        scanner.file_sha(artifacts / "off_prefill_states.pt"),
                        "cases": anchor_records}}
    for filename, field in (("config.toml", "source_config_sha256"),
                            ("source.zip", "source_zip_sha256"),
                            ("artifacts.zip", "archive_sha256"),
                            ("collection_receipt.json", "receipt_sha256")):
        (run / filename).write_bytes(b"fixture literal " + filename.encode())
        source[field] = scanner.file_sha(run / filename)
    cohort = {"paired_gates": [proposal_pair], "source_runs": [source["run_directory"]],
              "model_regime": {"key": "named_parameters_fixture", "model_proof": {
                  "named_parameter_snapshot": {"non_head_weights_sha256": "a" * 64}}},
              "dataset_sha256": "e" * 64, "asset_path": "fixture_asset.json",
              "all_cohort_cases_FULL_verified": True,
              "required_later_evaluation_case_ids": {
                  "discovery": ["one_trap", "one_clean"],
                  "internal_heldout_development": ["held_trap", "held_clean"],
                  "safety_only": ["changed_premise"],
              }}
    monkeypatch.setattr(script.planner, "plan_runs", lambda *a, **k: {
        "sources": [source], "cohorts": [cohort]})
    monkeypatch.setattr(scanner, "load_local_pinned_sae", lambda path: (tiny_sae(), {
        "file_sha256": scanner.SAE_FILE_SHA, "revision": scanner.SAE_REVISION}))
    return run, cohort


def test_full_scanner_bundle_preserves_DISC_and_absent_old_metadata(tmp_path, monkeypatch):
    full_proposal_fixture(tmp_path, monkeypatch)
    result, tensors = script.scan_runs([], root=tmp_path, sae_path="CPU toy only")
    assert result["status"] == "candidate_bundles_only"
    assert result["causal_effect_tested"] is False
    bundle = result["bundles"][0]
    assert bundle["fit_case_ids"] == ["one_clean", "one_trap"]
    assert "held_trap" not in bundle["signed_topk50_encodings"]
    assert "changed_premise" not in bundle["signed_topk50_encodings"]
    assert bundle["native_named_weight_snapshot_available"] is True
    for record in bundle["native_source_cases"].values():
        assert record["first_head_logits"] is None and record["head_input_sha256"] is None
        assert record["head_input_and_logits_available"] is False
        assert record["source_OFF_row"]["source_metadata"] == "all original values preserved"
    payload = tensors[bundle["tensor_bundle_key"]]
    assert payload["head_input_by_case"] == {}
    assert payload["feature_ids"].tolist() == [0, 1]
    assert scanner.tensor_sha(payload["decoder_vectors"]) == bundle["decoder_tensor_sha256"]
    assert bundle["selection"]["banks"][0]["actual_width"] == 2
    assert bundle["selection"]["banks"][0]["requested_widths"] == [8, 24]


@pytest.mark.parametrize("filename", ["config.toml", "source.zip", "artifacts.zip",
                                      "collection_receipt.json", "artifacts/baselines.json",
                                      "artifacts/case_metadata.json",
                                      "artifacts/off_prefill_states.pt"])
def test_scan_fails_closed_if_source_changes_after_FULL_audit(tmp_path, monkeypatch, filename):
    run, _ = full_proposal_fixture(tmp_path, monkeypatch)
    with (run / filename).open("ab") as handle:
        handle.write(b"changed after auditor returned")
    with pytest.raises(ValueError, match="changed_after"):
        script.scan_runs([], root=tmp_path, sae_path="CPU toy only")
